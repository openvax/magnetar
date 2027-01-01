# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Phase 3 tests for Wave 1 multi-VM long-read alignment chunking (N_align in 1..4).

Covers C99 ``bam_reset_fastq --stride N --offset K`` and Python fallback partitioning,
real ``minimap2`` + ``samtools`` end-to-end record parity (including MAPQ=0 paralogs,
0x800 supplementary split reads, and MM/ML methylation tags), zero-merge-VM DAG wiring
across all 5 backends, Illumina/WES rejection guardrails, and Monte Carlo anti-blowup checks.
"""

from __future__ import annotations

import io
import json
import queue
import random
import shutil
import subprocess
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from magnetar.cloud_pipeline import remote, runner, sharding, worker
from magnetar.io_architecture import detect_htslib_compile_flags
from magnetar.manifest import AssayInput, PatientManifest
from magnetar.topology import (
    BudgetExceededError,
    DatasetProfile,
    NoFeasibleTopologyError,
    TopologyObjective,
    default_gcp_capacity_snapshot,
    plan_optimal_topology,
    select_from_pareto_frontier,
)
from magnetar.ultra_dag import (
    UltraDagConfig,
    align_chunk_assay_and_index,
    build_fused_ultra_workflow,
    fused_role_key,
    is_align_chunk_role,
    wave1_dna_roles,
)
from magnetar.workflow import BackendRuntimeConfig


def _compile_bam_reset_fastq(tmp_path: Path) -> Path | None:
    """Compile C99 bam_reset_fastq.c with -Wall -Wextra -Werror when compiler & htslib are available."""
    cc = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
    if not cc:
        return None
    flags = detect_htslib_compile_flags(extra_prefixes=("/opt/homebrew",))
    if flags is None:
        return None
    cflags, lflags = flags
    src = Path(worker.__file__).resolve().parent / "bam_reset_fastq.c"
    out_bin = tmp_path / "bam_reset_fastq"
    subprocess.run(
        [cc, "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror", *cflags, str(src), *lflags, "-o", str(out_bin)],
        check=True,
    )
    return out_bin


def _parse_fastq_records(text: str) -> list[tuple[str, str, str]]:
    """Parse FASTQ text into list of (header_line, seq, qual)."""
    lines = [ln for ln in text.splitlines() if ln]
    assert len(lines) % 4 == 0
    recs: list[tuple[str, str, str]] = []
    for i in range(0, len(lines), 4):
        assert lines[i].startswith("@")
        assert lines[i + 2] == "+"
        recs.append((lines[i], lines[i + 1], lines[i + 3]))
    return recs


def _make_synthetic_hifi_fixture(tmp_path: Path) -> tuple[Path, Path, dict[str, int]]:
    """Build a realistic multi-chromosome HiFi reference + uBAM/BAM fixture containing:
    - Unique single-copy sequences across chr1, chr2, chr3, chr4
    - An identical 650 bp duplicated paralogous segment shared by chr1 and chr2 (producing MAPQ=0 reads)
    - Chimeric split reads spanning chr1 and chr3 (producing 0x800 supplementary + SA:Z tags)
    - Forward & reverse-complemented reads with MM:Z:/ML:B:C 5mC methylation tags
    - Secondary (0x100) and supplementary (0x800) records plus unmapped primary reads
    """
    rng = random.Random(314159)
    bases = "ACGT"

    def _rand_seq(n: int) -> str:
        return "".join(rng.choice(bases) for _ in range(n))

    paralog_seq = _rand_seq(650)
    # Build 4 contigs of 3,000 bp each; place the exact same 650 bp paralog on chr1 and chr2.
    seqs = {
        "chr1": _rand_seq(900) + paralog_seq + _rand_seq(1450),
        "chr2": _rand_seq(1100) + paralog_seq + _rand_seq(1250),
        "chr3": _rand_seq(3000),
        "chr4": _rand_seq(3000),
    }
    contigs = {c: len(s) for c, s in seqs.items()}
    ref = tmp_path / "ref.fa"
    ref.write_text("".join(f">{c}\n{s}\n" for c, s in seqs.items()), encoding="utf-8")
    subprocess.run(["samtools", "faidx", str(ref)], check=True)

    comp = str.maketrans("ACGTNacgtn", "TGCANtgcan")

    def _revcomp(s: str) -> str:
        return s.translate(comp)[::-1]

    sam_lines = ["@HD\tVN:1.6\tSO:unsorted\n"]
    for c, length in contigs.items():
        sam_lines.append(f"@SQ\tSN:{c}\tLN:{length}\n")

    read_idx = 0
    # 1. Unique primary reads on all 4 contigs (mix of forward unmapped, reverse-mapped, forward-mapped + MM/ML)
    for chrom, seq_ref in seqs.items():
        for k in range(5):
            start = 100 + k * 140
            rseq = seq_ref[start : start + 420]
            rqual = "I" * len(rseq)
            qname = f"hifi_unique_{chrom}_{read_idx}"
            read_idx += 1
            if k % 3 == 0:
                # Unaligned uBAM record (FLAG 4) with 5mC MM/ML tags
                sam_lines.append(
                    f"{qname}\t4\t*\t0\t0\t*\t*\t0\t0\t{rseq}\t{rqual}\tMM:Z:C+m?,1,3,2;\tML:B:C,230,40,245\n"
                )
            elif k % 3 == 1:
                # Reverse-mapped record (FLAG 16) to verify reset reverse-complementing + MM/ML preservation
                rc_seq = _revcomp(rseq)
                sam_lines.append(
                    f"{qname}\t16\t{chrom}\t{start + 1}\t60\t{len(rseq)}M\t*\t0\t0\t{rc_seq}\t{rqual}\tMM:Z:C+m?,0,4;\tML:B:C,210,190\n"
                )
                # Attach a secondary (0x100) and supplementary (0x800) record that bam_reset_fastq must skip.
                sam_lines.append(f"{qname}\t256\t{chrom}\t{start + 1}\t0\t{len(rseq)}M\t*\t0\t0\t*\t*\n")
                sam_lines.append(f"{qname}\t2048\t{chrom}\t{start + 10}\t20\t200S220M\t*\t0\t0\t*\t*\n")
            else:
                sam_lines.append(
                    f"{qname}\t0\t{chrom}\t{start + 1}\t60\t{len(rseq)}M\t*\t0\t0\t{rseq}\t{rqual}\tMM:Z:C+m?,2;\tML:B:C,250\n"
                )

    # 2. Multi-mapping paralog reads drawn strictly from inside the identical 650 bp duplicated block (MAPQ=0!)
    for p_i in range(4):
        pseq = paralog_seq[20 + p_i * 25 : 20 + p_i * 25 + 420]
        sam_lines.append(
            f"hifi_paralog_{p_i}\t4\t*\t0\t0\t*\t*\t0\t0\t{pseq}\t{'I' * len(pseq)}\tMM:Z:C+m?,0;\tML:B:C,200\n"
        )

    # 3. Chimeric split reads (450 bp from chr1 + 450 bp from chr3 -> produces 0x800 + SA:Z tag!)
    for s_i in range(4):
        left = seqs["chr1"][1700 + s_i * 40 : 1700 + s_i * 40 + 450]
        right = seqs["chr3"][1000 + s_i * 40 : 1000 + s_i * 40 + 450]
        chim = left + right
        sam_lines.append(
            f"hifi_split_{s_i}\t4\t*\t0\t0\t*\t*\t0\t0\t{chim}\t{'I' * len(chim)}\tMM:Z:C+m?,5,2;\tML:B:C,180,240\n"
        )

    # 4. Truly unmappable random reads (stay unmapped after minimap2)
    for u_i in range(3):
        useq = "A" * 120 + "T" * 120
        sam_lines.append(f"hifi_unmapped_{u_i}\t4\t*\t0\t0\t*\t*\t0\t0\t{useq}\t{'I' * len(useq)}\n")

    sam_path = tmp_path / "input.sam"
    bam_path = tmp_path / "input.bam"
    sam_path.write_text("".join(sam_lines), encoding="utf-8")
    subprocess.run(["samtools", "view", "-b", "-o", str(bam_path), str(sam_path)], check=True)
    return ref, bam_path, contigs


def _extract_full_alignment_signature(aln_path: Path, ref_path: Path) -> list[tuple[str, str, str, str, str, str, str]]:
    """Return sorted exact (qname, flag, rname, pos, mapq, cigar, SA|MM|ML) tuples."""
    proc = subprocess.run(
        ["samtools", "view", "-T", str(ref_path), str(aln_path)],
        check=True,
        capture_output=True,
        text=True,
    )
    rows: list[tuple[str, str, str, str, str, str, str]] = []
    for line in proc.stdout.splitlines():
        parts = line.split("\t")
        tags = sorted(t for t in parts[11:] if t.startswith(("MM:", "ML:", "SA:", "RG:")))
        rows.append((parts[0], parts[1], parts[2], parts[3], parts[4], parts[5], "|".join(tags)))
    rows.sort()
    return rows


def _make_manifest(*, platform: str = "pacbio_hifi", assay_type: str = "wgs") -> PatientManifest:
    return PatientManifest(
        patient_id="PT_PHASE3",
        cancer_type="SKCM",
        assays=(
            AssayInput(
                assay_id="normal_dna",
                role="normal",
                assay_type=assay_type,
                platform=platform,
                ubam="gs://demo/normal.ubam",
            ),
            AssayInput(
                assay_id="tumor_dna",
                role="tumor",
                assay_type=assay_type,
                platform=platform,
                ubam="gs://demo/tumor.ubam",
            ),
            AssayInput(
                assay_id="tumor_rna",
                role="tumor",
                assay_type="bulk_rna",
                platform="pacbio_hifi",
                ubam="gs://demo/rna.ubam",
            ),
        ),
    )


@pytest.mark.skipif(shutil.which("samtools") is None, reason="samtools required for BAM fixture")
def test_c99_bam_reset_fastq_compiles_with_wall_wextra_werror_and_stride_partitions_disjointly(tmp_path: Path):
    reset_bin = _compile_bam_reset_fastq(tmp_path)
    if reset_bin is None:
        pytest.skip("C compiler or htslib headers unavailable in this environment")
    _ref, in_bam, _contigs = _make_synthetic_hifi_fixture(tmp_path)

    # Baseline N=1
    base_qc = tmp_path / "qc_n1.json"
    base_out = subprocess.run(
        [str(reset_bin), "--input", str(in_bam), "--output", "-", "--qc-out", str(base_qc)],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    base_recs = _parse_fastq_records(base_out)
    base_qc_doc = json.loads(base_qc.read_text(encoding="utf-8"))
    assert base_qc_doc["stride"] == 1
    assert base_qc_doc["offset"] == 0
    assert base_qc_doc["total_primary_seen"] == len(base_recs) == 31  # 20 unique + 4 paralog + 4 split + 3 unmapped
    assert base_qc_doc["skipped_secondary"] > 0
    assert base_qc_doc["skipped_supplementary"] > 0

    for n_stride in (2, 3, 4):
        union_recs: list[tuple[str, str, str]] = []
        chunk_counts: list[int] = []
        receipts: list[dict] = []
        for offset in range(n_stride):
            qc_p = tmp_path / f"qc_n{n_stride}_k{offset}.json"
            out_txt = subprocess.run(
                [
                    str(reset_bin),
                    "--input",
                    str(in_bam),
                    "--output",
                    "-",
                    "--stride",
                    str(n_stride),
                    "--offset",
                    str(offset),
                    "--qc-out",
                    str(qc_p),
                ],
                check=True,
                capture_output=True,
                text=True,
            ).stdout
            recs_k = _parse_fastq_records(out_txt)
            qc_k = json.loads(qc_p.read_text(encoding="utf-8"))
            assert qc_k["stride"] == n_stride
            assert qc_k["offset"] == offset
            assert qc_k["total_primary_seen"] == len(base_recs)
            assert qc_k["emitted_reads"] == len(recs_k)
            assert qc_k["emitted_reads"] + qc_k["skipped_stride"] == qc_k["total_primary_seen"]
            chunk_counts.append(len(recs_k))
            union_recs.extend(recs_k)
            receipts.append(
                {
                    "reconciled": True,
                    "read_stride": qc_k["stride"],
                    "read_offset": qc_k["offset"],
                    "chunk_primary_count": qc_k["emitted_reads"],
                    "input_primary_total": len(recs_k),
                    "sharded_primary_total": len(recs_k),
                    "excluded_unmapped_primary": 0,
                    "excluded_noncanonical_primary": 0,
                    "total_input_primary_seen": qc_k["total_primary_seen"],
                }
            )
        # Disjoint, complete, balanced within +/-1 read, exact MM/ML & sequence parity.
        assert max(chunk_counts) - min(chunk_counts) <= 1
        assert sorted(union_recs) == sorted(base_recs)
        assert len({r[0].split("\t", 1)[0] for r in union_recs}) == len(base_recs)
        cons = worker.verify_wave1_chunk_conservation(receipts, expected_chunks=n_stride)
        assert cons["conserved"] is True
        assert cons["sum_chunk_primary"] == len(base_recs)


def test_c99_bam_reset_fastq_rejects_invalid_stride_and_offset(tmp_path: Path):
    reset_bin = _compile_bam_reset_fastq(tmp_path)
    if reset_bin is None:
        pytest.skip("C compiler or htslib headers unavailable in this environment")
    for bad_args in (
        ["--stride", "0"],
        ["--stride", "5"],
        ["--offset", "x"],
        ["--stride", "2junk"],
        ["--stride", "2", "--offset", "-1"],
        ["--stride", "2", "--offset", "2"],
    ):
        proc = subprocess.run([str(reset_bin), *bad_args], capture_output=True, text=True, check=False)
        assert proc.returncode == 2
        assert "invalid partition parameters" in proc.stderr


def test_demux_fastq_stream_stride_fallback_exact_disjoint_parity():
    records = [f"@read_{i}\tMM:Z:C+m?,0;\tML:B:C,200\n{'ACGT' * 10}\n+\n{'I' * 40}\n" for i in range(25)]
    raw_bytes = "".join(records).encode("ascii")
    # Also test without trailing newline on the final record.
    raw_no_nl = raw_bytes[:-1]

    for payload in (raw_bytes, raw_no_nl):
        for n_stride in (1, 2, 3, 4):
            collected: list[tuple[str, str, str]] = []
            counts: list[int] = []
            for offset in range(n_stride):
                counts_seen = {}
                qs = [queue.Queue() for _ in range(3)]
                cnt = worker.demux_fastq_stream(
                    io.BytesIO(payload),
                    qs,
                    batch_records=2,
                    counts=counts_seen,
                    chunk_bytes=97,  # Force mid-record chunk boundaries.
                    read_stride=n_stride,
                    read_offset=offset,
                )
                assert counts_seen == {"total_primary_seen": 25, "emitted_reads": cnt}
                counts.append(cnt)
                buf = bytearray()
                for q in qs:
                    while not q.empty():
                        buf.extend(q.get_nowait())
                recs_k = _parse_fastq_records(buf.decode("ascii"))
                assert len(recs_k) == cnt
                collected.extend(recs_k)
            assert max(counts) - min(counts) <= 1
            assert sorted(collected) == sorted(_parse_fastq_records(raw_bytes.decode("ascii")))

    with pytest.raises(ValueError, match="Invalid read partition"):
        worker.demux_fastq_stream(io.BytesIO(raw_bytes), [queue.Queue()], read_stride=2, read_offset=2)


def test_verify_wave1_chunk_conservation_passes_and_catches_drops_dups_and_drift():
    good = [
        {
            "reconciled": True,
            "read_stride": 2,
            "read_offset": i,
            "chunk_primary_count": 50,
            "total_input_primary_seen": 100,
            "input_primary_total": 50,
            "sharded_primary_total": 47,
            "excluded_unmapped_primary": 2,
            "excluded_noncanonical_primary": 1,
        }
        for i in (0, 1)
    ]
    res = worker.verify_wave1_chunk_conservation(good, expected_chunks=2)
    assert res["conserved"] is True
    assert res["sum_chunk_primary"] == 100
    assert res["sum_sharded_primary"] == 94
    for field in good[0]:
        incomplete = {k: v for k, v in good[0].items() if k != field}
        with pytest.raises(ValueError):
            worker.verify_wave1_chunk_conservation([incomplete, good[1]], expected_chunks=2)
    # An extra read and a missing read would cancel if only the sum were checked.
    with pytest.raises(ValueError, match="conservation"):
        worker.verify_wave1_chunk_conservation(
            [dict(good[0], chunk_primary_count=49), dict(good[1], chunk_primary_count=51)],
            expected_chunks=2,
        )

    # Missing chunk
    with pytest.raises(ValueError, match="expected 2 chunk receipts"):
        worker.verify_wave1_chunk_conservation(good[:1], expected_chunks=2)
    # Duplicate offset
    with pytest.raises(ValueError, match="duplicate"):
        worker.verify_wave1_chunk_conservation([good[0], dict(good[0])], expected_chunks=2)
    # Dropped read (sum 99 != 100)
    dropped = [good[0], {**good[1], "chunk_primary_count": 49}]
    with pytest.raises(ValueError, match="read conservation failed"):
        worker.verify_wave1_chunk_conservation(dropped, expected_chunks=2)
    # Disagreed total_input_primary_seen
    drift = [good[0], {**good[1], "total_input_primary_seen": 101}]
    with pytest.raises(ValueError, match="disagreed"):
        worker.verify_wave1_chunk_conservation(drift, expected_chunks=2)
    # Internal chunk reconciliation failure
    bad_rec = [good[0], {**good[1], "reconciled": False}]
    with pytest.raises(ValueError, match="failed internal shard reconciliation"):
        worker.verify_wave1_chunk_conservation(bad_rec, expected_chunks=2)


def test_align_rejects_invalid_stride_and_rna_chunking(tmp_path: Path):
    with pytest.raises(ValueError, match="Invalid Wave 1 chunk partition"):
        worker.align("normal", tmp_path, 4, True, read_stride=2, read_offset=2)
    with pytest.raises(ValueError, match="not RNA"):
        worker.align("rna", tmp_path, 4, True, read_stride=2, read_offset=0)


def test_assemble_shard_input_bam_fails_loudly_on_missing_chunk_part(tmp_path: Path):
    (tmp_path / "normal_chunk_0_shard_00.cram").write_bytes(b"CRAM")
    with pytest.raises(FileNotFoundError, match="normal_chunk_1_shard_00.cram"):
        worker.assemble_shard_input_bam(
            "normal",
            shard_id="shard_00",
            chroms=["chr1"],
            work_dir=tmp_path,
            reference_fasta=tmp_path / "ref.fa",
            wave1_chunks=2,
        )


@pytest.mark.skipif(
    shutil.which("minimap2") is None or shutil.which("samtools") is None,
    reason="minimap2 and samtools required for real E2E parity test",
)
@pytest.mark.parametrize(
    "platform,fmt,n_chunks",
    [
        ("pacbio_hifi", "cram", 2),
        ("pacbio_hifi", "bam", 3),
        ("pacbio_hifi", "cram", 4),
        ("ont", "cram", 2),
    ],
)
def test_worker_alignment_parity(tmp_path: Path, monkeypatch, platform, fmt, n_chunks):
    """Compare mapped record multisets, including split reads, paralogs and read groups."""
    ref, in_bam, contigs = _make_synthetic_hifi_fixture(tmp_path)
    shards = sharding.whole_chromosome_shards(2, contig_lengths=contigs)
    emit_specs = [(s.shard_id, list(s.regions)) for s in shards]
    baseline = tmp_path / "baseline"
    merged = tmp_path / "merged"
    baseline.mkdir()
    merged.mkdir()
    receipts = []
    for i in range(n_chunks + 1):
        work = tmp_path / f"worker_{i}"
        work.mkdir()
        monkeypatch.chdir(work)
        Path("ref.fa").symlink_to(ref)
        Path("ref.fa.fai").symlink_to(f"{ref}.fai")
        Path("input.bam").symlink_to(in_bam)
        count = worker.align(
            "normal",
            merged if i else baseline,
            cpus=4,
            tiny=True,
            emit_chr_shards=emit_specs,
            out_format=fmt,
            read_stride=n_chunks if i else 1,
            read_offset=i - 1 if i else 0,
            dna_platform=platform,
        )
        if i:
            receipt = json.loads((merged / f"normal_chunk_{i - 1}.shard-counts.json").read_text())
            assert count == receipt["input_primary_total"]
            receipts.append(receipt)
        else:
            assert count == 31

    summary = worker.verify_wave1_chunk_conservation(receipts, expected_chunks=n_chunks)
    assert summary == {"conserved": True, "sum_chunk_primary": 31, "sum_sharded_primary": 28}
    rows = []
    for sh in shards:
        sid = sh.shard_id
        w2 = tmp_path / f"w2_{sid}"
        w2.mkdir()
        for part in merged.glob(f"*_{sid}.{fmt}*"):
            (w2 / part.name).symlink_to(part)
        bam = worker.assemble_shard_input_bam(
            "normal",
            shard_id=sid,
            chroms=[r[0] for r in sh.regions],
            work_dir=w2,
            reference_fasta=ref,
            decode_threads=2,
            wave1_chunks=n_chunks,
        )
        subprocess.run(["samtools", "quickcheck", "-v", str(bam)], check=True)
        assert (w2 / "normal.bam.bai").stat().st_size
        header = subprocess.check_output(["samtools", "view", "-H", str(bam)], text=True)
        assert header.count("@RG\t") == 1
        assert ("PL:ONT" if platform == "ont" else "PL:PACBIO") in header
        actual = _extract_full_alignment_signature(bam, ref)
        assert actual == _extract_full_alignment_signature(baseline / f"normal_{sid}.{fmt}", ref)
        rows.extend(actual)
    assert any(r[0].startswith("hifi_paralog_") and r[4] == "0" for r in rows)
    assert any(int(r[1]) & 0x800 and "SA:Z:" in r[6] for r in rows)
    assert any("MM:Z:" in r[6] and "ML:B:C" in r[6] for r in rows)
    assert all("RG:Z:patient_normal" in r[6] for r in rows)


@pytest.mark.skipif(shutil.which("samtools") is None, reason="samtools required for combined Phase 2+3 CRAM test")
def test_e2e_chunked_per_chrom_cram_combine_phase2_and_phase3(tmp_path: Path):
    """Combine Phase 2 per-chrom CRAMs + Phase 3 multi-chunk Wave 1 inside assemble_shard_input_bam(wave1_chunks=2)."""
    ref = tmp_path / "ref.fa"
    ref.write_text(">chr1\n" + "ACGT" * 50 + "\n>chr2\n" + "TGCA" * 50 + "\n", encoding="utf-8")
    subprocess.run(["samtools", "faidx", str(ref)], check=True)

    wdir = tmp_path / "w2"
    wdir.mkdir()
    expected_qnames: set[str] = set()
    for k in range(2):
        for chrom, seq in (("chr1", "ACGT" * 10), ("chr2", "TGCA" * 10)):
            qn = f"r_{chrom}_c{k}"
            expected_qnames.add(qn)
            sam = tmp_path / f"{qn}.sam"
            sam.write_text(
                f"@HD\tVN:1.6\tSO:coordinate\n@SQ\tSN:chr1\tLN:200\n@SQ\tSN:chr2\tLN:200\n"
                f"{qn}\t0\t{chrom}\t{10 + k * 20}\t60\t40M\t*\t0\t0\t{seq}\t{'I' * 40}\n",
                encoding="utf-8",
            )
            cram = wdir / f"normal_chunk_{k}_{chrom}.cram"
            subprocess.run(
                ["samtools", "view", "-C", "-T", str(ref), "-o", str(cram), str(sam)],
                check=True,
            )

    out_bam = worker.assemble_shard_input_bam(
        "normal",
        shard_id="shard_00",
        chroms=["chr1", "chr2"],
        work_dir=wdir,
        reference_fasta=ref,
        decode_threads=2,
        wave1_chunks=2,
    )
    assert out_bam.is_file() and (wdir / "normal.bam.bai").is_file()
    sig = _extract_full_alignment_signature(out_bam, ref)
    assert {row[0] for row in sig} == expected_qnames


@pytest.mark.parametrize("wave1_chunks", [1, 2, 4])
@pytest.mark.parametrize("backend", ["gcp", "slurm", "aws", "modal", "local"])
def test_ultra_dag_multi_chunk_wave1_wiring_across_all_five_backends(wave1_chunks: int, backend: str):
    wf = build_fused_ultra_workflow(
        _make_manifest(),
        runtime=BackendRuntimeConfig(backend=backend),
        config=UltraDagConfig(shard_count=4, wave1_chunks=wave1_chunks),
    )
    by_id = {s.stage_id: s for s in wf.stages}
    fmt = "bam" if backend == "local" else "cram"
    assert wf.metadata["wave1_chunks"] == wave1_chunks
    # Zero intermediate Wave 1.5 merge stage.
    assert not any("merge" in sid for sid in by_id)

    expected_w1_dna = wave1_dna_roles(wave1_chunks)
    for r in expected_w1_dna:
        assert r in by_id
        assert by_id[r].depends_on == ()
        assert by_id[r].temp_outputs
        if wave1_chunks > 1:
            assay_name, idx = align_chunk_assay_and_index(r)
            assert by_id[r].params["wave1_chunk_assay"] == assay_name
            assert by_id[r].params["wave1_chunk_stride"] == str(wave1_chunks)
            assert by_id[r].params["wave1_chunk_offset"] == str(idx)
            assert f"{r}.shard-counts.json" in by_id[r].outputs
    assert "rna" in by_id

    for i in range(4):
        sh = by_id[f"call_phase_shard_{i:02d}"]
        assert sh.depends_on == expected_w1_dna
        if wave1_chunks > 1:
            assert sh.params["wave1_chunks"] == str(wave1_chunks)
            for p in expected_w1_dna:
                assert f"{p}_shard_{i:02d}.{fmt}" in sh.inputs
                assert f"{p}.shard-counts.json" in sh.inputs


def test_ultra_dag_rejects_wave1_chunking_on_illumina_and_wes_loudly():
    with pytest.raises(ValueError, match="only supported for independent single-end long-read WGS"):
        build_fused_ultra_workflow(
            _make_manifest(platform="illumina", assay_type="wgs"),
            config=UltraDagConfig(shard_count=4, wave1_chunks=2),
        )
    with pytest.raises(ValueError, match="only supported for independent single-end long-read WGS"):
        build_fused_ultra_workflow(
            _make_manifest(platform="pacbio_hifi", assay_type="wes"),
            config=UltraDagConfig(shard_count=4, wave1_chunks=2),
        )
    # ONT WGS is explicitly allowed.
    wf_ont = build_fused_ultra_workflow(
        _make_manifest(platform="ont", assay_type="wgs"),
        config=UltraDagConfig(shard_count=4, wave1_chunks=2),
    )
    assert wf_ont.metadata["wave1_chunks"] == 2
    assert {s.params["dna_platform"] for s in wf_ont.stages if is_align_chunk_role(s.stage_id)} == {"ont"}


def test_ultra_dag_rejects_out_of_range_wave1_chunks():
    with pytest.raises(ValueError, match="wave1_chunks"):
        UltraDagConfig(wave1_chunks=0)
    with pytest.raises(ValueError, match="wave1_chunks"):
        UltraDagConfig(wave1_chunks=5)


@pytest.mark.parametrize("per_chrom", [True, False])
def test_runner_build_budget_and_locality_handle_chunked_wave1_roles(tmp_path: Path, per_chrom):
    roles = runner.ultra_roles(4, wave1_chunks=2)
    args = SimpleNamespace(
        mode="plan",
        pipeline_profile="ultra",
        accelerator="auto",
        project="demo",
        zone="us-east1-b",
        subnet="home-sub",
        remote_subnet="regions/us-central1/subnetworks/c1",
        storage="gs://demo/out",
        scratch_storage=None,
        wgs_format="cram",
        subset_contigs=None,
        emit_per_chrom_cram=per_chrom,
        internal_ssh=True,
        stream_reads=True,
        image="ubuntu:24.04",
    )
    spec = runner.build(tmp_path, roles, args, {"run_id": "r-p3"})
    by_id = {s.stage_id: s for s in spec.stages}
    assert by_id["normal_chunk_0"].params["wave1_chunk_stride"] == "2"
    assert by_id["normal_chunk_1"].params["wave1_chunk_offset"] == "1"
    assert by_id["call_phase_shard_00"].params["wave1_chunks"] == "2"

    data = {
        "normal": {"uri": "gs://d/n.bam", "size": 55 << 30, "version": "1"},
        "tumor": {"uri": "gs://d/t.bam", "size": 55 << 30, "version": "1"},
        "rna": {"uri": "gs://d/r.bam", "size": 23 << 30, "version": "1"},
        "ref": {"uri": "gs://d/ref.fa", "size": 3 << 30, "version": "1"},
        "gtf": {"uri": "gs://d/g.gtf", "size": 50 << 20, "version": "1"},
    }
    ext_n0 = runner.stage_external_inputs("normal_chunk_0", data, local=False, remote=False)
    assert ext_n0["reads"] == data["normal"]
    ext_t1 = runner.stage_external_inputs("tumor_chunk_1", data, local=False, remote=False)
    assert ext_t1["reads"] == data["tumor"]

    stages = {s.stage_id: s.to_dict() for s in spec.stages}
    links = runner.handoffs(stages, spec, args)
    code_dir = tmp_path / "code"
    runner.prepare_code(code_dir, stream_reads=True)
    for key in ("normal_chunk_1", "call_phase_shard_00"):
        runner.bind_stage(code_dir, spec, by_id[key], args, data, links, stages)
    remote_plan = next(tmp_path.glob("call_phase_shard_00_us-central1_*.plan.json"))
    transfers = set(json.loads(remote_plan.read_text())["regional_transfer"]["files"])
    assert transfers == set(by_id["call_phase_shard_00"].inputs) | {"ref"}
    for role in wave1_dna_roles(2):
        received = set(links[role]["files"]["call_phase_shard_00"]["None"])
        assert f"{role}.shard-counts.json" in received
        assert received == set(by_id[role].outputs) & transfers
        regions = json.loads(by_id["call_phase_shard_00"].params["shard_regions_json"])
        assert len(received) == (2 * len(regions) + 1 if per_chrom else 3)

    # All workers scan the source, but each only maps its share.
    b1 = runner.budget(
        runner.ultra_roles(4, wave1_chunks=1),
        "auto",
        0.0,
        200.0,
        allow_remote=True,
        pipeline_profile="ultra",
        input_sizes_bytes={"normal": 100 << 30, "tumor": 100 << 30, "rna": 23 << 30},
    )
    b2 = runner.budget(
        roles,
        "auto",
        0.0,
        200.0,
        allow_remote=True,
        pipeline_profile="ultra",
        input_sizes_bytes={"normal": 100 << 30, "tumor": 100 << 30, "rna": 23 << 30},
    )
    assert b2["cost_model"]["dna_source_read_gib"] == 400
    assert b1["cost_model"]["dna_source_read_gib"] == 200
    assert b1["cost_model"]["cross_region_egress_gib"] == b2["cost_model"]["cross_region_egress_gib"]
    assert b2["expected_stage_minutes"]["normal_chunk_0"] < 0.65 * b1["expected_stage_minutes"]["normal"]

    loc = runner.plan_cloud_locality(spec, data, home_region="us-east1", remote_region="us-central1", wgs_format="cram")
    assert loc["selected_regions"]["normal_chunk_0"] == "gcp/us-east1"


def test_cli_wave1_chunks_flag_parses_and_forwards_in_remote_launch():
    ns_r = runner.build_parser().parse_args(
        [
            "plan",
            "--directory",
            "/tmp/d",
            "--manifest",
            "m.yaml",
            "--project",
            "p",
            "--subnet",
            "s",
            "--storage",
            "gs://b/r",
            "--wave1-chunks",
            "2",
        ]
    )
    assert ns_r.wave1_chunks == 2

    ns_l = remote.build_parser().parse_args(
        [
            "--manifest",
            "gs://b/m.yaml",
            "--project",
            "p",
            "--subnet",
            "s",
            "--storage",
            "gs://b/r",
            "--wave1-chunks",
            "3",
        ]
    )
    assert ns_l.wave1_chunks == 3
    cmd = remote.build_cloud_workflow_command(ns_l)
    assert "--wave1-chunks 3" in cmd


def test_runner_plan_cloud_topology_auto_enables_wave1_chunking_for_verified_long_read_wgs():
    abundant_cap = default_gcp_capacity_snapshot(
        home_region="us-east1",
        remote_regions=("us-central1",),
        available_overrides={("us-east1", "n2d-standard-224"): 10, ("us-central1", "g4-standard-96"): 10},
    )
    # Verified deep long-read WGS (140+140 GiB DNA, 20 GiB RNA) auto-enables N_align >= 2.
    deep_plan = runner.plan_cloud_topology(
        input_sizes_bytes={"normal": 140 << 30, "tumor": 140 << 30, "rna": 20 << 30},
        optimize="balanced",
        capacity=abundant_cap,
    )
    assert deep_plan.wave1_chunks_per_dna >= 2

    # Unverified sizes (fallback_default) stay conservative at N_align == 1.
    unverified_plan = runner.plan_cloud_topology(
        input_sizes_bytes=None,
        optimize="speed",
        capacity=abundant_cap,
    )
    assert unverified_plan.wave1_chunks_per_dna == 1

    # Illumina WGS & WES strictly keep N_align == 1.
    illumina_plan = runner.plan_cloud_topology(
        input_sizes_bytes={"normal": 140 << 30, "tumor": 140 << 30, "rna": 20 << 30},
        optimize="speed",
        capacity=abundant_cap,
        assay_kind="illumina_wgs",
    )
    assert illumina_plan.wave1_chunks_per_dna == 1


def test_wave1_dna_roles_and_role_key_helpers():
    assert wave1_dna_roles(1) == ("normal", "tumor")
    assert wave1_dna_roles(2) == ("normal_chunk_0", "normal_chunk_1", "tumor_chunk_0", "tumor_chunk_1")
    assert is_align_chunk_role("normal_chunk_0") is True
    assert is_align_chunk_role("tumor_chunk_3") is True
    assert is_align_chunk_role("normal") is False
    assert align_chunk_assay_and_index("tumor_chunk_2") == ("tumor", 2)
    assert fused_role_key("normal_chunk_1") == "normal"
    assert fused_role_key("tumor_chunk_0") == "tumor"
    with pytest.raises(ValueError, match="Not a Wave 1 alignment chunk"):
        align_chunk_assay_and_index("rna")


def test_wave1_chunking_guardrails_prevent_small_input_and_rna_bound_blowups():
    abundant = default_gcp_capacity_snapshot(
        home_region="us-east1",
        remote_regions=("us-central1",),
        available_overrides={("us-east1", "n2d-standard-224"): 10, ("us-central1", "g4-standard-96"): 10},
    )
    # Small inputs stay on one worker per assay regardless of objective.
    small = DatasetProfile(normal_dna_gib=12.0, tumor_dna_gib=12.0, rna_gib=6.0)
    for mode in ("cost", "balanced", "speed"):
        plan = plan_optimal_topology(small, abundant, TopologyObjective(mode=mode, allow_wave1_chunking=True))
        assert plan.wave1_chunks_per_dna == 1, f"Small dataset over-chunked in {mode} mode"

    # 2. RNA-dominated workload (55+55 GiB DNA + 48 GiB RNA -> RNA takes ~112m) must NOT waste Wave 1 DNA VMs.
    rna_bound = DatasetProfile(normal_dna_gib=55.0, tumor_dna_gib=55.0, rna_gib=48.0)
    for mode in ("cost", "balanced", "speed"):
        with pytest.raises(NoFeasibleTopologyError, match="timeout"):
            plan_optimal_topology(rna_bound, abundant, TopologyObjective(mode=mode, allow_wave1_chunking=True))
        plan = plan_optimal_topology(
            rna_bound, abundant, TopologyObjective(mode=mode, allow_wave1_chunking=True, wave1_timeout_minutes=150),
        )
        assert plan.wave1_chunks_per_dna == 1, f"RNA-bound dataset wasted Wave 1 DNA chunks in {mode} mode"

    # 3. DNA-dominated deep WGS (150+150 GiB DNA, 20 GiB RNA) DOES scale up N_align >= 2 cleanly.
    dna_heavy = DatasetProfile(normal_dna_gib=150.0, tumor_dna_gib=150.0, rna_gib=20.0)
    plan_heavy = plan_optimal_topology(
        dna_heavy, abundant, TopologyObjective(mode="balanced", allow_wave1_chunking=True)
    )
    assert plan_heavy.wave1_chunks_per_dna >= 2


def test_wave1_chunking_dna_only_speedup_beats_single_vm_at_low_cost_overhead():
    abundant = default_gcp_capacity_snapshot(
        home_region="us-east1",
        remote_regions=("us-central1",),
        available_overrides={("us-east1", "n2d-standard-224"): 10, ("us-central1", "g4-standard-96"): 10},
    )
    deep = DatasetProfile(normal_dna_gib=150.0, tumor_dna_gib=150.0, rna_gib=22.0)
    p_single = plan_optimal_topology(deep, abundant, TopologyObjective(mode="balanced", allow_wave1_chunking=False))
    p_chunked = plan_optimal_topology(deep, abundant, TopologyObjective(mode="balanced", allow_wave1_chunking=True))

    assert p_chunked.wave1_chunks_per_dna >= 2
    assert p_single.estimated_wall_minutes - p_chunked.estimated_wall_minutes >= 20.0
    assert p_chunked.estimated_cost_usd <= 1.15 * p_single.estimated_cost_usd


def test_500_seeded_workloads_respect_cost_wall_and_resource_limits():
    """500 randomized worlds with Wave 1 chunking enabled: zero Pareto, budget, quota, or blowup violations."""
    rng = random.Random(20270328)
    feasible = 0
    chunked = 0
    for _ in range(500):
        n_gib = round(10 ** rng.uniform(-0.3, 2.5), 2)  # 0.5 .. 316 GiB
        t_gib = round(10 ** rng.uniform(-0.3, 2.5), 2)
        r_gib = round(10 ** rng.uniform(-0.3, 2.0), 2) if rng.random() < 0.85 else 0.0
        dataset = DatasetProfile(normal_dna_gib=n_gib, tumor_dna_gib=t_gib, rna_gib=r_gib)

        n2d_avail = rng.randint(2, 10)
        g4_c1 = rng.randint(0, 12)
        g4_e5 = rng.randint(0, 12)
        h100_c1 = rng.randint(2, 12)
        cap = default_gcp_capacity_snapshot(
            home_region="us-east1",
            remote_regions=("us-central1", "us-east5"),
            available_overrides={
                ("us-east1", "n2d-standard-224"): n2d_avail,
                ("us-central1", "g4-standard-96"): g4_c1,
                ("us-east5", "g4-standard-96"): g4_e5,
                ("us-central1", "a3-highgpu-2g"): h100_c1,
            },
        )
        mode = rng.choice(("cost", "balanced", "speed"))
        obj = TopologyObjective(mode=mode, allow_wave1_chunking=True)
        try:
            plan = plan_optimal_topology(dataset, cap, obj)
        except NoFeasibleTopologyError as error:
            assert "timeout" in str(error) or "ceiling" in str(error)
            continue
        feasible += 1
        sel = plan.selected
        chunked += sel.wave1_chunks_per_dna > 1
        assert sel in plan.pareto_frontier

        assert 1 <= sel.wave1_chunks_per_dna <= 4
        assert 1 <= sel.wave2_shards <= 12
        assert sel.total_vms <= obj.max_total_vms
        assert sel.egress_gib <= obj.max_cross_region_gib + 1e-6

        # Strict Pareto optimality
        for other in plan.pareto_frontier:
            assert not (
                other.expected_cost_usd < sel.expected_cost_usd - 1e-6 and other.wall_minutes < sel.wall_minutes - 1e-6
            )

        # Anti-blowup envelope vs Pareto extremes
        min_cost = plan.pareto_frontier[0].expected_cost_usd
        min_wall = plan.pareto_frontier[-1].wall_minutes
        assert sel.expected_cost_usd <= min_cost * obj.resolved_max_cost_inflation() + 1e-6
        assert sel.wall_minutes <= min_wall * obj.resolved_max_wall_slowdown() + 1e-6
        if mode == "balanced" and sel != plan.pareto_frontier[0]:
            index = plan.pareto_frontier.index(sel)
            for base in (plan.pareto_frontier[0], plan.pareto_frontier[index - 1]):
                assert (
                    sel.expected_cost_usd - base.expected_cost_usd
                    <= 0.60 * (base.wall_minutes - sel.wall_minutes) + 1e-6
                )
        if max(n_gib, t_gib) < 30.0:
            assert sel.wave1_chunks_per_dna == 1
    assert feasible >= 350
    assert chunked >= 50


def test_forced_chunks_are_planned_with_quota_and_budget():
    sizes = {"normal": 55 << 30, "tumor": 55 << 30, "rna": 23 << 30}
    for n in (1, 2, 3, 4):
        plan = runner.plan_cloud_topology(input_sizes_bytes=sizes, fixed_wave1_chunks=n)
        assert plan.selected.total_vms == 2 * n + 2 + plan.wave2_shards
        assert all(c.wave1_chunks_per_dna == n for c in plan.pareto_frontier)
    with pytest.raises(BudgetExceededError):
        runner.plan_cloud_topology(input_sizes_bytes=sizes, fixed_wave1_chunks=4, limit_usd=3)
    capacity = replace(default_gcp_capacity_snapshot(), regional_vcpu_limits={"us-east1": 448})
    with pytest.raises(NoFeasibleTopologyError, match="quota"):
        runner.plan_cloud_topology(input_sizes_bytes=sizes, fixed_wave1_chunks=4, capacity=capacity)


@pytest.mark.parametrize("missing", ["normal", "tumor", "rna"])
def test_partial_measurements_never_trigger_read_splitting(missing):
    sizes = {"normal": 55 << 30, "tumor": 55 << 30, "rna": 10 << 30}
    del sizes[missing]
    plan = runner.plan_cloud_topology(input_sizes_bytes=sizes, optimize="speed")
    assert "size_source:fallback_default" in plan.guardrails_applied
    assert all(p.wave1_chunks_per_dna == 1 for p in plan.pareto_frontier)
    with pytest.raises(ValueError, match="verified"):
        runner.plan_cloud_topology(input_sizes_bytes=sizes, fixed_wave1_chunks=2)


@pytest.mark.parametrize("kind", ["wes", "illumina_wgs", "unknown"])
def test_unsupported_assay_cannot_force_chunking(kind):
    sizes = {"normal": 55 << 30, "tumor": 55 << 30, "rna": 10 << 30}
    with pytest.raises(ValueError, match="assay_kind|long-read WGS"):
        runner.plan_cloud_topology(input_sizes_bytes=sizes, assay_kind=kind, fixed_wave1_chunks=2)


@pytest.mark.parametrize(
    "args",
    [
        {"pipeline_profile": "fast"},
        {"mode": "fixture"},
        {"mode": "probe"},
        {"subset_contigs": "chr20"},
        {"gpu_align": True},
    ],
)
def test_cloud_rejects_chunking_on_unsupported_paths(args):
    with pytest.raises(ValueError, match="wave1-chunks"):
        runner.validate_cloud_options(SimpleNamespace(wave1_chunks=2, **args))


def test_cloud_manifest_checks_both_dna_assays():
    hifi = _make_manifest()
    ont = _make_manifest(platform="ont")
    assert runner.cloud_dna_assay_kind(hifi) == "hifi_wgs"
    assert runner.cloud_dna_assay_kind(ont) == "ont_wgs"
    assert runner.cloud_dna_assay_kind(_make_manifest(assay_type="wes")) == "wes"
    assert runner.cloud_dna_assay_kind(_make_manifest(platform="illumina")) == "illumina_wgs"
    with pytest.raises(ValueError, match="matched DNA platforms"):
        runner.cloud_dna_assay_kind(replace(hifi, assays=(ont.assays[0], *hifi.assays[1:])))


def test_live_plan_tracks_cpu_quota_pins_and_assay():
    args = SimpleNamespace(
        project="demo",
        zone="us-east1-b",
        subnet="home",
        pipeline_profile="ultra",
        remote_subnet="regions/us-central1/subnetworks/c1",
        optimize="speed",
        wave1_chunks=None,
    )
    limits = {"CPUS": 3000, "N2D_CPUS": 3000}
    preflight = {
        "ok": True,
        "regional_quotas": {
            "us-east1": limits,
            "us-central1": {"CPUS": 1200, "PREEMPTIBLE_NVIDIA_RTX_PRO_6000_GPUS": 16},
        },
    }
    sizes = {"normal": 55 << 30, "tumor": 55 << 30, "rna": 13_592_276_300}

    def replan(kind="hifi_wgs"):
        return runner.replan_topology_from_live_preflight(preflight, args, input_sizes_bytes=sizes, assay_kind=kind)

    assert replan().wave1_chunks_per_dna >= 2
    assert replan("wes").wave1_chunks_per_dna == 1
    args.wave1_chunks = 4
    assert replan().wave1_chunks_per_dna == 4
    limits.update(CPUS=448, N2D_CPUS=448)
    with pytest.raises(NoFeasibleTopologyError, match="quota"):
        replan()
    args.wave1_chunks = None
    assert replan().wave1_chunks_per_dna == 1


def test_disjoint_pareto_limits_and_deadlines_cannot_bypass_spend_bounds():
    sample = runner.plan_cloud_topology().selected
    cheap = replace(sample, expected_cost_usd=10.0, wall_minutes=100.0)
    fast = replace(sample, expected_cost_usd=100.0, wall_minutes=10.0)
    objective = TopologyObjective(mode="balanced", target_minutes=10.0)
    with pytest.raises(NoFeasibleTopologyError, match="ceiling"):
        select_from_pareto_frontier([cheap, fast], objective)
    safe = replace(sample, expected_cost_usd=15.0, wall_minutes=15.0)
    chosen, notes = select_from_pareto_frontier([cheap, safe, fast], objective)
    assert chosen == safe
    expensive_tail = replace(sample, expected_cost_usd=16.0, wall_minutes=14.99)
    chosen, _ = select_from_pareto_frontier((cheap, safe, expensive_tail), objective)
    assert chosen == safe
    assert any("unachievable" in note for note in notes)


@pytest.mark.parametrize("missing", ["normal_chunk_0", "tumor_chunk_1"])
def test_missing_receipt_stops_before_any_caller(tmp_path, monkeypatch, missing):
    monkeypatch.chdir(tmp_path)
    for role in wave1_dna_roles(2):
        if role != missing:
            Path(f"{role}.shard-counts.json").write_text(
                json.dumps(
                    {
                        "reconciled": True,
                        "read_stride": 2,
                        "read_offset": int(role[-1]),
                        "total_input_primary_seen": 4,
                        "chunk_primary_count": 2,
                        "input_primary_total": 2,
                        "sharded_primary_total": 2,
                        "excluded_unmapped_primary": 0,
                        "excluded_noncanonical_primary": 0,
                    }
                )
            )
    config = {
        "shard_id": "shard_00",
        "shard_regions": [("chr1", 0, 3000)],
        "devices": 1,
        "gpu": "G4",
        "host_gib": 128,
        "tiny": True,
        "cpus": 4,
        "wave1_chunks": 2,
    }
    with pytest.raises(FileNotFoundError, match=missing):
        worker.call_phase_shard(tmp_path, config, {})


@pytest.mark.skipif(not shutil.which("samtools"), reason="samtools required")
def test_native_reset_refuses_paired_reads_before_partitioning(tmp_path):
    binary = _compile_bam_reset_fastq(tmp_path)
    if binary is None:
        pytest.skip("htslib headers unavailable")
    proc = subprocess.run(
        [binary, "--stride", "2", "--offset", "1"],
        check=False,
        input="@HD\tVN:1.6\nread1\t77\t*\t0\t0\t*\t*\t0\t0\tACGT\tIIII\n",
        text=True,
        capture_output=True,
    )
    assert proc.returncode != 0 and "paired reads" in proc.stderr


def test_alignment_chunks_inherit_the_dna_publication_budget(tmp_path):
    (tmp_path / "reads.cram").write_bytes(b"CRAM")

    def check(role):
        return worker.verify_stage_publication_outputs(tmp_path, role=role, required_files=["reads.cram"])["max_bytes"]

    assert check("normal_chunk_0") == check("normal") > check("call_phase_shard")


@pytest.mark.parametrize("platform,mode", [("pacbio_hifi", "pacbio"), ("ont", "ont")])
@pytest.mark.parametrize("chunks", [1, 2])
def test_matched_long_read_driver_selects_models_and_phasing(tmp_path, platform, mode, chunks):
    manifest = _make_manifest(platform=platform)
    args = runner.build_parser().parse_args(["plan", "--directory", str(tmp_path), "--pipeline-profile", "ultra"])
    args.storage = "gs://demo/out"
    args.wgs_format = "cram"
    spec = runner.build(
        tmp_path, runner.ultra_roles(2, wave1_chunks=chunks), args, {"run_id": "r-platform"},
        patient=runner.extract_patient_config(manifest),
    )
    workflow = build_fused_ultra_workflow(manifest, config=UltraDagConfig(shard_count=2, wave1_chunks=chunks))
    for dag in (spec, workflow):
        for stage in dag.stages:
            if stage.stage_id == "rna":
                assert "dna_platform" not in stage.params
                continue
            assert stage.params["dna_platform"] == platform
            if not runner.is_call_phase_shard(stage.stage_id):
                continue
            for tool in ("deepvariant", "deepsomatic"):
                argv = worker.pbrun(
                    tool, 2, host_gib=360, gpu="G4", cpus=96, sharded=True,
                    dna_platform=stage.params["dna_platform"],
                )
                assert argv[argv.index("--mode") + 1] == mode
            plan = worker.choose_phasing_plan(
                platform=stage.params["dna_platform"], cpus=24, available_tools=("longphase",),
            )
            assert ("--ont" if platform == "ont" else "--pb") in str(plan.to_dict())


def test_fused_ont_rejects_incompatible_alignment_and_mixed_platforms(tmp_path):
    ont = _make_manifest(platform="ont")
    with pytest.raises(ValueError, match="CPU minimap2"):
        build_fused_ultra_workflow(ont, config=UltraDagConfig(gpu_align=True))
    with pytest.raises(ValueError, match="matched DNA platforms"):
        build_fused_ultra_workflow(replace(ont, assays=(_make_manifest().assays[0], *ont.assays[1:])))
    with pytest.raises(ValueError, match="Unsupported fused DNA"):
        worker.pbrun("deepvariant", 1, tiny=True, dna_platform="illumina")
    with pytest.raises(ValueError, match="GPU DNA"):
        worker.align("normal", tmp_path, 2, False, devices=1, dna_platform="ont")


def test_cloud_plan_pins_one_worker_image_per_invocation(tmp_path, monkeypatch):
    from magnetar import cloud

    reads = []

    def read_receipt(path):
        reads.append(str(path))
        return json.dumps({
            "image_project": "demo",
            "native_environment": {
                "image": "worker-image",
                "image_id": str(120 + len(reads)),
                "python": "/opt/magnetar-venv/bin/python",
                "imports": ["runplz"],
            },
        }), str(path)

    sizes = {"normal": 55 << 30, "tumor": 55 << 30, "rna": 23 << 30, "ref": 3 << 30, "gtf": 50 << 20}
    data = {k: {"size": size, "uri": f"gs://demo/{k}", "version": "1"} for k, size in sizes.items()}
    monkeypatch.setattr(cloud, "_read_receipt_text", read_receipt)
    monkeypatch.setattr(runner, "verify_sources", lambda *args, **kwargs: data)
    monkeypatch.setattr(runner, "load_patient_manifest", lambda path: _make_manifest(platform="ont"))
    for i in range(2):
        out = runner.main([
            "plan", "--directory", str(tmp_path), "--manifest", "inputs.yaml", "--subnet", "home",
            "--storage", "gs://demo/results", "--project", "demo", "--baked-env", "gs://demo/active.yaml",
            "--remote-subnet", "regions/us-central1/subnetworks/remote",
            "--wave1-chunks", "2", "--somatic-shards", "4",
        ])
        assert reads == ["gs://demo/active.yaml"] * (i + 1)
        spec = json.loads((out / "workflow_spec.json").read_text())
        assert all(s["params"]["dna_platform"] == "ont" for s in spec["stages"] if s["stage_id"] != "rna")
        assert len(list(out.glob("*.plan.json"))) > 8


@pytest.mark.parametrize("overlap", [False, True])
@pytest.mark.parametrize("delivered", [None, True, False])
def test_ont_shard_dispatches_both_callers_and_records_delivery(tmp_path, monkeypatch, overlap, delivered):
    monkeypatch.chdir(tmp_path)
    for sample in ("tumor", "normal"):
        for suffix in ("bam", "bam.bai"):
            Path(f"{sample}_shard_00.{suffix}").touch()
    models = {}

    def record_caller(role, *args, dna_platform, **kwargs):
        models[role] = dna_platform
        return 1

    def record_phasing(*, plan, **kwargs):
        models["phasing"] = plan.platform
        return {"elapsed_s": 1.0}

    def run_tasks(*tasks):
        if "phasing" not in models:
            return [task() for task in tasks]
        # Omit the external SV and CN tools. Exercise the worker's actual checkpoint branch.
        return [0, 0, *(task() for task in tasks[2:])]

    monkeypatch.setattr(worker, "parallel", run_tasks)
    monkeypatch.setattr(worker, "publish_shard_small_variants", lambda *args: {"delivery_ok": delivered})

    monkeypatch.delenv("MAGNETAR_PHASING_TOOL", raising=False)
    monkeypatch.setattr(worker, "available_worker_phasing_tools", lambda: ("hiphase", "longphase"))
    monkeypatch.setattr(worker, "call", record_caller)
    monkeypatch.setattr(worker, "execute_phasing_stage", record_phasing)
    config = {
        "shard_id": "shard_00", "shard_regions": [("chr1", 0, 3000)], "devices": 2,
        "gpu": "G4", "host_gib": 128, "tiny": True, "cpus": 48, "dna_platform": "ont",
        "overlap_hiphase": overlap,
    }
    if delivered is not None:
        config["shard_checkpoint"] = {"prefix": str(tmp_path / "checkpoint")}
    worker.call_phase_shard(tmp_path, config, {})
    summary = json.loads((tmp_path / "shard-summary-shard_00.json").read_text())
    assert summary["early_checkpoint_ok"] is delivered
    assert ("early_checkpoint_publish_s" in summary["timings"]) == (delivered is not None)
    assert summary["phasing_plan"]["platform_flag"] == "--ont"
    assert models == {"germline": "ont", "somatic_shard": "ont", "phasing": "ont"}


def test_unsharded_fused_inputs_fail_before_placement_for_incompatible_assays():
    with pytest.raises(ValueError, match="single-end long-read WGS"):
        build_fused_ultra_workflow(_make_manifest(platform="illumina"))
    manifest = _make_manifest()
    rna = replace(manifest.assays[-1], platform="illumina")
    with pytest.raises(ValueError, match="PacBio Kinnex"):
        build_fused_ultra_workflow(replace(manifest, assays=(*manifest.assays[:2], rna)))


@pytest.mark.parametrize("chunk", [1, 2, 17, 32, 1024])
@pytest.mark.parametrize("newline", [False, True])
def test_reuse_rna_reads_preserves_primary_order_and_alignment_comments(chunk, newline):
    rows = [b"@u\tMM:Z:C+m,0;\tML:B:C,123", b"@r", b"@r", b"@q\tMm:Z:C+m,0;"]
    body = b"\nACGT\n+\nI@+!\n"
    original = b"".join(row + body for row in rows)
    expected = b"".join(row.split(b"\t", 1)[0] + body for row in rows)
    capture = io.BytesIO()
    queues = [queue.Queue(), queue.Queue()]
    count = worker.demux_fastq_stream(
        io.BytesIO(original if newline else original[:-1]), queues, chunk_bytes=chunk, batch_records=2,
        quant_reads=capture, quant_limit_bytes=len(expected),
    )
    assert count == 4
    assert capture.getvalue() == expected
    assert b"".join(q.get_nowait() for q in queues) == original


@pytest.mark.parametrize("record", [b"@x\nAT\n+\nI\n", b"@x\nAT\n+\n", b"@x\nA\n*\nI\n", b"@x\nAA"])
def test_rna_capture_rejects_truncated_or_invalid_records(record):
    with pytest.raises(ValueError, match="FASTQ|quality"):
        worker.demux_fastq_stream(io.BytesIO(record), [queue.Queue()], quant_reads=io.BytesIO())


def test_rna_capture_rejects_partial_samples_and_bounds_disk_writes():
    src = io.BytesIO(b"@r\nA\n+\nI\n")
    dst = io.BytesIO()
    with pytest.raises(ValueError, match="complete input"):
        worker.demux_fastq_stream(src, [queue.Queue()], quant_reads=dst, read_stride=2)
    with pytest.raises(OSError, match="scratch budget"):
        worker.demux_fastq_stream(src, [queue.Queue()], quant_reads=dst, quant_limit_bytes=2)
    assert dst.tell() == 0


@pytest.mark.skipif(not shutil.which("samtools") or not shutil.which("minimap2"), reason="needs alignment tools")
def test_rna_capture_matches_second_reset_after_spliced_alignment(tmp_path, monkeypatch):
    """Exercise strand restoration, repeat placements, split reads, unmapped reads and MM/ML tags."""
    monkeypatch.chdir(tmp_path)
    reset = _compile_bam_reset_fastq(tmp_path)
    if reset is None:
        pytest.skip("requires htslib")
    ref, bam, _ = _make_synthetic_hifi_fixture(tmp_path)
    raw = subprocess.check_output([reset, "--input", bam, "--output", "-"])
    capture = io.BytesIO()
    queue_out = queue.Queue()
    worker.demux_fastq_stream(io.BytesIO(raw), [queue_out], chunk_bytes=359, quant_reads=capture)
    sam = subprocess.check_output(
        ["minimap2", "-ax", "splice:hq", "-uf", "-y", "-Y", "--secondary=no", ref, "-"],
        input=b"".join(queue_out.queue),
    )
    subprocess.run(["samtools", "sort", "-o", "rna.bam", "-"], input=sam, check=True)
    baseline = subprocess.check_output([reset, "--input", "rna.bam", "--output", "-", "--no-aux"])
    assert sorted(_parse_fastq_records(capture.getvalue().decode())) == sorted(_parse_fastq_records(baseline.decode()))


@pytest.mark.skipif(not shutil.which("oarfish"), reason="requires oarfish with spearfish")
def test_indexed_global_rna_quant_is_stable_across_read_order_with_multimappers(tmp_path, monkeypatch):
    """Quantify unique and shared reads together, including fully ambiguous copies."""
    monkeypatch.chdir(tmp_path)
    rng = random.Random(128)
    sequence = "".join(rng.choices("ACGT", k=3600))
    first, second = sequence[:2400], sequence[1200:]
    tx = tmp_path / "transcripts.fa"
    tx.write_text(f">ENST000001.1|ENSG000001.1\n{first}\n>ENST000002.1|ENSG000002.1\n{second}\n")
    index = tmp_path / "transcripts.sfi"
    subprocess.run([
        "oarfish", "--only-index", "--annotated", tx, "--mapper", "spearfish",
        "--seq-tech", "pac-bio-hifi", "--gencode", "--index-out", index, "--threads", "2",
    ], check=True)
    # Both transcripts have unique support and share 1200 bases.
    starts = [160, 2600, 1300, 1350, 380, 200] * 60
    records = [f"@read{i}\n{sequence[j:j + 900]}\n+\n{'I' * 900}\n" for i, j in enumerate(starts)]
    estimates = []
    for subdir, order in [("original", range(len(starts))), ("coordinate", sorted(range(len(starts)), key=starts.__getitem__))]:
        out = tmp_path / subdir
        out.mkdir()
        path = out / "reads.fq"
        path.write_text("".join(records[i] for i in order))
        subprocess.run(worker.build_rna_quant_command(
            out, 2, quant_mode="oarfish-reads", reads_fq=path, spearfish_index=index,
        ), check=True)
        lines = (out / "oarfish.quant").read_text().splitlines()
        estimates.append({row.split("\t")[0]: float(row.split("\t")[-1]) for row in lines[1:]})
    assert len(estimates[0]) == 2 and min(estimates[0].values()) > 0
    assert estimates[0] == pytest.approx(estimates[1], rel=1e-4, abs=1e-4)
