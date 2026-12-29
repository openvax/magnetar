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

"""Regression tests for COLO829 Wave 1-3 C99/htslib and Python speedups (#60, #99, #102, #204)."""

from __future__ import annotations

import hashlib
import io
import json
import queue
import shutil
import subprocess
from pathlib import Path

import pytest

from magnetar.align_scanner import count_primary_reads_with_scanner, ensure_align_profile_scan
from magnetar.cloud_pipeline import runner as colo_bench
from magnetar.cloud_pipeline import worker
from magnetar.fusion_reconcile import load_gtf_coding_transcripts
from magnetar.genomics_interpretation import extract_sbs96_spectrum_from_vcf
from magnetar.read_router import compute_global_alignment_stats
from magnetar.translocation_recovery import (
    _count_indexed_alignment_records,
    discover_cross_shard_breakend_windows,
)


def _write_indexed_bam(sam_text: str, out_bam: Path) -> Path:
    subprocess.run(["samtools", "view", "-bS", "-"], input=sam_text, text=True, stdout=out_bam.open("wb"), check=True)
    sorted_bam = out_bam.with_suffix(".sorted.bam")
    subprocess.run(["samtools", "sort", "-o", str(sorted_bam), str(out_bam)], check=True)
    sorted_bam.replace(out_bam)
    subprocess.run(["samtools", "index", str(out_bam)], check=True)
    return out_bam


@pytest.mark.skipif(shutil.which("samtools") is None, reason="samtools not installed")
def test_native_align_profile_scan_count_primary_contigs_and_parallel_reconcile(tmp_path: Path):
    scanner = ensure_align_profile_scan(build_dir=tmp_path / "bin")
    if scanner is None:
        pytest.skip("htslib/compiler not available to build align_profile_scan")

    hdr = "@HD\tVN:1.6\tSO:coordinate\n@SQ\tSN:chr1\tLN:10000\n@SQ\tSN:chr2\tLN:10000\n@SQ\tSN:chrM\tLN:2000\n"
    seq = "ACGT" * 25  # 100 bp
    qual = "I" * 100
    part0_sam = (
        hdr
        + f"r1\t0\tchr1\t100\t60\t40=2I10X5D48=\t*\t0\t0\t{seq}\t{qual}\n"
        + f"r1\t2048\tchr2\t500\t60\t100=\t*\t0\t0\t{seq}\t{qual}\n"  # supplementary
        + f"r1\t256\tchr1\t200\t20\t100=\t*\t0\t0\t{seq}\t{qual}\n"   # secondary
        + f"r2\t4\t*\t0\t0\t*\t*\t0\t0\t{seq}\t{qual}\n"              # unmapped primary
        + f"r3\t0\tchrM\t50\t60\t100M\t*\t0\t0\t{seq}\t{qual}\n"      # excluded noncanonical contig
    )
    part1_sam = (
        hdr
        + f"r4\t0\tchr2\t300\t60\t80M20S\t*\t0\t0\t{seq}\t{qual}\n"
        + f"r5\t0\tchr1\t400\t60\t100M\t*\t0\t0\t{seq}\t{qual}\n"
    )
    p0 = _write_indexed_bam(part0_sam, tmp_path / "part0.bam")
    p1 = _write_indexed_bam(part1_sam, tmp_path / "part1.bam")

    c0 = count_primary_reads_with_scanner(p0, threads=2, scanner_bin=scanner)
    assert c0 is not None
    assert c0["schema"] == "magnetar.primary_counts.v1"
    assert c0["total_primary"] == 3
    assert c0["mapped_primary"] == 2
    assert c0["unmapped_primary"] == 1
    assert c0["secondary_reads"] == 1
    assert c0["supplementary_reads"] == 1
    assert c0["mapped_by_contig"] == {"chr1": 1, "chrM": 1}
    # r1: 40(=) + 10(X) + 5(D) + 48(=) = 103 ref-aligned bp; r3: 100 bp
    assert c0["aligned_bases_by_contig"] == {"chr1": 103, "chrM": 100}

    # GlobalAlignmentStats picks up identical counts via native scanner
    g0 = compute_global_alignment_stats(p0, sample_id="S0", threads=2)
    assert g0.primary_reads == 3
    assert g0.mapped_reads == 2
    assert g0.unmapped_count == 1
    assert g0.supplementary_segments == 1
    assert g0.secondary_segments == 1
    assert g0.mapped_aligned_bases == 203

    # Build two disjoint shard BAMs and verify reconcile_chr_shard_alignments in parallel
    s0 = _write_indexed_bam(
        hdr
        + f"r1\t0\tchr1\t100\t60\t40=2I10X5D48=\t*\t0\t0\t{seq}\t{qual}\n"
        + f"r1\t256\tchr1\t200\t20\t100=\t*\t0\t0\t{seq}\t{qual}\n"
        + f"r5\t0\tchr1\t400\t60\t100M\t*\t0\t0\t{seq}\t{qual}\n",
        tmp_path / "tumor_shard_00.bam",
    )
    s1 = _write_indexed_bam(
        hdr
        + f"r1\t2048\tchr2\t500\t60\t100=\t*\t0\t0\t{seq}\t{qual}\n"
        + f"r4\t0\tchr2\t300\t60\t80M20S\t*\t0\t0\t{seq}\t{qual}\n",
        tmp_path / "tumor_shard_01.bam",
    )
    reconcil = worker.reconcile_chr_shard_alignments(
        [p0, p1],
        {"shard_00": s0, "shard_01": s1},
        [("shard_00", [("chr1", 0, 10000)]), ("shard_01", [("chr2", 0, 10000)])],
        expected_input_primary=5,
        ext="bam",
        threads=4,
    )
    assert reconcil["shard_primary_counts"] == {"shard_00": 2, "shard_01": 1}
    assert reconcil["excluded_unmapped_primary"] == 1
    assert reconcil["excluded_noncanonical_primary"] == 1
    assert reconcil["excluded_noncanonical_by_contig"] == {"chrM": 1}


@pytest.mark.skipif(shutil.which("samtools") is None, reason="samtools not installed")
def test_native_sa_stream_fix_bam0_pipe_and_lazy_split_fields(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.chdir(tmp_path)
    sa_bin = worker.ensure_sa_stream_fix()
    if sa_bin is None or worker.sa_stream_fix_mode(sa_bin) != "htslib":
        pytest.skip("htslib sa_stream_fix build not available")

    sam_in = (
        "@HD\tVN:1.6\tSO:unsorted\n"
        "@SQ\tSN:chr1\tLN:10000\n"
        "@SQ\tSN:chr2\tLN:10000\n"
        "@RG\tID:RNA\tSM:COLO829\n"
        "plain_read\t0\tchr1\t100\t60\t10=\t*\t0\t0\tACGTACGTAC\tIIIIIIIIII\tRG:Z:RNA\n"
        "split_read\t0\tchr1\t200\t60\t5=5S\t*\t0\t0\tACGTACGTAC\tIIIIIIIIII\tNM:i:0\tRG:Z:RNA\tSA:Z:chr2,300,+,5S5M,60,0;\n"
        "split_read\t2048\tchr2\t300\t60\t5S5=\t*\t0\t0\tACGTACGTAC\tIIIIIIIIII\tNM:i:0\tRG:Z:RNA\tSA:Z:chr1,200,+,5M5S,60,0;\n"
    )
    main_bam = tmp_path / "main.bam"
    fus_bam = tmp_path / "fus_pipe_noext"
    col_bam = tmp_path / "collated.bam"
    metrics_p = tmp_path / "metrics.json"
    qc_p = tmp_path / "qc.json"

    proc = subprocess.run(
        [
            str(sa_bin),
            "--out-format", "bam0",
            "--fusion-out", str(fus_bam),
            "--collated-out", str(col_bam),
            "--metrics-out", str(metrics_p),
            "--qc-out", str(qc_p),
        ],
        input=sam_in.encode("utf-8"),
        capture_output=True,
        check=True,
    )
    main_bam.write_bytes(proc.stdout)
    # Verify stdout (--out-format bam0) and non-.bam fusion output are valid binary BAM!
    main_lines = subprocess.check_output(["samtools", "view", str(main_bam)], text=True).splitlines()
    fus_lines = subprocess.check_output(["samtools", "view", str(fus_bam)], text=True).splitlines()
    assert len(main_lines) == 3
    assert len(fus_lines) == 3
    assert any("SA:Z:chr2,300,+,5S5=,60,0;" in ln for ln in fus_lines)
    assert any("SA:Z:chr1,200,+,5=5S,60,0;" in ln for ln in fus_lines)
    m = json.loads(metrics_p.read_text(encoding="utf-8"))
    assert m["records"] == 3 and m["accepted_groups"] == 1 and m["updated_records"] == 2
    qc = json.loads(qc_p.read_text(encoding="utf-8"))
    assert qc["primary_reads"] == 2 and qc["supplementary_reads"] == 1


@pytest.mark.skipif(shutil.which("samtools") is None, reason="samtools not installed")
def test_native_bam_reset_fastq_uint8_lut_preserves_exact_ml_values(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.chdir(tmp_path)
    reset_bin = worker.ensure_bam_reset_fastq()
    if reset_bin is None:
        pytest.skip("htslib bam_reset_fastq build not available")

    sam_in = (
        "@HD\tVN:1.6\tSO:unsorted\n"
        "@SQ\tSN:chr1\tLN:1000\n"
        "mod_read\t0\tchr1\t10\t60\t10M\t*\t0\t0\tACGTCGCGCG\tIIIIIIIIII\tMM:Z:C+m,0,0,0,0,0;\tML:B:C,0,1,12,128,255\n"
    )
    in_bam = _write_indexed_bam(sam_in, tmp_path / "in.bam")
    out_fq = tmp_path / "out.fq"
    subprocess.run([str(reset_bin), "--input", str(in_bam), "--output", str(out_fq)], check=True)
    lines = out_fq.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 4
    assert lines[0] == "@mod_read\tMM:Z:C+m,0,0,0,0,0;\tML:B:C,0,1,12,128,255"
    assert lines[1] == "ACGTCGCGCG"


@pytest.mark.skipif(shutil.which("samtools") is None, reason="samtools not installed")
def test_translocation_sa_filter_respects_min_mapq_and_o1_idxstats_count(tmp_path: Path):
    hdr = "@HD\tVN:1.6\tSO:coordinate\n@SQ\tSN:chr1\tLN:50000\n@SQ\tSN:chr2\tLN:50000\n"
    seq = "A" * 100
    qual = "I" * 100
    lines = [hdr]
    # 3 high-MAPQ (60) cross-shard split reads at chr1:15000 -> chr2:20000
    for i in range(3):
        lines.append(
            f"hi_{i}\t0\tchr1\t{15000 + i * 5}\t60\t50M50S\t*\t0\t0\t{seq}\t{qual}\tSA:Z:chr2,20000,+,50S50M,60,0;\n"
        )
    # 5 MAPQ=0 repeat split reads at chr1:35000 -> chr2:40000 (excluded at default min_mapq=10)
    for i in range(5):
        lines.append(
            f"lo_{i}\t0\tchr1\t{35000 + i * 5}\t0\t50M50S\t*\t0\t0\t{seq}\t{qual}\tSA:Z:chr2,40000,+,50S50M,0,0;\n"
        )
    bam = _write_indexed_bam("".join(lines), tmp_path / "tumor.ht.bam")

    clusters_q10, _ = discover_cross_shard_breakend_windows(bam, ["chr1"], pad_bp=5000)
    assert len(clusters_q10) == 1
    assert clusters_q10[0].supporting_reads == 3

    clusters_q0, _ = discover_cross_shard_breakend_windows(bam, ["chr1"], pad_bp=5000, min_mapq=0)
    assert len(clusters_q0) == 2
    assert _count_indexed_alignment_records(bam) == 8


def test_gtf_raw_substring_precheck_and_contig_cached_sbs96(tmp_path: Path):
    gtf = tmp_path / "genes.gtf"
    gtf.write_text(
        'chr1\tHAVANA\texon\t100\t200\t.\t+\t.\tgene_id "ENSG000001.1"; transcript_id "ENST000001.1"; gene_name "BRAF";\n'
        'chr1\tHAVANA\tCDS\t100\t199\t.\t+\t0\tgene_id "ENSG000001.1"; transcript_id "ENST000001.1"; gene_name "BRAF";\n'
        'chr2\tHAVANA\texon\t300\t400\t.\t-\t.\tgene_id "ENSG000002.1"; transcript_id "ENST000002.1"; gene_name "TP53";\n'
        'chr2\tHAVANA\tCDS\t300\t399\t.\t-\t0\tgene_id "ENSG000002.1"; transcript_id "ENST000002.1"; gene_name "TP53";\n',
        encoding="utf-8",
    )
    models = load_gtf_coding_transcripts(gtf, target_genes=["braf"])
    assert [m.gene_name for m in models] == ["BRAF"]

    ref = tmp_path / "ref.fa"
    ref.write_text(">chr1\nTTCCGGAACC\n>chr2\nAAGGTTCCTT\n", encoding="utf-8")
    fai = tmp_path / "ref.fa.fai"
    fai.write_text("chr1\t10\t6\t10\t11\nchr2\t10\t23\t10\t11\n", encoding="utf-8")
    vcf = tmp_path / "somatic.vcf"
    vcf.write_text(
        "##fileformat=VCFv4.2\n"
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n"
        "chr1\t3\t.\tC\tT\t.\tPASS\t.\n"
        "chr1\t4\t.\tC\tT\t.\tPASS\t.\n"
        "chr2\t4\t.\tG\tA\t.\tPASS\t.\n",
        encoding="utf-8",
    )
    counts_96, total_snvs, uv_dbs = extract_sbs96_spectrum_from_vcf(vcf, ref)
    assert total_snvs == 3
    assert uv_dbs == 1  # adjacent C>T at chr1:3-4 (CC>TT)
    assert sum(counts_96.values()) == 3


def test_pbrun_minimap2_cram_no_deflate_l4_plan_overlap_budget_and_prebaked_annotation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    # 1. pbrun_minimap2 omits BAM-only --gpuwrite-deflate-algo on CRAM output
    cmd_bam = worker.pbrun_minimap2("tumor", 2, 48, in_fq=Path("in.fq"), out_format="bam")
    cmd_cram = worker.pbrun_minimap2("tumor", 2, 48, in_fq=Path("in.fq"), out_format="cram")
    assert "--gpuwrite-deflate-algo" in cmd_bam
    assert "--gpuwrite-deflate-algo" not in cmd_cram

    # 2. L4 caller_plan scales above 48 threads on 96-vCPU hosts; 50/50 overlap split
    l4_plan = worker.caller_plan("deepvariant", 8, 384, 1, gpu="L4", cpus=96, sharded=True)
    assert l4_plan["producer_threads"] >= 80
    assert worker.compute_shard_overlap_thread_budget(96, 2) == (48, 48)
    assert worker.compute_shard_overlap_thread_budget(52, 2) == (26, 26)
    assert worker.compute_shard_overlap_thread_budget(48, 2) == (24, 24)

    # 3. Prebaked annotation cache reuse skips GTF parsing when SHA-256 digests match
    work = tmp_path / "work"
    pb = tmp_path / "prebaked"
    work.mkdir()
    pb.mkdir()
    monkeypatch.chdir(work)
    (work / "ref.fa").write_text(">chr1\nACGTACGT\n", encoding="utf-8")
    (work / "ref.fa.fai").write_text("chr1\t8\t6\t8\t9\n", encoding="utf-8")
    (work / "genes.gtf").write_text("# corrupted if parsed\n", encoding="utf-8")

    def _sha(p: Path) -> str:
        return "sha256:" + hashlib.sha256(p.read_bytes()).hexdigest()

    (pb / "junctions.bed").write_text("chr1\t10\t20\tj0\t0\t+\t10\t20\t0\t2\t1,1\t0,9\n", encoding="utf-8")
    (pb / "coding.bed").write_text("chr1\t1\t8\n", encoding="utf-8")
    (pb / "transcript_to_gene.tsv").write_text("ENST1.1\tENSG1\tBRAF\n", encoding="utf-8")
    (pb / "annotation-cache-identity.json").write_text(
        json.dumps(
            {
                "schema": "magnetar.annotation_cache.v1",
                "ref_sha256": _sha(work / "ref.fa"),
                "gtf_sha256": _sha(work / "genes.gtf"),
                "junctions_sha256": _sha(pb / "junctions.bed"),
                "transcript_to_gene_sha256": _sha(pb / "transcript_to_gene.tsv"),
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("MAGNETAR_PREBAKED_DIR", str(pb))
    genes = worker.annotation()
    assert genes == {"ENST1.1": ("ENSG1", "BRAF")}
    assert (work / "junctions.bed").is_symlink()
    assert (work / "coding.bed").is_symlink()


def test_gcs_composite_parts_scoped_to_scratch_roles_only():
    # Verify Bug C3 fix: RUNPLZ_GCS_COMPOSITE_PARTS is NOT exported to rank_unified when --scratch-storage is set.
    scratch = "gs://zero-softdelete-scratch/colo829"
    assert colo_bench.should_use_gcs_composite_parts("normal", composite_parts=8, local=False, scratch_storage=scratch) is True
    assert colo_bench.should_use_gcs_composite_parts("call_phase_shard_00", composite_parts=8, local=False, scratch_storage=scratch) is True
    assert colo_bench.should_use_gcs_composite_parts("rank_unified", composite_parts=8, local=False, scratch_storage=scratch) is False
    # When --scratch-storage is omitted, --storage itself was validated as 0-day soft-delete.
    assert colo_bench.should_use_gcs_composite_parts("rank_unified", composite_parts=8, local=False, scratch_storage=None) is True
    assert colo_bench.should_use_gcs_composite_parts("normal", composite_parts=0, local=False, scratch_storage=scratch) is False
    assert colo_bench.should_use_gcs_composite_parts("normal", composite_parts=8, local=True, scratch_storage=scratch) is False


def test_fast_demux_fastq_stream_handles_arbitrary_chunks_and_no_trailing_newline():
    recs = [f"@r{i}\nACGTACGT\n+\nIIIIIIII\n".encode() for i in range(9)]
    raw = b"".join(recs)[:-1]  # strip final trailing newline
    qs = [queue.Queue() for _ in range(3)]
    n = worker.demux_fastq_stream(io.BytesIO(raw), qs, batch_records=2, chunk_bytes=13)
    assert n == 9
    got = []
    for q in qs:
        while not q.empty():
            got.append(q.get())
    got_lines = [ln for chunk in got for ln in chunk.splitlines()]
    assert sorted(got_lines) == sorted(raw.splitlines())

    with pytest.raises(ValueError, match="Partial FASTQ record"):
        worker.demux_fastq_stream(io.BytesIO(b"badheader\nACGT\n+\nIIII\n"), [queue.Queue()])
