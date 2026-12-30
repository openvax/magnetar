"""Tests for htslib binary I/O tools, genomics I/O hierarchy primitives, and inline QC (#95, #97, #99)."""

from __future__ import annotations

import json
import shutil
import subprocess
import threading
from pathlib import Path

import pytest

from magnetar import (
    INLINE_QC_SCHEMA,
    DoubleBufferedChunkStager,
    InlineAlignmentQC,
    MemoryMappedIndex,
    advise_path_dontneed,
    advise_sequential_dontneed,
    build_native_htslib_binary,
    detect_htslib_compile_flags,
    infer_karyotype_from_sex_counts,
    merge_inline_qc_reports,
    parse_inline_qc_json,
    summarize_viral_decoy_hits,
)
from magnetar.cloud_pipeline import worker

REPO_ROOT = Path(__file__).resolve().parent.parent
SA_STREAM_FIX_C = REPO_ROOT / "magnetar" / "cloud_pipeline" / "sa_stream_fix.c"
BAM_RESET_FASTQ_C = REPO_ROOT / "magnetar" / "cloud_pipeline" / "bam_reset_fastq.c"


def _sample_split_sam_text() -> str:
    return (
        "@HD\tVN:1.6\tSO:unsorted\n"
        "@SQ\tSN:chr1\tLN:10000\n"
        "@SQ\tSN:chr2\tLN:10000\n"
        "@SQ\tSN:chrX\tLN:10000\n"
        "@SQ\tSN:chrY\tLN:10000\n"
        "@SQ\tSN:chrEBV\tLN:171823\n"
        "@SQ\tSN:HPV16\tLN:7906\n"
        "split1\t0\tchr1\t100\t60\t10=5S\t*\t0\t0\tACGTACGTACGGGTT\tIIIIIIIIIIIIIII\tNM:i:0\tSA:Z:chr2,200,+,10S5M,60,0;\tMM:Z:C+m?,0;\n"
        "split1\t2048\tchr2\t200\t60\t10S5=\t*\t0\t0\tACGTACGTACGGGTT\tIIIIIIIIIIIIIII\tNM:i:0\tSA:Z:chr1,100,+,10M5S,60,0;\n"
        "ambig1\t0\tchr1\t300\t60\t10=\t*\t0\t0\tACGTACGTAC\tIIIIIIIIII\tNM:i:0\tSA:Z:chr2,400,+,10M,60,0;\n"
        "ambig1\t2048\tchr2\t400\t60\t10=\t*\t0\t0\tACGTACGTAC\tIIIIIIIIII\tNM:i:0\tSA:Z:chr1,300,+,10M,60,0;\n"
        "ambig1\t2048\tchr2\t400\t60\t5=5X\t*\t0\t0\tACGTACGTAC\tIIIIIIIIII\tNM:i:0\tSA:Z:chr1,300,+,10M,60,0;\n"
        "sex_x\t0\tchrX\t50\t60\t10=\t*\t0\t0\tGCGCGCGCGC\tJJJJJJJJJJ\n"
        "ebv1\t0\tchrEBV\t50\t60\t10=\t*\t0\t0\tATATATATAT\tHHHHHHHHHH\n"
        "hpv1\t0\tHPV16\t80\t60\t10=\t*\t0\t0\tCCCCCCCCCC\tHHHHHHHHHH\n"
    )


def test_sa_stream_fix_pure_c99_mode_rewrites_sa_and_emits_inline_qc(tmp_path: Path):
    compiler = shutil.which("gcc") or shutil.which("cc") or shutil.which("clang")
    if not compiler:
        pytest.skip("No C compiler available")
    binary = tmp_path / "sa_stream_fix_pure"
    subprocess.run(
        [compiler, "-std=c99", "-O3", "-Wall", "-Wextra", "-Werror", str(SA_STREAM_FIX_C), "-lm", "-o", str(binary)],
        check=True,
    )
    assert worker.sa_stream_fix_mode(binary) == "sam-text"

    fus_sam = tmp_path / "fusion.sam"
    col_sam = tmp_path / "collated.sam"
    metrics = tmp_path / "metrics.json"
    qc_path = tmp_path / "qc.json"
    proc = subprocess.run(
        [
            str(binary),
            "--fusion-out",
            str(fus_sam),
            "--collated-out",
            str(col_sam),
            "--metrics-out",
            str(metrics),
            "--qc-out",
            str(qc_path),
        ],
        input=_sample_split_sam_text(),
        text=True,
        capture_output=True,
        check=True,
    )
    assert "split1\t0\tchr1" in proc.stdout
    fus_text = fus_sam.read_text(encoding="utf-8")
    assert "SA:Z:chr2,200,+,10S5=,60,0;" in fus_text
    assert "SA:Z:chr1,100,+,10=5S,60,0;" in fus_text
    assert "ambig1" not in fus_text
    assert "ambig1" in col_sam.read_text(encoding="utf-8")

    m = json.loads(metrics.read_text(encoding="utf-8"))
    assert m["records"] == 8
    assert m["accepted_groups"] == 1
    assert m["excluded_groups"] == 1
    assert m["excluded_records"] == 3
    assert m["updated_records"] == 2

    qc = parse_inline_qc_json(qc_path)
    assert qc.io_mode == "sam-text"
    assert qc.primary_reads == 5
    assert qc.supplementary_reads == 3
    assert qc.mod_5mc_reads == 1
    assert qc.chrx_reads == 1
    assert qc.viral_decoy_hits["EBV"] == 1
    assert qc.viral_decoy_hits["HPV"] == 1
    assert qc.read_length_n50 >= 10


def test_sa_stream_fix_htslib_direct_binary_bam_io(tmp_path: Path):
    if detect_htslib_compile_flags() is None or shutil.which("samtools") is None:
        pytest.skip("htslib headers or samtools unavailable")
    binary, mode = build_native_htslib_binary(
        SA_STREAM_FIX_C,
        tmp_path / "sa_stream_fix_hts",
        define_use_htslib=True,
        allow_pure_c_fallback=False,
    )
    assert mode == "htslib"
    assert worker.sa_stream_fix_mode(binary) == "htslib"

    in_sam = tmp_path / "in.sam"
    in_sam.write_text(_sample_split_sam_text(), encoding="utf-8")
    in_bam = tmp_path / "in.bam"
    subprocess.run(["samtools", "view", "-b", "-o", str(in_bam), str(in_sam)], check=True)

    main_bam = tmp_path / "main.bam"
    fus_bam = tmp_path / "fusion.bam"
    col_bam = tmp_path / "collated.bam"
    metrics = tmp_path / "metrics.json"
    qc_path = tmp_path / "qc.json"
    subprocess.run(
        [
            str(binary),
            "--input",
            str(in_bam),
            "--bam-out",
            str(main_bam),
            "--fusion-out",
            str(fus_bam),
            "--collated-out",
            str(col_bam),
            "--metrics-out",
            str(metrics),
            "--qc-out",
            str(qc_path),
            "--threads",
            "2",
        ],
        check=True,
    )
    for out_bam in (main_bam, fus_bam, col_bam):
        subprocess.run(["samtools", "quickcheck", "-v", str(out_bam)], check=True)

    fus_sam = subprocess.check_output(["samtools", "view", str(fus_bam)], text=True)
    assert "SA:Z:chr2,200,+,10S5=,60,0;" in fus_sam
    assert "SA:Z:chr1,100,+,10=5S,60,0;" in fus_sam
    assert "ambig1" not in fus_sam

    col_count = int(subprocess.check_output(["samtools", "view", "-c", str(col_bam)], text=True).strip())
    assert col_count == 8

    qc = parse_inline_qc_json(qc_path)
    assert qc.io_mode == "htslib"
    assert qc.primary_reads == 5
    assert qc.supplementary_reads == 3
    assert qc.mod_5mc_reads == 1
    assert qc.viral_decoy_hits == {"EBV": 1, "HPV": 1}


def test_bam_reset_fastq_exact_parity_with_samtools_reset_pipe(tmp_path: Path):
    if detect_htslib_compile_flags() is None or shutil.which("samtools") is None:
        pytest.skip("htslib headers or samtools unavailable")
    binary, mode = build_native_htslib_binary(
        BAM_RESET_FASTQ_C,
        tmp_path / "bam_reset_fastq",
        define_use_htslib=True,
        allow_pure_c_fallback=False,
    )
    assert mode == "htslib"

    sam = tmp_path / "aligned_and_unaligned.sam"
    sam.write_text(
        "@HD\tVN:1.6\tSO:coordinate\n"
        "@SQ\tSN:chr1\tLN:10000\n"
        "r_fwd\t0\tchr1\t100\t60\t12=\t*\t0\t0\tACGTACGTTTGG\tIIIIIIIIIIII\tMM:Z:C+m?,0,1;\tML:B:C,200,50\n"
        "r_rev\t16\tchr1\t200\t60\t12=\t*\t0\t0\tAACGTTAGCGCT\tABCDEFGHIJKL\tMM:Z:C+m?,1;\tML:B:C,240\n"
        "r_unmap\t4\t*\t0\t0\t*\t*\t0\t0\tGGGAAACCCTTT\tJJJJJJJJJJJJ\tMm:Z:C+m,0;\tMl:B:C,180\n"
        "r_sec\t256\tchr1\t300\t0\t12=\t*\t0\t0\tACGTACGTTTGG\tIIIIIIIIIIII\n"
        "r_supp\t2048\tchr1\t400\t60\t12=\t*\t0\t0\tACGTACGTTTGG\tIIIIIIIIIIII\n",
        encoding="utf-8",
    )
    bam = tmp_path / "input.bam"
    subprocess.run(["samtools", "view", "-b", "-o", str(bam), str(sam)], check=True)

    ref_fq = subprocess.check_output(
        [
            "bash",
            "-euo",
            "pipefail",
            "-c",
            f"samtools reset -O bam,level=0 --no-PG {bam} | samtools fastq -T MM,ML,Mm,Ml -",
        ]
    )
    out_fq = tmp_path / "reset.fq"
    qc_path = tmp_path / "reset_qc.json"
    subprocess.run(
        [str(binary), "--input", str(bam), "--output", str(out_fq), "--qc-out", str(qc_path), "--threads", "2"],
        check=True,
    )
    assert out_fq.read_bytes() == ref_fq

    qc = parse_inline_qc_json(qc_path)
    assert qc.tool == "bam_reset_fastq"
    assert qc.records == 5
    assert qc.primary_reads == 3
    assert qc.secondary_reads == 1
    assert qc.supplementary_reads == 1
    assert qc.already_unaligned_reads == 1
    assert qc.reset_forward_reads == 1
    assert qc.reset_reverse_reads == 1
    assert qc.mod_5mc_reads == 3
    assert qc.gc_fraction == pytest.approx(0.5)


def test_memory_mapped_index_and_fadvise_helpers(tmp_path: Path):
    idx_file = tmp_path / "ref.fa.fai"
    payload = b"chr1\t248956422\t6\t60\t61\nchr2\t242193529\t253105707\t60\t61\n"
    idx_file.write_bytes(payload)

    with MemoryMappedIndex(idx_file, access_pattern="random") as mm:
        assert bytes(mm[:]) == payload
        assert mm.find(b"chr2") > 0

    with pytest.raises(ValueError):
        MemoryMappedIndex(idx_file, access_pattern="bogus")

    empty = tmp_path / "empty.fai"
    empty.write_bytes(b"")
    with pytest.raises(ValueError), MemoryMappedIndex(empty):
        pass

    # Safe cross-platform call (True on Linux, False on macOS without raising)
    res_path = advise_path_dontneed(idx_file)
    assert isinstance(res_path, bool)
    with idx_file.open("rb") as fh:
        res_fd = advise_sequential_dontneed(fh.fileno(), 0, len(payload))
        assert isinstance(res_fd, bool)


def test_double_buffered_chunk_stager_overlaps_and_bounds_staged_chunks(tmp_path: Path):
    cleaned: list[int] = []
    consumer_in_flight = threading.Event()
    producer_overlapped = threading.Event()

    def stage(idx: int, item: str) -> Path:
        if idx == 1:
            # Proves producer stages chunk 1 concurrently while consumer is still processing chunk 0.
            assert consumer_in_flight.wait(timeout=2.0), "Expected chunk 0 consumer to run concurrently with chunk 1 staging"
            producer_overlapped.set()
        p = tmp_path / f"chunk_{idx}.fq"
        p.write_text(item, encoding="utf-8")
        return p

    def consume(idx: int, staged: Path) -> str:
        if idx == 0:
            consumer_in_flight.set()
            assert producer_overlapped.wait(timeout=2.0), "Expected chunk 1 producer to overlap with chunk 0 consumer"
        return f"{idx}:{staged.read_text(encoding='utf-8')}"

    def cleanup(idx: int, staged: Path) -> None:
        staged.unlink(missing_ok=True)
        cleaned.append(idx)

    stager = DoubleBufferedChunkStager(max_buffered=2)
    results, stats = stager.run(
        ["a", "b", "c", "d", "e", "f"],
        stage_chunk=stage,
        consume_chunk=consume,
        cleanup_chunk=cleanup,
    )
    assert producer_overlapped.is_set()
    assert results == ["0:a", "1:b", "2:c", "3:d", "4:e", "5:f"]
    assert cleaned == [0, 1, 2, 3, 4, 5]
    assert stats.chunks_processed == 6
    assert stats.peak_staged_chunks <= 2  # bounded strictly by max_buffered semaphore
    assert stats.overlap_speedup > 0.0
    assert list(tmp_path.glob("chunk_*.fq")) == []


def test_double_buffered_chunk_stager_cleans_up_on_consumer_error(tmp_path: Path):
    cleaned: list[int] = []

    def stage(idx: int, item: str) -> Path:
        p = tmp_path / f"err_chunk_{idx}.fq"
        p.write_text(item, encoding="utf-8")
        return p

    def consume(idx: int, staged: Path) -> str:
        if idx == 1:
            raise RuntimeError("boom")
        return staged.read_text(encoding="utf-8")

    def cleanup(idx: int, staged: Path) -> None:
        staged.unlink(missing_ok=True)
        cleaned.append(idx)

    stager = DoubleBufferedChunkStager(max_buffered=2)
    with pytest.raises(RuntimeError, match="boom"):
        stager.run(["a", "b", "c", "d"], stage_chunk=stage, consume_chunk=consume, cleanup_chunk=cleanup)
    assert 0 in cleaned and 1 in cleaned


def test_merge_inline_qc_reports_and_karyotype_and_viral_filtering():
    p0 = InlineAlignmentQC(
        tool="sa_stream_fix",
        io_mode="htslib",
        records=120,
        primary_reads=100,
        mapped_reads=98,
        unmapped_reads=2,
        supplementary_reads=20,
        total_bases=100_000,
        gc_bases=42_000,
        gc_fraction=0.42,
        mean_read_length=1000.0,
        read_length_n50=1200,
        mean_base_qual=30.0,
        mod_5mc_reads=80,
        mod_5mc_rate=0.8,
        chrx_reads=500,
        chry_reads=120,
        viral_decoy_hits={"EBV": 40, "HPV": 2, "hs38d1_decoy": 300},
    )
    p1 = InlineAlignmentQC(
        tool="sa_stream_fix",
        io_mode="htslib",
        records=130,
        primary_reads=100,
        mapped_reads=96,
        unmapped_reads=4,
        supplementary_reads=30,
        total_bases=200_000,
        gc_bases=96_000,
        gc_fraction=0.48,
        mean_read_length=2000.0,
        read_length_n50=2400,
        mean_base_qual=36.0,
        mod_5mc_reads=90,
        mod_5mc_rate=0.9,
        chrx_reads=500,
        chry_reads=130,
        viral_decoy_hits={"EBV": 15, "HPV": 4, "hs38d1_decoy": 100},
    )
    merged = merge_inline_qc_reports([p0, p1])
    doc = merged.to_dict()
    assert doc["schema"] == INLINE_QC_SCHEMA
    assert merged.primary_reads == 200
    assert merged.mapped_reads == 194
    assert merged.gc_fraction == pytest.approx(138_000 / 300_000)
    assert merged.mean_base_qual == pytest.approx(34.0)
    assert merged.inferred_karyotype == "XY"
    assert merged.detected_oncoviruses == {"EBV": 55, "HPV": 6}
    assert infer_karyotype_from_sex_counts(1000, 3) == "XX"
    assert infer_karyotype_from_sex_counts(10, 0) == "undetermined"
    assert summarize_viral_decoy_hits({"EBV": 20, "hs38d1_decoy": 500, "CMV": 3}, min_reads=5) == {"EBV": 20}


def test_pbrun_minimap2_use_gds_and_rna_quant_modes(tmp_path: Path, monkeypatch):
    cmd_default = worker.pbrun_minimap2("tumor", 2, 48, in_fq=Path("input.fq"), use_gds=False)
    assert "--use-gds" not in cmd_default
    cmd_gds = worker.pbrun_minimap2("tumor", 2, 48, in_fq=Path("input.fq"), use_gds=True)
    assert "--use-gds" in cmd_gds

    q_aligned = worker.build_rna_quant_command(tmp_path, 64, quant_mode="oarfish")
    assert "--genome-alignments" in q_aligned
    assert "collated.bam" in q_aligned

    fq = tmp_path / "rna.fq"
    sfi = tmp_path / "transcripts.sfi"
    tx_fa = tmp_path / "transcripts.fa"
    q_sfi = worker.build_rna_quant_command(tmp_path, 224, quant_mode="oarfish-reads", reads_fq=fq, spearfish_index=sfi)
    assert "--reads" in q_sfi and str(fq) in q_sfi
    assert "--mapper" in q_sfi and q_sfi[q_sfi.index("--mapper") + 1] == "spearfish"
    assert "--index" in q_sfi and q_sfi[q_sfi.index("--index") + 1] == str(sfi)
    assert "--gencode" in q_sfi
    assert "--genome-alignments" not in q_sfi
    assert q_sfi[q_sfi.index("--threads") + 1] == "64"

    q_tx = worker.build_rna_quant_command(tmp_path, 64, quant_mode="oarfish-reads", reads_fq=fq, transcripts_fa=tx_fa)
    assert "--annotated" in q_tx and q_tx[q_tx.index("--annotated") + 1] == str(tx_fa)
    assert "--gencode" in q_tx
    assert q_tx[q_tx.index("--threads") + 1] == "32"

    with pytest.raises(ValueError, match="spearfish_index or transcripts_fa"):
        worker.build_rna_quant_command(tmp_path, 64, quant_mode="oarfish-reads", reads_fq=fq)

    # Verify bundle-identity bound spearfish index resolution and GTF-mismatch rejection.
    prebaked = tmp_path / "prebaked"
    prebaked.mkdir()
    gtf = prebaked / "genes.gtf"
    gtf.write_text('chr1\t.\tgene\t1\t10\t.\t+\t.\tgene_id "ENSG1";\n', encoding="utf-8")
    gtf_sha = worker._file_sha256(gtf)
    baked_tx = prebaked / "transcripts.fa"
    baked_tx.write_text(">ENST1|ENSG1\nACGT\n", encoding="utf-8")
    baked_sfi = prebaked / "transcripts.sfi"
    baked_sfi.write_bytes(b"sfi-index")
    (prebaked / "bundle-identity.json").write_text(
        json.dumps(
            {
                "schema": "magnetar.prebaked_bundle.v1",
                "gtf": {"sha256": gtf_sha, "size": gtf.stat().st_size},
                "transcriptome": {
                    "file": "transcripts.fa",
                    "size": baked_tx.stat().st_size,
                    "gtf_sha256": gtf_sha,
                },
                "spearfish_index": {
                    "file": "transcripts.sfi",
                    "size": baked_sfi.stat().st_size,
                    "gtf_sha256": gtf_sha,
                },
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.delenv("MAGNETAR_RNA_QUANT", raising=False)
    monkeypatch.chdir(tmp_path)
    mode, resolved_sfi, resolved_tx = worker.resolve_rna_quant_strategy(
        prebaked_dir=prebaked,
        active_gtf_sha256=gtf_sha,
    )
    assert mode == "oarfish-reads"
    assert resolved_sfi == baked_sfi
    assert resolved_tx == baked_tx

    # Wrong GTF SHA-256 must reject the prebaked index and fall back cleanly to genome-aligned oarfish.
    mode_bad, bad_sfi, bad_tx = worker.resolve_rna_quant_strategy(
        prebaked_dir=prebaked,
        active_gtf_sha256="sha256:0000",
    )
    assert mode_bad == "oarfish"
    assert bad_sfi is None and bad_tx is None
