"""Tests for streaming artifact publishing, hardware watchdog, and unified finalize postprocessing."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from magnetar import cli
from magnetar.postprocess import (
    extract_coding_exons_bed,
    prefilter_germline_near_somatic,
    prefilter_vcf_to_bed,
    run_postprocess_pipeline,
    sanitize_sv_vcf_for_varcode,
)
from magnetar.publish import (
    ArtifactPolicy,
    ArtifactPublisher,
    GpuMetric,
    HardwareSnapshot,
    ResourceWatchdog,
    build_upload_argv,
    check_stage_output_nonempty,
    is_publishable_artifact,
    parse_nvidia_smi_csv,
)


@pytest.mark.parametrize(
    ("rel_path", "include_rna_bam", "expected"),
    [
        pytest.param("align/tumor.bam", False, False, id="blocked_dna_bam"),
        pytest.param("align/tumor.bam.bai", False, False, id="blocked_dna_bai"),
        pytest.param("align/tumor.cram", False, False, id="blocked_dna_cram"),
        pytest.param("raw/R1.fastq.gz", False, False, id="blocked_fastq"),
        pytest.param("_work/scratch.tsv", False, False, id="blocked_work_scratch"),
        pytest.param("cellranger/SC_RNA_COUNTER_CS/outs.json", False, False, id="blocked_cellranger_cs"),
        pytest.param("make_examples/examples.tfrecord.gz", False, False, id="blocked_tfrecord"),
        pytest.param("ref/GRCh38.hifi.mmi", False, False, id="blocked_mmi_index"),
        pytest.param("variants/COLO829.somatic.vcf.gz", False, True, id="allowed_somatic_vcf"),
        pytest.param("variants/COLO829.somatic.vcf.gz.tbi", False, True, id="allowed_somatic_tbi"),
        pytest.param("isovar/COLO829.isovar.csv", False, True, id="allowed_isovar_csv"),
        pytest.param("topiary/COLO829.epitopes.tsv", False, True, id="allowed_topiary_tsv"),
        pytest.param("vaxrank/COLO829.tumor_board_dossier.json", False, True, id="allowed_vaxrank_dossier"),
        pytest.param("sleuth/COLO829.sleuth.md", False, True, id="allowed_sleuth_md"),
        pytest.param("logs/stage_deepsomatic.log", False, True, id="allowed_stage_log"),
        pytest.param("telemetry/metrics.jsonl", False, True, id="allowed_telemetry_jsonl"),
        pytest.param("rna/tumor_rna.bam", True, True, id="opt_in_rna_bam_allowed"),
        pytest.param("dna/tumor_dna.bam", True, False, id="opt_in_rna_bam_still_blocks_dna_bam"),
    ],
)
def test_artifact_policy_path_filtering(rel_path: str, include_rna_bam: bool, expected: bool) -> None:
    assert is_publishable_artifact(rel_path, include_rna_bam=include_rna_bam) is expected


def test_incremental_publisher_streams_only_final_artifacts(tmp_path: Path) -> None:
    src = tmp_path / "run_out"
    dst = tmp_path / "bucket_mirror"
    (src / "variants").mkdir(parents=True)
    (src / "align").mkdir(parents=True)
    (src / "_work").mkdir(parents=True)
    (src / "logs").mkdir(parents=True)

    (src / "variants" / "somatic.vcf.gz").write_bytes(b"vcfdata")
    (src / "align" / "tumor.bam").write_bytes(b"huge_bam")
    (src / "_work" / "temp.tsv").write_text("temp\n", encoding="utf-8")
    (src / "logs" / "run.log").write_text("line1\n", encoding="utf-8")

    pub = ArtifactPublisher(src, dst, policy=ArtifactPolicy())
    r1 = pub.sync_now()
    assert set(r1.uploaded_files) == {"variants/somatic.vcf.gz", "logs/run.log"}
    assert r1.skipped_excluded == 2
    assert (dst / "variants" / "somatic.vcf.gz").is_file()
    assert not (dst / "align" / "tumor.bam").exists()
    assert not (dst / "_work" / "temp.tsv").exists()

    # Second sync skips unchanged files
    r2 = pub.sync_now()
    assert r2.uploaded_files == ()
    assert r2.skipped_unchanged == 2

    # Appending to log triggers incremental snapshot upload
    (src / "logs" / "run.log").write_text("line1\nline2\n", encoding="utf-8")
    r3 = pub.sync_now()
    assert r3.uploaded_files == ("logs/run.log",)
    assert (dst / "logs" / "run.log").read_text(encoding="utf-8") == "line1\nline2\n"


def test_build_upload_argv_schemes() -> None:
    gs = build_upload_argv("/tmp/a.tsv", "gs://my-bucket/run1/a.tsv")
    assert "gs://my-bucket/run1/a.tsv" in gs
    r2 = build_upload_argv(
        "/tmp/a.tsv",
        "r2://my-bucket/run1/a.tsv",
        env={"CLOUDFLARE_ACCOUNT_ID": "abc123"},
    )
    assert "https://abc123.r2.cloudflarestorage.com" in r2
    assert "s3://my-bucket/run1/a.tsv" in r2


def test_nvidia_smi_parser_and_watchdog_bailout(tmp_path: Path) -> None:
    gpus = parse_nvidia_smi_csv("0, 95, 18432, 23034, 68\n1, 12, 512, 23034, 42\n")
    assert len(gpus) == 2
    assert gpus[0].util_pct == 95.0
    assert gpus[1].temp_c == 42.0

    metrics = tmp_path / "telemetry" / "metrics.jsonl"
    snaps = [
        HardwareSnapshot(
            timestamp_utc="2026-12-17T20:00:00Z",
            stage="align",
            ram_total_gb=384.0,
            ram_available_gb=320.0,
            disk_total_gb=3000.0,
            disk_free_gb=2800.0,
            gpus=(GpuMetric(0, 80.0, 10000.0, 23034.0, 65.0),),
        ),
        HardwareSnapshot(
            timestamp_utc="2026-12-17T20:01:00Z",
            stage="deepsomatic",
            ram_total_gb=384.0,
            ram_available_gb=300.0,
            disk_total_gb=3000.0,
            disk_free_gb=12.0,
        ),
    ]
    idx = {"n": 0}

    def _fake_sampler(_scratch: str | Path, _stage: str) -> HardwareSnapshot:
        snap = snaps[idx["n"]]
        idx["n"] += 1
        return snap

    wd = ResourceWatchdog(tmp_path, metrics, min_free_disk_gb=30.0, sampler=_fake_sampler)
    wd.sample_once()
    assert not wd.bailout_event.is_set()
    wd.sample_once()
    assert wd.bailout_event.is_set()
    assert "LOW_DISK" in wd.violations[0]
    lines = metrics.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2


def test_check_stage_output_nonempty_rejects_empty_file(tmp_path: Path) -> None:
    empty = tmp_path / "empty.vcf"
    empty.write_bytes(b"")
    with pytest.raises(RuntimeError):
        check_stage_output_nonempty([empty], stage_name="deepsomatic")


def test_unified_postprocess_runs_consensus_sleuth_benchmark_and_preserves_isovar_topiary(tmp_path: Path) -> None:
    root = tmp_path / "COLO829_out"
    (root / "deepsomatic").mkdir(parents=True)
    (root / "severus").mkdir(parents=True)
    (root / "expression").mkdir(parents=True)

    somatic_vcf = root / "deepsomatic" / "COLO829.somatic.vcf"
    somatic_vcf.write_text(
        "##fileformat=VCFv4.2\n"
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tTUMOR\n"
        "chr7\t140753336\t.\tA\tT\t99\tPASS\tANN=T|missense_variant|MODERATE|BRAF|ENSG00000157764\tGT:AF\t0/1:0.74\n",
        encoding="utf-8",
    )
    truth_vcf = tmp_path / "truth.vcf"
    truth_vcf.write_text(somatic_vcf.read_text(encoding="utf-8"), encoding="utf-8")

    sv_vcf = root / "severus" / "COLO829.somatic_sv.vcf"
    sv_vcf.write_text(
        "##fileformat=VCFv4.2\n"
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n"
        "chr9\t21970000\tsv1\tN\t<DEL>\t60\tPASS\tSVTYPE=DEL;END=21990000\n",
        encoding="utf-8",
    )
    (root / "expression" / "gene_expression.tsv").write_text(
        "gene_symbol\ttpm\n"
        "MLANA\t210.0\nPMEL\t220.0\nTYR\t750.0\nDCT\t480.0\nSOX10\t310.0\n"
        "HLA-A\t190.0\nB2M\t320.0\n",
        encoding="utf-8",
    )

    res = run_postprocess_pipeline(
        root,
        sample="COLO829",
        cancer_type="SKCM",
        specimen_type="cell_line",
        mhc_alleles=("HLA-A*01:01", "HLA-B*08:01", "HLA-B*40:02", "HLA-C*03:04", "HLA-C*07:01"),
        tumor_purity=1.0,
        truth_somatic_vcf=truth_vcf,
        execute_vaxrank=False,
    )

    assert res.sleuth_verdict == "PASS"
    assert "somatic_snv" in res.benchmark_reports
    bm_data = json.loads(Path(res.benchmark_reports["somatic_snv"]).read_text(encoding="utf-8"))
    assert bm_data["f1"] == 1.0
    assert "--output-isovar-csv" in res.vaxrank_command
    assert "--output-epitopes" in res.vaxrank_command
    assert "--output-neoepitope-report" in res.vaxrank_command
    assert "--output-tumor-board-report" in res.vaxrank_command
    assert "--mhc-predictor" in res.vaxrank_command
    assert Path(res.summary_path or "").is_file()

    # CLI finalize round-trip
    rc = cli.main(["finalize", str(root), "--sample", "COLO829", "--cancer-type", "SKCM", "--json"])
    assert rc == 0


def test_coding_exon_bed_extract_and_vcf_prefilter(tmp_path: Path) -> None:
    gtf = tmp_path / "mini.gtf"
    gtf.write_text(
        'chr7\tHAVANA\tCDS\t140753300\t140753399\t.\t-\t0\tgene_id "ENSG00000157764";\n'
        'chr7\tHAVANA\tCDS\t140753380\t140753450\t.\t-\t0\tgene_id "ENSG00000157764";\n'
        'chr7\tHAVANA\texon\t1000\t1200\t.\t+\t.\tgene_id "ENSG_NONCODING";\n',
        encoding="utf-8",
    )
    bed = tmp_path / "coding_pad25.bed"
    out_bed, n_iv = extract_coding_exons_bed(gtf, bed, pad_bp=25)
    assert out_bed == bed.resolve()
    assert n_iv == 1  # overlapping CDS merged into one padded interval
    assert bed.read_text(encoding="utf-8").strip() == "chr7\t140753274\t140753475"

    vcf_in = tmp_path / "wgs.vcf"
    vcf_in.write_text(
        "##fileformat=VCFv4.2\n"
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n"
        "chr7\t140753336\t.\tA\tT\t99\tPASS\t.\n"   # BRAF V600E inside CDS
        "chr7\t140753460\t.\tG\tA\t99\tPASS\t.\n"   # splice site within +25bp pad
        "chr7\t50000000\t.\tC\tT\t99\tPASS\t.\n",   # intergenic -> filtered out
        encoding="utf-8",
    )
    vcf_out = tmp_path / "coding.vcf"
    _, kept, total = prefilter_vcf_to_bed(vcf_in, bed, vcf_out)
    assert total == 3
    assert kept == 2
    out_txt = vcf_out.read_text(encoding="utf-8")
    assert "140753336" in out_txt
    assert "140753460" in out_txt
    assert "50000000" not in out_txt


def test_prefilter_germline_near_somatic_scopes_window_and_drops_overlap(tmp_path: Path) -> None:
    som_vcf = tmp_path / "somatic.vcf"
    som_vcf.write_text(
        "##fileformat=VCFv4.2\n"
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n"
        "chr7\t140753336\t.\tA\tT\t99\tPASS\t.\n",
        encoding="utf-8",
    )
    germ_vcf = tmp_path / "germline.vcf"
    germ_vcf.write_text(
        "##fileformat=VCFv4.2\n"
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n"
        "chr7\t140753330\t.\tC\tG\t99\tPASS\t.\n"   # within +-10kb cis window -> keep
        "chr7\t140753336\t.\tA\tT\t99\tPASS\t.\n"   # exact somatic overlap -> drop
        "chr7\t140753340\t.\tG\tA\t20\tLowQual\t.\n"  # non-PASS -> drop
        "chr7\t50000000\t.\tT\tC\t99\tPASS\t.\n",   # distant germline -> drop
        encoding="utf-8",
    )
    out_vcf = tmp_path / "germline_som10kb.vcf"
    res = prefilter_germline_near_somatic(germ_vcf, som_vcf, out_vcf, pad_bp=10_000)
    assert res.somatic_loci_count == 1
    assert res.kept_count == 1
    assert res.dropped_somatic_overlap_count == 1
    txt = out_vcf.read_text(encoding="utf-8")
    assert "140753330" in txt
    assert "140753336" not in txt
    assert "140753340" not in txt
    assert "50000000" not in txt


def test_sanitize_sv_vcf_for_varcode_rewrites_ref_n_resolved_ins(tmp_path: Path) -> None:
    sv_in = tmp_path / "severus.vcf"
    sv_in.write_text(
        "##fileformat=VCFv4.2\n"
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n"
        "chr1\t140396\tsev_DEL0\tN\t<DEL>\t58.5\tPASS\tSVTYPE=DEL;SVLEN=595990\n"
        "chr1\t34802227\tsev_INS1\tN\tGGTTTGGTTGGTTT\t60\tPASS\tSVTYPE=INS;SVLEN=14\n"
        "chr1\t86871328\tsev_BND2\tN\tN]chr10:33097536]\t60\tPASS\tSVTYPE=BND\n",
        encoding="utf-8",
    )
    sv_out = tmp_path / "severus.sanitized.vcf"
    _, rewritten, total = sanitize_sv_vcf_for_varcode(sv_in, sv_out)
    assert total == 3
    assert rewritten == 1
    txt = sv_out.read_text(encoding="utf-8")
    assert "sev_DEL0\tN\t<DEL>" in txt
    assert "sev_INS1\tN\t<INS>" in txt
    assert "sev_BND2\tN\tN]chr10:33097536]" in txt
