"""Regression tests for reusable full-depth --subset-contigs smoke validation."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from magnetar.cloud_pipeline import remote as launch_remote
from magnetar.cloud_pipeline import runner as benchmark
from magnetar.cloud_pipeline import sharding, worker


def test_parse_subset_contigs_and_regions_validate_and_deduplicate():
    assert sharding.parse_subset_contigs(None) == ()
    assert sharding.parse_subset_contigs("chr20") == ("chr20",)
    assert sharding.parse_subset_contigs(" chr20 , chr7 , chr20 ") == ("chr20", "chr7")
    assert sharding.parse_subset_contigs(["chr20", "chr21"]) == ("chr20", "chr21")

    regs = sharding.subset_contig_regions(["chr20", "chr21"])
    assert regs == (
        ("chr20", 0, sharding.GRCH38_CONTIG_LENGTHS["chr20"]),
        ("chr21", 0, sharding.GRCH38_CONTIG_LENGTHS["chr21"]),
    )

    with pytest.raises(ValueError, match="Unknown subset contig"):
        sharding.parse_subset_contigs("chr99")
    with pytest.raises(ValueError, match="Unknown subset contig"):
        sharding.parse_subset_contigs("20")
    with pytest.raises(ValueError, match="Empty contig name"):
        sharding.parse_subset_contigs("chr20,")


def test_subset_contigs_caps_ultra_shards_and_wires_plan_and_launch_remote(tmp_path: Path):
    profile_1, shards_1 = benchmark.resolve_execution_profile("auto", subset_contigs="chr20")
    assert profile_1 == "ultra"
    assert shards_1 == 1

    profile_2, shards_2 = benchmark.resolve_execution_profile("auto", subset_contigs="chr20,chr21")
    assert profile_2 == "ultra"
    assert shards_2 == 2

    args = SimpleNamespace(
        mode="plan",
        pipeline_profile="ultra",
        accelerator="auto",
        preferred_gpu="G4",
        project="proj",
        zone="us-east1-b",
        subnet="projects/p/regions/us-east1/subnetworks/s",
        storage="gs://bucket/run",
        scratch_storage=None,
        image="ubuntu:24.04",
        remote_subnet=None,
        colocate_dna_region=False,
        gpu_align=False,
        wgs_format="bam",
        coding_first_shard=False,
        subset_contigs="chr20",
        stream_reads=False,
        deepvariant_t4_cpus=None,
        deepvariant_max_partitions=2,
    )
    roles = benchmark.ultra_roles(shards_1)
    assert roles == ("normal", "tumor", "rna", "call_phase_shard_00", "rank_unified")

    spec = benchmark.build(tmp_path, roles, args, {"run_id": "colo829-chr20"})
    assert spec.metadata["subset_contigs"] == ["chr20"]
    stages_by_name = {s.stage_id: s for s in spec.stages}
    assert json.loads(stages_by_name["normal"].params["subset_contigs_json"]) == ["chr20"]
    assert json.loads(stages_by_name["rna"].params["subset_contigs_json"]) == ["chr20"]
    assert json.loads(stages_by_name["rank_unified"].params["subset_contigs_json"]) == ["chr20"]
    shard_regions = json.loads(stages_by_name["call_phase_shard_00"].params["shard_regions_json"])
    assert shard_regions == [["chr20", 0, sharding.GRCH38_CONTIG_LENGTHS["chr20"]]]
    # Single-shard subset has no cross-shard boundaries; 2-shard subset enables translocation recovery.
    assert "translocation-recovery.yaml" not in stages_by_name["rank_unified"].outputs
    args_2 = SimpleNamespace(**{**vars(args), "subset_contigs": "chr20,chr21"})
    spec_2 = benchmark.build(tmp_path, benchmark.ultra_roles(shards_2), args_2, {"run_id": "colo829-chr20-21"})
    stages_2 = {s.stage_id: s for s in spec_2.stages}
    assert "translocation-recovery.yaml" in stages_2["rank_unified"].outputs

    # stage_external_inputs passes companion reads_bai to Wave 1 alignment stages.
    data = {
        "normal": {"uri": "gs://b/normal.bam", "size": 100},
        "normal_bai": {"uri": "gs://b/normal.bam.bai", "size": 10},
        "ref": {"uri": "gs://b/ref.fa", "size": 50},
    }
    ext_in = benchmark.stage_external_inputs("normal", data, local=False, remote=False)
    assert ext_in["reads"] == data["normal"]
    assert ext_in["reads_bai"] == data["normal_bai"]

    # launch_remote forwards --subset-contigs and rejects invalid contigs or --stream-reads early.
    lr_args = launch_remote.build_parser().parse_args(
        [
            "--manifest", "patient.yaml",
            "--project", "proj",
            "--subnet", "sub",
            "--storage", "gs://b/out",
            "--subset-contigs", "chr20",
        ]
    )
    cmd = launch_remote.build_cloud_workflow_command(lr_args)
    assert "--subset-contigs chr20" in cmd

    # Contig-subset runs automatically disable sequential read streaming in favor of BAI slicing.
    assert benchmark.should_stream_reads(local=False, subset_contigs=("chr20",), sources={"normal": {"crc32c": "a"}, "tumor": {"crc32c": "b"}, "rna": {"crc32c": "c"}}) is False
    fix_args = SimpleNamespace(**{**vars(args), "mode": "fixture"})
    with pytest.raises(ValueError, match="not supported in local --mode fixture"):
        benchmark.validate_cloud_options(fix_args, roles=roles)

    # A completed streaming fixture receipt is valid for --subset-contigs (which uses BAI slicing),
    # while whole-genome non-streaming runs still require a matching non-streaming receipt.
    streaming_receipt = {
        "state": "completed",
        "metrics": {
            "normal": {"stream_reads": True},
            "tumor": {"stream_reads": True},
            "rna": {"stream_reads": True},
            "verify": {"count": 24},
        },
    }
    benchmark.validate_fixture_receipt(streaming_receipt, stream_reads=False, subset_contigs=("chr20",))
    with pytest.raises(ValueError, match="requested streaming mode"):
        benchmark.validate_fixture_receipt(streaming_receipt, stream_reads=False, subset_contigs=())


@pytest.mark.skipif(shutil.which("samtools") is None, reason="requires samtools")
def test_slice_remote_input_bam_extracts_exact_chr20_reads_with_mm_ml_tags(tmp_path: Path):
    """Native samtools + BAI test: slicing chr20 returns only chr20 reads and preserves 5mC tags."""
    sam_lines = [
        "@HD\tVN:1.6\tSO:coordinate",
        "@SQ\tSN:chr19\tLN:500000",
        "@SQ\tSN:chr20\tLN:500000",
        "@SQ\tSN:chr21\tLN:500000",
    ]
    seq = "ACGT" * 50  # 200 bp
    qual = "I" * 200
    for chrom in ("chr19", "chr20", "chr21"):
        for idx in range(25):
            pos = 1000 + idx * 5000
            sam_lines.append(
                f"{chrom}_r{idx}\t0\t{chrom}\t{pos}\t60\t200M\t*\t0\t0\t{seq}\t{qual}\tMM:Z:C+m?,0;\tML:B:C,210"
            )
    src_sam = tmp_path / "src.sam"
    src_bam = tmp_path / "src.bam"
    src_sam.write_text("\n".join(sam_lines) + "\n", encoding="utf-8")
    subprocess.run(["samtools", "view", "-bS", str(src_sam), "-o", str(src_bam)], check=True)
    subprocess.run(["samtools", "index", str(src_bam)], check=True)

    dst_bam = tmp_path / "chr20_input.bam"
    stats = worker.slice_remote_input_bam(
        {"local": str(src_bam), "size": src_bam.stat().st_size},
        {"local": str(tmp_path / "src.bam.bai")},
        [("chr20", 0, 500000)],
        dst_bam,
        cpus=2,
    )
    assert stats["subset_contigs"] == ["chr20"]
    assert stats["sliced_bytes"] > 0

    out_lines = subprocess.check_output(["samtools", "view", str(dst_bam)], text=True).splitlines()
    assert len(out_lines) == 25
    assert all(line.split("\t")[2] == "chr20" for line in out_lines)
    assert all("MM:Z:C+m?,0;" in line and "ML:B:C,210" in line for line in out_lines)


def test_evaluate_ranking_audit_subset_contigs_enforces_loh_swap_and_design():
    base_subset_audit = {
        "vaxrank/ranked.csv": {"rows": 2},
        "vaxrank/isovar.csv": {"rows": 2},
        "vaxrank/epitopes.tsv": {"rows": 40},
        "vaxrank/tumor_board_report.yaml": {
            "candidate_count": 2,
            "explicit_mask_fields_present": True,
            "active_alleles": ["HLA-A*01:01", "HLA-B*40:02", "HLA-C*03:04"],
            "masked_alleles": ["HLA-B*08:01", "HLA-C*07:06"],
            "unmasked_excluded_allele_leaks": [],
            "masked_positive_score_leaks": [],
            "missing_mask_reason_count": 0,
        },
        "vaccine_design": {
            "verified": True,
            "files": {"vaxrank/vaccine-peptides.csv": 256},
            "missing_or_empty": [],
        },
        # Single-chr RNA cannot classify cancer type and may emit a cancer-type alert, while donor swap passes.
        "final": "ALERT",
        "sleuth_checks": {
            "rna_expression": {"status": "failed", "inferred_cancer_type": "BRCA"},
            "sample_swap": {"status": "passed"},
            "somatic_drivers": {"status": "skipped"},
        },
        "sleuth_findings": [
            {"severity": "ALERT", "category": "rna_expression", "message": "subset transcriptome"}
        ],
    }
    loh_excl = ("HLA-B*08:01", "HLA-C*07:06")

    ok = worker.evaluate_ranking_audit(
        base_subset_audit, expected_cancer_type="SKCM", loh_excluded_alleles=loh_excl, subset_contigs=("chr20",)
    )
    assert ok["passed"] is True
    assert ok["scope"] == "subset_contigs"
    assert ok["subset_contigs"] == ["chr20"]

    # Sample swap failure MUST fail subset mode!
    bad_swap = {
        **base_subset_audit,
        "sleuth_checks": {**base_subset_audit["sleuth_checks"], "sample_swap": {"status": "failed"}},
    }
    res_swap = worker.evaluate_ranking_audit(
        bad_swap, expected_cancer_type="SKCM", loh_excluded_alleles=loh_excl, subset_contigs=("chr20",)
    )
    assert res_swap["passed"] is False
    assert "sleuth_qc" in res_swap["failed_gates"]

    # LOH leak MUST fail subset mode!
    bad_loh = {
        **base_subset_audit,
        "vaxrank/tumor_board_report.yaml": {
            **base_subset_audit["vaxrank/tumor_board_report.yaml"],
            "active_alleles": ["HLA-A*01:01", "HLA-B*08:01"],
        },
    }
    res_loh = worker.evaluate_ranking_audit(
        bad_loh, expected_cancer_type="SKCM", loh_excluded_alleles=loh_excl, subset_contigs=("chr20",)
    )
    assert res_loh["passed"] is False
    assert "loh_excluded_alleles_absent:vaxrank/ranked.csv" in res_loh["failed_gates"]

    # Empty ranked table MUST fail subset mode!
    empty_tbl = {**base_subset_audit, "vaxrank/ranked.csv": {"rows": 0}}
    res_empty = worker.evaluate_ranking_audit(
        empty_tbl, expected_cancer_type="SKCM", loh_excluded_alleles=loh_excl, subset_contigs=("chr20",)
    )
    assert res_empty["passed"] is False
    assert "subset_nonempty:vaxrank/ranked.csv" in res_empty["failed_gates"]

    # Whole-genome mode (subset_contigs=None) MUST still strictly fail this same subset audit!
    res_wg = worker.evaluate_ranking_audit(
        base_subset_audit, expected_cancer_type="SKCM", loh_excluded_alleles=loh_excl, subset_contigs=None
    )
    assert res_wg["passed"] is False
    assert res_wg["scope"] == "whole_genome"
    assert "sleuth_qc" in res_wg["failed_gates"]
