"""Tests for parameterized two-predicate Read & Locus Router ((G ≈ Ref) × (T ≈ G)) & subset safety contracts (#105)."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from magnetar import (
    CONSUMER_SUBSET_CONTRACTS,
    GLOBAL_STATS_SCHEMA,
    READ_ROUTER_SCHEMA,
    EmittedPartitionArtifact,
    GlobalAlignmentStats,
    LocusSignals,
    ReadPartitionPolicy,
    ReadPartitionReceipt,
    SubsetContractViolation,
    classify_locus_quadrant,
    compute_global_alignment_stats,
    get_consumer_subset_contract,
    load_global_stats,
    load_partition_receipt,
    merge_genomic_intervals,
    partition_genome_quadrants,
    save_global_stats,
    save_partition_receipt,
    validate_consumer_subset_input,
)
from magnetar.cli import main as cli_main


def test_two_predicate_quadrant_classification_is_deterministic_and_complete(tmp_path: Path):
    cand_vcf = tmp_path / "candidates.vcf"
    cand_vcf.write_text(
        "##fileformat=VCFv4.2\n"
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n"
        "chr7\t140753336\t.\tA\tT\t60\tPASS\t.\n",
        encoding="utf-8",
    )
    policy = ReadPartitionPolicy(
        mode="two_tier_loci",
        min_sa_reads=2,
        sv_pad_bp=10_000,
        snv_pad_bp=500,
        candidate_sites_vcf=str(cand_vcf),
    )

    windows = [
        # Q1: clean diploid GRCh38 locus (G ≈ Ref, T ≈ G)
        LocusSignals("chr1", 1_000_000, 1_100_000, normal_depth_ratio=1.0, tumor_normal_depth_ratio=1.0, tumor_minor_baf=0.48),
        # Q2: somatic translocation / CN jump on clean diploid normal (G ≈ Ref, T ≠ G)
        LocusSignals("chr2", 2_000_000, 2_100_000, normal_sa_reads=0, tumor_sa_reads=6, tumor_normal_depth_ratio=1.55),
        # Q2 via candidate somatic SNV site (BRAF V600E high-MAPQ paralog guard)
        LocusSignals("chr7", 140_750_000, 140_760_000, normal_depth_ratio=1.0, tumor_normal_depth_ratio=1.0),
        # Q3: germline-divergent MHC locus with intact tumor (G ≠ Ref via static prior, T ≈ G)
        LocusSignals("chr6", 29_940_000, 29_950_000, normal_depth_ratio=1.0, tumor_normal_depth_ratio=1.0, tumor_minor_baf=0.47),
        # Q4: somatic HLA-LOH atop germline-divergent MHC (G ≠ Ref AND T ≠ G)
        LocusSignals("chr6", 31_350_000, 31_360_000, normal_sa_reads=3, tumor_sa_reads=3, tumor_minor_baf=0.08),
    ]

    part = partition_genome_quadrants(windows, policy)
    by_coord = {(c.chrom, c.start): c for c in part.classified_loci}

    assert by_coord[("chr1", 1_000_000)].quadrant == "Q1"
    assert not by_coord[("chr1", 1_000_000)].is_hard_locus
    assert by_coord[("chr2", 2_000_000)].quadrant == "Q2"
    assert by_coord[("chr7", 140_750_000)].quadrant == "Q2"
    assert "candidate_somatic_site" in by_coord[("chr7", 140_750_000)].reasons
    assert by_coord[("chr6", 29_940_000)].quadrant == "Q3"
    assert "static_hyperpolymorphic_prior" in by_coord[("chr6", 29_940_000)].reasons
    assert by_coord[("chr6", 31_350_000)].quadrant == "Q4"

    # Hard loci union (Q2 ∪ Q3 ∪ Q4) is padded by sv_pad_bp=10,000 while Q1 is excluded
    hard_chroms = {c for c, _, _ in part.hard_locus_padded_intervals}
    assert "chr1" not in hard_chroms
    assert {"chr2", "chr6", "chr7"} <= hard_chroms

    # Check BED emission
    beds = part.write_quadrant_beds(tmp_path / "beds")
    assert beds["Q1"].is_file() and "chr1\t1000000\t1100000" in beds["Q1"].read_text(encoding="utf-8")
    assert beds["hard_loci"].is_file() and "chr2\t1990000\t2110000" in beds["hard_loci"].read_text(encoding="utf-8")
    assert sum(part.coverage_fraction_by_quadrant.values()) == pytest.approx(1.0, abs=1e-4)

    # Single-window direct call
    q4_direct = classify_locus_quadrant(LocusSignals("chr3", 100, 200, normal_low_mapq_fraction=0.40, tumor_minor_baf=0.10), policy)
    assert q4_direct.quadrant == "Q4"


def test_every_forbidden_downstream_subset_contract_raises_clearly():
    fake_stats = GlobalAlignmentStats(
        schema=GLOBAL_STATS_SCHEMA,
        sample_id="COLO829",
        source_alignment="tumor.bam",
        total_reads=1000,
        mapped_reads=990,
        unmapped_count=10,
        median_depth=35.0,
        per_contig_depth={"chr1": 35.0},
        contig_lengths={"chr1": 10000},
    )

    # 1. Must receive 100% of reads (subsetting blocked)
    for full_only in ("hifiasm", "oarfish", "spearfish", "piscem", "profile_copy_number_and_loh"):
        validate_consumer_subset_input(full_only, input_kind="full_all_reads")
        with pytest.raises(SubsetContractViolation):
            validate_consumer_subset_input(full_only, input_kind="chr_sharded_all_reads")
        with pytest.raises(SubsetContractViolation):
            validate_consumer_subset_input(full_only, input_kind="rna_antigen_subset")
        with pytest.raises(SubsetContractViolation):
            validate_consumer_subset_input(full_only, input_kind="single_shard_partial")

    # 2. SA-only BAMs are unconditionally blocked everywhere (especially Severus!)
    for consumer in CONSUMER_SUBSET_CONTRACTS:
        with pytest.raises(SubsetContractViolation, match="SA-only"):
            validate_consumer_subset_input(consumer, input_kind="sa_only_reads")

    # 3. Cross-shard Severus BND requires full spanning pileup + post-HiPhase + >=5kb pad + global_stats.json
    with pytest.raises(SubsetContractViolation, match="spanning"):
        validate_consumer_subset_input(
            "severus_transloc_bnd",
            input_kind="hard_locus_full_pileup",
            includes_spanning_reads=False,
            post_hiphase=True,
            global_stats=fake_stats,
            pad_bp=10_000,
        )
    with pytest.raises(SubsetContractViolation, match="HiPhase"):
        validate_consumer_subset_input(
            "severus_transloc_bnd",
            input_kind="hard_locus_full_pileup",
            includes_spanning_reads=True,
            post_hiphase=False,
            global_stats=fake_stats,
            pad_bp=10_000,
        )
    with pytest.raises(SubsetContractViolation, match="global_stats"):
        validate_consumer_subset_input(
            "severus_transloc_bnd",
            input_kind="hard_locus_full_pileup",
            includes_spanning_reads=True,
            post_hiphase=True,
            global_stats=None,
            pad_bp=10_000,
        )
    with pytest.raises(SubsetContractViolation, match="padding"):
        validate_consumer_subset_input(
            "severus_transloc_bnd",
            input_kind="hard_locus_full_pileup",
            includes_spanning_reads=True,
            post_hiphase=True,
            global_stats=fake_stats,
            pad_bp=500,
        )
    # Valid full-pileup cross-shard BND sidecar passes cleanly
    c = validate_consumer_subset_input(
        "severus_transloc_bnd",
        input_kind="hard_locus_full_pileup",
        includes_spanning_reads=True,
        post_hiphase=True,
        global_stats=fake_stats,
        pad_bp=10_000,
    )
    assert c.consumer == "severus_transloc_bnd"

    # 4. Isovar RNA antigen subset requires global_stats AND whole-transcriptome expression.tsv
    with pytest.raises(SubsetContractViolation, match="expression.tsv"):
        validate_consumer_subset_input(
            "isovar_rna_subset",
            input_kind="rna_antigen_subset",
            global_stats=fake_stats,
            global_tpm_path=None,
        )
    validate_consumer_subset_input(
        "isovar_rna_subset",
        input_kind="rna_antigen_subset",
        global_stats=fake_stats,
        global_tpm_path="expression.tsv",
    )

    # 5. DeepVariant/DeepSomatic padded BED requires >= 500 bp
    with pytest.raises(SubsetContractViolation, match="500"):
        validate_consumer_subset_input("deepsomatic", input_kind="padded_bed_full_pileup", pad_bp=100)
    validate_consumer_subset_input("deepsomatic", input_kind="padded_bed_full_pileup", pad_bp=500)
    assert get_consumer_subset_contract("hiphase").allowed_input_kinds == ("full_all_reads", "chr_sharded_all_reads")


def test_global_stats_from_real_bam_receipt_roundtrip_and_cli(tmp_path: Path):
    if shutil.which("samtools") is None:
        pytest.skip("samtools unavailable")
    sam = tmp_path / "sample.sam"
    sam.write_text(
        "@HD\tVN:1.6\tSO:coordinate\n"
        "@SQ\tSN:chr1\tLN:10000\n"
        "@SQ\tSN:chr2\tLN:10000\n"
        "r1\t0\tchr1\t100\t60\t100M\t*\t0\t0\t" + ("A" * 100) + "\t" + ("I" * 100) + "\n"
        "r2\t0\tchr2\t200\t60\t100M\t*\t0\t0\t" + ("C" * 100) + "\t" + ("I" * 100) + "\n"
        "r3\t4\t*\t0\t0\t*\t*\t0\t0\t" + ("G" * 100) + "\t" + ("I" * 100) + "\n",
        encoding="utf-8",
    )
    bam = tmp_path / "sample.bam"
    subprocess.run(["samtools", "sort", "-o", str(bam), str(sam)], check=True)
    subprocess.run(["samtools", "index", str(bam)], check=True)

    stats = compute_global_alignment_stats(bam, sample_id="COLO829", mean_read_length_bp=100.0, include_sha256=True)
    assert stats.total_reads == 3
    assert stats.mapped_reads == 2
    assert stats.unmapped_count == 1
    assert stats.source_sha256 and stats.source_sha256.startswith("sha256:")

    stats_path = save_global_stats(stats, tmp_path / "global_stats.json")
    loaded_stats = load_global_stats(stats_path)
    assert loaded_stats == stats

    receipt = ReadPartitionReceipt(
        schema=READ_ROUTER_SCHEMA,
        patient_id="COLO829",
        genome_build="GRCh38",
        policy=ReadPartitionPolicy(mode="two_tier_loci"),
        global_stats_path=str(stats_path),
        quadrant_coverage_fractions={"Q1": 0.92, "Q2": 0.02, "Q3": 0.05, "Q4": 0.01},
        artifacts=(
            EmittedPartitionArtifact(
                name="transloc_sidecar",
                path=str(bam),
                input_kind="hard_locus_full_pileup",
                read_count=2,
                size_bytes=bam.stat().st_size,
                sha256=stats.source_sha256 or "",
                includes_spanning_reads=True,
                post_hiphase=True,
                pad_bp=10_000,
                global_stats_path=str(stats_path),
            ),
        ),
    )
    rec_path = save_partition_receipt(receipt, tmp_path / "partition_receipt.json")
    assert load_partition_receipt(rec_path) == receipt
    assert merge_genomic_intervals([("chr1", 10, 50), ("chr1", 40, 80)], pad_bp=5) == (("chr1", 5, 85),)

    # CLI route-check smoke: valid contract returns 0, SA-only Severus returns 2
    assert cli_main(["route-check", "--consumer", "severus_transloc_bnd", "--input-kind", "hard_locus_full_pileup", "--post-hiphase", "--pad-bp", "10000", "--global-stats", str(stats_path), "--json"]) == 0
    assert cli_main(["route-check", "--consumer", "severus_transloc_bnd", "--input-kind", "sa_only_reads"]) == 2
