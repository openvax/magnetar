"""Regression tests for allele-specific HLA DNA CN and RNA ASE profiling (#289)."""

from __future__ import annotations

import gzip
import inspect
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from magnetar import (
    IMGTHLA_NUC_FASTA_SHA256,
    IMGTHLA_RELEASE,
    CopyNumberLohResult,
    CopyNumberSegment,
    DepthBin,
    TumorProfilerConfig,
    count_allele_specific_hla_reads,
    count_hla_allele_reads_from_bam,
    discover_imgt_hla_fasta,
    load_imgt_hla_allele_sequences,
    normalize_mhc_allele_two_field,
    profile_hla_and_apm,
    run_unified_tumor_profile,
)
from magnetar.cloud_pipeline import runner as benchmark
from magnetar.cloud_pipeline import worker


def _revcomp(seq: str) -> str:
    return seq.translate(str.maketrans("ACGTacgt", "TGCAtgca"))[::-1]


def _make_distinct_hla_sequences() -> dict[str, str]:
    """Build realistic paralog-sharing + allele-polymorphic class I CDS fixtures (~240 bp each)."""
    shared_backbone = "ATGGCCGTCATGGCGCCCCGAACCCTCCTCCTGCTACTCTCGGGGGCCCTGGCCCTGACCCAGACCTGGGCGGGCTCTCACTCCATGAGGTATTTC"
    return {
        "HLA-A*01:01": shared_backbone + "AACCGGTTAAGGCCAATTGGCCAA" + "TTCGAAGCTAGCTAGCTGATCGTA" + "CCAGTCAGTCAGTCAGTCAGTCAG",
        "HLA-B*08:01": shared_backbone + "GGCTTAGCTTAAGGCTTAGCTTAA" + "ACGTCCATGGACGTCCATGGACGT" + "TGCAATCGATTGCAATCGATTGCA",
        "HLA-B*40:02": shared_backbone + "CGTACGTACGTACGTACGTTAGCA" + "TTAACCGGTTAACCGGTTAACCGG" + "GCTAGCTAGCTAGCTAGCTAGCTA",
        "HLA-C*03:04": shared_backbone + "CATGCATGCATGCATGCATGACTG" + "GCCAATTGGCCAATTGGCCAATTG" + "ATCGATCGATCGATCGATCGATCG",
        "HLA-C*07:01": shared_backbone + "TGCATGCATGCATGCATGCATCGA" + "CCAATTGGCCAATTGGCCAATTGG" + "CGATCGATCGATCGATCGATCGAT",
    }


def test_load_imgt_hla_allele_sequences_selects_canonical_coding_alleles(tmp_path):
    seqs = _make_distinct_hla_sequences()
    fa_lines = [
        # Shorter partial allele should lose to canonical full-length :01:01
        ">HLA:HLA99999 B*08:01:02 60 bp",
        seqs["HLA-B*08:01"][:60],
        ">HLA:HLA00146 B*08:01:01:01 168 bp",
        seqs["HLA-B*08:01"],
        ">HLA:HLA00147 B*08:01:01:02 168 bp",
        "A" * len(seqs["HLA-B*08:01"]),
        ">HLA:HLA00293 B*40:02:01:01 168 bp",
        seqs["HLA-B*40:02"],
        ">HLA:HLA00001 A*01:01:01:01 168 bp",
        seqs["HLA-A*01:01"],
        ">HLA:HLA00999 DQA1*01:01:01:01 168 bp",
        "C" * 168,
    ]
    fa_path = tmp_path / "hla_nuc.fasta"
    fa_path.write_text("\n".join(fa_lines) + "\n", encoding="utf-8")
    gz_path = tmp_path / "hla_nuc.fasta.gz"
    with gzip.open(gz_path, "wt", encoding="utf-8") as fh:
        fh.write("\n".join(fa_lines) + "\n")

    typed = ("HLA-A*01:01", "HLA-B*08:01", "HLA-B*40:02")
    loaded = load_imgt_hla_allele_sequences(fa_path, typed)
    assert loaded == {a: seqs[a] for a in typed}
    assert load_imgt_hla_allele_sequences(gz_path, typed) == loaded
    assert normalize_mhc_allele_two_field("B*08:01:01:01") == "HLA-B*08:01"
    assert normalize_mhc_allele_two_field("HLA-C*07:01") == "HLA-C*07:01"


def test_count_allele_specific_hla_reads_distinguishes_het_pairs_both_strands_and_paralog_exclusion():
    seqs = _make_distinct_hla_sequences()
    typed = tuple(seqs)
    shared_only_read = seqs["HLA-A*01:01"][:80]  # 100% shared across all 5 alleles -> must be ignored
    chimeric_read = seqs["HLA-B*08:01"][96:130] + seqs["HLA-B*40:02"][96:130]  # ambiguous -> must be rejected

    reads = [
        *[seqs["HLA-A*01:01"] for _ in range(12)],
        *[_revcomp(seqs["HLA-A*01:01"]) for _ in range(8)],
        *[seqs["HLA-B*08:01"] for _ in range(15)],
        *[_revcomp(seqs["HLA-B*40:02"]) for _ in range(15)],
        *[seqs["HLA-C*03:04"] for _ in range(10)],
        *[_revcomp(seqs["HLA-C*07:01"]) for _ in range(5)],
        *[shared_only_read for _ in range(25)],
        *[chimeric_read for _ in range(10)],
    ]
    counts = count_allele_specific_hla_reads(reads, typed, seqs, k=21, min_unique_hits=2)
    assert counts == {
        "HLA-A*01:01": 20,
        "HLA-B*08:01": 15,
        "HLA-B*40:02": 15,
        "HLA-C*03:04": 10,
        "HLA-C*07:01": 5,
    }


def _make_cn_result(*, purity: float, chr6_tot_cn: float, chr6_minor_cn: int, chr6_loh: bool) -> CopyNumberLohResult:
    seg = CopyNumberSegment(
        chrom="chr6",
        start=25_000_000,
        end=40_000_000,
        log2_ratio=0.0,
        minor_baf=0.05 if chr6_loh else 0.46,
        n_bins=15,
        n_het_snps=120,
        total_cn_continuous=chr6_tot_cn,
        total_cn=round(chr6_tot_cn),
        major_cn=max(0, round(chr6_tot_cn) - chr6_minor_cn),
        minor_cn=chr6_minor_cn,
        is_loh=chr6_loh,
        is_homozygous_deletion=False,
        is_amplification=False,
    )
    return CopyNumberLohResult(
        patient_id="COLO829",
        specimen_id="COLO829",
        genome_build="GRCh38",
        purity=purity,
        purity_lower=max(0.05, purity - 0.05),
        purity_upper=min(1.0, purity + 0.05),
        ploidy=chr6_tot_cn,
        ploidy_lower=chr6_tot_cn - 0.2,
        ploidy_upper=chr6_tot_cn + 0.2,
        fit_score=0.95,
        backend_used="numpy",
        segments=(seg,),
        loh_fraction=0.25 if chr6_loh else 0.05,
        wgd_detected=chr6_tot_cn >= 3.0,
        wall_seconds=0.01,
    )


def test_profile_hla_and_apm_calls_intact_dna_loh_rna_silenced_and_normal_calibrated(tmp_path):
    typed = ("HLA-A*01:01", "HLA-B*08:01", "HLA-B*40:02", "HLA-C*03:04", "HLA-C*07:01")
    expr_tsv = tmp_path / "expression.tsv"
    expr_tsv.write_text(
        "gene_symbol\ttpm\nHLA-A\t420.0\nHLA-B\t380.0\nHLA-C\t290.0\nB2M\t1650.0\n",
        encoding="utf-8",
    )

    # 1. Balanced tetraploid COLO829 ATCC/PacBio control: all 5 alleles retained in DNA & RNA (0 unassessed!)
    cn_intact = _make_cn_result(purity=0.95, chr6_tot_cn=3.82, chr6_minor_cn=2, chr6_loh=False)
    prof_intact = profile_hla_and_apm(
        patient_id="COLO829",
        copy_number=cn_intact,
        typed_alleles=typed,
        hla_dna_allele_counts={
            "HLA-A*01:01": 120,
            "HLA-B*08:01": 62,
            "HLA-B*40:02": 58,
            "HLA-C*03:04": 54,
            "HLA-C*07:01": 56,
        },
        hla_rna_allele_counts={
            "HLA-A*01:01": 400,
            "HLA-B*08:01": 195,
            "HLA-B*40:02": 205,
            "HLA-C*03:04": 150,
            "HLA-C*07:01": 140,
        },
        gene_expression_tsv=expr_tsv,
        output_dir=tmp_path / "intact",
    )
    assert prof_intact.unassessed_alleles == ()
    assert prof_intact.loh_alleles == ()
    assert set(prof_intact.retained_alleles) == set(typed)
    mhc_json = json.loads((tmp_path / "intact" / "COLO829.mhc_allele_status.json").read_text(encoding="utf-8"))
    assert all(row["status"] == "retained" for row in mhc_json["alleles"])

    # 2. Single-haplotype DNA LOH (HLA-B*08:01 + HLA-C*07:01 lost on chr6p LOH segment)
    cn_loh = _make_cn_result(purity=0.90, chr6_tot_cn=2.0, chr6_minor_cn=0, chr6_loh=True)
    prof_loh = profile_hla_and_apm(
        patient_id="COLO829_HLA_LOH",
        copy_number=cn_loh,
        typed_alleles=typed,
        hla_dna_allele_counts={
            "HLA-A*01:01": 110,
            "HLA-B*08:01": 4,
            "HLA-B*40:02": 106,
            "HLA-C*03:04": 104,
            "HLA-C*07:01": 5,
        },
        hla_rna_allele_counts={
            "HLA-A*01:01": 350,
            "HLA-B*08:01": 0,
            "HLA-B*40:02": 320,
            "HLA-C*03:04": 260,
            "HLA-C*07:01": 0,
        },
        gene_expression_tsv=expr_tsv,
    )
    assert set(prof_loh.loh_alleles) == {"HLA-B*08:01", "HLA-C*07:01"}
    assert set(prof_loh.retained_alleles) == {"HLA-A*01:01", "HLA-B*40:02", "HLA-C*03:04"}
    assert prof_loh.unassessed_alleles == ()

    # 3. RNA silencing with intact DNA (HLA-C*07:01 transcriptionally silenced despite 1:1 DNA)
    prof_rna_sil = profile_hla_and_apm(
        patient_id="COLO829_SIL",
        copy_number=cn_intact,
        typed_alleles=typed,
        hla_dna_allele_counts={
            "HLA-A*01:01": 100,
            "HLA-B*08:01": 50,
            "HLA-B*40:02": 50,
            "HLA-C*03:04": 50,
            "HLA-C*07:01": 50,
        },
        hla_rna_allele_counts={
            "HLA-A*01:01": 300,
            "HLA-B*08:01": 150,
            "HLA-B*40:02": 150,
            "HLA-C*03:04": 240,
            "HLA-C*07:01": 0,
        },
        gene_expression_tsv=expr_tsv,
    )
    by_allele = {o.allele: o for o in prof_rna_sil.allele_statuses}
    assert by_allele["HLA-C*07:01"].status == "silenced_rna"
    assert by_allele["HLA-C*07:01"].allele_estimated_tpm == 0.0
    assert by_allele["HLA-C*03:04"].status == "intact"

    # 4. Matched-normal reference mapping bias calibration (2:1 normal bias 40:20 -> balanced tumor 80:40 = 0.50/0.50)
    prof_cal = profile_hla_and_apm(
        patient_id="COLO829_CAL",
        copy_number=cn_intact,
        typed_alleles=("HLA-B*08:01", "HLA-B*40:02"),
        hla_dna_allele_counts={"HLA-B*08:01": 80, "HLA-B*40:02": 40},
        normal_dna_allele_counts={"HLA-B*08:01": 40, "HLA-B*40:02": 20},
    )
    cal_map = {o.allele: o for o in prof_cal.allele_statuses}
    assert cal_map["HLA-B*08:01"].dna_allele_fraction == pytest.approx(0.5, abs=0.001)
    assert cal_map["HLA-B*40:02"].dna_allele_fraction == pytest.approx(0.5, abs=0.001)
    assert cal_map["HLA-B*08:01"].status == "intact"
    assert cal_map["HLA-B*40:02"].status == "intact"


@pytest.mark.skipif(shutil.which("samtools") is None, reason="samtools not installed")
def test_count_hla_allele_reads_from_bam_real_samtools_and_worker_shard_roundtrip(tmp_path, monkeypatch):
    seqs = _make_distinct_hla_sequences()
    typed = ("HLA-A*01:01", "HLA-B*08:01", "HLA-B*40:02", "HLA-C*03:04", "HLA-C*07:01")

    hla_fa = tmp_path / "hla_nuc.fasta"
    fa_rows = []
    for idx, (allele, seq) in enumerate(seqs.items(), start=1):
        short_a = allele.removeprefix("HLA-") + ":01:01"
        fa_rows.append(f">HLA:HLA{idx:05d} {short_a} {len(seq)} bp")
        fa_rows.append(seq)
    hla_fa.write_text("\n".join(fa_rows) + "\n", encoding="utf-8")

    def _write_indexed_bam(name: str, per_allele_counts: dict[str, int]) -> Path:
        sam = tmp_path / f"{name}.sam"
        bam = tmp_path / f"{name}.bam"
        lines = ["@HD\tVN:1.6\tSO:coordinate", "@SQ\tSN:chr6\tLN:170805979"]
        pos_by_allele = {
            "HLA-A*01:01": 29942532,
            "HLA-B*08:01": 31353875,
            "HLA-B*40:02": 31354000,
            "HLA-C*03:04": 31268750,
            "HLA-C*07:01": 31269000,
        }
        rid = 0
        for allele, cnt in sorted(per_allele_counts.items(), key=lambda kv: pos_by_allele[kv[0]]):
            seq = seqs[allele]
            pos = pos_by_allele[allele]
            for i in range(cnt):
                rid += 1
                flag = 16 if i % 2 else 0
                rseq = _revcomp(seq) if flag == 16 else seq
                lines.append(f"r{rid}\t{flag}\tchr6\t{pos + i}\t60\t{len(rseq)}M\t*\t0\t0\t{rseq}\t{'I' * len(rseq)}")
        sam.write_text("\n".join(lines) + "\n", encoding="utf-8")
        subprocess.run(["samtools", "view", "-bS", "-o", str(bam), str(sam)], check=True)
        subprocess.run(["samtools", "index", str(bam)], check=True)
        return bam

    tum_bam = _write_indexed_bam(
        "tumor",
        {"HLA-A*01:01": 12, "HLA-B*08:01": 10, "HLA-B*40:02": 10, "HLA-C*03:04": 8, "HLA-C*07:01": 8},
    )
    norm_bam = _write_indexed_bam(
        "normal",
        {"HLA-A*01:01": 12, "HLA-B*08:01": 10, "HLA-B*40:02": 10, "HLA-C*03:04": 8, "HLA-C*07:01": 8},
    )
    rna_bam = _write_indexed_bam(
        "rna",
        {"HLA-A*01:01": 20, "HLA-B*08:01": 14, "HLA-B*40:02": 16, "HLA-C*03:04": 12, "HLA-C*07:01": 12},
    )

    tum_counts = count_hla_allele_reads_from_bam(tum_bam, typed, hla_fa, genome_build="GRCh38", threads=2)
    assert tum_counts == {"HLA-A*01:01": 12, "HLA-B*08:01": 10, "HLA-B*40:02": 10, "HLA-C*03:04": 8, "HLA-C*07:01": 8}

    # Verify discover_imgt_hla_fasta + run_unified_tumor_profile auto-measurement end-to-end
    monkeypatch.setenv("MAGNETAR_HLA_NUC_FASTA", str(hla_fa))
    assert discover_imgt_hla_fasta() == hla_fa
    bins = [
        DepthBin(
            chrom="chr6",
            start=25_000_000 + i * 1_000_000,
            end=26_000_000 + i * 1_000_000,
            tumor_depth=40.0,
            normal_depth=40.0,
            gc_fraction=0.45,
            minor_baf=0.47,
            n_het_snps=40,
        )
        for i in range(15)
    ]
    unified = run_unified_tumor_profile(
        bins,
        patient_id="TEST",
        typed_alleles=typed,
        tumor_dna_bam=tum_bam,
        normal_dna_bam=norm_bam,
        rna_bam=rna_bam,
        config=TumorProfilerConfig(run_clonality=False),
        output_dir=tmp_path / "unified",
    )
    assert unified.hla_apm.unassessed_alleles == ()
    assert set(unified.hla_apm.retained_alleles) == set(typed)

    # Verify worker shard JSON roundtrip + RNA measurement helper
    shard_json = tmp_path / "cn_bins_shard_00.json"
    shard_json.write_text(
        json.dumps({"shard_id": "shard_00", "bins": [], "hla_dna_allele_counts": {"tumor": tum_counts, "normal": tum_counts}}),
        encoding="utf-8",
    )
    loaded_t, loaded_n = worker.load_shard_hla_dna_allele_counts([shard_json])
    assert loaded_t == tum_counts and loaded_n == tum_counts
    rna_measured = worker.measure_hla_rna_allele_counts(typed, rna_bam=rna_bam, threads=2)
    assert rna_measured == {"HLA-A*01:01": 20, "HLA-B*08:01": 14, "HLA-B*40:02": 16, "HLA-C*03:04": 12, "HLA-C*07:01": 12}


def test_prebake_and_refresh_pin_verified_imgthla_3650_fasta():
    prebake_text = (Path(benchmark.__file__).resolve().parent / "prebake.sh").read_text(encoding="utf-8")
    assert IMGTHLA_RELEASE in prebake_text
    assert IMGTHLA_NUC_FASTA_SHA256 in prebake_text
    assert "hla_nuc.fasta" in prebake_text

    refresh_src = inspect.getsource(benchmark.refresh_native_worker_image_stack)
    assert "IMGTHLA_RELEASE" in refresh_src
    assert "IMGTHLA_NUC_FASTA_URL" in refresh_src
    assert "IMGTHLA_NUC_FASTA_SHA256" in refresh_src
    assert "hla_nuc.fasta" in refresh_src
    assert benchmark.IMGTHLA_RELEASE == IMGTHLA_RELEASE
    assert benchmark.IMGTHLA_NUC_FASTA_SHA256 == IMGTHLA_NUC_FASTA_SHA256
