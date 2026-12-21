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

"""Tests for the unified fast Parakeet-accelerated tumor profiler (CN/purity/LOH + HLA/APM + clonality)."""

from __future__ import annotations

import importlib
import json
import random
from pathlib import Path

import pytest

from magnetar import (
    TUMOR_PROFILER_SCHEMA,
    DepthBin,
    TumorProfilerConfig,
    profile_copy_number_and_loh,
    profile_hla_and_apm,
    run_unified_tumor_profile,
    score_hla_alleles_from_kmers,
    verify_vaxrank_pyclone_vi_tsv,
)


def _synthetic_tumor_bins(
    *,
    true_purity: float = 0.72,
    true_ploidy: float = 2.0,
    chr6p_loh: bool = True,
) -> list[DepthBin]:
    """Generate realistic multi-chromosome depth + het-SNP minor-BAF bins with known CN/LOH."""
    bins: list[DepthBin] = []
    # (chrom, n_bins, major_cn, minor_cn, start_offset)
    layout = [
        ("chr1", 12, 1, 1, 0),  # diploid balanced (CN=2, 1+1)
        ("chr2", 10, 2, 1, 0),  # single-copy gain (CN=3, 2+1)
        ("chr3", 10, 1, 0, 0),  # hemizygous deletion LOH (CN=1, 1+0)
        ("chr6", 8, 2 if chr6p_loh else 1, 0 if chr6p_loh else 1, 26_000_000),  # chr6p MHC CN-LOH (2+0)
        ("chr15", 8, 1, 1, 42_000_000),  # chr15q B2M diploid intact (1+1)
    ]
    denom_mean = 2.0 * (1.0 - true_purity) + true_purity * true_ploidy
    for chrom, n_bins, maj, min_c, offset in layout:
        tot = maj + min_c
        seg_denom = 2.0 * (1.0 - true_purity) + true_purity * tot
        expected_ratio = seg_denom / denom_mean
        expected_baf = ((1.0 - true_purity) + true_purity * min_c) / seg_denom
        for i in range(n_bins):
            s = offset + i * 1_000_000
            bins.append(
                DepthBin(
                    chrom=chrom,
                    start=s,
                    end=s + 1_000_000,
                    tumor_depth=60.0 * expected_ratio,
                    normal_depth=60.0,
                    gc_fraction=0.42 + (i % 3) * 0.02,
                    minor_baf=round(min(0.5, expected_baf), 4),
                    n_het_snps=40,
                )
            )
    return bins


def _write_synthetic_somatic_vcf(path: Path, *, seed: int = 13) -> Path:
    """Write a synthetic somatic VCF with 36 coding SNVs (2 clones) + 1 B2M somatic hit."""
    rng = random.Random(seed)
    lines = [
        "##fileformat=VCFv4.2",
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tTUMOR",
    ]
    # 18 truncal SNVs on chr1 (CN=2, purity=0.72 -> VAF ~ 0.36) + 18 subclonal SNVs (CCF=0.35 -> VAF ~ 0.126)
    for idx in range(18):
        dp = 140
        alt = sum(1 for _ in range(dp) if rng.random() < 0.36)
        lines.append(f"chr1\t{100_000 + idx * 5000}\t.\tA\tG\t50\tPASS\t.\tGT:AD:DP\t0/1:{dp - alt},{alt}:{dp}")
    for idx in range(18):
        dp = 140
        alt = sum(1 for _ in range(dp) if rng.random() < 0.126)
        lines.append(f"chr1\t{500_000 + idx * 5000}\t.\tC\tT\t50\tPASS\t.\tGT:AD:DP\t0/1:{dp - alt},{alt}:{dp}")
    # Somatic frameshift in B2M (chr15:44711550)
    lines.append("chr15\t44711550\t.\tCT\tC\t60\tPASS\t.\tGT:AD:DP\t0/1:60,40:100")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _write_synthetic_tpm(path: Path) -> Path:
    lines = [
        "gene_id\tgene_symbol\ttpm",
        "ENSG00000206503\tHLA-A\t420.5",
        "ENSG00000234745\tHLA-B\t310.0",
        "ENSG00000204525\tHLA-C\t180.0",
        "ENSG00000166710\tB2M\t950.0",
        "ENSG00000168394\tTAP1\t42.0",
        "ENSG00000204267\tTAP2\t31.5",
        "ENSG00000140853\tNLRC5\t12.0",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_kmer_hla_typing_recovers_heterozygous_alleles():
    ref_seqs = {
        "HLA-A*01:01": "ACGTACGTACGTACGTACGTACGTACGTACGTAAAACCCCGGGGTTTTACGTACGTACGT",
        "HLA-A*02:01": "TGCATGCATGCATGCATGCATGCATGCATGCATTTTGGGGCCCCAAAATGCATGCATGCA",
        "HLA-A*03:01": "CCCCGGGGAAAATTTTCCCCGGGGAAAATTTTGGGGCCCCAAAATTTTCCCCGGGGAAAA",
        "HLA-B*08:01": "ATATATATGCGCGCGCATATATATGCGCGCGCTTTTAAAACCCCGGGGATATATATGCGC",
        "HLA-B*40:02": "GCGCGCGCATATATATGCGCGCGCATATATATGGGGCCCCAAAATTTTGCGCGCGCATAT",
    }
    reads = [
        ref_seqs["HLA-A*01:01"][:40],
        ref_seqs["HLA-A*01:01"][10:55],
        ref_seqs["HLA-A*02:01"][:40],
        ref_seqs["HLA-A*02:01"][10:55],
        ref_seqs["HLA-B*08:01"][:45],
        ref_seqs["HLA-B*40:02"][:45],
    ] * 4
    called = score_hla_alleles_from_kmers(reads, ref_seqs, k=15)
    assert set(called) == {"HLA-A*01:01", "HLA-A*02:01", "HLA-B*08:01", "HLA-B*40:02"}


def test_unified_tumor_profiler_cn_purity_loh_hla_and_clonality_end_to_end(tmp_path: Path):
    bins = _synthetic_tumor_bins(true_purity=0.72, true_ploidy=2.0, chr6p_loh=True)
    vcf = _write_synthetic_somatic_vcf(tmp_path / "somatic.vcf")
    tpm = _write_synthetic_tpm(tmp_path / "expression.tsv")

    out_dir = tmp_path / "profile_out"
    profile = run_unified_tumor_profile(
        bins,
        patient_id="COLO829_SYN",
        specimen_id="COLO829_T",
        genome_build="GRCh38",
        typed_alleles=("HLA-A*01:01", "HLA-B*08:01", "HLA-B*40:02", "HLA-C*03:04", "HLA-C*07:06"),
        typing_source="kmer_em",
        hla_dna_allele_counts={
            "HLA-A*01:01": 100,
            "HLA-B*08:01": 16,  # lost in tumor (~14% normal stroma)
            "HLA-B*40:02": 104,  # retained / duplicated
            "HLA-C*03:04": 102,
            "HLA-C*07:06": 15,  # lost in tumor
        },
        hla_rna_allele_counts={
            "HLA-A*01:01": 240,
            "HLA-B*08:01": 4,
            "HLA-B*40:02": 220,
            "HLA-C*03:04": 180,
            "HLA-C*07:06": 2,
        },
        somatic_vcf=vcf,
        gene_expression_tsv=tpm,
        config=TumorProfilerConfig(backend="python"),
        output_dir=out_dir,
    )

    assert profile.to_dict()["schema"] == TUMOR_PROFILER_SCHEMA
    # 1. Purity, ploidy, allele-specific CN & LOH recovery
    assert abs(profile.copy_number.purity - 0.72) <= 0.04
    assert abs(profile.copy_number.ploidy - 2.0) <= 0.15
    assert profile.copy_number.cn_segments_tsv is not None and profile.copy_number.cn_segments_tsv.is_file()
    assert profile.copy_number.loh_bed is not None and profile.copy_number.loh_bed.is_file()
    assert profile.copy_number.purity_evidence_json is not None and profile.copy_number.purity_evidence_json.is_file()

    by_chr = {s.chrom: s for s in profile.copy_number.segments}
    assert (by_chr["chr1"].major_cn, by_chr["chr1"].minor_cn, by_chr["chr1"].is_loh) == (1, 1, False)
    assert (by_chr["chr2"].major_cn, by_chr["chr2"].minor_cn, by_chr["chr2"].is_loh) == (2, 1, False)
    assert (by_chr["chr3"].major_cn, by_chr["chr3"].minor_cn, by_chr["chr3"].is_loh) == (1, 0, True)
    assert (by_chr["chr6"].major_cn, by_chr["chr6"].minor_cn, by_chr["chr6"].is_loh) == (2, 0, True)

    # 2. HLA LOH, somatic APM variants & RNA ASE
    assert profile.hla_apm.chr6p_mhc_loh is True
    assert profile.hla_apm.b2m_loh is False
    assert set(profile.hla_apm.loh_alleles) == {"HLA-B*08:01", "HLA-C*07:06"}
    assert set(profile.hla_apm.retained_alleles) == {"HLA-A*01:01", "HLA-B*40:02", "HLA-C*03:04"}
    assert len(profile.hla_apm.somatic_variants) == 1
    assert profile.hla_apm.somatic_variants[0].gene == "B2M"
    assert profile.hla_apm.apm_gene_tpm["HLA-A"] == pytest.approx(420.5)
    assert profile.hla_apm.mhc_status_json is not None and profile.hla_apm.mhc_status_json.is_file()

    # 3. Parakeet clonality & Vaxrank flags
    assert profile.clonality is not None
    assert profile.clonality.converged is True
    assert profile.clonality.active_clusters >= 2
    assert profile.clonality.vaxrank_export is not None
    v_check = verify_vaxrank_pyclone_vi_tsv(profile.clonality.vaxrank_export.results_tsv)
    assert v_check["mutation_count"] == 36
    assert v_check["ancestry_inferred"] is False

    flags = list(profile.recommended_vaxrank_flags())
    assert "--mhc-alleles" in flags
    assert "--mhc-loh-alleles" in flags
    assert "--mhc-allele-status" in flags
    assert "--cn-segments" in flags
    assert "--purity-evidence" in flags
    assert "--clonality-input" in flags
    assert profile.summary_json is not None and json.loads(profile.summary_json.read_text())["schema"] == TUMOR_PROFILER_SCHEMA


def test_tumor_profiler_parakeet_and_numpy_backend_parity():
    bins = _synthetic_tumor_bins(true_purity=0.72, true_ploidy=2.0, chr6p_loh=True)
    py_cn = profile_copy_number_and_loh(bins, patient_id="PT_PAR", config=TumorProfilerConfig(backend="python"))
    assert abs(py_cn.purity - 0.72) <= 0.04

    try:
        importlib.import_module("numpy")
        has_np = True
    except ImportError:
        has_np = False

    if has_np:
        np_cn = profile_copy_number_and_loh(bins, patient_id="PT_PAR", config=TumorProfilerConfig(backend="numpy"))
        assert abs(np_cn.purity - py_cn.purity) <= 0.01
        assert abs(np_cn.ploidy - py_cn.ploidy) <= 0.05

    try:
        par = importlib.import_module("parakeet")
    except ImportError:
        return
    avail = par.available_backends()
    for sub in ("openmp", "metal", "cuda"):
        if avail.get(sub) != "ok":
            continue
        par_cn = profile_copy_number_and_loh(
            bins, patient_id="PT_PAR", config=TumorProfilerConfig(backend=f"parakeet:{sub}")
        )
        assert abs(par_cn.purity - py_cn.purity) <= 0.02
        assert abs(par_cn.ploidy - py_cn.ploidy) <= 0.05


def test_hla_rna_silencing_detected_when_dna_intact():
    bins = _synthetic_tumor_bins(true_purity=0.72, true_ploidy=2.0, chr6p_loh=False)
    cn = profile_copy_number_and_loh(bins, patient_id="PT_SIL", config=TumorProfilerConfig(backend="python"))
    hla = profile_hla_and_apm(
        patient_id="PT_SIL",
        copy_number=cn,
        typed_alleles=("HLA-A*01:01", "HLA-A*02:01"),
        hla_dna_allele_counts={"HLA-A*01:01": 60, "HLA-A*02:01": 62},
        hla_rna_allele_counts={"HLA-A*01:01": 180, "HLA-A*02:01": 3},
    )
    by_a = {a.allele: a for a in hla.allele_statuses}
    assert by_a["HLA-A*02:01"].loh_lost is False
    assert by_a["HLA-A*02:01"].status in ("low_expression", "silenced_rna")
    assert by_a["HLA-A*01:01"].status == "intact"
