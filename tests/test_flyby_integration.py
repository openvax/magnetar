"""Tests for optional pirl-unc/flyby unified tumor-state integration."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from magnetar.cloud_pipeline import pins, worker
from magnetar.flyby_profile import (
    FlybyProfileOutput,
    build_flyby_audit_payloads,
    convert_flyby_cn_result,
    count_hla_reads_with_flyby,
    flyby_available,
    run_flyby_dna_profile,
    run_flyby_integrated_profile,
)
from magnetar.genomics_interpretation import compute_hrd_scar_scores
from magnetar.tumor_profiler import DepthBin


def test_flyby_worker_pins_and_audit_payload_translation(tmp_path: Path):
    """Flyby pin is synced and build_flyby_audit_payloads satisfies Magnetar audit + HRD + Vaxrank contracts."""
    assert "flyby" in pins.WORKER_BASE_PINS
    assert any(spec.startswith("flyby==") for spec in pins.worker_pip_specs())

    out_dir = tmp_path / "flyby_out"
    out_dir.mkdir()
    (out_dir / "cn_segments.tsv").write_text(
        "chromosome\tstart\tend\tmajor_cn\tminor_cn\ttotal_cn\tlog2_ratio\tminor_baf\n"
        "chr10\t1\t133000000\t2\t0\t2\t-0.4\t0.02\n",
        encoding="utf-8",
    )
    (out_dir / "purity_evidence.json").write_text(
        json.dumps({"schema": "openvax2.purity_evidence.v1", "estimates": [{"point_estimate": 0.95}]}),
        encoding="utf-8",
    )
    (out_dir / "clonality.tsv").write_text(
        "mutation_id\tsample_id\tcluster_id\tcellular_prevalence\tcluster_assignment_prob\n"
        "chr7:140753336:A:T\tPT01\t0\t1.0\t0.999\n",
        encoding="utf-8",
    )
    (out_dir / "mhc_allele_status.json").write_text(
        json.dumps(
            {
                "schema": "vaxrank.mhc_allele_status.v1",
                "alleles": [
                    {"allele": "HLA-A*01:01", "status": "retained"},
                    {"allele": "HLA-B*08:01", "status": "retained"},
                ],
            }
        ),
        encoding="utf-8",
    )
    (out_dir / "sv_annotations.tsv").write_text("sv_id\tsvt\n", encoding="utf-8")
    (out_dir / "immune_genes.tsv").write_text("gene\tsummary\n", encoding="utf-8")
    (out_dir / "summary.md").write_text("# Flyby\n", encoding="utf-8")
    (out_dir / "tumor_state.yaml").write_text("patient_id: PT01\n", encoding="utf-8")

    fake_seg_6 = SimpleNamespace(
        chrom="chr6", start=0, end=50_000_000, cn_major=2, cn_minor=2, cn_total=4,
        log2_ratio=0.45, minor_baf=0.48, n_bins=50, loh=False, subclonal_cn=None,
    )
    fake_seg_10a = SimpleNamespace(
        chrom="chr10", start=0, end=40_000_000, cn_major=2, cn_minor=2, cn_total=4,
        log2_ratio=0.35, minor_baf=0.47, n_bins=40, loh=False, subclonal_cn=None,
    )
    fake_seg_10b = SimpleNamespace(
        chrom="chr10", start=40_000_000, end=133_000_000, cn_major=2, cn_minor=0, cn_total=2,
        log2_ratio=-0.35, minor_baf=0.02, n_bins=93, loh=True, subclonal_cn=None,
    )
    fake_cn = SimpleNamespace(
        purity=0.95,
        ploidy=3.08,
        wgd=True,
        inferred_sex="XY",
        segments=(fake_seg_6, fake_seg_10a, fake_seg_10b),
        excluded_zero_depth_bins=12,
        backend_used="parakeet:openmp",
        wall_seconds=0.9,
        purity_range=(0.90, 1.0),
    )
    fake_purity = SimpleNamespace(estimate=0.95, lower=0.90, upper=1.0, method="joint_cn")
    fake_clonality = SimpleNamespace(
        variants=(SimpleNamespace(mutation_id="chr7:140753336:A:T"),),
        active_clusters=3,
        elbo=-4200.5,
        converged=True,
        backend_used="parakeet:openmp",
        wall_seconds=0.64,
        fit_health={"healthy": True, "median_assignment_prob": 0.996, "issues": []},
    )
    fake_hla = SimpleNamespace(
        chr6p_mhc_loh=False,
        alleles=(
            SimpleNamespace(
                gene="HLA-A", allele="HLA-A*01:01", status="intact",
                dna_reads=400, rna_reads=9000, dna_fraction=None, rna_fraction=None,
                allele_copy_number=None, somatic_variants=(), disrupting_svs=(), evidence_note="",
            ),
            SimpleNamespace(
                gene="HLA-B", allele="HLA-B*08:01", status="intact",
                dna_reads=35, rna_reads=1300, dna_fraction=0.52, rna_fraction=0.26,
                allele_copy_number=2.08, somatic_variants=(), disrupting_svs=(), evidence_note="dna_frac=0.52",
            ),
        ),
        immune_genes=(
            SimpleNamespace(
                gene="B2M", category="mhc1_apm", cn_major=2, cn_minor=0, cn_total=2,
                loh=True, homozygous_deletion=False, somatic_variants=(), disrupting_svs=(),
                rna_tpm=1497.7, potential_disruption=False, summary="LOH(2+0), tpm=1497.7",
            ),
            SimpleNamespace(
                gene="PTEN", category="immune_exclusion_driver", cn_major=2, cn_minor=0, cn_total=2,
                loh=True, homozygous_deletion=False, somatic_variants=(),
                disrupting_svs=("DEL:severus_DEL977",),
                rna_tpm=9.17, potential_disruption=True, summary="LOH(2+0), deletion_in_loh",
            ),
        ),
    )
    fake_svs = (
        SimpleNamespace(cn_consistent=True),
        SimpleNamespace(cn_consistent=True),
        SimpleNamespace(cn_consistent=False),
    )
    fake_rna = SimpleNamespace(
        source="flyby_hpa", cancer_type_hint="SKCM", inferred_cancer_type=None,
        lineage={"references": {"status": "leading", "matches": [{"cohort": "SKCM", "similarity": 0.815}]}},
        rna_purity_estimate=0.73, residual_fraction=0.93,
    )
    fake_profile = SimpleNamespace(
        cn=fake_cn,
        purity=fake_purity,
        clonality=fake_clonality,
        hla_immune=fake_hla,
        annotated_svs=fake_svs,
        rna_context=fake_rna,
        warnings=(),
        metadata={"version": "0.2.1"},
    )

    out = build_flyby_audit_payloads(
        fake_profile,
        patient_id="COLO829",
        specimen_id="COLO829",
        genome_build="GRCh38",
        output_dir=out_dir,
        cn_validation={"valid": True, "bin_count": 183},
    )
    assert isinstance(out, FlybyProfileOutput)
    assert out.flyby_version == "0.2.1"
    assert out.flyby_audit["rna_cancer_type_hint"] == "SKCM"
    assert out.flyby_audit["rna_inferred_cancer_type"] is None
    assert out.flyby_audit["rna_reference_status"] == "leading"
    assert out.flyby_audit["rna_top_reference"] == "SKCM"
    assert out.flyby_audit["rna_top_similarity"] == 0.815
    assert out.cn_result is not None
    assert out.cn_result.purity == pytest.approx(0.95)
    assert out.cn_result.wgd_detected is True
    assert out.cn_result.inferred_sex == "XY"
    # Converted segments feed Magnetar's native HRD scar scorer cleanly.
    hrd = compute_hrd_scar_scores(out.cn_result.segments)
    assert hrd.hrd_loh >= 1 and hrd.loh_genome_fraction > 0.4

    assert out.copy_number_audit is not None
    assert out.copy_number_audit["profiler"] == "flyby"
    assert out.clonality_audit is not None
    assert out.clonality_audit["variants_fit"] == 1
    assert out.hla_apm_summary is not None
    assert out.hla_apm_summary["b2m_loh"] is True
    assert out.hla_apm_summary["chr6p_mhc_loh"] is False
    assert out.hla_apm_summary["retained_alleles"] == ["HLA-A*01:01", "HLA-B*08:01"]
    assert out.hla_apm_summary["unassessed_alleles"] == []
    assert out.flyby_audit["sv_total"] == 3
    assert out.flyby_audit["sv_cn_consistent"] == 2
    assert [g["gene"] for g in out.flyby_audit["disrupted_immune_genes"]] == ["PTEN"]

    # Audit payloads pass Magnetar's exact ranking correctness gates.
    audit = {
        "vaxrank/ranked.csv": {"rows": 10},
        "vaxrank/isovar.csv": {"rows": 20},
        "vaxrank/epitopes.parquet": {"rows": 500},
        "copy_number_loh": out.copy_number_audit,
        "parakeet_clonality": out.clonality_audit,
        "vaccine_design": {"verified": True, "files": {"vaxrank/peptide/vaccine.fasta": 100}, "missing_or_empty": []},
        "sleuth_checks": {
            "sample_swap": {"status": "passed"},
            "somatic_drivers": {"status": "passed"},
            "rna_expression": {"status": "passed", "inferred_cancer_type": "SKCM"},
        },
        "final": "PASS",
    }
    gates = worker.evaluate_ranking_audit(audit, vaxrank_dir="vaxrank", expected_cancer_type="SKCM")
    assert gates["passed"] is True
    assert gates["checks"]["copy_number_sanity"]["passed"] is True
    assert gates["checks"]["parakeet_clonality_health"]["passed"] is True


def test_count_hla_reads_with_flyby_returns_none_gracefully_when_absent(tmp_path: Path, monkeypatch):
    """When flyby is absent, count_hla_reads_with_flyby returns None so built-in samtools fallback runs."""
    monkeypatch.setattr("magnetar.flyby_profile.flyby_available", lambda: False)
    fake_bam = tmp_path / "rna.bam"
    fake_bam.write_bytes(b"")
    fake_fa = tmp_path / "hla_nuc.fasta"
    fake_fa.write_text(">HLA:HLA00001 A*01:01:01:01 100 bp\n" + "ACGT" * 25 + "\n", encoding="utf-8")
    assert count_hla_reads_with_flyby(fake_bam, ["HLA-A*01:01"], fake_fa) is None


def test_convert_flyby_cn_result_handles_missing_purity_obj():
    """convert_flyby_cn_result falls back cleanly to cn.purity and purity_range."""
    seg = SimpleNamespace(
        chrom="chr1", start=0, end=20_000_000, cn_major=1, cn_minor=1, cn_total=2,
        log2_ratio=0.0, minor_baf=0.49, n_bins=20, loh=False, subclonal_cn=2.0,
    )
    cn = SimpleNamespace(
        purity=0.72, ploidy=2.0, wgd=False, inferred_sex="XX", segments=(seg,),
        excluded_zero_depth_bins=0, backend_used="numpy", wall_seconds=0.1, purity_range=(0.65, 0.80),
    )
    res = convert_flyby_cn_result(cn, patient_id="P1", specimen_id="S1", genome_build="GRCh38")
    assert res.purity == pytest.approx(0.72)
    assert res.purity_lower == pytest.approx(0.65)
    assert res.purity_upper == pytest.approx(0.80)
    assert res.inferred_sex == "XX"
    assert res.loh_fraction == 0.0


@pytest.mark.skipif(not flyby_available(), reason="optional flyby package not installed")
def test_flyby_real_dna_and_integrated_profile_end_to_end(tmp_path: Path):
    """Real flyby.run end-to-end test verifying CN, clonality, SV<->CN PTEN disruption, and 5/5 HLA intact."""
    bins: list[DepthBin] = []
    # Diploid balanced chr1..chr9 + chr6 MHC (2+2 WGD) + chr10 2+0 LOH covering PTEN + male chrX/chrY
    for chrom, t_dep, n_dep, baf in (
        ("chr1", 80.0, 40.0, 0.48),
        ("chr2", 80.0, 40.0, 0.49),
        ("chr6", 80.0, 40.0, 0.47),
        ("chr10", 40.0, 40.0, 0.03),
        ("chr15", 40.0, 40.0, 0.03),
        ("chrX", 40.0, 20.0, None),
        ("chrY", 2.0, 20.0, None),
    ):
        for i in range(100):
            bins.append(
                DepthBin(
                    chrom=chrom,
                    start=i * 1_000_000,
                    end=(i + 1) * 1_000_000,
                    tumor_depth=t_dep,
                    normal_depth=n_dep,
                    minor_baf=baf,
                    n_het_snps=80 if baf is not None else 0,
                )
            )
    somatic_vcf = tmp_path / "somatic.vcf"
    vcf_lines = [
        "##fileformat=VCFv4.2",
        '##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">',
        '##FORMAT=<ID=DP,Number=1,Type=Integer,Description="Depth">',
        '##FORMAT=<ID=AD,Number=R,Type=Integer,Description="Allelic depths">',
        '##FORMAT=<ID=VAF,Number=A,Type=Float,Description="VAF">',
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tTUMOR\tNORMAL",
    ]
    for i in range(30):
        pos = 1_000_000 + i * 500_000
        vcf_lines.append(f"chr1\t{pos}\t.\tC\tT\t60\tPASS\t.\tGT:DP:AD:VAF\t0/1:80:40,40:0.50\t0/0:40:40,0:0.00")
    somatic_vcf.write_text("\n".join(vcf_lines) + "\n", encoding="utf-8")

    sv_vcf = tmp_path / "sv.vcf"
    sv_vcf.write_text(
        "##fileformat=VCFv4.2\n"
        '##INFO=<ID=SVTYPE,Number=1,Type=String,Description="Type">\n'
        '##INFO=<ID=END,Number=1,Type=Integer,Description="End">\n'
        '##FORMAT=<ID=DR,Number=1,Type=Integer,Description="Ref reads">\n'
        '##FORMAT=<ID=DV,Number=1,Type=Integer,Description="Alt reads">\n'
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tTUMOR\n"
        "chr10\t87940542\tPTEN_DEL\tN\t<DEL>\t60\tPASS\tSVTYPE=DEL;END=87952583\tDR:DV\t12:24\n",
        encoding="utf-8",
    )

    dna_out = run_flyby_dna_profile(
        bins,
        patient_id="SYN01",
        specimen_id="SYN01",
        somatic_vcf=somatic_vcf,
        genome_build="GRCh38",
        output_dir=tmp_path / "dna_prof",
        backend="numpy",
    )
    assert dna_out.cn_result is not None
    assert dna_out.cn_segments_tsv is not None and dna_out.cn_segments_tsv.is_file()
    assert dna_out.clonality_tsv is not None and dna_out.clonality_tsv.is_file()
    assert dna_out.purity_evidence_json is not None and dna_out.purity_evidence_json.is_file()

    full_out = run_flyby_integrated_profile(
        bins,
        patient_id="SYN01",
        specimen_id="SYN01",
        somatic_vcf=somatic_vcf,
        sv_vcf=sv_vcf,
        typed_alleles=("HLA-A*01:01", "HLA-B*08:01", "HLA-B*40:02"),
        hla_dna_counts={"HLA-A*01:01": 200, "HLA-B*08:01": 80, "HLA-B*40:02": 75},
        normal_hla_dna_counts={"HLA-A*01:01": 100, "HLA-B*08:01": 50, "HLA-B*40:02": 50},
        hla_rna_counts={"HLA-A*01:01": 500, "HLA-B*08:01": 200, "HLA-B*40:02": 210},
        genome_build="GRCh38",
        output_dir=tmp_path / "flyby_full",
        backend="numpy",
    )
    assert full_out.mhc_allele_status_json is not None and full_out.mhc_allele_status_json.is_file()
    assert full_out.hla_apm_summary is not None
    assert len(full_out.hla_apm_summary["retained_alleles"]) == 3
    assert any(g["gene"] == "PTEN" and "DEL:PTEN_DEL" in g["disrupting_svs"] for g in full_out.flyby_audit["disrupted_immune_genes"])
    _ = sys.version_info
