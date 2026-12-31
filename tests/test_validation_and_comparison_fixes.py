"""Regression tests for Batch 1 validation & comparison fixes (#135, #140, #153, #166, #170, #171, #172)."""

from __future__ import annotations

import json
import shutil
from io import StringIO
from pathlib import Path

import pytest

from magnetar.cloud_pipeline import runner as colo_bench
from magnetar.cloud_pipeline import worker as colo_worker
from magnetar.compare import benchmark_against_truth
from magnetar.consensus import reconcile_somatic_vcfs
from magnetar.postprocess import run_postprocess_pipeline
from magnetar.sleuth import run_holistic_sleuth
from magnetar.translocation_recovery import benchmark_sv_vcf_against_truth


def test_sv_benchmark_rejects_del_vs_dup_reversed_bnd_and_is_order_independent(tmp_path: Path):
    """#135: DEL vs DUP must not match, reversed BND must not match, and matching is order-independent."""
    hdr = "##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n"

    # 1. DEL vs DUP at exact same coordinates -> TP=0, F1=0.0 (coordinate_only_tp=1).
    called_del = tmp_path / "del.vcf"
    truth_dup = tmp_path / "dup.vcf"
    called_del.write_text(hdr + "chr1\t100\tc1\tN\t<DEL>\t60\tPASS\tSVTYPE=DEL;END=5000\n", encoding="utf-8")
    truth_dup.write_text(hdr + "chr1\t100\tt1\tN\t<DUP>\t60\tPASS\tSVTYPE=DUP;END=5000\n", encoding="utf-8")
    r_mismatch = benchmark_sv_vcf_against_truth(called_del, truth_dup, method_name="del_vs_dup", breakpoint_slop_bp=0)
    assert r_mismatch.tp == 0 and r_mismatch.fp == 1 and r_mismatch.fn == 1
    assert r_mismatch.f1 == 0.0
    assert r_mismatch.coordinate_only_tp == 1
    assert r_mismatch.interchr_bnd_evaluable is False
    assert r_mismatch.interchr_bnd_recall is None

    # 2. Reversed inter-chromosomal BND orientation does not match.
    c_bnd = tmp_path / "c_bnd.vcf"
    t_bnd = tmp_path / "t_bnd.vcf"
    c_bnd.write_text(hdr + "chr1\t1000\tc1\tA\tA]chr2:2000]\t60\tPASS\tSVTYPE=BND\n", encoding="utf-8")
    t_bnd.write_text(hdr + "chr1\t1000\tt1\tA\tA[chr2:2000[\t60\tPASS\tSVTYPE=BND\n", encoding="utf-8")
    r_ori = benchmark_sv_vcf_against_truth(c_bnd, t_bnd, method_name="rev_bnd", breakpoint_slop_bp=100)
    assert r_ori.tp == 0 and r_ori.tp_interchr_bnd == 0 and r_ori.interchr_bnd_recall == 0.0

    # 3. Nearby competing matches yield identical TP/FP/FN regardless of VCF row order.
    t_ord = tmp_path / "t_ord.vcf"
    t_rev = tmp_path / "t_rev.vcf"
    c_ord = tmp_path / "c_ord.vcf"
    t_lines = [
        "chr1\t1000\tt1\tN\t<DEL>\t60\tPASS\tSVTYPE=DEL;END=2000\n",
        "chr1\t1100\tt2\tN\t<DEL>\t60\tPASS\tSVTYPE=DEL;END=2100\n",
    ]
    t_ord.write_text(hdr + "".join(t_lines), encoding="utf-8")
    t_rev.write_text(hdr + "".join(reversed(t_lines)), encoding="utf-8")
    c_ord.write_text(
        hdr
        + "chr1\t1095\tc1\tN\t<DEL>\t60\tPASS\tSVTYPE=DEL;END=2095\n"
        + "chr1\t1450\tc2\tN\t<DEL>\t60\tPASS\tSVTYPE=DEL;END=2450\n",
        encoding="utf-8",
    )
    r1 = benchmark_sv_vcf_against_truth(c_ord, t_ord, method_name="ord", breakpoint_slop_bp=400)
    r2 = benchmark_sv_vcf_against_truth(c_ord, t_rev, method_name="rev", breakpoint_slop_bp=400)
    assert (r1.tp, r1.fp, r1.fn, r1.f1) == (r2.tp, r2.fp, r2.fn, r2.f1)

    # 4. Empty truth & calls -> unevaluable (never F1=1.0).
    empty_a = tmp_path / "empty_a.vcf"
    empty_b = tmp_path / "empty_b.vcf"
    empty_a.write_text(hdr, encoding="utf-8")
    empty_b.write_text(hdr, encoding="utf-8")
    r_empty = benchmark_sv_vcf_against_truth(empty_a, empty_b, method_name="empty")
    assert r_empty.evaluable is False
    assert r_empty.f1 is None and r_empty.precision is None and r_empty.recall is None


def test_chromosome_alias_reconciliation_and_filter_consistency(tmp_path: Path):
    """#153: 1/chr1 and MT/chrM merge cleanly into one N_ASSAYS=2 call with both depths; FILTER=. handled consistently."""
    hdr = "##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tTUMOR\n"
    v1 = tmp_path / "v1.vcf"
    v2 = tmp_path / "v2.vcf"
    v1.write_text(
        hdr
        + "1\t100\t.\tA\tG\t50\tPASS\t.\tGT:AF:DP\t0/1:0.40:40\n"
        + "MT\t200\t.\tC\tT\t50\tPASS\t.\tGT:AF:DP\t0/1:0.50:80\n"
        + "chrUn_KI270442v1\t300\t.\tG\tA\t50\tPASS\t.\tGT:AF:DP\t0/1:0.30:25\n",
        encoding="utf-8",
    )
    v2.write_text(
        hdr
        + "chr1\t100\t.\tA\tG\t60\tPASS\t.\tGT:AF:DP\t0/1:0.45:60\n"
        + "chrM\t200\t.\tC\tT\t60\tPASS\t.\tGT:AF:DP\t0/1:0.55:90\n",
        encoding="utf-8",
    )
    bm = benchmark_against_truth(v1, v2, label="alias_check")
    assert bm.tp == 2 and bm.fp == 1 and bm.fn == 0

    out_vcf = tmp_path / "consensus.vcf"
    summary = reconcile_somatic_vcfs({"assay_a": v1, "assay_b": v2}, out_vcf)
    assert summary.total_variants == 3
    assert summary.multi_assay_variants == 2
    data_lines = [ln for ln in out_vcf.read_text(encoding="utf-8").splitlines() if not ln.startswith("#")]
    chr1_line = next(ln for ln in data_lines if ln.startswith("chr1\t100\t"))
    assert "N_ASSAYS=2" in chr1_line
    assert "assay_a=40" in chr1_line and "assay_b=60" in chr1_line
    assert any(ln.startswith("chrUn_KI270442v1\t300\t") for ln in data_lines)

    # Incompatible genome build contig lengths raise ValueError.
    b37 = tmp_path / "b37.vcf"
    b38 = tmp_path / "b38.vcf"
    b37.write_text("##fileformat=VCFv4.2\n##contig=<ID=1,length=249250621>\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n1\t100\t.\tA\tG\t50\tPASS\t.\n", encoding="utf-8")
    b38.write_text("##fileformat=VCFv4.2\n##contig=<ID=chr1,length=248956422>\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\nchr1\t100\t.\tA\tG\t50\tPASS\t.\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Incompatible genome builds"):
        reconcile_somatic_vcfs({"a": b37, "b": b38}, tmp_path / "bad.vcf")

    # FILTER=. is preserved rather than silently promoted to PASS, and rejected when allow_unfiltered_dot=False.
    dot_vcf = tmp_path / "dot.vcf"
    dot_vcf.write_text(hdr + "chr1\t100\t.\tA\tG\t50\t.\t.\tGT:AF:DP\t0/1:0.40:40\n", encoding="utf-8")
    dot_out = tmp_path / "dot_cons.vcf"
    reconcile_somatic_vcfs({"a": dot_vcf}, dot_out, allow_unfiltered_dot=True)
    rec = next(ln for ln in dot_out.read_text(encoding="utf-8").splitlines() if not ln.startswith("#"))
    assert rec.split("\t")[6] == "."
    strict_sum = reconcile_somatic_vcfs({"a": dot_vcf}, tmp_path / "dot_strict.vcf", allow_unfiltered_dot=False)
    assert strict_sum.total_variants == 0


def test_empty_and_bed_filtered_truth_comparisons_never_report_f1_one(tmp_path: Path):
    """#172: Empty or all-filtered truth comparisons report unevaluable/None, never precision=recall=F1=1.0."""
    hdr = "##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n"
    called = tmp_path / "called.vcf"
    truth = tmp_path / "truth.vcf"
    called.write_text(hdr + "chr1\t99\t.\tA\tT\t60\tPASS\t.\n", encoding="utf-8")
    truth.write_text(hdr + "chr1\t12\t.\tC\tG\t60\tPASS\t.\n", encoding="utf-8")
    bed = tmp_path / "disjoint.bed"
    bed.write_text("chrZ\t30\t40\n", encoding="utf-8")

    bm = benchmark_against_truth(called, truth, truth_regions_bed=bed, label="filtered_empty")
    assert bm.called_total == 0 and bm.truth_total == 0
    assert bm.called_before_bed == 1 and bm.truth_before_bed == 1
    assert bm.evaluable is False
    assert bm.unevaluable_reason == "no_variants_after_bed_filter"
    assert bm.precision is None and bm.recall is None and bm.f1 is None

    # One-sided empty (0 calls vs 1 truth) -> recall=0.0, f1=0.0, precision=None.
    empty = tmp_path / "empty.vcf"
    empty.write_text(hdr, encoding="utf-8")
    bm_zero_calls = benchmark_against_truth(empty, truth, label="zero_calls")
    assert bm_zero_calls.recall == 0.0 and bm_zero_calls.f1 == 0.0 and bm_zero_calls.precision is None
    bm_zero_truth = benchmark_against_truth(called, empty, label="zero_truth")
    assert bm_zero_truth.evaluable is False and bm_zero_truth.recall is None and bm_zero_truth.f1 is None

    # Malformed BED raises ValueError instead of silently skipping lines.
    bad_bed = tmp_path / "bad.bed"
    bad_bed.write_text("chr1\t50\t20\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid half-open BED interval"):
        benchmark_against_truth(called, truth, truth_regions_bed=bad_bed)


def test_sleuth_never_passes_without_evidence_and_tracks_check_statuses(tmp_path: Path):
    """#170: Empty Sleuth inputs yield INCONCLUSIVE (never PASS); disjoint germline sites yield inconclusive."""
    empty_rep = run_holistic_sleuth(sample="TEST")
    assert empty_rep.verdict == "INCONCLUSIVE"
    assert any(f.code == "NO_EVIDENCE_SUPPLIED" for f in empty_rep.findings)
    assert all(v["status"] == "skipped" for v in empty_rep.check_statuses.values())

    # Disjoint germline sites -> sample_swap is inconclusive, never PASS.
    hdr = "##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tS1\n"
    g1 = tmp_path / "g1.vcf"
    g2 = tmp_path / "g2.vcf"
    g1.write_text(hdr + "chr1\t100\t.\tA\tG\t50\tPASS\t.\tGT\t0/1\n", encoding="utf-8")
    g2.write_text(hdr + "chr2\t200\t.\tC\tT\t50\tPASS\t.\tGT\t0/1\n", encoding="utf-8")
    disjoint_rep = run_holistic_sleuth(sample="DISJOINT", germline_vcfs={"n": g1, "t": g2})
    assert disjoint_rep.verdict == "INCONCLUSIVE"
    assert disjoint_rep.check_statuses["sample_swap"]["status"] == "inconclusive"

    # Deliberate sample swap -> ALERT + failed.
    rows_a = [f"chr1\t{100 + i * 10}\t.\tA\tG\t50\tPASS\t.\tGT\t0/0\n" for i in range(10)]
    rows_b = [f"chr1\t{100 + i * 10}\t.\tA\tG\t50\tPASS\t.\tGT\t1/1\n" for i in range(10)]
    sa = tmp_path / "sa.vcf"
    sb = tmp_path / "sb.vcf"
    sa.write_text(hdr + "".join(rows_a), encoding="utf-8")
    sb.write_text(hdr + "".join(rows_b), encoding="utf-8")
    swap_rep = run_holistic_sleuth(sample="SWAP", germline_vcfs={"n": sa, "t": sb})
    assert swap_rep.verdict == "ALERT"
    assert swap_rep.check_statuses["sample_swap"]["status"] == "failed"

    # Matched specimens (10/10 concordant) -> PASS.
    match_rep = run_holistic_sleuth(sample="MATCH", germline_vcfs={"n": sa, "t": sa})
    assert match_rep.verdict == "PASS"
    assert match_rep.check_statuses["sample_swap"]["status"] == "passed"


def test_postprocess_benchmarks_exact_effective_callset_and_refuses_missing_bed(tmp_path: Path):
    """#171: Multiple raw VCFs are benchmarked together (order-invariant); missing BED blocks unscoped F1."""
    hdr = "##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tTUMOR\n"
    sdir = tmp_path / "somatic"
    sdir.mkdir()
    (sdir / "a.deepsomatic.vcf").write_text(hdr + "chr1\t12\t.\tA\tT\t60\tPASS\t.\tGT:AF\t0/1:0.5\n", encoding="utf-8")
    (sdir / "b.deepsomatic.vcf").write_text(hdr + "chr1\t99\t.\tA\tT\t60\tPASS\t.\tGT:AF\t0/1:0.5\n", encoding="utf-8")
    truth = tmp_path / "truth.vcf"
    truth.write_text(hdr + "chr1\t12\t.\tA\tT\t60\tPASS\t.\tGT:AF\t0/1:0.5\n", encoding="utf-8")

    # Missing truth_regions_bed must refuse to emit an unscoped F1=1.0 benchmark.
    res_bad_bed = run_postprocess_pipeline(
        tmp_path,
        sample="TEST",
        reconcile_vcfs=False,
        run_sleuth=False,
        truth_somatic_vcf=truth,
        truth_regions_bed=tmp_path / "does_not_exist.bed",
        execute_vaxrank=False,
    )
    assert "somatic_snv" not in res_bad_bed.benchmark_reports
    assert any("truth_regions_bed not found" in w for w in res_bad_bed.warnings)

    # Without missing BED, effective union of both VCFs is scored (TP=1, FP=1, F1=0.6667, NOT 1.0!).
    res_union = run_postprocess_pipeline(
        tmp_path,
        sample="TEST",
        reconcile_vcfs=False,
        run_sleuth=False,
        truth_somatic_vcf=truth,
        execute_vaxrank=False,
    )
    bm = json.loads(Path(res_union.benchmark_reports["somatic_snv"]).read_text(encoding="utf-8"))
    assert bm["tp"] == 1 and bm["fp"] == 1 and bm["fn"] == 0
    assert bm["f1"] == 0.6667
    assert len(bm["called_vcfs"]) == 2


def test_ranking_audit_correctness_gates_reject_zero_controls_and_loh_leak():
    """#140: Valid-header zero-control tables and leaked LOH alleles fail machine-checkable audit gates."""
    controls = ("TESTPEPONE", "TESTPEPTWO", "TESTPEPTHREE", "TESTPEPFOUR", "TESTPEPFIVE")
    empty_ctrl_ranked = colo_worker.audit_table(
        StringIO("gene,amino_acids,allele\nBRAF,AAAAAAAAAAAA,HLA-A*01:01\n"),
        "ranked.csv",
        expected_peptides=controls,
    )
    assert empty_ctrl_ranked["peptides"] == []
    assert empty_ctrl_ranked["observed_alleles"] == ["HLA-A*01:01"]

    bad_audit = {
        "vaxrank/ranked.csv": empty_ctrl_ranked,
        "vaxrank/isovar.csv": {"rows": 1, "peptides": [], "predicted_effect_peptides": []},
        "vaxrank/epitopes.tsv": {"rows": 1, "peptides": []},
        "loh/ranked.csv": {"rows": 1, "peptides": [], "observed_alleles": ["HLA-B*08:01"]},
        "final": "INCONCLUSIVE",
    }
    gate = colo_worker.evaluate_ranking_audit(
        bad_audit,
        vaxrank_dir="vaxrank",
        loh_dir="loh",
        expected_cancer_type="SKCM",
        expected_min_peptides=3,
        expected_min_predicted_peptides=5,
        loh_excluded_alleles=("HLA-B*08:01", "HLA-C*07:01"),
    )
    assert gate["passed"] is False
    assert "control_recovery:vaxrank/ranked.csv" in gate["failed_gates"]
    assert "loh_excluded_alleles_absent:loh/ranked.csv" in gate["failed_gates"]
    assert "sleuth_qc" in gate["failed_gates"]

    good_audit = {
        "vaxrank/ranked.csv": {"rows": 216, "peptides": list(controls[:3]), "observed_alleles": ["HLA-A*01:01", "HLA-B*08:01"]},
        "vaxrank/isovar.csv": {"rows": 487, "peptides": list(controls[:3]), "predicted_effect_peptides": list(controls)},
        "vaxrank/epitopes.tsv": {"rows": 1000, "peptides": list(controls[:3])},
        "loh/ranked.csv": {"rows": 190, "peptides": list(controls[:3]), "observed_alleles": ["HLA-A*01:01", "HLA-B*40:02"]},
        "final": "PASS",
        "sleuth_checks": {
            "rna_expression": {"status": "passed", "inferred_cancer_type": "SKCM"},
            "sample_swap": {"status": "passed"},
            "somatic_drivers": {"status": "passed"},
        },
        "sleuth_findings": [],
    }
    good_gate = colo_worker.evaluate_ranking_audit(
        good_audit,
        vaxrank_dir="vaxrank",
        loh_dir="loh",
        expected_cancer_type="SKCM",
        expected_min_peptides=3,
        expected_min_predicted_peptides=5,
        loh_excluded_alleles=("HLA-B*08:01", "HLA-C*07:01"),
    )
    assert good_gate["passed"] is True


@pytest.mark.skipif(not (shutil.which("samtools") and shutil.which("minimap2")), reason="requires samtools and minimap2")
def test_integration_preflight_fixture_exercises_bam_and_cram_handoffs(tmp_path: Path):
    """#166: Compact paired multi-contig integration fixture exercises real BAM+CRAM handoffs & negative check."""
    res = colo_bench.run_integration_preflight_fixture(tmp_path / "preflight")
    assert res["formats_verified"] == ["bam", "cram"]
    for fmt in ("bam", "cram"):
        assert res["format_results"][fmt]["corrupt_rejected"] is True
        assert res["format_results"][fmt]["roles"]["normal"]["primary"] == 4
        assert res["format_results"][fmt]["roles"]["tumor"]["primary"] == 3
    assert "pbrun_deepsomatic" in res["uncovered_gpu_steps"]
