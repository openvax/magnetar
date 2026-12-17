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

"""Tests for the shared DNA/RNA tumor purity evidence record (#7)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from magnetar import (
    PURITY_EVIDENCE_SCHEMA,
    PurityEstimate,
    PurityEvidenceRecord,
    PurityMethod,
    PurityQC,
    PurityUncertainty,
    SourceReceipt,
    SpecimenIdentity,
    assemble_vaxrank_inputs,
    compute_ccf_purity_sensitivity,
    detect_purity_conflicts,
    load_purity_evidence_record,
    purity_estimate_from_purple_tsv,
    purity_estimate_from_trufflepig_result,
    save_purity_evidence_record,
    select_purity_for_dna_ccf,
)
from magnetar.cli import main as cli_main

REPO_ROOT = Path(__file__).resolve().parents[1]
EXAMPLES_DIR = REPO_ROOT / "docs" / "examples" / "purity_evidence"
SCHEMA_PATH = REPO_ROOT / "docs" / "schemas" / "purity_evidence.v1.schema.json"


def test_schema_and_all_five_versioned_examples_round_trip_losslessly(tmp_path):
    schema_obj = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    assert schema_obj["properties"]["schema"]["const"] == PURITY_EVIDENCE_SCHEMA
    assert schema_obj["properties"]["schema_version"]["const"] == 1

    expected_files = (
        "matched_dna.v1.json",
        "rna_only.v1.json",
        "conflicting_assays.v1.json",
        "missing_estimates.v1.json",
        "enriched_aliquots.v1.json",
    )
    for fname in expected_files:
        ex_path = EXAMPLES_DIR / fname
        assert ex_path.is_file(), f"Missing versioned example: {fname}"
        raw = json.loads(ex_path.read_text(encoding="utf-8"))
        record = load_purity_evidence_record(ex_path)

        # Exact lossless round-trip through JSON preserving source, units, interval type, and calibration flag
        out_path = save_purity_evidence_record(record, tmp_path / fname)
        reloaded = load_purity_evidence_record(out_path)
        assert reloaded == record
        assert reloaded.to_dict() == raw


def test_validation_guards_for_interval_calibration_modality_missing_and_duplicates():
    spec = SpecimenIdentity(specimen_id="S1", aliquot_id="A1")
    method = PurityMethod(name="purple")

    # Model range / heuristic / method_spread cannot masquerade as a calibrated CI
    for non_cal in ("model_range", "method_spread", "expert_range", "uncalibrated_heuristic"):
        with pytest.raises(ValueError, match="not a calibrated confidence interval"):
            PurityUncertainty(
                status="interval",
                lower=0.4,
                upper=0.6,
                interval_type=non_cal,
                is_calibrated_ci=True,
            )

    # Modality/quantity mismatch rejected (RNA cannot claim dna_tumor_cell_fraction)
    with pytest.raises(ValueError, match="requires modality='dna'"):
        PurityEstimate(
            estimate_id="bad_qty",
            specimen=spec,
            assay="rna_bulk",
            quantity="dna_tumor_cell_fraction",
            units="fraction_of_cells",
            point_estimate=0.5,
            uncertainty=PurityUncertainty(status="point_only_unquantified"),
            method=PurityMethod(name="trufflepig"),
        )

    # Missing point_estimate cannot carry an interval
    with pytest.raises(ValueError, match="Missing point_estimate"):
        PurityEstimate(
            estimate_id="bad_missing",
            specimen=spec,
            assay="dna_wgs",
            quantity="dna_tumor_cell_fraction",
            units="fraction_of_cells",
            point_estimate=None,
            uncertainty=PurityUncertainty(status="point_only_unquantified"),
            method=method,
        )

    # Duplicate JSON keys rejected
    with pytest.raises(ValueError, match="Duplicate key"):
        PurityEvidenceRecord.from_json('{"schema":"openvax2.purity_evidence.v1","schema":"x","schema_version":1,"specimen_id":"S1","estimates":[]}')

    # Duplicate estimate_id rejected
    est = PurityEstimate(
        estimate_id="dup_1",
        specimen=spec,
        assay="dna_wgs",
        quantity="dna_tumor_cell_fraction",
        units="fraction_of_cells",
        point_estimate=0.6,
        uncertainty=PurityUncertainty(status="point_only_unquantified"),
        method=method,
    )
    with pytest.raises(ValueError, match="Duplicate estimate_id"):
        PurityEvidenceRecord(specimen_id="S1", estimates=(est, est))


def test_selection_on_matched_dna_conflicting_assays_missing_and_enriched_aliquots():
    # 1. Matched DNA
    rec_dna = load_purity_evidence_record(EXAMPLES_DIR / "matched_dna.v1.json")
    sel_dna = select_purity_for_dna_ccf(rec_dna, target_aliquot_id="ALQ-DNA-001")
    assert sel_dna.status == "matched_dna_aliquot"
    assert sel_dna.selected_purity == pytest.approx(0.68)
    assert sel_dna.selected_interval == (0.63, 0.72)
    assert sel_dna.vaxrank_purity_modality == "dna"
    assert sel_dna.vaxrank_allow_rna_purity_proxy is False
    kwargs = sel_dna.to_vaxrank_direct_ccf_kwargs()
    assert kwargs["tumor_purity"] == pytest.approx(0.68)
    assert kwargs["purity_ci"] == (0.63, 0.72)
    assert kwargs["purity_modality"] == "dna"
    assert kwargs["allow_rna_purity_proxy"] is False
    assert kwargs["specimen_id"] == "SPEC-SYN-001"
    assert kwargs["aliquot_id"] == "ALQ-DNA-001"

    # 2. Conflicting assays: selects matched DNA aliquot, surfaces cross-assay conflict, never averages
    rec_conf = load_purity_evidence_record(EXAMPLES_DIR / "conflicting_assays.v1.json")
    sel_conf = select_purity_for_dna_ccf(rec_conf, target_aliquot_id="ALQ-DNA-003")
    assert sel_conf.status == "matched_dna_aliquot"
    assert sel_conf.selected_purity == pytest.approx(0.72)  # NOT averaged with 0.41 or 0.55!
    assert any(c.kind == "cross_assay_discordance" for c in sel_conf.conflicts)
    assert any("without averaging" in w for w in sel_conf.warnings)

    # 3. Missing estimates: stays missing (never 0.0)
    rec_miss = load_purity_evidence_record(EXAMPLES_DIR / "missing_estimates.v1.json")
    sel_miss = select_purity_for_dna_ccf(rec_miss, allow_rna_proxy=True)
    assert sel_miss.status == "missing"
    assert sel_miss.selected is None
    assert sel_miss.selected_purity is None
    with pytest.raises(ValueError, match="unresolved selection"):
        sel_miss.to_vaxrank_direct_ccf_kwargs()

    # 4. Differently enriched aliquots from one specimen: ambiguous unless aliquot/fraction specified
    rec_enr = load_purity_evidence_record(EXAMPLES_DIR / "enriched_aliquots.v1.json")
    sel_amb = select_purity_for_dna_ccf(rec_enr)
    assert sel_amb.status == "ambiguous"
    assert sel_amb.selected is None
    assert any(c.kind == "ambiguous_aliquot_mapping" for c in sel_amb.conflicts)

    sel_unsorted = select_purity_for_dna_ccf(rec_enr, target_aliquot_id="ALQ-UNSORTED-05")
    assert sel_unsorted.status == "matched_dna_aliquot"
    assert sel_unsorted.selected_purity == pytest.approx(0.34)

    sel_sorted = select_purity_for_dna_ccf(rec_enr, target_fraction="epcam_flow_sorted_tumor")
    assert sel_sorted.status == "matched_dna_aliquot"
    assert sel_sorted.selected_purity == pytest.approx(0.86)

    # Asking for a non-existent aliquot refuses silently borrowing another enriched aliquot
    sel_wrong_alq = select_purity_for_dna_ccf(rec_enr, target_aliquot_id="ALQ-OTHER-99")
    assert sel_wrong_alq.status == "ambiguous"
    assert sel_wrong_alq.selected is None


def test_rna_only_requires_explicit_opt_in_and_reports_ccf_interval_sensitivity():
    rec_rna = load_purity_evidence_record(EXAMPLES_DIR / "rna_only.v1.json")

    # Refused by default
    sel_default = select_purity_for_dna_ccf(rec_rna)
    assert sel_default.status == "rna_proxy_requires_opt_in"
    assert sel_default.selected is None

    # Explicit RNA proxy fallback succeeds, preserves RNA quantity/units, and computes CCF sensitivity
    sel_opt_in = select_purity_for_dna_ccf(
        rec_rna,
        allow_rna_proxy=True,
        rna_proxy_requested_reason="WGS copy-number unavailable",
        vafs=(0.20,),
    )
    assert sel_opt_in.status == "rna_proxy_fallback"
    assert sel_opt_in.selected is not None
    assert sel_opt_in.selected.quantity == "rna_tumor_content_estimate"
    assert sel_opt_in.selected.units == "fraction_of_rna_reference_calibrated"
    assert sel_opt_in.vaxrank_purity_modality == "rna_proxy"
    assert sel_opt_in.vaxrank_allow_rna_purity_proxy is True
    assert sel_opt_in.rna_proxy_requested_reason == "WGS copy-number unavailable"

    sens = sel_opt_in.ccf_sensitivity
    assert sens is not None
    assert sens.lower_purity == pytest.approx(0.31)
    assert sens.upper_purity == pytest.approx(0.58)
    assert sens.is_calibrated_ci is False
    assert len(sens.profiles) == 1
    p = sens.profiles[0]
    # Diploid VAF=0.20: at purity=0.31 -> CCF=1.0 (clonal); at purity=0.58 -> CCF=0.6897 (subclonal)
    assert p.ccf_at_lower_purity == pytest.approx(1.0)
    assert p.ccf_at_upper_purity == pytest.approx(0.6897, abs=1e-3)
    assert p.clonality_label_changes is True
    assert p.ccf_span > 0.30

    # Fallback ±0.15 band when an RNA proxy has no explicit uncertainty interval
    no_iv_sens = compute_ccf_purity_sensitivity(0.50, alt_reads=25, total_depth=100)
    assert no_iv_sens.interval_source == "default_rna_proxy_fallback_band"
    assert no_iv_sens.lower_purity == pytest.approx(0.35)
    assert no_iv_sens.upper_purity == pytest.approx(0.65)


def test_within_aliquot_discordant_dna_callers_policy():
    spec = SpecimenIdentity(specimen_id="S_DISC", aliquot_id="ALQ1", fraction="unsorted_bulk")
    e_purple = PurityEstimate(
        estimate_id="purple_1",
        specimen=spec,
        assay="dna_wgs",
        quantity="dna_tumor_cell_fraction",
        units="fraction_of_cells",
        point_estimate=0.75,
        uncertainty=PurityUncertainty(status="interval", lower=0.70, upper=0.80, interval_type="model_range"),
        method=PurityMethod(name="purple", version="4.0.2"),
        qc=PurityQC(status="pass"),
    )
    e_facets = PurityEstimate(
        estimate_id="facets_1",
        specimen=spec,
        assay="dna_wgs",
        quantity="dna_tumor_cell_fraction",
        units="fraction_of_cells",
        point_estimate=0.42,
        uncertainty=PurityUncertainty(status="point_only_unquantified"),
        method=PurityMethod(name="facets", version="0.6.2"),
        qc=PurityQC(status="pass"),
    )
    rec = PurityEvidenceRecord(specimen_id="S_DISC", estimates=(e_purple, e_facets))
    conflicts = detect_purity_conflicts(rec.estimates)
    assert any(c.kind == "within_aliquot_dna_discordance" for c in conflicts)

    # Default policy refuses silent averaging and flags ambiguous
    sel_amb = select_purity_for_dna_ccf(rec, target_aliquot_id="ALQ1")
    assert sel_amb.status == "ambiguous"
    assert sel_amb.selected is None

    # Precedence policy picks PURPLE over FACETS while keeping the discordance conflict attached
    sel_prec = select_purity_for_dna_ccf(rec, target_aliquot_id="ALQ1", conflict_policy="precedence")
    assert sel_prec.status == "matched_dna_aliquot"
    assert sel_prec.selected is not None and sel_prec.selected.estimate_id == "purple_1"
    assert any(c.kind == "within_aliquot_dna_discordance" for c in sel_prec.conflicts)


def test_purple_and_trufflepig_adapters_and_assemble_cli_integration(tmp_path, capsys):
    # 1. PURPLE TSV adapter
    purple_tsv = tmp_path / "P1.purple.purity.tsv"
    purple_tsv.write_text(
        "purity\tnormFactor\tscore\tdiploidProportion\tploidy\tgender\tstatus\tpolyclonalProportion\tminPurity\tmaxPurity\twholeGenomeDuplication\tqcStatus\n"
        "0.64\t1.0\t0.1\t0.8\t2.1\tFEMALE\tNORMAL\t0.1\t0.59\t0.69\tfalse\tPASS\n",
        encoding="utf-8",
    )
    spec_dna = SpecimenIdentity(specimen_id="P1", aliquot_id="ALQ-DNA-1", fraction="unsorted_bulk")
    est_purple = purity_estimate_from_purple_tsv(purple_tsv, specimen=spec_dna, method_version="4.0.2")
    assert est_purple.point_estimate == pytest.approx(0.64)
    assert est_purple.uncertainty.interval_type == "model_range"
    assert est_purple.uncertainty.is_calibrated_ci is False
    assert est_purple.uncertainty.lower == pytest.approx(0.59)
    assert est_purple.uncertainty.upper == pytest.approx(0.69)
    assert est_purple.qc.status == "pass"

    # 2. Trufflepig dict adapter: reference-calibrated, gated/uncertain, and missing cases
    spec_rna = SpecimenIdentity(specimen_id="P1", aliquot_id="ALQ-RNA-1", fraction="unsorted_bulk")
    tp_est = purity_estimate_from_trufflepig_result(
        {
            "cancer_type": "SARC",
            "reference_cancer_type": "SARC",
            "reference_expression_source": "TCGA",
            "overall_estimate": 0.52,
            "overall_lower": 0.39,
            "overall_upper": 0.65,
            "purity_consistency": {"flag": "decomposition_discordant", "message": "Decomposition higher than signature"},
            "components": {
                "signature": {"purity": 0.50, "lower": 0.38, "upper": 0.62, "stability": 0.85},
                "estimate_purity": None,
                "estimate_gated_for_lineage": True,
                "integration": {"source": "random_effects_logit", "signature_deprioritized": False},
            },
        },
        specimen=spec_rna,
        method_version="0.14.0",
        source=SourceReceipt(uri="local://trufflepig.json", format="trufflepig.purity.json", producer="trufflepig"),
    )
    assert tp_est.quantity == "rna_tumor_content_estimate"
    assert tp_est.units == "fraction_of_rna_reference_calibrated"
    assert tp_est.uncertainty.interval_type == "random_effects_interval"
    assert tp_est.uncertainty.is_calibrated_ci is False
    assert "estimate_gated_for_lineage" in tp_est.qc.flags
    assert "decomposition_discordant" in tp_est.qc.flags
    assert tp_est.qc.status == "warn"

    tp_missing = purity_estimate_from_trufflepig_result(
        {"cancer_type": "SARC", "overall_estimate": None, "overall_lower": None, "overall_upper": None, "components": {}},
        specimen=spec_rna,
    )
    assert tp_missing.point_estimate is None
    assert tp_missing.uncertainty.status == "unavailable"
    assert tp_missing.qc.status == "unavailable"

    # 3. assemble_vaxrank_inputs discovers *.purple.purity.tsv and emits --purity-evidence (Vaxrank v3.131+)
    run_out = tmp_path / "run_out"
    (run_out / "purple").mkdir(parents=True)
    (run_out / "purple" / "P1.purple.purity.tsv").write_text(purple_tsv.read_text(encoding="utf-8"), encoding="utf-8")
    assembled = assemble_vaxrank_inputs(run_out, sample="P1")
    assert assembled.tumor_purity == pytest.approx(0.64)
    assert assembled.purity_evidence_path is not None and Path(assembled.purity_evidence_path).is_file()
    assert "--purity-evidence" in assembled.recommended_vaxrank_flags
    assert "--tumor-purity" not in assembled.recommended_vaxrank_flags

    # assemble_vaxrank_inputs refuses RNA-only purity_evidence.json unless allow_rna_purity_proxy=True
    rna_out = tmp_path / "rna_only_out"
    rna_out.mkdir()
    (rna_out / "purity_evidence.json").write_text(
        (EXAMPLES_DIR / "rna_only.v1.json").read_text(encoding="utf-8"), encoding="utf-8"
    )
    asm_no_proxy = assemble_vaxrank_inputs(rna_out, sample="SPEC-SYN-002")
    assert asm_no_proxy.tumor_purity is None
    assert "--purity-evidence" not in asm_no_proxy.recommended_vaxrank_flags
    assert "--tumor-purity" not in asm_no_proxy.recommended_vaxrank_flags
    assert any("allow_rna_proxy=True" in w for w in asm_no_proxy.warnings)

    asm_with_proxy = assemble_vaxrank_inputs(rna_out, sample="SPEC-SYN-002", allow_rna_purity_proxy=True)
    assert asm_with_proxy.tumor_purity == pytest.approx(0.44)
    assert "--purity-evidence" in asm_with_proxy.recommended_vaxrank_flags
    assert "--allow-rna-purity-proxy" in asm_with_proxy.recommended_vaxrank_flags
    assert "--tumor-purity" not in asm_with_proxy.recommended_vaxrank_flags

    # 4. CLI `magnetar purity inspect` and `magnetar purity select`
    assert cli_main(["purity", "inspect", str(EXAMPLES_DIR / "conflicting_assays.v1.json"), "--json"]) == 0
    ins_payload = json.loads(capsys.readouterr().out)
    assert ins_payload["specimen_id"] == "SPEC-SYN-003"
    assert any(c["kind"] == "cross_assay_discordance" for c in ins_payload["detected_conflicts"])

    assert (
        cli_main([
            "purity",
            "select",
            str(EXAMPLES_DIR / "rna_only.v1.json"),
            "--allow-rna-proxy",
            "--vaf",
            "0.20",
            "--json",
        ])
        == 0
    )
    sel_payload = json.loads(capsys.readouterr().out)
    assert sel_payload["status"] == "rna_proxy_fallback"
    assert sel_payload["ccf_sensitivity"]["profiles"][0]["clonality_label_changes"] is True
