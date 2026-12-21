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

"""Comprehensive tests for specimen-scoped purity & longitudinal Vaxrank export (#38)."""

from __future__ import annotations

import csv
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

from magnetar import (
    LONGITUDINAL_OBSERVATIONS_SCHEMA,
    OBS_STATE_BELOW_THRESHOLD,
    OBS_STATE_DETECTED,
    OBS_STATE_DISCORDANT,
    OBS_STATE_UNASSESSED,
    SCOPED_CLONALITY_INPUT_SCHEMA,
    VALID_OBS_STATES,
    CrossPatientError,
    LongitudinalEvidenceItem,
    LongitudinalIdentityError,
    PurityEstimate,
    PurityMethod,
    PurityQC,
    PurityResolution,
    PurityUncertainty,
    ReferenceBuildMismatchError,
    RunReceipt,
    SourceReceipt,
    SpecimenIdentity,
    SpecimenScope,
    UncommittedEvidenceError,
    UnresolvedDiscordanceError,
    analyze_multisite_call_sharing,
    assemble_vaxrank_inputs,
    benchmark_partitioned_vs_serial_export,
    compute_binomial_detection_power,
    export_longitudinal_to_vaxrank,
    normalize_genomic_target,
    normalize_sorted_fraction,
    resolve_specimen_aliquot_purity,
    run_holistic_sleuth,
)


def _receipt(
    run_id: str = "run_001",
    stage_id: str = "mutect2",
    uri: str = "s3://bucket/run_001/out.vcf.gz",
    *,
    committed: bool = True,
    status: str = "committed",
    sha256: str = "sha256:" + "a" * 64,
    attempt_id: str = "attempt-1",
    generated_at: str = "2026-12-20T00:00:00Z",
) -> RunReceipt:
    return RunReceipt(
        run_id=run_id,
        stage_id=stage_id,
        uri=uri,
        committed=committed,
        status=status,
        sha256=sha256,
        tool_name="mutect2",
        tool_version="4.5.0",
        attempt_id=attempt_id,
        generated_at=generated_at,
    )


def _dna_purity(
    estimate_id: str,
    *,
    patient_id: str = "PT001",
    specimen_id: str = "SPEC_T0_R1",
    aliquot_id: str = "ALQ_DNA_1",
    fraction: str = "unsorted",
    timepoint: str = "T0",
    region: str = "R1",
    value: float = 0.70,
    lower: float | None = None,
    upper: float | None = None,
    with_interval: bool = True,
    method: str = "purple",
) -> PurityEstimate:
    lo = max(0.0, round(value - 0.05, 4)) if (with_interval and lower is None) else lower
    hi = min(1.0, round(value + 0.05, 4)) if (with_interval and upper is None) else upper
    unc = (
        PurityUncertainty(
            status="interval",
            lower=lo,
            upper=hi,
            interval_type="model_range",
            is_calibrated_ci=False,
        )
        if (with_interval and lo is not None and hi is not None)
        else PurityUncertainty(status="point_only_unquantified")
    )
    return PurityEstimate(
        estimate_id=estimate_id,
        specimen=SpecimenIdentity(
            specimen_id=specimen_id,
            aliquot_id=aliquot_id,
            fraction=fraction,
            collection_timepoint=timepoint,
            anatomic_region=region,
            patient_id=patient_id,
        ),
        assay="dna_wgs",
        modality="dna",
        quantity="dna_tumor_cell_fraction",
        units="fraction_of_cells",
        point_estimate=value,
        uncertainty=unc,
        method=PurityMethod(name=method, version="4.0.2"),
        qc=PurityQC(status="pass"),
        source=SourceReceipt(uri=f"s3://bucket/{estimate_id}.tsv", format="purple.purity.tsv"),
    )


def _rna_purity(
    estimate_id: str,
    *,
    patient_id: str = "PT001",
    specimen_id: str = "SPEC_T0_R1",
    aliquot_id: str = "ALQ_RNA_1",
    fraction: str = "unsorted",
    timepoint: str = "T0",
    region: str = "R1",
    value: float = 0.44,
    lower: float = 0.31,
    upper: float = 0.58,
) -> PurityEstimate:
    return PurityEstimate(
        estimate_id=estimate_id,
        specimen=SpecimenIdentity(
            specimen_id=specimen_id,
            aliquot_id=aliquot_id,
            fraction=fraction,
            collection_timepoint=timepoint,
            anatomic_region=region,
            patient_id=patient_id,
        ),
        assay="rna_bulk",
        modality="rna",
        quantity="rna_tumor_content_estimate",
        units="fraction_of_rna_reference_calibrated",
        point_estimate=value,
        uncertainty=PurityUncertainty(
            status="interval",
            lower=lower,
            upper=upper,
            interval_type="method_spread",
            is_calibrated_ci=False,
        ),
        method=PurityMethod(name="trufflepig", version="0.14.0"),
        qc=PurityQC(status="pass"),
        source=SourceReceipt(uri=f"s3://bucket/{estimate_id}.json", format="trufflepig.json"),
    )


def test_identity_normalization_unknown_refusal_cross_patient_ref_mismatch_and_uncommitted(tmp_path):
    # Target normalization collapses chr prefixes and trims shared allele bases
    norm_id, c, p, r, a = normalize_genomic_target("chr7", 140753336, "AT", "TT")
    assert (norm_id, c, p, r, a) == ("7:140753336:A:T", "7", 140753336, "A", "T")
    assert normalize_sorted_fraction("unsorted_bulk") == "unsorted"
    assert normalize_sorted_fraction("EpCAM_Flow_Sorted_Tumor") == "epcam_flow_sorted_tumor"

    # Refuse unknown identity values
    for bad_token in ("", "unknown", "N/A", "unspecified", "."):
        with pytest.raises(LongitudinalIdentityError):
            SpecimenScope(
                patient_id=bad_token,
                reference_build="GRCh38",
                timepoint_id="T0",
                timepoint_index=0,
                region_id="R1",
                specimen_id="S1",
                aliquot_id="A1",
                library_id="L1",
                pipeline_group="mutect2_wgs",
            )
        with pytest.raises(LongitudinalIdentityError):
            SpecimenScope(
                patient_id="PT001",
                reference_build="GRCh38",
                timepoint_id="T0",
                timepoint_index=0,
                region_id="R1",
                specimen_id="S1",
                aliquot_id=bad_token,
                library_id="L1",
                pipeline_group="mutect2_wgs",
            )

    scope_ok = SpecimenScope(
        patient_id="PT001",
        reference_build="hg38",
        timepoint_id="T0",
        timepoint_index=0,
        region_id="R1",
        specimen_id="SPEC_1",
        aliquot_id="ALQ_1",
        library_id="LIB_1",
        pipeline_group="mutect2_wgs",
    )
    assert scope_ok.reference_build == "GRCh38"

    # Uncommitted evidence is refused by default and skipped/counted when on_uncommitted='skip'
    item_committed = LongitudinalEvidenceItem(
        scope=scope_ok,
        target_id="chr7:140753336:A>T",
        run_receipt=_receipt(run_id="run_ok", committed=True),
        ref_count=55,
        alt_count=45,
        depth=100,
    )
    item_uncommitted = LongitudinalEvidenceItem(
        scope=scope_ok,
        target_id="chr12:25245350:C:A",
        run_receipt=_receipt(run_id="run_staged", committed=False, status="staged"),
        ref_count=60,
        alt_count=40,
        depth=100,
    )
    with pytest.raises(UncommittedEvidenceError):
        export_longitudinal_to_vaxrank([item_committed, item_uncommitted], tmp_path / "uncomm_err")

    res_skip = export_longitudinal_to_vaxrank(
        [item_committed, item_uncommitted],
        tmp_path / "uncomm_skip",
        on_uncommitted="skip",
    )
    assert res_skip.metrics.uncommitted_rejected == 1
    assert len(res_skip.observations) == 1
    assert res_skip.observations[0]["target_id"] == "7:140753336:A:T"

    # Cross-patient rejection on observations
    scope_other_pt = SpecimenScope(
        patient_id="PT002",
        reference_build="GRCh38",
        timepoint_id="T0",
        timepoint_index=0,
        region_id="R1",
        specimen_id="SPEC_2",
        aliquot_id="ALQ_2",
        library_id="LIB_2",
        pipeline_group="mutect2_wgs",
    )
    item_other_pt = LongitudinalEvidenceItem(
        scope=scope_other_pt,
        target_id="7:140753336:A:T",
        run_receipt=_receipt(run_id="run_pt2"),
        alt_count=20,
        depth=80,
    )
    with pytest.raises(CrossPatientError):
        export_longitudinal_to_vaxrank([item_committed, item_other_pt], tmp_path / "cross_pt")

    # Cross-patient rejection on purity input
    wrong_pt_purity = _dna_purity("p_wrong", patient_id="PT999", specimen_id="SPEC_1", aliquot_id="ALQ_1")
    with pytest.raises(CrossPatientError):
        export_longitudinal_to_vaxrank([item_committed], tmp_path / "cross_pt_purity", purity_inputs=[wrong_pt_purity])

    # Unknown identity on purity record refused (missing patient_id)
    anon_purity = PurityEstimate(
        estimate_id="p_anon",
        specimen=SpecimenIdentity(specimen_id="SPEC_1", aliquot_id="ALQ_1", collection_timepoint="T0", anatomic_region="R1"),
        assay="dna_wgs",
        quantity="dna_tumor_cell_fraction",
        units="fraction_of_cells",
        point_estimate=0.65,
        uncertainty=PurityUncertainty(status="point_only_unquantified"),
        method=PurityMethod(name="purple"),
    )
    with pytest.raises(LongitudinalIdentityError):
        export_longitudinal_to_vaxrank([item_committed], tmp_path / "anon_purity", purity_inputs=[anon_purity])

    # Reference build mismatch refused
    scope_grch37 = SpecimenScope(
        patient_id="PT001",
        reference_build="hg19",
        timepoint_id="T0",
        timepoint_index=0,
        region_id="R1",
        specimen_id="SPEC_1",
        aliquot_id="ALQ_1",
        library_id="LIB_37",
        pipeline_group="mutect2_wgs",
    )
    item_grch37 = LongitudinalEvidenceItem(
        scope=scope_grch37,
        target_id="7:140453136:A:T",
        run_receipt=_receipt(run_id="run_37"),
        alt_count=30,
        depth=80,
    )
    with pytest.raises(ReferenceBuildMismatchError):
        export_longitudinal_to_vaxrank([item_committed, item_grch37], tmp_path / "ref_mismatch")


def test_duplicate_reruns_collapse_without_double_counting_while_preserving_distinct_materials(tmp_path):
    purity = _dna_purity("purple_s1", specimen_id="SPEC_1", aliquot_id="ALQ_1", value=0.68)

    # Two technical reruns of the EXACT same prepared molecules & pipeline group
    base_scope = SpecimenScope(
        patient_id="PT001",
        reference_build="GRCh38",
        timepoint_id="T0",
        timepoint_index=0,
        region_id="R1",
        specimen_id="SPEC_1",
        aliquot_id="ALQ_1",
        sorted_fraction="unsorted",
        library_id="LIB_WGS_A",
        pipeline_group="mutect2_wgs",
        matched_normal_id="NORM_BLOOD",
    )
    rerun_1 = LongitudinalEvidenceItem(
        scope=base_scope,
        target_id="chr7:140753336:A:T",
        run_receipt=_receipt(run_id="run_1", attempt_id="attempt-1", sha256="sha256:" + "1" * 64),
        ref_count=66,
        alt_count=34,
        depth=100,
    )
    rerun_2 = LongitudinalEvidenceItem(
        scope=base_scope,
        target_id="7:140753336:AT:TT",  # normalizes to the exact same target!
        run_receipt=_receipt(run_id="run_2", attempt_id="attempt-2", sha256="sha256:" + "2" * 64),
        ref_count=66,
        alt_count=34,
        depth=100,
    )

    # Distinct library on same aliquot -> MUST be preserved separately
    distinct_lib_scope = SpecimenScope(
        patient_id="PT001",
        reference_build="GRCh38",
        timepoint_id="T0",
        timepoint_index=0,
        region_id="R1",
        specimen_id="SPEC_1",
        aliquot_id="ALQ_1",
        sorted_fraction="unsorted",
        library_id="LIB_WGS_B",
        pipeline_group="mutect2_wgs",
        matched_normal_id="NORM_BLOOD",
    )
    distinct_lib = LongitudinalEvidenceItem(
        scope=distinct_lib_scope,
        target_id="7:140753336:A:T",
        run_receipt=_receipt(run_id="run_lib_b"),
        ref_count=62,
        alt_count=38,
        depth=100,
    )

    # Distinct matched normal on same tumor library -> MUST be preserved separately
    distinct_norm_scope = SpecimenScope(
        patient_id="PT001",
        reference_build="GRCh38",
        timepoint_id="T0",
        timepoint_index=0,
        region_id="R1",
        specimen_id="SPEC_1",
        aliquot_id="ALQ_1",
        sorted_fraction="unsorted",
        library_id="LIB_WGS_A",
        pipeline_group="mutect2_wgs",
        matched_normal_id="NORM_SKIN",
    )
    distinct_norm = LongitudinalEvidenceItem(
        scope=distinct_norm_scope,
        target_id="7:140753336:A:T",
        run_receipt=_receipt(run_id="run_norm_skin"),
        ref_count=67,
        alt_count=33,
        depth=100,
    )

    # Discordant reruns on a second variant -> MUST emit state='discordant'
    disc_r1 = LongitudinalEvidenceItem(
        scope=base_scope,
        target_id="12:25245350:C:A",
        run_receipt=_receipt(run_id="run_d1"),
        ref_count=70,
        alt_count=30,
        depth=100,
    )
    disc_r2 = LongitudinalEvidenceItem(
        scope=base_scope,
        target_id="12:25245350:C:A",
        run_receipt=_receipt(run_id="run_d2"),
        ref_count=100,
        alt_count=0,
        depth=100,
    )

    res = export_longitudinal_to_vaxrank(
        [rerun_1, rerun_2, distinct_lib, distinct_norm, disc_r1, disc_r2],
        tmp_path / "dedup_out",
        purity_inputs=[purity],
    )
    assert res.metrics.reruns_collapsed == 2
    assert len(res.observations) == 4  # 3 for BRAF (collapsed A+blood, B+blood, A+skin) + 1 discordant KRAS

    braf_obs = [o for o in res.observations if o["target_id"] == "7:140753336:A:T"]
    assert len(braf_obs) == 3
    collapsed_a = next(
        o for o in braf_obs
        if o["library_id"] == "LIB_WGS_A" and o["metadata"]["matched_normal_id"] == "NORM_BLOOD"
    )
    # Never double-counted: alt_count stays 34 and depth stays 100 (NOT 68 / 200!)
    assert collapsed_a["numerator"] == 34.0
    assert collapsed_a["denominator"] == 100.0
    assert collapsed_a["metadata"]["alt_count"] == 34
    assert collapsed_a["metadata"]["depth"] == 100
    assert collapsed_a["metadata"]["collapsed_rerun_count"] == 2
    assert len(collapsed_a["metadata"]["run_receipts"]) == 2
    assert collapsed_a["explicit_state"] == OBS_STATE_DETECTED
    assert collapsed_a["value"] is not None and collapsed_a["value"] > 0.85

    kras_obs = [o for o in res.observations if o["target_id"] == "12:25245350:C:A"]
    assert len(kras_obs) == 1
    assert kras_obs[0]["explicit_state"] == OBS_STATE_DISCORDANT
    assert kras_obs[0]["value"] is None
    assert any(d.kind == "same_molecule_rerun_discordance" for d in res.discordant_estimates)


def test_two_regions_symmetric_explicit_visit_ordering_missing_visit_and_no_purity_averaging(tmp_path):
    # Visit order is explicitly ("baseline", 0) -> ("on_treatment", 1 [MISSING]) -> ("relapse", 2)
    # Note: alphabetically "baseline" < "on_treatment" < "relapse", so test non-alphabetical names too:
    # ("T2_first", 0), ("T1_mid_missing", 1), ("T10_latest", 2) — lexicographical sort would get this WRONG!
    pur_t2_r1 = _dna_purity(
        "p_t2_r1", specimen_id="SPEC_A", aliquot_id="ALQ_A", timepoint="T2_first", region="region_beta", value=0.80
    )
    pur_t2_r2 = _dna_purity(
        "p_t2_r2", specimen_id="SPEC_B", aliquot_id="ALQ_B", timepoint="T2_first", region="region_alpha", value=0.40
    )
    pur_t10 = _dna_purity(
        "p_t10", specimen_id="SPEC_C", aliquot_id="ALQ_C", timepoint="T10_latest", region="region_alpha", value=0.30
    )

    item_r_beta = LongitudinalEvidenceItem(
        scope=SpecimenScope(
            patient_id="PT001",
            reference_build="GRCh38",
            timepoint_id="T2_first",
            timepoint_index=0,
            region_id="region_beta",
            specimen_id="SPEC_A",
            aliquot_id="ALQ_A",
            library_id="LIB_A",
            pipeline_group="purple_wgs",
        ),
        target_id="7:140753336:A:T",
        run_receipt=_receipt(run_id="run_a"),
        ref_count=60,
        alt_count=40,
        depth=100,
    )
    item_r_alpha = LongitudinalEvidenceItem(
        scope=SpecimenScope(
            patient_id="PT001",
            reference_build="GRCh38",
            timepoint_id="T2_first",
            timepoint_index=0,
            region_id="region_alpha",
            specimen_id="SPEC_B",
            aliquot_id="ALQ_B",
            library_id="LIB_B",
            pipeline_group="purple_wgs",
        ),
        target_id="7:140753336:A:T",
        run_receipt=_receipt(run_id="run_b"),
        ref_count=80,
        alt_count=20,
        depth=100,
    )
    item_t10 = LongitudinalEvidenceItem(
        scope=SpecimenScope(
            patient_id="PT001",
            reference_build="GRCh38",
            timepoint_id="T10_latest",
            timepoint_index=2,
            region_id="region_alpha",
            specimen_id="SPEC_C",
            aliquot_id="ALQ_C",
            library_id="LIB_C",
            pipeline_group="purple_wgs",
        ),
        target_id="7:140753336:A:T",
        run_receipt=_receipt(run_id="run_c"),
        ref_count=85,
        alt_count=15,
        depth=100,
    )

    expected_visits = [("T2_first", 0), ("T1_mid_missing", 1), ("T10_latest", 2)]
    res_ab = export_longitudinal_to_vaxrank(
        [item_r_beta, item_r_alpha, item_t10],
        tmp_path / "order_ab",
        purity_inputs=[pur_t2_r1, pur_t2_r2, pur_t10],
        expected_visits=expected_visits,
    )
    res_ba = export_longitudinal_to_vaxrank(
        [item_t10, item_r_alpha, item_r_beta],
        tmp_path / "order_ba",
        purity_inputs=[pur_t10, pur_t2_r2, pur_t2_r1],
        expected_visits=expected_visits,
    )

    # Symmetric region aggregation: order of input regions/visits does not change output!
    assert res_ab.observations == res_ba.observations
    assert res_ab.visit_summaries == res_ba.visit_summaries
    assert res_ab.ordered_timepoints == (("T2_first", 0), ("T1_mid_missing", 1), ("T10_latest", 2))

    visits = res_ab.visit_summaries[0]["visits"]
    assert [v["timepoint_id"] for v in visits] == ["T2_first", "T1_mid_missing", "T10_latest"]
    assert visits[0]["regions_sampled"] == 2
    assert visits[0]["regions_detected"] == 2
    assert visits[0]["region_fraction_detected"] == 1.0
    # Missing middle visit is preserved as unassessed (never dropped, never 0 / below threshold)
    assert visits[1]["missing_visit"] is True
    assert visits[1]["visit_state"] == OBS_STATE_UNASSESSED
    # Latest visit T10_latest retains its own purity (0.30), never averaged with T2_first (0.80/0.40)!
    assert visits[2]["visit_state"] == OBS_STATE_DETECTED
    assert res_ab.qc_summary["purity_averaged_across_visits"] is False
    purities_by_spec = {p["specimen_id"]: p["selected_purity"] for p in res_ab.purity_by_specimen}
    assert purities_by_spec == {"SPEC_A": 0.80, "SPEC_B": 0.40, "SPEC_C": 0.30}

    # Conflicting visit order (same label with two indices, or two labels with same index) refused
    item_bad_order = LongitudinalEvidenceItem(
        scope=SpecimenScope(
            patient_id="PT001",
            reference_build="GRCh38",
            timepoint_id="T10_latest",
            timepoint_index=99,
            region_id="region_alpha",
            specimen_id="SPEC_D",
            aliquot_id="ALQ_D",
            library_id="LIB_D",
            pipeline_group="purple_wgs",
        ),
        target_id="7:140753336:A:T",
        run_receipt=_receipt(run_id="run_bad_tp"),
        alt_count=10,
        depth=50,
    )
    with pytest.raises(LongitudinalIdentityError, match="Conflicting timepoint_index"):
        export_longitudinal_to_vaxrank([item_t10, item_bad_order], tmp_path / "bad_order")


def test_sorted_aliquots_discordant_same_aliquot_purity_and_opt_in_rna_proxy(tmp_path):
    # 1. Sorted vs unsorted aliquots of the same specimen/region: enriched fraction detects low-CCF variant
    pur_unsorted = _dna_purity(
        "p_unsorted", specimen_id="SPEC_SORT", aliquot_id="ALQ_BULK", fraction="unsorted_bulk", value=0.30
    )
    pur_sorted = _dna_purity(
        "p_sorted", specimen_id="SPEC_SORT", aliquot_id="ALQ_EPCAM", fraction="epcam_flow_sorted_tumor", value=0.88
    )
    obs_unsorted = LongitudinalEvidenceItem(
        scope=SpecimenScope(
            patient_id="PT001",
            reference_build="GRCh38",
            timepoint_id="T0",
            timepoint_index=0,
            region_id="R1",
            specimen_id="SPEC_SORT",
            aliquot_id="ALQ_BULK",
            sorted_fraction="unsorted_bulk",
            library_id="LIB_BULK",
            pipeline_group="mutect2_wgs",
        ),
        target_id="7:140753336:A:T",
        run_receipt=_receipt(run_id="run_bulk"),
        ref_count=80,
        alt_count=0,
        depth=80,
    )
    obs_sorted = LongitudinalEvidenceItem(
        scope=SpecimenScope(
            patient_id="PT001",
            reference_build="GRCh38",
            timepoint_id="T0",
            timepoint_index=0,
            region_id="R1",
            specimen_id="SPEC_SORT",
            aliquot_id="ALQ_EPCAM",
            sorted_fraction="epcam_flow_sorted_tumor",
            library_id="LIB_EPCAM",
            pipeline_group="mutect2_wgs",
        ),
        target_id="7:140753336:A:T",
        run_receipt=_receipt(run_id="run_epcam"),
        ref_count=56,
        alt_count=44,
        depth=100,
    )
    res_sorted = export_longitudinal_to_vaxrank(
        [obs_unsorted, obs_sorted],
        tmp_path / "sorted_out",
        purity_inputs=[pur_unsorted, pur_sorted],
    )
    assert len(res_sorted.clonality_input_paths) == 2
    reg_summary = res_sorted.visit_summaries[0]["visits"][0]["regions"][0]
    assert reg_summary["state"] == OBS_STATE_DETECTED
    assert reg_summary["resolution_rule"] == "detected_in_enriched_fraction_only"

    # 2. Discordant same-aliquot DNA purity estimates: retained & requires explicit resolution
    p_purple = _dna_purity("purple_d", specimen_id="SPEC_D", aliquot_id="ALQ_D", value=0.78, method="purple")
    p_facets = _dna_purity("facets_d", specimen_id="SPEC_D", aliquot_id="ALQ_D", value=0.40, with_interval=False, method="facets")
    item_d = LongitudinalEvidenceItem(
        scope=SpecimenScope(
            patient_id="PT001",
            reference_build="GRCh38",
            timepoint_id="T0",
            timepoint_index=0,
            region_id="R1",
            specimen_id="SPEC_D",
            aliquot_id="ALQ_D",
            library_id="LIB_D",
            pipeline_group="mutect2_wgs",
        ),
        target_id="7:140753336:A:T",
        run_receipt=_receipt(run_id="run_d"),
        ref_count=70,
        alt_count=30,
        depth=100,
    )
    # Strict mode raises UnresolvedDiscordanceError
    with pytest.raises(UnresolvedDiscordanceError):
        export_longitudinal_to_vaxrank(
            [item_d],
            tmp_path / "disc_strict",
            purity_inputs=[p_purple, p_facets],
            strict_unresolved_discordance=True,
        )

    # Non-strict default retains competing estimates, refuses averaging, withholds CCF (presence-only)
    res_unres = export_longitudinal_to_vaxrank(
        [item_d],
        tmp_path / "disc_unres",
        purity_inputs=[p_purple, p_facets],
    )
    assert len(res_unres.discordant_estimates) == 1
    assert res_unres.discordant_estimates[0].resolved is False
    assert set(res_unres.discordant_estimates[0].competing_ids) == {"purple_d", "facets_d"}
    assert res_unres.observations[0]["value"] is None
    assert res_unres.observations[0]["presence_only_ccf_unknown"] is True
    assert "unresolved_same_aliquot_purity_discordance" in res_unres.observations[0]["metadata"]["qc_flags"]

    # Explicit resolution selects specified estimate while retaining competing estimates
    res_explicit = export_longitudinal_to_vaxrank(
        [item_d],
        tmp_path / "disc_resolved",
        purity_inputs=[p_purple, p_facets],
        purity_resolutions={
            "SPEC_D:ALQ_D": PurityResolution(
                policy="explicit_estimate_id",
                selected_estimate_id="purple_d",
                reason="Verified against AMBER BAF and pathology cellularity",
                resolved_by="tumor_board_reviewer",
            )
        },
    )
    assert res_explicit.discordant_estimates[0].resolved is True
    assert res_explicit.discordant_estimates[0].selected_id == "purple_d"
    assert set(res_explicit.discordant_estimates[0].competing_ids) == {"purple_d", "facets_d"}
    assert res_explicit.observations[0]["metadata"]["purity_value"] == pytest.approx(0.78)
    assert res_explicit.observations[0]["value"] is not None

    # Precedence resolution also retains competing estimates
    res_prec = export_longitudinal_to_vaxrank(
        [item_d],
        tmp_path / "disc_prec",
        purity_inputs=[p_purple, p_facets],
        purity_resolutions={
            "SPEC_D:ALQ_D": PurityResolution(
                policy="precedence",
                preferred_dna_methods=("facets", "purple"),
                reason="Clinical protocol prioritizes FACETS on WES panel",
            )
        },
    )
    assert res_prec.discordant_estimates[0].resolved is True
    assert res_prec.discordant_estimates[0].selected_id == "facets_d"
    assert res_prec.observations[0]["metadata"]["purity_value"] == pytest.approx(0.40)

    # Same-aliquot cross-pipeline discordance (two distinct pipeline_groups disagree on the same library)
    item_d_alt_pipe = LongitudinalEvidenceItem(
        scope=SpecimenScope(
            patient_id="PT001",
            reference_build="GRCh38",
            timepoint_id="T0",
            timepoint_index=0,
            region_id="R1",
            specimen_id="SPEC_D",
            aliquot_id="ALQ_D",
            library_id="LIB_D",
            pipeline_group="strelka2_wgs",
        ),
        target_id="7:140753336:A:T",
        run_receipt=_receipt(run_id="run_strelka_zero"),
        ref_count=100,
        alt_count=0,
        depth=100,
    )
    res_pipe_disc = export_longitudinal_to_vaxrank(
        [item_d, item_d_alt_pipe],
        tmp_path / "disc_pipe",
        purity_inputs=[p_purple],
    )
    assert any(d.kind == "same_aliquot_pipeline_discordance" for d in res_pipe_disc.discordant_estimates)
    assert res_pipe_disc.visit_summaries[0]["visits"][0]["visit_state"] == OBS_STATE_DISCORDANT

    # 3. RNA purity proxy is strictly opt-in
    p_rna = _rna_purity("tp_rna_1", specimen_id="SPEC_RNA", aliquot_id="ALQ_RNA_ONLY", value=0.44)
    item_rna_only = LongitudinalEvidenceItem(
        scope=SpecimenScope(
            patient_id="PT001",
            reference_build="GRCh38",
            timepoint_id="T0",
            timepoint_index=0,
            region_id="R1",
            specimen_id="SPEC_RNA",
            aliquot_id="ALQ_DNA_NO_PURITY",
            library_id="LIB_DNA_NP",
            pipeline_group="mutect2_wgs",
        ),
        target_id="7:140753336:A:T",
        run_receipt=_receipt(run_id="run_rna_np"),
        ref_count=80,
        alt_count=20,
        depth=100,
    )
    res_no_proxy = export_longitudinal_to_vaxrank(
        [item_rna_only], tmp_path / "rna_no_optin", purity_inputs=[p_rna]
    )
    assert res_no_proxy.observations[0]["metadata"]["purity_status"] == "rna_proxy_requires_opt_in"
    assert res_no_proxy.observations[0]["metadata"]["purity_value"] is None
    assert res_no_proxy.observations[0]["value"] is None
    assert res_no_proxy.observations[0]["presence_only_ccf_unknown"] is True

    res_optin = export_longitudinal_to_vaxrank(
        [item_rna_only],
        tmp_path / "rna_optin",
        purity_inputs=[p_rna],
        allow_rna_proxy=True,
        rna_proxy_reason="WGS CN fit unavailable",
    )
    assert res_optin.observations[0]["metadata"]["purity_modality"] == "rna_proxy"
    assert res_optin.observations[0]["metadata"]["purity_allow_rna_proxy"] is True
    assert res_optin.observations[0]["value"] is not None
    assert "rna_purity_proxy_used" in res_optin.observations[0]["metadata"]["qc_flags"]

    # Direct helper check
    rp_direct = resolve_specimen_aliquot_purity(
        ("PT001", "SPEC_RNA", "ALQ_DNA_NO_PURITY", "unsorted", "T0", "R1"),
        [p_rna],
        resolution=PurityResolution(allow_rna_proxy=False),
    )
    assert rp_direct.status == "rna_proxy_requires_opt_in"
    assert rp_direct.selected is None


def test_inadequate_latest_coverage_absent_vcf_states_and_mt_boundary(tmp_path):
    assert compute_binomial_detection_power(100, target_vaf=0.05, min_alt_reads=2) > 0.95
    assert compute_binomial_detection_power(5, target_vaf=0.05, min_alt_reads=2) < 0.05

    pur_t0 = _dna_purity("p0", specimen_id="SPEC_T0", aliquot_id="ALQ_T0", timepoint="T0", region="R1", value=0.65)
    pur_t1 = _dna_purity("p1", specimen_id="SPEC_T1", aliquot_id="ALQ_T1", timepoint="T1", region="R1", value=0.60)
    scope_t0 = SpecimenScope(
        patient_id="PT001", reference_build="GRCh38", timepoint_id="T0", timepoint_index=0,
        region_id="R1", specimen_id="SPEC_T0", aliquot_id="ALQ_T0", library_id="L0", pipeline_group="mutect2_wgs",
    )
    scope_t1 = SpecimenScope(
        patient_id="PT001", reference_build="GRCh38", timepoint_id="T1", timepoint_index=1,
        region_id="R1", specimen_id="SPEC_T1", aliquot_id="ALQ_T1", library_id="L1", pipeline_group="mutect2_wgs",
    )

    # Variant 1: detected at T0, inadequate coverage at T1 (depth=6 < 20) -> MUST be unassessed even if hinted below_threshold
    v1_t0 = LongitudinalEvidenceItem(scope=scope_t0, target_id="7:140753336:A:T", run_receipt=_receipt("r0"), ref_count=65, alt_count=35, depth=100)
    v1_t1 = LongitudinalEvidenceItem(
        scope=scope_t1, target_id="7:140753336:A:T", run_receipt=_receipt("r1"),
        ref_count=6, alt_count=0, depth=6, explicit_state=OBS_STATE_BELOW_THRESHOLD,
    )
    # Variant 2: detected at T0, absent VCF entry at T1 -> MUST be unassessed (absent VCF != absence!)
    v2_t0 = LongitudinalEvidenceItem(scope=scope_t0, target_id="12:25245350:C:A", run_receipt=_receipt("r2"), ref_count=70, alt_count=30, depth=100)
    v2_t1 = LongitudinalEvidenceItem(
        scope=scope_t1, target_id="12:25245350:C:A", run_receipt=_receipt("r3"),
        vcf_only_absent=True, explicit_state=OBS_STATE_BELOW_THRESHOLD,
    )
    # Variant 3: detected at T0, adequately powered measured zero at T1 (depth=80 >= 20) -> assessed_below_threshold
    v3_t0 = LongitudinalEvidenceItem(scope=scope_t0, target_id="17:7674220:C:T", run_receipt=_receipt("r4"), ref_count=60, alt_count=40, depth=100)
    v3_t1 = LongitudinalEvidenceItem(
        scope=scope_t1, target_id="17:7674220:C:T", run_receipt=_receipt("r5"),
        ref_count=80, alt_count=0, depth=80,
    )
    # Variant 4: mitochondrial variant -> refuses nuclear diploid CCF
    v4_mt = LongitudinalEvidenceItem(
        scope=scope_t0, target_id="chrM:1234:A:G", run_receipt=_receipt("r6"),
        ref_count=30, alt_count=70, depth=100, mt_heteroplasmy_tumor=0.70, value=0.70,
    )

    res = export_longitudinal_to_vaxrank(
        [v1_t0, v1_t1, v2_t0, v2_t1, v3_t0, v3_t1, v4_mt],
        tmp_path / "states_out",
        purity_inputs=[pur_t0, pur_t1],
    )

    by_target_tp = {(o["target_id"], o["timepoint"]): o for o in res.observations}
    assert by_target_tp[("7:140753336:A:T", "T0")]["explicit_state"] == OBS_STATE_DETECTED
    assert by_target_tp[("7:140753336:A:T", "T1")]["explicit_state"] == OBS_STATE_UNASSESSED
    assert by_target_tp[("7:140753336:A:T", "T1")]["adequately_powered"] is False
    assert "inadequate_coverage_or_power" in by_target_tp[("7:140753336:A:T", "T1")]["metadata"]["qc_flags"]

    assert by_target_tp[("12:25245350:C:A", "T1")]["explicit_state"] == OBS_STATE_UNASSESSED
    assert "absent_vcf_entry_unassessed" in by_target_tp[("12:25245350:C:A", "T1")]["metadata"]["qc_flags"]

    assert by_target_tp[("17:7674220:C:T", "T1")]["explicit_state"] == OBS_STATE_BELOW_THRESHOLD
    assert by_target_tp[("17:7674220:C:T", "T1")]["adequately_powered"] is True

    assert by_target_tp[("MT:1234:A:G", "T0")]["measurement_type"] == "heteroplasmy"
    assert by_target_tp[("MT:1234:A:G", "T0")]["metadata"]["compartment"] == "mitochondrial"

    # TSV export is valid and preserves states, counts, power, QC
    assert res.longitudinal_observations_tsv_path is not None
    with open(res.longitudinal_observations_tsv_path, encoding="utf-8") as fh:
        tsv_rows = list(csv.DictReader(fh, delimiter="\t"))
    assert len(tsv_rows) == len(res.observations)
    assert all(r["explicit_state"] in VALID_OBS_STATES for r in tsv_rows)


def test_assemble_emits_repeatable_clonality_inputs_and_longitudinal_observations_and_rejects_cross_patient(tmp_path):
    run_dir = tmp_path / "patient_run"
    pur_t0 = _dna_purity("p0", patient_id="PT_ASM", specimen_id="SPEC_T0", aliquot_id="ALQ_T0", timepoint="T0", region="R1", value=0.72)
    pur_t1 = _dna_purity("p1", patient_id="PT_ASM", specimen_id="SPEC_T1", aliquot_id="ALQ_T1", timepoint="T1", region="R2", value=0.45)

    items = [
        LongitudinalEvidenceItem(
            scope=SpecimenScope(
                patient_id="PT_ASM", reference_build="GRCh38", timepoint_id="T0", timepoint_index=0,
                region_id="R1", specimen_id="SPEC_T0", aliquot_id="ALQ_T0", library_id="L0", pipeline_group="purple_wgs",
            ),
            target_id="7:140753336:A:T", run_receipt=_receipt("r0"), ref_count=64, alt_count=36, depth=100,
        ),
        LongitudinalEvidenceItem(
            scope=SpecimenScope(
                patient_id="PT_ASM", reference_build="GRCh38", timepoint_id="T1", timepoint_index=1,
                region_id="R2", specimen_id="SPEC_T1", aliquot_id="ALQ_T1", library_id="L1", pipeline_group="purple_wgs",
            ),
            target_id="7:140753336:A:T", run_receipt=_receipt("r1"), ref_count=78, alt_count=22, depth=100,
        ),
    ]
    export_longitudinal_to_vaxrank(items, run_dir, purity_inputs=[pur_t0, pur_t1])

    assembled = assemble_vaxrank_inputs(run_dir, sample="PT_ASM", patient_id="PT_ASM")
    assert len(assembled.clonality_input_paths) == 2
    assert len(assembled.longitudinal_observations_paths) == 1
    assert assembled.longitudinal_observations_paths[0].endswith(".json")
    assert len(assembled.purity_evidence_paths) == 2
    # Multi-visit purity is NEVER averaged into a single global --tumor-purity or --purity-evidence
    assert assembled.tumor_purity is None
    assert "--tumor-purity" not in assembled.recommended_vaxrank_flags
    assert "--purity-evidence" not in assembled.recommended_vaxrank_flags

    flags = list(assembled.recommended_vaxrank_flags)
    clon_flag_vals = [flags[i + 1] for i, tok in enumerate(flags) if tok == "--clonality-input"]
    long_flag_vals = [flags[i + 1] for i, tok in enumerate(flags) if tok == "--longitudinal-observations"]
    assert len(clon_flag_vals) == 2
    assert len(long_flag_vals) == 1

    # Cross-patient rejection in assemble_vaxrank_inputs
    with pytest.raises(CrossPatientError):
        assemble_vaxrank_inputs(run_dir, sample="PT_OTHER", patient_id="PT_OTHER")

    # Dropping a foreign patient's clonality file in the same directory also triggers CrossPatientError
    (run_dir / "clonality" / "foreign.clonality.json").write_text(
        json.dumps({"schema": SCOPED_CLONALITY_INPUT_SCHEMA, "patient_id": "PT_FOREIGN", "records": []}),
        encoding="utf-8",
    )
    with pytest.raises(CrossPatientError):
        assemble_vaxrank_inputs(run_dir, sample="PT_ASM")


def test_sleuth_distinguishes_shared_detection_from_clonal_inference(tmp_path):
    site_a = tmp_path / "site_a.vcf"
    site_b = tmp_path / "site_b.vcf"
    header = "##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tT\n"
    site_a.write_text(
        header
        + "chr7\t140753336\t.\tA\tT\t.\tPASS\t.\tGT:AF:DP\t0/1:0.40:80\n"
        + "chr1\t1000\t.\tC\tG\t.\tPASS\t.\tGT:AF:DP\t0/1:0.20:80\n"
        + "chr1\t2000\t.\tC\tG\t.\tPASS\t.\tGT:AF:DP\t0/1:0.20:80\n"
        + "chr1\t3000\t.\tC\tG\t.\tPASS\t.\tGT:AF:DP\t0/1:0.20:80\n"
        + "chr1\t4000\t.\tC\tG\t.\tPASS\t.\tGT:AF:DP\t0/1:0.20:80\n"
        + "chr1\t5000\t.\tC\tG\t.\tPASS\t.\tGT:AF:DP\t0/1:0.20:80\n",
        encoding="utf-8",
    )
    site_b.write_text(
        header
        + "chr2\t1000\t.\tA\tG\t.\tPASS\t.\tGT:AF:DP\t0/1:0.25:80\n"
        + "chr2\t2000\t.\tA\tG\t.\tPASS\t.\tGT:AF:DP\t0/1:0.25:80\n",
        encoding="utf-8",
    )
    summary, findings = analyze_multisite_call_sharing({"site_a": site_a, "site_b": site_b})
    assert summary["clonal_inference_performed"] is False
    assert summary["shared_all_sites_count"] == 0
    assert any(f.code == "LOW_SITE_CALL_OVERLAP" for f in findings)
    assert not any("TRUNCAL" in f.code for f in findings)

    report = run_holistic_sleuth(sample="PT_QC", site_vcfs={"site_a": site_a, "site_b": site_b})
    md = report.render_markdown()
    assert "Shared Detection" in md
    assert "Shared detection alone cannot establish clonal membership" in md


def test_partitioned_bounded_merge_equivalence_throughput_and_peak_memory(tmp_path):
    # Multi-specimen fixture exercising multiple spills and multi-pass bounded k-way merges
    purities: list[PurityEstimate] = []
    items: list[LongitudinalEvidenceItem] = []

    for s_idx in range(4):
        spec_id = f"SPEC_{s_idx}"
        tp_id = f"T{s_idx % 2}"
        tp_order = s_idx % 2
        reg_id = f"R{s_idx // 2}"
        alq_id = f"ALQ_{s_idx}"
        purities.append(
            _dna_purity(
                f"pur_{s_idx}",
                patient_id="PT_BENCH",
                specimen_id=spec_id,
                aliquot_id=alq_id,
                timepoint=tp_id,
                region=reg_id,
                value=round(0.35 + 0.12 * s_idx, 2),
            )
        )
        scope = SpecimenScope(
            patient_id="PT_BENCH",
            reference_build="GRCh38",
            timepoint_id=tp_id,
            timepoint_index=tp_order,
            region_id=reg_id,
            specimen_id=spec_id,
            aliquot_id=alq_id,
            library_id=f"LIB_{s_idx}",
            pipeline_group="mutect2_wgs",
        )
        for v_idx in range(40):
            pos = 100_000 + v_idx * 100
            alt_c = (v_idx % 25) + 5
            dep = 80
            # Emit 2 duplicate technical reruns per variant in shuffled order
            for attempt in (2, 1):
                items.append(
                    LongitudinalEvidenceItem(
                        scope=scope,
                        target_id=f"chr1:{pos}:A:G",
                        run_receipt=_receipt(
                            run_id=f"run_{s_idx}_{attempt}",
                            attempt_id=f"att-{attempt}",
                            sha256="sha256:" + f"{s_idx}{attempt}" * 32,
                        ),
                        ref_count=dep - alt_c,
                        alt_count=alt_c,
                        depth=dep,
                    )
                )

    # Reverse input stream to ensure merge does not depend on input order
    items_reversed = list(reversed(items))
    bench = benchmark_partitioned_vs_serial_export(
        items_reversed,
        tmp_path / "bench",
        purity_inputs=purities,
        max_buffer_items=12,
        max_merge_fanin=3,
        compute_direct_ccf=True,
    )
    assert bench["equivalent"] is True
    p_metrics = bench["partitioned"]
    s_metrics = bench["serial"]
    assert p_metrics["items_ingested"] == 320
    assert p_metrics["items_emitted"] == 160
    assert p_metrics["reruns_collapsed"] == 160
    assert p_metrics["specimen_partitions"] == 4
    assert p_metrics["spill_files_created"] > 4
    assert p_metrics["merge_passes"] > 4
    assert p_metrics["throughput_items_per_sec"] > 0
    assert p_metrics["peak_memory_bytes"] > 0
    assert s_metrics["items_emitted"] == 160


def _find_offline_vaxrank_runtime() -> tuple[str, str | None] | None:
    """Locate an offline Vaxrank >= 3.140.1 runtime for round-trip verification."""
    if importlib.util.find_spec("vaxrank") is not None:
        return (sys.executable, None)
    candidate_py = Path("/Users/iskander/code/vaxrank/.venv/bin/python")
    candidate_src = Path("/Users/iskander/code/vaxrank-perf-wt")
    if candidate_py.is_file() and (candidate_src / "vaxrank" / "longitudinal_observations.py").is_file():
        return (str(candidate_py), str(candidate_src))
    return None


def test_offline_vaxrank_schema_and_pinned_roundtrip(tmp_path):
    """Build a full multi-visit, multi-region, sorted-aliquot, inadequate-latest-coverage export
    and round-trip it offline through Vaxrank's real readers (and strict schema contract checks)."""
    purities = [
        _dna_purity("p_t0_r1", patient_id="PT_RT", specimen_id="S_T0_R1", aliquot_id="A_T0_R1", timepoint="T0", region="R1", value=0.72),
        _dna_purity("p_t0_r2", patient_id="PT_RT", specimen_id="S_T0_R2", aliquot_id="A_T0_R2", timepoint="T0", region="R2", value=0.60),
        _dna_purity("p_t1_bulk", patient_id="PT_RT", specimen_id="S_T1_R1", aliquot_id="A_T1_BULK", fraction="unsorted", timepoint="T1", region="R1", value=0.25),
        _dna_purity("p_t1_epcam", patient_id="PT_RT", specimen_id="S_T1_R1", aliquot_id="A_T1_EPCAM", fraction="epcam_flow_sorted_tumor", timepoint="T1", region="R1", value=0.85),
        _dna_purity("p_t2_r1", patient_id="PT_RT", specimen_id="S_T2_R1", aliquot_id="A_T2_R1", timepoint="T2", region="R1", value=0.50),
    ]
    s_t0_r1 = SpecimenScope("PT_RT", "GRCh38", "T0", 0, "R1", "S_T0_R1", "A_T0_R1", "L_T0_R1", "purple_wgs")
    s_t0_r2 = SpecimenScope("PT_RT", "GRCh38", "T0", 0, "R2", "S_T0_R2", "A_T0_R2", "L_T0_R2", "purple_wgs")
    s_t1_bulk = SpecimenScope("PT_RT", "GRCh38", "T1", 1, "R1", "S_T1_R1", "A_T1_BULK", "L_T1_BULK", "purple_wgs", sorted_fraction="unsorted_bulk")
    s_t1_epcam = SpecimenScope("PT_RT", "GRCh38", "T1", 1, "R1", "S_T1_R1", "A_T1_EPCAM", "L_T1_EPCAM", "purple_wgs", sorted_fraction="epcam_flow_sorted_tumor")
    s_t2_r1 = SpecimenScope("PT_RT", "GRCh38", "T2", 2, "R1", "S_T2_R1", "A_T2_R1", "L_T2_R1", "purple_wgs")

    items = [
        # Variant A (BRAF): detected across R1 + R2 at T0 (plus duplicate rerun!), enriched-only at T1, detected at T2
        LongitudinalEvidenceItem(scope=s_t0_r1, target_id="chr7:140753336:A:T", run_receipt=_receipt("r1"), ref_count=64, alt_count=36, depth=100),
        LongitudinalEvidenceItem(scope=s_t0_r1, target_id="7:140753336:AT:TT", run_receipt=_receipt("r1_dup"), ref_count=64, alt_count=36, depth=100),
        LongitudinalEvidenceItem(scope=s_t0_r2, target_id="7:140753336:A:T", run_receipt=_receipt("r2"), ref_count=70, alt_count=30, depth=100),
        LongitudinalEvidenceItem(scope=s_t1_bulk, target_id="7:140753336:A:T", run_receipt=_receipt("r3"), ref_count=80, alt_count=0, depth=80),
        LongitudinalEvidenceItem(scope=s_t1_epcam, target_id="7:140753336:A:T", run_receipt=_receipt("r4"), ref_count=58, alt_count=42, depth=100),
        LongitudinalEvidenceItem(scope=s_t2_r1, target_id="7:140753336:A:T", run_receipt=_receipt("r5"), ref_count=75, alt_count=25, depth=100),
        # Variant B (KRAS): detected at T0, inadequate coverage at latest visit T2 (depth=5 < 20) -> latest_unassessed
        LongitudinalEvidenceItem(scope=s_t0_r1, target_id="chr12:25245350:C:A", run_receipt=_receipt("r6"), ref_count=65, alt_count=35, depth=100),
        LongitudinalEvidenceItem(scope=s_t2_r1, target_id="12:25245350:C:A", run_receipt=_receipt("r7"), ref_count=5, alt_count=0, depth=5),
    ]

    res = export_longitudinal_to_vaxrank(
        items,
        tmp_path / "vaxrank_rt",
        purity_inputs=purities,
    )

    # Always-on contract assertions matching Vaxrank's exact AssayObservation + canonical clonality schema
    payload = json.loads(Path(res.longitudinal_observations_json_path).read_text(encoding="utf-8"))
    assert payload["schema"] == LONGITUDINAL_OBSERVATIONS_SCHEMA
    required_obs_keys = {
        "target_id", "assay", "target_resolution", "measurement_type", "patient_id",
        "timepoint", "timepoint_order", "region_id", "specimen_id", "aliquot_id",
        "sorted_fraction", "library_id", "pipeline_group", "source_receipt",
        "value", "numerator", "denominator", "unit", "coverage_or_power",
        "adequately_powered", "threshold", "ci_lower", "ci_upper",
        "explicit_state", "presence_only_ccf_unknown", "uncertainty_notes",
        "minimum_power", "metadata",
    }
    for obs in payload["observations"]:
        assert required_obs_keys <= set(obs.keys())
        assert obs["explicit_state"] in VALID_OBS_STATES
        assert obs["patient_id"] == "PT_RT"

    runtime = _find_offline_vaxrank_runtime()
    if runtime is None:
        pytest.skip("Offline Vaxrank >= 3.140.1 runtime not installed in this environment")

    py_bin, vaxrank_src = runtime
    script = """
import json, sys
from pathlib import Path
src_override = sys.argv[1]
if src_override:
    sys.path.insert(0, src_override)
import vaxrank
from vaxrank.longitudinal_observations import (
    load_longitudinal_observations,
    summarize_observations,
    collect_observations,
)
from vaxrank.clonality import (
    ClonalityBundle,
    detect_and_load_clonality_file,
    merge_clonality_records,
)
from vaxrank.cli.arg_parser import make_vaxrank_arg_parser
from vaxrank.purity_evidence import resolve_purity_evidence

obs_json = sys.argv[2]
obs_tsv = sys.argv[3]
n_clon = int(sys.argv[4])
clon_paths = sys.argv[5 : 5 + n_clon]
purity_paths = sys.argv[5 + n_clon :]

# Verify pinned Vaxrank version >= 3.140.1 offline
ver_str = str(getattr(vaxrank, "__version__", "0.0.0"))
ver_tuple = tuple(int(tok) for tok in ver_str.split(".")[:3] if tok.isdigit())
assert ver_tuple >= (3, 140, 1), f"Expected Vaxrank >= 3.140.1, got {ver_str}"

# Verify Vaxrank CLI arg parser accepts repeatable --clonality-input and --longitudinal-observations
parser = make_vaxrank_arg_parser()
cli_flags = ["--mhc-predictor", "mhcflurry", "--longitudinal-observations", obs_json]
for cp in clon_paths:
    cli_flags.extend(["--clonality-input", cp])
parsed = parser.parse_args(cli_flags)
assert parsed.longitudinal_observations == [obs_json]
assert parsed.clonality_input == clon_paths

# Verify Vaxrank resolves every exported specimen-scoped purity_evidence.json offline
assert len(purity_paths) == 4
for pp in purity_paths:
    raw_p = json.loads(Path(pp).read_text(encoding="utf-8"))
    for est in raw_p["estimates"]:
        resolved_p = resolve_purity_evidence(pp, target_aliquot_id=est["specimen"]["aliquot_id"])
        assert resolved_p.tumor_purity == est["point_estimate"]

obs_from_json = load_longitudinal_observations(obs_json)
obs_from_tsv = load_longitudinal_observations(obs_tsv)
assert len(obs_from_json) == len(obs_from_tsv) == 7

summary = summarize_observations(obs_from_json, patient_id="PT_RT")
assert summary["ordered_timepoints"] == ["T0", "T1", "T2"]
assert summary["latest_scheduled_timepoint"] == "T2"

braf_series = summary["targets"]["7:140753336:A:T"][0]
assert braf_series["trajectory"] == "persistent"
t0_entry = next(t for t in braf_series["timepoints"] if t["timepoint"] == "T0")
assert t0_entry["regions_positive"] == 2
t1_entry = next(t for t in braf_series["timepoints"] if t["timepoint"] == "T1")
r1_t1 = next(r for r in t1_entry["regions"] if r["region_key"] == "R1")
assert r1_t1["state"] == "detected"
assert r1_t1["resolution_rule"] == "detected in an enriched fraction only"

kras_series = summary["targets"]["12:25245350:C:A"][0]
assert kras_series["trajectory"] == "latest_unassessed"

# Cross-patient rejection inside Vaxrank
try:
    summarize_observations(obs_from_json, patient_id="WRONG_PATIENT")
    raise AssertionError("Expected Vaxrank to reject cross-patient observations")
except ValueError as exc:
    assert "patient" in str(exc).lower()

# Repeatable scoped --clonality-input round-trip + collect_observations reconciliation
loaded_maps = [detect_and_load_clonality_file(cp) for cp in clon_paths]
assert len(loaded_maps) == 5
merged = merge_clonality_records(loaded_maps)
assert "7:140753336:A:T" in merged
assert "12:25245350:C:A" in merged
bundle = ClonalityBundle(records=merged)
combined_report = collect_observations([obs_json], None, bundle, "PT_RT")
combined_braf = combined_report["summary"]["targets"]["7:140753336:A:T"][0]
combined_kras = combined_report["summary"]["targets"]["12:25245350:C:A"][0]
assert combined_braf["trajectory"] == "persistent"
assert combined_kras["trajectory"] == "latest_unassessed"

print(json.dumps({
    "vaxrank_version": ver_str,
    "n_obs": len(obs_from_json),
    "n_clon_files": len(loaded_maps),
    "n_purity_files": len(purity_paths),
    "braf_trajectory": combined_braf["trajectory"],
    "kras_trajectory": combined_kras["trajectory"],
}))
"""
    proc = subprocess.run(
        [
            py_bin,
            "-c",
            script,
            vaxrank_src or "",
            res.longitudinal_observations_json_path,
            res.longitudinal_observations_tsv_path or "",
            str(len(res.clonality_input_paths)),
            *res.clonality_input_paths,
            *res.purity_evidence_paths,
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Vaxrank offline round-trip failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    out = json.loads(proc.stdout.strip())
    assert out["braf_trajectory"] == "persistent"
    assert out["kras_trajectory"] == "latest_unassessed"
    assert out["n_clon_files"] == 5
    assert out["n_purity_files"] == 4
