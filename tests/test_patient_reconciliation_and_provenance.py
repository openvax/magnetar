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

"""Tests for provenance-driven consensus (#229) and patient-wide multi-biopsy reconciliation (#218)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from magnetar.assemble import assemble_vaxrank_inputs
from magnetar.consensus import (
    AssayCallsetProvenance,
    classify_assay_platform,
    reconcile_somatic_vcfs,
    reconcile_sv_vcfs,
)
from magnetar.postprocess import (
    PATIENT_RECONCILIATION_SCHEMA,
    SpecimenDirectorySpec,
    reconcile_patient_specimens,
)


def _write_snv_vcf(path: Path, records: list[tuple[str, int, str, str, int, int]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "##fileformat=VCFv4.2",
        '##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">',
        '##FORMAT=<ID=AD,Number=R,Type=Integer,Description="Allelic depths">',
        '##FORMAT=<ID=DP,Number=1,Type=Integer,Description="Read depth">',
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tTUMOR",
    ]
    for chrom, pos, ref, alt, alt_c, dp in records:
        ref_c = max(0, dp - alt_c)
        lines.append(f"{chrom}\t{pos}\t.\t{ref}\t{alt}\t60\tPASS\t.\tGT:AD:DP\t0/1:{ref_c},{alt_c}:{dp}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _write_sv_vcf(path: Path, records: list[tuple[str, int, str, str, str, str]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "##fileformat=VCFv4.3",
        '##INFO=<ID=SVTYPE,Number=1,Type=String,Description="SV type">',
        '##INFO=<ID=END,Number=1,Type=Integer,Description="End position">',
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO",
    ]
    for chrom, pos, sv_id, ref, alt, info in records:
        lines.append(f"{chrom}\t{pos}\t{sv_id}\t{ref}\t{alt}\t60\tPASS\t{info}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_neutral_directory_names_keep_unknown_platform_explicit(tmp_path: Path) -> None:
    """#229: Neutral labels like t0a/t0b/t1 or control must NEVER fabricate SR_SUPPORTED or ONT."""
    assert classify_assay_platform("control") == "unknown"
    assert classify_assay_platform("t0a") == "unknown"

    v1 = _write_snv_vcf(tmp_path / "t0a" / "somatic.vcf", [("chr7", 140753336, "A", "T", 20, 60)])
    v2 = _write_snv_vcf(tmp_path / "control" / "somatic.vcf", [("chr12", 25245350, "C", "A", 18, 50)])
    v3 = _write_snv_vcf(tmp_path / "t1" / "somatic.vcf", [("chr17", 7674220, "C", "T", 25, 70)])

    summary = reconcile_somatic_vcfs(
        {"t0a": v1, "control": v2, "t1": v3},
        tmp_path / "out.vcf",
        sample="DEMO",
    )
    assert summary.total_variants == 3
    assert summary.single_sr_variants == 0
    assert summary.single_lr_variants == 0
    assert summary.unknown_platform_variants == 3
    vcf_lines = [ln for ln in Path(summary.out_vcf).read_text(encoding="utf-8").splitlines() if not ln.startswith("#")]
    assert len(vcf_lines) == 3
    for data_line in vcf_lines:
        assert "SR_SUPPORTED" not in data_line
        assert "LR_SUPPORTED" not in data_line
        assert "N_PLATFORMS=0" in data_line
        assert "PLATFORMS=unknown" in data_line


def test_provenance_consensus_invariant_to_renames_and_distinguishes_same_library_callers(tmp_path: Path) -> None:
    """#229: Directory renames and input order have zero effect; same-library callers do not inflate N_ASSAYS."""
    # Case 1: Two independent platforms (PacBio + Illumina) run with the SAME caller name, under renamed dirs.
    dir_a = tmp_path / "layout_a"
    dir_b = tmp_path / "layout_b"
    a_pb = _write_snv_vcf(dir_a / "neutral_dir_1" / "somatic.vcf", [("chr7", 140753336, "A", "T", 22, 50)])
    a_ilmn = _write_snv_vcf(dir_a / "neutral_dir_2" / "somatic.vcf", [("chr7", 140753336, "A", "T", 45, 100)])
    b_pb = _write_snv_vcf(dir_b / "renamed_zebra" / "somatic.vcf", [("chr7", 140753336, "A", "T", 22, 50)])
    b_ilmn = _write_snv_vcf(dir_b / "renamed_alpha" / "somatic.vcf", [("chr7", 140753336, "A", "T", 45, 100)])

    prov_pb = AssayCallsetProvenance(
        assay_id="pb_wgs", platform="pacbio", library_id="LIB_PB1", specimen_id="SPEC1", caller="deepsomatic"
    )
    prov_ilmn = AssayCallsetProvenance(
        assay_id="ilmn_wgs", platform="illumina", library_id="LIB_ILMN1", specimen_id="SPEC1", caller="deepsomatic"
    )

    sum_a = reconcile_somatic_vcfs(
        {"neutral_dir_1": a_pb, "neutral_dir_2": a_ilmn},
        tmp_path / "cons_a.vcf",
        sample="PT1",
        callset_provenance={"neutral_dir_1": prov_pb, "neutral_dir_2": prov_ilmn},
    )
    sum_b = reconcile_somatic_vcfs(
        {"renamed_alpha": b_ilmn, "renamed_zebra": b_pb},
        tmp_path / "cons_b.vcf",
        sample="PT1",
        callset_provenance={"renamed_zebra": prov_pb, "renamed_alpha": prov_ilmn},
    )
    text_a = Path(sum_a.out_vcf).read_text(encoding="utf-8")
    text_b = Path(sum_b.out_vcf).read_text(encoding="utf-8")
    assert text_a == text_b
    assert sum_a.multi_platform_variants == 1
    assert "N_CALLSETS=2" in text_a
    assert "N_ASSAYS=2" in text_a
    assert "N_PLATFORMS=2" in text_a
    assert "CONSENSUS_TIER=MULTI_PLATFORM" in text_a
    assert "SR_SUPPORTED" in text_a and "LR_SUPPORTED" in text_a

    # Same invariance check on SV breakpoint selection (long-read preferred regardless of dir names/order).
    sv_a_pb = _write_sv_vcf(dir_a / "sv_x" / "sv.vcf", [("chr1", 10000, "PB_DEL1", "A", "<DEL>", "SVTYPE=DEL;END=12000")])
    sv_a_sr = _write_sv_vcf(dir_a / "sv_y" / "sv.vcf", [("chr1", 10025, "SR_DEL1", "A", "<DEL>", "SVTYPE=DEL;END=12015")])
    sv_b_pb = _write_sv_vcf(dir_b / "sv_zz" / "sv.vcf", [("chr1", 10000, "PB_DEL1", "A", "<DEL>", "SVTYPE=DEL;END=12000")])
    sv_b_sr = _write_sv_vcf(dir_b / "sv_aa" / "sv.vcf", [("chr1", 10025, "SR_DEL1", "A", "<DEL>", "SVTYPE=DEL;END=12015")])
    sv_sum_a = reconcile_sv_vcfs(
        {"sv_x": sv_a_pb, "sv_y": sv_a_sr},
        tmp_path / "sv_cons_a.vcf",
        callset_provenance={"sv_x": prov_pb, "sv_y": prov_ilmn},
    )
    sv_sum_b = reconcile_sv_vcfs(
        {"sv_aa": sv_b_sr, "sv_zz": sv_b_pb},
        tmp_path / "sv_cons_b.vcf",
        callset_provenance={"sv_zz": prov_pb, "sv_aa": prov_ilmn},
    )
    assert Path(sv_sum_a.out_vcf).read_text(encoding="utf-8") == Path(sv_sum_b.out_vcf).read_text(encoding="utf-8")
    assert sv_sum_a.multi_platform_events == 1
    assert "PREF_BREAKPOINT_SOURCE=pb_wgs" in Path(sv_sum_a.out_vcf).read_text(encoding="utf-8")

    # Case 2: Two callers (mutect2 + strelka2) on the SAME physical library -> N_CALLSETS=2, N_ASSAYS=1 (NOT MULTI_ASSAY).
    m2 = _write_snv_vcf(tmp_path / "same_lib" / "m2.vcf", [("chr7", 140753336, "A", "T", 25, 60)])
    st2 = _write_snv_vcf(tmp_path / "same_lib" / "st2.vcf", [("chr7", 140753336, "A", "T", 24, 60)])
    prov_m2 = AssayCallsetProvenance(
        assay_id="wes_lib1", platform="illumina", library_id="LIB_SINGLE", specimen_id="SPEC1", caller="mutect2"
    )
    prov_st2 = AssayCallsetProvenance(
        assay_id="wes_lib1", platform="illumina", library_id="LIB_SINGLE", specimen_id="SPEC1", caller="strelka2"
    )
    same_lib_sum = reconcile_somatic_vcfs(
        {"m2": m2, "st2": st2},
        tmp_path / "same_lib_cons.vcf",
        callset_provenance={"m2": prov_m2, "st2": prov_st2},
    )
    same_lib_txt = Path(same_lib_sum.out_vcf).read_text(encoding="utf-8")
    assert "N_CALLSETS=2" in same_lib_txt
    assert "N_ASSAYS=1" in same_lib_txt
    assert "N_PLATFORMS=1" in same_lib_txt
    assert "CONSENSUS_TIER=SINGLE_ASSAY" in same_lib_txt
    assert same_lib_sum.multi_assay_variants == 0

    # Case 3: Cross-specimen VCFs are refused in single-specimen consensus and assembly.
    prov_other = AssayCallsetProvenance(
        assay_id="other_wgs", platform="illumina", library_id="LIB_OTHER", specimen_id="SPEC2", caller="mutect2"
    )
    with pytest.raises(ValueError, match="distinct specimens"):
        reconcile_somatic_vcfs(
            {"a": a_pb, "b": a_ilmn},
            tmp_path / "bad_cross_spec.vcf",
            callset_provenance={"a": prov_pb, "b": prov_other},
        )
    cross_dir = tmp_path / "cross_spec_dir"
    _write_snv_vcf(cross_dir / "s1" / "somatic.vcf", [("chr7", 140753336, "A", "T", 20, 50)])
    _write_snv_vcf(cross_dir / "s2" / "somatic.vcf", [("chr12", 25245350, "C", "A", 20, 50)])
    with pytest.raises(ValueError, match="distinct specimens"):
        assemble_vaxrank_inputs(
            cross_dir,
            sample="PT1",
            reconcile_multi_assay=True,
            callset_provenance={"s1": prov_pb, "s2": prov_other},
        )


def test_patient_wide_reconciliation_across_biopsies_visits_and_sorted_aliquot(tmp_path: Path) -> None:
    """#218: Two assays for one biopsy, two biopsies at T0 (one sorted) + T1 with discordant RNA, order-invariant."""
    # Specimen 1 (T0, liver_r1, unsorted): 2 independent assays (PacBio + Illumina) -> within-specimen consensus!
    sp1_dir = tmp_path / "biopsy_t0_liver"
    v_pb = _write_snv_vcf(
        sp1_dir / "call_a" / "somatic.vcf",
        [("chr7", 140753336, "A", "T", 30, 60), ("chr12", 25245350, "C", "A", 18, 60)],
    )
    v_il = _write_snv_vcf(
        sp1_dir / "call_b" / "somatic.vcf",
        [("chr7", 140753336, "A", "T", 48, 100), ("chr12", 25245350, "C", "A", 26, 100)],
    )
    (sp1_dir / "rna.bam").write_bytes(b"BAM_T0_LIVER")
    (sp1_dir / "gene_expression.tsv").write_text("gene_id\ttpm\nBRAF\t42.0\nKRAS\t18.0\n", encoding="utf-8")
    sp1_prov = {
        str(v_pb): AssayCallsetProvenance(
            assay_id="t0_liver_pb", platform="pacbio", library_id="L_PB_1", specimen_id="SP_T0_LIVER", caller="deepsomatic"
        ),
        str(v_il): AssayCallsetProvenance(
            assay_id="t0_liver_ilmn", platform="illumina", library_id="L_IL_1", specimen_id="SP_T0_LIVER", caller="mutect2"
        ),
    }

    # Specimen 2 (T0, lung_r2, sorted tumor fraction): has BRAF only; callable zero-alt for KRAS, inadequate depth for TP53.
    sp2_dir = tmp_path / "biopsy_t0_lung_sorted"
    _write_snv_vcf(sp2_dir / "mutect2" / "somatic.vcf", [("chr7", 140753336, "A", "T", 70, 90)])
    (sp2_dir / "rna.bam").write_bytes(b"BAM_T0_LUNG")
    (sp2_dir / "gene_expression.tsv").write_text("gene_id\ttpm\nBRAF\t85.0\nKRAS\t0.1\n", encoding="utf-8")

    # Specimen 3 (T1, progression, unsorted): has BRAF + new TP53 progression variant; callable zero-alt for KRAS.
    sp3_dir = tmp_path / "biopsy_t1_prog"
    _write_snv_vcf(
        sp3_dir / "deepsomatic" / "somatic.vcf",
        [("chr7", 140753336, "A", "T", 35, 70), ("chr17", 7674220, "C", "T", 28, 70)],
    )
    (sp3_dir / "rna.bam").write_bytes(b"BAM_T1_PROG")
    (sp3_dir / "gene_expression.tsv").write_text("gene_id\ttpm\nBRAF\t50.0\nTP53\t33.0\n", encoding="utf-8")

    spec1 = SpecimenDirectorySpec(
        specimen_id="SP_T0_LIVER",
        output_dir=sp1_dir,
        timepoint_id="T0",
        timepoint_index=0,
        region_id="liver_r1",
        aliquot_id="ALIQ_LIVER",
        sorted_fraction="unsorted",
        callset_provenance=sp1_prov,
        tumor_purity=0.65,
        # TP53 absent from T0 liver with no pileup coverage -> VCF-only unassessed!
        rna_support_by_target={"chr7:140753336:A>T": (24, 50), "chr12:25245350:C>A": (10, 40)},
    )
    spec2 = SpecimenDirectorySpec(
        specimen_id="SP_T0_LUNG",
        output_dir=sp2_dir,
        timepoint_id="T0",
        timepoint_index=0,
        region_id="lung_r2",
        aliquot_id="ALIQ_LUNG_SORTED",
        sorted_fraction="cd45_neg_epcam_pos",
        tumor_purity=0.92,
        coverage_by_target={
            "chr12:25245350:C>A": (0, 80),  # Callable zero-alt -> assessed_below_threshold
            "chr17:7674220:C>T": (0, 4),  # Inadequate depth -> unassessed
        },
        # Discordant RNA: BRAF high in sorted lung, KRAS 0/30
        rna_support_by_target={"chr7:140753336:A>T": (0, 35), "chr12:25245350:C>A": (0, 30)},
    )
    spec3 = SpecimenDirectorySpec(
        specimen_id="SP_T1_PROG",
        output_dir=sp3_dir,
        timepoint_id="T1",
        timepoint_index=1,
        region_id="liver_prog",
        aliquot_id="ALIQ_PROG",
        sorted_fraction="unsorted",
        tumor_purity=0.78,
        coverage_by_target={"chr12:25245350:C>A": (0, 90)},  # Callable zero-alt at T1
        rna_support_by_target={"chr7:140753336:A>T": (30, 60), "chr17:7674220:C>T": (19, 45)},
    )

    fwd = reconcile_patient_specimens(
        "PT_MULTI",
        [spec1, spec2, spec3],
        tmp_path / "patient_fwd",
        selected_specimen_id="SP_T1_PROG",
        run_sleuth=False,
    )
    rev = reconcile_patient_specimens(
        "PT_MULTI",
        [spec3, spec1, spec2],
        tmp_path / "patient_rev",
        selected_specimen_id="SP_T1_PROG",
        run_sleuth=False,
    )

    assert fwd.schema == PATIENT_RECONCILIATION_SCHEMA
    assert fwd.target_union == (
        "12:25245350:C:A",
        "17:7674220:C:T",
        "7:140753336:A:T",
    )
    assert fwd.target_union == rev.target_union

    # Each specimen kept its own RNA BAM & expression table (no cross-biopsy pooling).
    assert fwd.specimen_results["SP_T0_LIVER"]["assembled"]["rna_bam_path"].endswith("biopsy_t0_liver/rna.bam")
    assert fwd.specimen_results["SP_T0_LUNG"]["assembled"]["rna_bam_path"].endswith("biopsy_t0_lung_sorted/rna.bam")
    assert fwd.specimen_results["SP_T1_PROG"]["assembled"]["rna_bam_path"].endswith("biopsy_t1_prog/rna.bam")
    # SP_T0_LIVER reconciled its two assays into a consensus VCF!
    sp1_vcf = Path(fwd.specimen_results["SP_T0_LIVER"]["assembled"]["vcf_paths"][0])
    assert "consensus" in sp1_vcf.name
    sp1_vcf_txt = sp1_vcf.read_text(encoding="utf-8")
    assert "N_PLATFORMS=2" in sp1_vcf_txt and "CONSENSUS_TIER=MULTI_PLATFORM" in sp1_vcf_txt

    # Selected visit Vaxrank command gets both direct inputs and patient-wide longitudinal evidence.
    assert fwd.selected_specimen_id == "SP_T1_PROG"
    assert "--longitudinal-observations" in fwd.selected_vaxrank_command
    assert fwd.longitudinal_observations_path in fwd.selected_vaxrank_command
    assert "--clonality-input" in fwd.selected_vaxrank_command

    # Inspect exported longitudinal observations for exact states & order invariance.
    obs_fwd = json.loads(Path(fwd.longitudinal_observations_path).read_text(encoding="utf-8"))
    obs_rev = json.loads(Path(rev.longitudinal_observations_path).read_text(encoding="utf-8"))
    rows_fwd = obs_fwd["observations"]
    rows_rev = obs_rev["observations"]
    assert len(rows_fwd) == len(rows_rev)
    # Strip run-specific file paths in source_receipt before comparing invariance
    norm_fwd = [{k: v for k, v in r.items() if k != "source_receipt"} for r in rows_fwd]
    norm_rev = [{k: v for k, v in r.items() if k != "source_receipt"} for r in rows_rev]
    assert norm_fwd == norm_rev

    by_key = {(r["specimen_id"], r["assay"], r["target_id"]): r for r in rows_fwd}
    # 1. Callable zero-alt at high depth -> assessed_below_threshold
    assert by_key[("SP_T0_LUNG", "bulk_dna", "12:25245350:C:A")]["explicit_state"] == "assessed_below_threshold"
    assert by_key[("SP_T1_PROG", "bulk_dna", "12:25245350:C:A")]["explicit_state"] == "assessed_below_threshold"
    # 2. Inadequate coverage (depth 4 < min 20) -> unassessed
    assert by_key[("SP_T0_LUNG", "bulk_dna", "17:7674220:C:T")]["explicit_state"] == "unassessed"
    # 3. VCF-only absent (no coverage info) -> unassessed
    assert by_key[("SP_T0_LIVER", "bulk_dna", "17:7674220:C:T")]["explicit_state"] == "unassessed"
    # 4. Sorted fraction preserved on lung biopsy
    assert by_key[("SP_T0_LUNG", "bulk_dna", "7:140753336:A:T")]["sorted_fraction"] == "cd45_neg_epcam_pos"
    # 5. Discordant bulk RNA preserved alongside DNA
    assert by_key[("SP_T0_LUNG", "bulk_rna", "7:140753336:A:T")]["explicit_state"] == "assessed_below_threshold"
    assert by_key[("SP_T0_LIVER", "bulk_rna", "7:140753336:A:T")]["explicit_state"] == "detected"

    # Real Vaxrank 3.156.0 ingestion check when optional vaxrank is installed
    try:
        from vaxrank.longitudinal_observations import load_longitudinal_observations
    except ImportError:
        load_longitudinal_observations = None
    if load_longitudinal_observations is not None:
        loaded = load_longitudinal_observations(fwd.longitudinal_observations_path)
        assert len(loaded) == len(rows_fwd)
        assert {o.specimen_id for o in loaded} == {"SP_T0_LIVER", "SP_T0_LUNG", "SP_T1_PROG"}
