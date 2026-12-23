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

"""Regression tests for Vaxrank assembly & purity-evidence contracts (#180-#184)."""

from __future__ import annotations

import importlib
import json
from pathlib import Path

import pytest

from magnetar import (
    PURITY_EVIDENCE_SCHEMA,
    PipelineInputs,
    PurityEstimate,
    PurityEvidenceRecord,
    PurityMethod,
    PurityQC,
    PurityUncertainty,
    SpecimenIdentity,
    assemble_vaxrank_inputs,
    compute_ccf_purity_sensitivity,
    detect_purity_conflicts,
    inspect_fusion_file_translatability,
    run_postprocess_pipeline,
    select_purity_for_dna_ccf,
)

_MINIMAL_VCF = (
    "##fileformat=VCFv4.2\n"
    "##contig=<ID=chr7,length=159345973>\n"
    "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n"
    "chr7\t140753336\t.\tA\tT\t99\tPASS\t.\n"
)
_MINIMAL_EXPR = "gene_id\tgene_symbol\ttpm\nENSG00000157764\tBRAF\t42.0\n"
_MINIMAL_ARRIBA = (
    "#gene1\tgene2\tsplit_reads1\tsplit_reads2\tdiscordant_mates\tconfidence\treading_frame\tpeptide_sequence\n"
    "BRAF\tAKAP9\t12\t8\t5\thigh\tin-frame\tMAAAAKQLG|LLLLVVRST\n"
)
_STAR_FUSION_RAW = (
    "#FusionName\tJunctionReadCount\tSpanningFragCount\tLeftGene\tRightGene\tLeftBreakpoint\tRightBreakpoint\n"
    "A--B\t15\t7\tA^ENSG00000000001.1\tB^ENSG00000000002.1\tchr1:1000:+\tchr2:2000:+\n"
)
_STAR_FUSION_TRANSL = (
    "#FusionName\tJunctionReadCount\tSpanningFragCount\tLeftGene\tRightGene\tLeftBreakpoint\tRightBreakpoint\t"
    "CDS_LEFT_ID\tCDS_LEFT_RANGE\tCDS_RIGHT_ID\tCDS_RIGHT_RANGE\tPROT_FUSION_TYPE\tFUSION_TRANSL\n"
    "A--B\t15\t7\tA^ENSG00000000001.1\tB^ENSG00000000002.1\tchr1:1000:+\tchr2:2000:+\t"
    "ENST00000000001\t1-30\tENST00000000002\t31-60\tINFRAME\tMAACDEFGHIKLMNPQRSTVWY\n"
)
_STAR_FUSION_UNTRANSLATABLE_ROWS = (
    "#FusionName\tJunctionReadCount\tSpanningFragCount\tLeftGene\tRightGene\t"
    "CDS_LEFT_RANGE\tPROT_FUSION_TYPE\tFUSION_TRANSL\n"
    "A--B\t15\t7\tA^ENSG00000000001.1\tB^ENSG00000000002.1\t.\t.\t.\n"
)
_PBFUSION_BED = (
    "#chr1\tstart1\tend1\tchr2\tstart2\tend2\n"
    "chr7\t140753300\t140753400\tchr7\t91900000\t91900100\n"
)


def _try_import(mod_name: str):
    try:
        return importlib.import_module(mod_name)
    except (ImportError, OSError, AttributeError):
        return None


def _make_dna_estimate(
    est_id: str,
    *,
    specimen_id: str = "SPEC1",
    point: float = 0.62,
    is_calibrated_ci: bool = False,
) -> PurityEstimate:
    return PurityEstimate(
        estimate_id=est_id,
        specimen=SpecimenIdentity(specimen_id=specimen_id, aliquot_id="DNA1", fraction="unsorted_bulk"),
        assay="dna_wgs",
        quantity="dna_tumor_cell_fraction",
        units="fraction_of_cells",
        point_estimate=point,
        uncertainty=PurityUncertainty(
            status="interval",
            lower=max(0.0, point - 0.05),
            upper=min(1.0, point + 0.05),
            interval_type="bootstrap_interval",
            is_calibrated_ci=is_calibrated_ci,
        ),
        method=PurityMethod(name="purple", version="4.0.2"),
        qc=PurityQC(status="pass"),
    )


def _make_rna_estimate(
    est_id: str,
    *,
    specimen_id: str = "SPEC_RNA",
    aliquot_id: str = "RNA_BASE",
    fraction: str | None = "unsorted_bulk",
    timepoint: str | None = "baseline",
    region: str | None = "primary_lung",
    point: float = 0.54,
    lower: float = 0.38,
    upper: float = 0.70,
    method_name: str = "trufflepig",
) -> PurityEstimate:
    return PurityEstimate(
        estimate_id=est_id,
        specimen=SpecimenIdentity(
            specimen_id=specimen_id,
            aliquot_id=aliquot_id,
            fraction=fraction,
            collection_timepoint=timepoint,
            anatomic_region=region,
        ),
        assay="rna_bulk",
        quantity="rna_tumor_content_estimate",
        units="fraction_of_rna_reference_calibrated",
        point_estimate=point,
        uncertainty=PurityUncertainty(
            status="interval",
            lower=lower,
            upper=upper,
            interval_type="random_effects_interval",
            is_calibrated_ci=False,
        ),
        method=PurityMethod(name=method_name, version="0.14.0"),
        qc=PurityQC(status="pass"),
    )


def test_assembled_flags_use_input_manifest_for_mixed_fusions_and_guard_cancer_type_with_bam(tmp_path: Path):
    """#180: Mixed direct+fusion inputs emit --input-manifest; --bam without expression omits --cancer-type."""
    # Case 1: Mixed VCF + BAM + translated fusions + gene expression + cancer_type
    d_mixed = tmp_path / "mixed"
    (d_mixed / "mutect2").mkdir(parents=True)
    (d_mixed / "mutect2" / "somatic.vcf").write_text(_MINIMAL_VCF, encoding="utf-8")
    (d_mixed / "star").mkdir()
    (d_mixed / "star" / "rna.bam").write_bytes(b"BAM")
    (d_mixed / "arriba").mkdir()
    (d_mixed / "arriba" / "fusions.tsv").write_text(_MINIMAL_ARRIBA, encoding="utf-8")
    (d_mixed / "expression").mkdir()
    (d_mixed / "expression" / "gene_expression.tsv").write_text(_MINIMAL_EXPR, encoding="utf-8")

    existing_alleles = PipelineInputs(
        sample="PT1",
        genome_build="GRCh38",
        existing_mhc_alleles=("HLA-A*02:01", "HLA-B*07:02"),
        cancer_type="SKCM",
    )
    asm_mixed = assemble_vaxrank_inputs(d_mixed, sample="PT1", existing_inputs=existing_alleles)
    flags_mixed = list(asm_mixed.recommended_vaxrank_flags)
    assert "--vcf" in flags_mixed
    assert "--bam" in flags_mixed
    assert "--input-manifest" in flags_mixed
    assert "--fusions" not in flags_mixed
    assert "--cancer-type" not in flags_mixed
    assert asm_mixed.cancer_type == "SKCM"
    assert asm_mixed.vaxrank_input_manifest_path is not None
    man_doc = json.loads(Path(asm_mixed.vaxrank_input_manifest_path).read_text(encoding="utf-8"))
    assert man_doc["schema"] == "vaxrank.input_manifest.v1"
    assert man_doc["patient_id"] == "PT1"
    assert man_doc["reference_assembly"] == "GRCh38"
    assert man_doc["mhc_alleles"] == ["HLA-A*02:01", "HLA-B*07:02"]
    assert man_doc["inputs"] == [{"format": "fusions", "path": str((d_mixed / "arriba" / "fusions.tsv").resolve())}]

    # Case 2: VCF + BAM + cancer_type WITHOUT gene_expression -> omit --cancer-type, preserve metadata
    d_bam_ct = tmp_path / "bam_ct"
    (d_bam_ct / "mutect2").mkdir(parents=True)
    (d_bam_ct / "mutect2" / "somatic.vcf").write_text(_MINIMAL_VCF, encoding="utf-8")
    (d_bam_ct / "star").mkdir()
    (d_bam_ct / "star" / "rna.bam").write_bytes(b"BAM")

    asm_bam_ct = assemble_vaxrank_inputs(
        d_bam_ct, sample="PT2", cancer_type="SKCM", existing_inputs=existing_alleles,
    )
    assert "--bam" in asm_bam_ct.recommended_vaxrank_flags
    assert "--cancer-type" not in asm_bam_ct.recommended_vaxrank_flags
    assert asm_bam_ct.cancer_type == "SKCM"
    assert any("--cancer-type" in w and "--bam" in w for w in asm_bam_ct.warnings)

    # Case 3: DNA-only VCF + cancer_type WITHOUT BAM or gene_expression -> emit --cancer-type
    d_dna_ct = tmp_path / "dna_ct"
    (d_dna_ct / "mutect2").mkdir(parents=True)
    (d_dna_ct / "mutect2" / "somatic.vcf").write_text(_MINIMAL_VCF, encoding="utf-8")

    asm_dna_ct = assemble_vaxrank_inputs(
        d_dna_ct, sample="PT3", cancer_type="SKCM", existing_inputs=existing_alleles,
    )
    assert "--cancer-type" in asm_dna_ct.recommended_vaxrank_flags
    assert "--bam" not in asm_dna_ct.recommended_vaxrank_flags

    # Case 4: DNA-only VCF without BAM, gene_expression, or cancer_type -> emit --reference-fallback always
    d_dna_bare = tmp_path / "dna_bare"
    (d_dna_bare / "mutect2").mkdir(parents=True)
    (d_dna_bare / "mutect2" / "somatic.vcf").write_text(_MINIMAL_VCF, encoding="utf-8")
    asm_dna_bare = assemble_vaxrank_inputs(d_dna_bare, sample="PT4")
    f_bare = list(asm_dna_bare.recommended_vaxrank_flags)
    assert "--reference-fallback" in f_bare
    assert f_bare[f_bare.index("--reference-fallback") + 1] == "always"

    # Case 5: Fusion-only run with cancer_type and stray germline VCF -> emits --fusions only (valid import mode)
    d_fus_only = tmp_path / "fus_only"
    (d_fus_only / "star_fusion").mkdir(parents=True)
    (d_fus_only / "star_fusion" / "star-fusion.fusion_predictions.abridged.coding_effect.tsv").write_text(
        _STAR_FUSION_TRANSL, encoding="utf-8",
    )
    (d_fus_only / "germline").mkdir()
    (d_fus_only / "germline" / "germline.vcf").write_text(_MINIMAL_VCF, encoding="utf-8")
    asm_fus_only = assemble_vaxrank_inputs(
        d_fus_only, sample="PT5", cancer_type="SKCM", existing_inputs=existing_alleles,
    )
    f_fus = list(asm_fus_only.recommended_vaxrank_flags)
    assert "--fusions" in f_fus
    assert "--input-manifest" not in f_fus
    assert "--cancer-type" not in f_fus
    assert "--germline-vcf" not in f_fus
    assert "--reference-fallback" not in f_fus

    # Case 6: finalize (run_postprocess_pipeline) emits valid Vaxrank commands across all shapes
    pp_mixed = run_postprocess_pipeline(
        d_mixed, sample="PT1", cancer_type="SKCM", mhc_alleles=("HLA-A*02:01",),
        run_sleuth=False, execute_vaxrank=False,
    )
    assert "--input-manifest" in pp_mixed.vaxrank_command
    assert "--fusions" not in pp_mixed.vaxrank_command
    assert "--mhc-predictor" in pp_mixed.vaxrank_command

    pp_bam_ct = run_postprocess_pipeline(
        d_bam_ct, sample="PT2", cancer_type="SKCM", mhc_alleles=("HLA-A*02:01",),
        run_sleuth=False, execute_vaxrank=False,
    )
    assert "--cancer-type" not in pp_bam_ct.vaxrank_command
    assert "--bam" in pp_bam_ct.vaxrank_command

    pp_fus = run_postprocess_pipeline(
        d_fus_only, sample="PT5", cancer_type="SKCM", mhc_alleles=("HLA-A*02:01",),
        run_sleuth=False, execute_vaxrank=False,
    )
    assert "--fusions" in pp_fus.vaxrank_command
    assert "--mhc-predictor" in pp_fus.vaxrank_command

    # Real Vaxrank parser & check_args validation when vaxrank is installed in the test environment
    arg_parser_mod = _try_import("vaxrank.cli.arg_parser")
    input_scope_mod = _try_import("vaxrank.input_scope")
    if arg_parser_mod is not None and input_scope_mod is not None:
        input_scope_mod.read_input_manifest(asm_mixed.vaxrank_input_manifest_path, include_direct=True)
        for label, cmd in (
            ("mixed_finalize", pp_mixed.vaxrank_command),
            ("bam_ct_finalize", pp_bam_ct.vaxrank_command),
            ("fus_only_finalize", pp_fus.vaxrank_command),
            ("dna_ct_assemble", ("vaxrank", *asm_dna_ct.recommended_vaxrank_flags, "--mhc-predictor", "mhcflurry", "--output-dir", str(tmp_path / "vx_dna_ct"))),
            ("dna_bare_assemble", ("vaxrank", *asm_dna_bare.recommended_vaxrank_flags, "--mhc-alleles", "HLA-A*02:01", "--mhc-predictor", "mhcflurry", "--output-dir", str(tmp_path / "vx_dna_bare"))),
        ):
            # Strip leading executable / -m vaxrank.cli.entry_point prefix
            argv = list(cmd)
            if len(argv) >= 3 and argv[1] == "-m":
                argv = argv[3:]
            else:
                argv = argv[1:]
            parsed = arg_parser_mod.parse_vaxrank_args(argv)
            arg_parser_mod.check_args(parsed)
            assert parsed is not None, label


def test_rna_purity_proxy_respects_scope_and_rejects_discordant_estimates():
    """#181: RNA proxy never crosses fraction/timepoint/region scope and rejects discordant estimates."""
    base_rna = _make_rna_estimate(
        "rna_baseline",
        specimen_id="SPEC_SCOPE",
        aliquot_id="ALQ_RNA_BASE",
        fraction="unsorted_bulk",
        timepoint="baseline",
        region="primary_lung",
        point=0.54,
    )
    rec_scope = PurityEvidenceRecord(specimen_id="SPEC_SCOPE", estimates=(base_rna,))

    # Mismatched timepoint + region must NEVER borrow baseline primary_lung RNA purity
    sel_relapse = select_purity_for_dna_ccf(
        rec_scope,
        target_timepoint="relapse",
        target_region="metastasis",
        allow_rna_proxy=True,
    )
    assert sel_relapse.status == "missing"
    assert sel_relapse.selected is None
    assert sel_relapse.selected_purity is None
    assert sel_relapse.vaxrank_allow_rna_purity_proxy is False

    # Mismatched fraction must NEVER borrow unsorted_bulk RNA purity
    sel_sorted = select_purity_for_dna_ccf(
        rec_scope,
        target_fraction="sorted_tumor",
        allow_rna_proxy=True,
    )
    assert sel_sorted.status == "missing"
    assert sel_sorted.selected is None
    assert sel_sorted.selected_purity is None

    # Sanctioned cross-aliquot fallback WITHIN exact matching scope succeeds with provenance warning
    sel_matched_scope = select_purity_for_dna_ccf(
        rec_scope,
        target_aliquot_id="ALQ_DNA_BASE",
        target_fraction="unsorted_bulk",
        target_timepoint="baseline",
        target_region="primary_lung",
        allow_rna_proxy=True,
    )
    assert sel_matched_scope.status == "rna_proxy_fallback"
    assert sel_matched_scope.selected is not None
    assert sel_matched_scope.selected.estimate_id == "rna_baseline"
    assert sel_matched_scope.selected_purity == pytest.approx(0.54)
    assert any("matching specimen scope" in w for w in sel_matched_scope.warnings)

    # Discordant RNA estimates in the same scope (0.40 vs 0.65, diff=0.25 >= 0.15) fail under fail_ambiguous
    e1 = _make_rna_estimate("e1", specimen_id="SPEC_DISC", aliquot_id="RNA1", point=0.40, lower=0.38, upper=0.70, method_name="method_a")
    e2 = _make_rna_estimate("e2", specimen_id="SPEC_DISC", aliquot_id="RNA1", point=0.65, lower=0.38, upper=0.70, method_name="method_b")
    rec_disc = PurityEvidenceRecord(specimen_id="SPEC_DISC", estimates=(e1, e2))

    conflicts = detect_purity_conflicts(rec_disc.estimates)
    assert any(c.kind == "within_aliquot_rna_discordance" for c in conflicts)

    sel_disc = select_purity_for_dna_ccf(rec_disc, target_aliquot_id="RNA1", allow_rna_proxy=True)
    assert sel_disc.status == "ambiguous"
    assert sel_disc.selected is None
    assert sel_disc.selected_purity is None
    assert sel_disc.vaxrank_allow_rna_purity_proxy is False
    assert any(c.kind == "within_aliquot_rna_discordance" for c in sel_disc.conflicts)

    # Explicit conflict_policy="precedence" picks deterministically while keeping the conflict attached
    sel_disc_prec = select_purity_for_dna_ccf(
        rec_disc, target_aliquot_id="RNA1", allow_rna_proxy=True, conflict_policy="precedence",
    )
    assert sel_disc_prec.status == "rna_proxy_fallback"
    assert sel_disc_prec.selected is not None
    assert any(c.kind == "within_aliquot_rna_discordance" for c in sel_disc_prec.conflicts)

    # Verify agreement with Vaxrank consumer on discordant RNA estimates when vaxrank is installed
    vx_purity = _try_import("vaxrank.purity_evidence")
    if vx_purity is not None and hasattr(vx_purity, "resolve_purity_evidence"):
        with pytest.raises(ValueError, match="disagree"):
            vx_purity.resolve_purity_evidence(
                rec_disc.to_dict(),
                target_aliquot_id="RNA1",
                allow_rna_purity_proxy=True,
                conflict_policy="fail_ambiguous",
            )


def test_purity_uncertainty_requires_strict_boolean_is_calibrated_ci(tmp_path: Path):
    """#182: Literal true/false round-trip cleanly; string/numeric/None substitutes raise ValueError."""
    # Literal True and False round-trip through JSON and selection
    for literal_val in (True, False):
        est = _make_dna_estimate(f"est_{literal_val}", point=0.68, is_calibrated_ci=literal_val)
        rec = PurityEvidenceRecord(specimen_id="SPEC1", estimates=(est,))
        reloaded = PurityEvidenceRecord.from_json(rec.to_json())
        sel = select_purity_for_dna_ccf(reloaded, target_aliquot_id="DNA1")
        assert sel.selected is not None
        assert sel.selected.uncertainty.is_calibrated_ci is literal_val

    # Reject string, numeric, and None substitutes on direct constructor, from_dict, and CCF sensitivity
    for bad_val in ("false", "true", "0", 0, 1, None):
        with pytest.raises(ValueError, match="is_calibrated_ci"):
            PurityUncertainty(
                status="interval",
                lower=0.50,
                upper=0.70,
                interval_type="bootstrap_interval",
                is_calibrated_ci=bad_val,  # type: ignore[arg-type]
            )
        payload = {
            "schema": PURITY_EVIDENCE_SCHEMA,
            "schema_version": 1,
            "specimen_id": "SPEC1",
            "estimates": [
                {
                    "estimate_id": "bad_bool",
                    "specimen": {"specimen_id": "SPEC1", "aliquot_id": "DNA1", "fraction": "unsorted_bulk"},
                    "assay": "dna_wgs",
                    "modality": "dna",
                    "quantity": "dna_tumor_cell_fraction",
                    "units": "fraction_of_cells",
                    "point_estimate": 0.62,
                    "uncertainty": {
                        "status": "interval",
                        "lower": 0.55,
                        "upper": 0.69,
                        "interval_type": "bootstrap_interval",
                        "is_calibrated_ci": bad_val,
                    },
                    "method": {"name": "purple", "version": "4.0.2"},
                    "qc": {"status": "pass", "flags": [], "caveats": []},
                }
            ],
            "conflicts": [],
            "notes": [],
        }
        with pytest.raises(ValueError, match="is_calibrated_ci"):
            PurityEvidenceRecord.from_dict(payload)
        with pytest.raises(ValueError, match="is_calibrated_ci"):
            compute_ccf_purity_sensitivity(0.60, lower_purity=0.50, upper_purity=0.70, is_calibrated_ci=bad_val)  # type: ignore[arg-type]

    # Mixed-source merge in assemble_vaxrank_inputs rejects malformed JSON with "false" instead of marking calibrated
    mix_dir = tmp_path / "mix_purity"
    (mix_dir / "purple").mkdir(parents=True)
    (mix_dir / "purple" / "SPEC1.purple.purity.tsv").write_text(
        "purity\tnormFactor\tscore\tdiploidProportion\tploidy\tgender\tstatus\tpolyclonalProportion\tminPurity\tmaxPurity\twholeGenomeDuplication\tqcStatus\n"
        "0.64\t1.0\t0.1\t0.8\t2.0\tFEMALE\tNORMAL\t0.1\t0.59\t0.69\tfalse\tPASS\n",
        encoding="utf-8",
    )
    (mix_dir / "trufflepig").mkdir()
    (mix_dir / "trufflepig" / "trufflepig_purity_evidence.json").write_text(
        json.dumps(
            {
                "schema": PURITY_EVIDENCE_SCHEMA,
                "schema_version": 1,
                "specimen_id": "SPEC1",
                "estimates": [
                    {
                        "estimate_id": "bad_rna",
                        "specimen": {"specimen_id": "SPEC1", "aliquot_id": "RNA1"},
                        "assay": "rna_bulk",
                        "modality": "rna",
                        "quantity": "rna_tumor_content_estimate",
                        "units": "fraction_of_rna_reference_calibrated",
                        "point_estimate": 0.50,
                        "uncertainty": {
                            "status": "interval",
                            "lower": 0.40,
                            "upper": 0.60,
                            "interval_type": "bootstrap_interval",
                            "is_calibrated_ci": "false",
                        },
                        "method": {"name": "trufflepig"},
                        "qc": {"status": "pass"},
                    }
                ],
                "conflicts": [],
                "notes": [],
            }
        ),
        encoding="utf-8",
    )
    asm = assemble_vaxrank_inputs(mix_dir, sample="SPEC1")
    assert asm.tumor_purity == pytest.approx(0.64)
    assert any("is_calibrated_ci" in w for w in asm.warnings)
    assert asm.purity_evidence_path is not None
    saved = json.loads(Path(asm.purity_evidence_path).read_text(encoding="utf-8"))
    assert len(saved["estimates"]) == 1
    assert saved["estimates"][0]["uncertainty"]["is_calibrated_ci"] is False


def test_pbfusion_breakpoint_bed_preserved_separately_and_never_forwarded_as_translated_fusions(tmp_path: Path):
    """#183: Raw pbfusion breakpoint BEDs are never passed as Vaxrank --fusions."""
    out = tmp_path / "kinnex_bed_only"
    (out / "pbfusion").mkdir(parents=True)
    bed = out / "pbfusion" / "PT1.pbfusion.breakpoints.groups.bed"
    bed.write_text(_PBFUSION_BED, encoding="utf-8")

    info = inspect_fusion_file_translatability(bed)
    assert info["translatable"] is False
    assert info["format"] == "pbfusion_breakpoints"

    asm = assemble_vaxrank_inputs(out, sample="PT1")
    assert asm.fusion_breakpoint_paths == (str(bed.resolve()),)
    assert asm.fusions_paths == ()
    assert asm.fusions_path is None
    assert "--fusions" not in asm.recommended_vaxrank_flags
    assert "--input-manifest" not in asm.recommended_vaxrank_flags
    assert any("breakpoint BED" in w for w in asm.warnings)

    # Confirm Vaxrank's real fusion reader rejects raw BED directly (motivating the guard)
    vx_fus = _try_import("vaxrank.fusion_input")
    top_fus = _try_import("topiary.io_fusion")
    if vx_fus is not None and top_fus is not None:
        with pytest.raises(ValueError, match="Unrecognized fusion headers"):
            vx_fus.antigens_from_fusions(bed)


def test_star_fusion_coding_effect_preferred_over_raw_without_double_counting(tmp_path: Path):
    """#184: Discover translated STAR-Fusion coding_effect outputs, skip raw siblings, and surface untranslatable rows."""
    # 1. Raw-only STAR-Fusion predictions -> not forwarded as --fusions, surfaced in warnings & untranslatable_fusion_paths
    d_raw = tmp_path / "raw_only"
    (d_raw / "star_fusion").mkdir(parents=True)
    raw_tsv = d_raw / "star_fusion" / "star-fusion.fusion_predictions.tsv"
    raw_tsv.write_text(_STAR_FUSION_RAW, encoding="utf-8")

    raw_info = inspect_fusion_file_translatability(raw_tsv)
    assert raw_info["translatable"] is False
    assert raw_info["format"] == "star_fusion_raw"

    asm_raw = assemble_vaxrank_inputs(d_raw, sample="PT_RAW")
    assert asm_raw.fusions_paths == ()
    assert asm_raw.untranslatable_fusion_paths == (str(raw_tsv.resolve()),)
    assert "--fusions" not in asm_raw.recommended_vaxrank_flags
    assert any("FUSION_TRANSL" in w for w in asm_raw.warnings)

    # 2. Translated-only abridged.coding_effect.tsv -> discovered and forwarded cleanly
    d_tr = tmp_path / "translated_only"
    (d_tr / "star_fusion").mkdir(parents=True)
    tr_tsv = d_tr / "star_fusion" / "star-fusion.fusion_predictions.abridged.coding_effect.tsv"
    tr_tsv.write_text(_STAR_FUSION_TRANSL, encoding="utf-8")

    tr_info = inspect_fusion_file_translatability(tr_tsv)
    assert tr_info["translatable"] is True
    assert tr_info["format"] == "star_fusion"
    assert tr_info["translatable_row_count"] == 1

    asm_tr = assemble_vaxrank_inputs(d_tr, sample="PT_TR")
    assert asm_tr.fusions_paths == (str(tr_tsv.resolve()),)
    assert "--fusions" in asm_tr.recommended_vaxrank_flags
    f_tr = list(asm_tr.recommended_vaxrank_flags)
    assert f_tr[f_tr.index("--fusions") + 1] == str(tr_tsv.resolve())

    # 3. Both raw + abridged.coding_effect together -> selects ONLY abridged.coding_effect (no double counting!)
    d_both = tmp_path / "both_raw_and_abridged"
    (d_both / "star_fusion").mkdir(parents=True)
    (d_both / "star_fusion" / "star-fusion.fusion_predictions.tsv").write_text(_STAR_FUSION_RAW, encoding="utf-8")
    both_tr = d_both / "star_fusion" / "star-fusion.fusion_predictions.abridged.coding_effect.tsv"
    both_tr.write_text(_STAR_FUSION_TRANSL, encoding="utf-8")

    asm_both = assemble_vaxrank_inputs(d_both, sample="PT_BOTH")
    assert asm_both.fusions_paths == (str(both_tr.resolve()),)
    assert asm_both.untranslatable_fusion_paths == ()
    assert asm_both.recommended_vaxrank_flags.count("--fusions") == 1

    # 4. Full coding_effect + abridged coding_effect + raw in same dir -> selects ONLY full coding_effect (no double counting!)
    d_all3 = tmp_path / "all_three"
    (d_all3 / "star_fusion").mkdir(parents=True)
    (d_all3 / "star_fusion" / "star-fusion.fusion_predictions.tsv").write_text(_STAR_FUSION_RAW, encoding="utf-8")
    (d_all3 / "star_fusion" / "star-fusion.fusion_predictions.abridged.coding_effect.tsv").write_text(
        _STAR_FUSION_TRANSL, encoding="utf-8",
    )
    full_tr = d_all3 / "star_fusion" / "star-fusion.fusion_predictions.coding_effect.tsv"
    full_tr.write_text(_STAR_FUSION_TRANSL, encoding="utf-8")

    asm_all3 = assemble_vaxrank_inputs(d_all3, sample="PT_ALL3")
    assert asm_all3.fusions_paths == (str(full_tr.resolve()),)
    assert asm_all3.recommended_vaxrank_flags.count("--fusions") == 1

    # 5. Coding-effect table where every row has FUSION_TRANSL='.' -> surfaces untranslatable-rows warning
    d_dots = tmp_path / "only_untranslatable_rows"
    (d_dots / "star_fusion").mkdir(parents=True)
    (d_dots / "star_fusion" / "star-fusion.fusion_predictions.abridged.coding_effect.tsv").write_text(
        _STAR_FUSION_UNTRANSLATABLE_ROWS, encoding="utf-8",
    )
    asm_dots = assemble_vaxrank_inputs(d_dots, sample="PT_DOTS")
    assert any("lack translated amino-acid sequences" in w for w in asm_dots.warnings)

    # Real Topiary + Vaxrank integration check when both libraries are importable
    top_fus = _try_import("topiary.io_fusion")
    vx_fus = _try_import("vaxrank.fusion_input")
    if top_fus is not None and vx_fus is not None:
        with pytest.raises(ValueError, match="FUSION_TRANSL"):
            top_fus.detect_fusion_format(raw_tsv)
        for asm_ok in (asm_tr, asm_both, asm_all3):
            assert len(asm_ok.fusions_paths) == 1
            assert top_fus.detect_fusion_format(asm_ok.fusions_paths[0]) == "star_fusion"
            ds = vx_fus.antigens_from_fusions(asm_ok.fusions_paths[0])
            assert len(ds.antigens) == 1
