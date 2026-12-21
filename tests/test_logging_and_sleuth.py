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

"""Tests for generous structured logging, artifact inventory, and holistic sample sleuthing QC."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from magnetar import (
    ARTIFACT_MANIFEST_SCHEMA,
    SLEUTH_REPORT_SCHEMA,
    RunAuditLogger,
    analyze_multisite_clonality,
    check_replicate_agreement,
    check_sample_swaps,
    inventory_artifacts,
    load_sleuth_gene_panels,
    load_trufflepig_sleuthing_summary,
    resolve_cancer_type_code,
    run_holistic_sleuth,
    sleuth_bulk_rna,
)
from magnetar.cli import main as cli_main


def _lines(*rows: str) -> str:
    return "\n".join(rows) + "\n"


def _write_germline_vcf(path: Path, genotypes: list[str]) -> Path:
    rows = [
        "##fileformat=VCFv4.2",
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tSAMPLE",
    ]
    for idx, gt in enumerate(genotypes, start=1):
        rows.append(f"chr1\t{1000 * idx}\t.\tA\tG\t50\tPASS\t.\tGT\t{gt}")
    path.write_text(_lines(*rows), encoding="utf-8")
    return path


def test_structured_logging_and_artifact_inventory(tmp_path):
    run_dir = tmp_path / "run_out"
    run_dir.mkdir()
    (run_dir / "mutect2").mkdir()
    (run_dir / "mutect2" / "PT1.somatic.vcf").write_text("##fileformat=VCFv4.2\n", encoding="utf-8")
    (run_dir / "_work").mkdir()
    (run_dir / "_work" / "scratch.tmp").write_text("ignored", encoding="utf-8")

    logger = RunAuditLogger(run_dir, sample="PT1")
    logger.emit("stage_start", "Running mutect2", stage="mutect2", details={"threads": 8})
    logger.emit("stage_ok", "Finished mutect2", stage="mutect2", details={"elapsed_s": 12.3})

    events = [json.loads(line) for line in logger.events_path.read_text(encoding="utf-8").splitlines()]
    assert len(events) == 2
    assert events[0]["stage"] == "mutect2"
    assert (run_dir / "_logs" / "mutect2.log").is_file()
    assert (run_dir / "_logs" / "magnetar.log").is_file()

    artifacts = inventory_artifacts(run_dir, sample="PT1")
    rel_paths = [a.rel_path for a in artifacts]
    assert "mutect2/PT1.somatic.vcf" in rel_paths
    assert not any("_work" in r for r in rel_paths)
    manifest = json.loads((run_dir / "artifact_manifest.json").read_text(encoding="utf-8"))
    assert manifest["schema"] == ARTIFACT_MANIFEST_SCHEMA
    assert manifest["total_artifacts"] == len(artifacts)


def test_sample_swap_and_tumor_in_normal_detection(tmp_path):
    base_gts = ["0/1", "1/1", "0/0", "0/1", "1/1", "0/1", "0/0", "1/1", "0/1", "0/0"]
    swapped_gts = ["1/1", "0/0", "1/1", "0/0", "0/1", "0/0", "1/1", "0/0", "1/1", "0/1"]

    norm = _write_germline_vcf(tmp_path / "norm.vcf", base_gts)
    tum_ok = _write_germline_vcf(tmp_path / "tum_ok.vcf", base_gts)
    tum_swap = _write_germline_vcf(tmp_path / "tum_swap.vcf", swapped_gts)

    pairs_ok, f_ok = check_sample_swaps({"NORMAL": norm, "TUMOR": tum_ok})
    assert pairs_ok[0]["status"] == "MATCH"
    assert any(f.code == "PATIENT_IDENTITY_VERIFIED" for f in f_ok)

    pairs_bad, f_bad = check_sample_swaps({"NORMAL": norm, "TUMOR": tum_swap})
    assert pairs_bad[0]["status"] == "POSSIBLE_SAMPLE_SWAP"
    assert any(f.severity == "ALERT" and f.code == "POSSIBLE_SAMPLE_SWAP" for f in f_bad)

    # Tumor-in-Normal (TiN) contamination + short-vs-long replicate discordance
    tin_vcf = tmp_path / "ilmn_tin.vcf"
    tin_vcf.write_text(
        _lines(
            "##fileformat=VCFv4.2",
            "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tPT_TUMOR\tPT_NORMAL",
            "chr1\t100\t.\tA\tT\t.\tPASS\t.\tGT:AF:DP\t0/1:0.40:80\t0/0:0.06:80",
            "chr1\t200\t.\tC\tG\t.\tPASS\t.\tGT:AF:DP\t0/1:0.35:70\t0/0:0.05:75",
            "chr1\t300\t.\tG\tA\t.\tPASS\t.\tGT:AF:DP\t0/1:0.30:60\t0/0:0.04:70",
            "chr1\t400\t.\tT\tC\t.\tPASS\t.\tGT:AF:DP\t0/1:0.38:90\t0/0:0.05:85",
            "chr1\t500\t.\tA\tG\t.\tPASS\t.\tGT:AF:DP\t0/1:0.25:60\t0/0:0.04:65",
        ),
        encoding="utf-8",
    )
    discordant_lr = tmp_path / "pb_wrong_sample.vcf"
    discordant_lr.write_text(
        _lines(
            "##fileformat=VCFv4.2",
            "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tPT_TUMOR",
            "chr2\t1100\t.\tA\tT\t.\tPASS\t.\tGT:AF:DP\t0/1:0.35:40",
            "chr2\t1200\t.\tC\tG\t.\tPASS\t.\tGT:AF:DP\t0/1:0.30:40",
            "chr2\t1300\t.\tG\tA\t.\tPASS\t.\tGT:AF:DP\t0/1:0.28:40",
            "chr2\t1400\t.\tT\tC\t.\tPASS\t.\tGT:AF:DP\t0/1:0.33:40",
            "chr2\t1500\t.\tA\tG\t.\tPASS\t.\tGT:AF:DP\t0/1:0.29:40",
        ),
        encoding="utf-8",
    )
    matrix, rep_findings, _ = check_replicate_agreement({"ILMN_WGS": tin_vcf, "PB_WGS": discordant_lr})
    assert matrix[0]["overlap_coefficient"] == 0.0
    assert any(f.code == "TUMOR_IN_NORMAL" for f in rep_findings)
    assert any(f.severity == "ALERT" and f.code == "REPLICATE_DISCORDANCE" for f in rep_findings)


def test_multisite_clonal_sharing_drivers_and_immune_escape(tmp_path):
    primary = tmp_path / "primary.vcf"
    liver_met = tmp_path / "liver_met.vcf"
    relapse = tmp_path / "relapse.vcf"

    primary.write_text(
        _lines(
            "##fileformat=VCFv4.2",
            "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tT",
            "chr7\t140753336\t.\tA\tT\t.\tPASS\t.\tGT:AF:DP\t0/1:0.42:90",
            "chr17\t7674220\t.\tC\tT\t.\tPASS\t.\tGT:AF:DP\t0/1:0.38:85",
            "chr3\t50000\t.\tG\tA\t.\tPASS\t.\tGT:AF:DP\t0/1:0.12:80",
        ),
        encoding="utf-8",
    )
    liver_met.write_text(
        _lines(
            "##fileformat=VCFv4.2",
            "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tT",
            "chr7\t140753336\t.\tA\tT\t.\tPASS\t.\tGT:AF:DP\t0/1:0.39:75",
            "chr17\t7674220\t.\tC\tT\t.\tPASS\t.\tGT:AF:DP\t0/1:0.35:70",
        ),
        encoding="utf-8",
    )
    relapse.write_text(
        _lines(
            "##fileformat=VCFv4.2",
            "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tT",
            "chr7\t140753336\t.\tA\tT\t.\tPASS\t.\tGT:AF:DP\t0/1:0.45:95",
            "chr17\t7674220\t.\tC\tT\t.\tPASS\t.\tGT:AF:DP\t0/1:0.41:90",
            "chr15\t44711580\t.\tG\tA\t.\tPASS\tGENE=B2M\tGT:AF:DP\t0/1:0.36:80",
        ),
        encoding="utf-8",
    )

    summary, findings = analyze_multisite_clonality(
        {"primary": primary, "liver_met": liver_met, "relapse": relapse},
        annotated_cancer_type="SKCM",
    )
    assert summary["shared_all_sites_count"] == 2
    assert summary["single_site_only_count"] == 2
    assert summary["clonal_inference_performed"] is False
    assert summary["evidence_scope"] == "vcf_call_overlap_only"
    assert "truncal_count" not in summary
    assert any(
        d["gene"] == "BRAF"
        and d["detection_sharing"] == "shared_all_sites"
        and d["clonality"] == "unassessed"
        and d["clonal_inference"] == "not_inferred_vcf_presence_only"
        and d["hotspot"] == "BRAF p.V600E"
        for d in summary["drivers_detected"]
    )
    assert summary["sharing_assessed"]
    assert any(f.code == "SITE_CALL_OVERLAP" for f in findings)
    assert any(f.code == "EXPECTED_DRIVERS_PRESENT" and "BRAF" in f.summary for f in findings)
    assert any(f.code == "IMMUNE_ESCAPE_DRIVER_MUTATED" and "B2M" in f.summary for f in findings)


def test_bulk_rna_lineage_trufflepig_deconvolution_and_sleuth_cli(tmp_path, capsys):
    # Melanoma RNA inside a liver metastasis biopsy (strong MLANA/PMEL/TYR/SOX10 + liver ALB/APOB background + low B2M)
    expr = tmp_path / "gene_expression.tsv"
    expr.write_text(
        _lines(
            "gene_id\tgene_symbol\ttpm",
            "ENSG1\tMLANA\t420.0",
            "ENSG2\tPMEL\t380.0",
            "ENSG3\tTYR\t150.0",
            "ENSG4\tSOX10\t95.0",
            "ENSG5\tMITF\t65.0",
            "ENSG6\tDCT\t110.0",
            "ENSG7\tALB\t900.0",
            "ENSG8\tAPOB\t250.0",
            "ENSG9\tHP\t300.0",
            "ENSG10\tFGA\t180.0",
            "ENSG11\tFGB\t140.0",
            "ENSG12\tCD3D\t18.0",
            "ENSG13\tCD8A\t22.0",
            "ENSG14\tHLA-A\t3.0",
            "ENSG15\tB2M\t2.5",
        ),
        encoding="utf-8",
    )

    # Trufflepig output containing BOTH sample sleuthing AND therapy recommendations (which must be excluded!)
    tp_dir = tmp_path / "trufflepig"
    tp_dir.mkdir()
    (tp_dir / "PT1_summary.json").write_text(
        json.dumps({
            "inferred_cancer_type": "SKCM",
            "overall_estimate": 0.58,
            "overall_lower": 0.48,
            "overall_upper": 0.68,
            "deconvolution": {"tumor_melanoma": 0.58, "hepatocyte": 0.24, "t_cell": 0.12, "fibroblast": 0.06},
            "therapy_recommendations": [{"drug": "nivolumab", "score": 0.99}],
            "drugs": ["vemurafenib"],
        }),
        encoding="utf-8",
    )

    tp_clean = load_trufflepig_sleuthing_summary(tp_dir)
    assert tp_clean["therapy_recommendations_excluded"] is True
    assert "therapy_recommendations" not in tp_clean
    assert "drugs" not in tp_clean
    assert tp_clean["inferred_cancer_type"] == "SKCM"
    assert tp_clean["deconvolution_fractions"]["hepatocyte"] == 0.24

    # 1. Unknown cancer type -> cleanly infers SKCM + detects liver met background + low APM
    rna_res, rna_findings = sleuth_bulk_rna(gene_expression_tsv=expr, trufflepig_path=tp_dir, annotated_cancer_type=None)
    assert rna_res["inferred_cancer_type"] == "SKCM"
    assert any(f.code == "CANCER_TYPE_INFERRED" and "SKCM" in f.summary for f in rna_findings)
    assert any(f.code == "LIVER_BACKGROUND_DETECTED" for f in rna_findings)
    assert any(f.code == "APM_DOWNREGULATED" for f in rna_findings)

    # 2. Misannotated LUAD triggers ALERT: CANCER_TYPE_MISMATCH via full holistic sleuth + CLI
    out_dir = tmp_path / "sleuth_out"
    rc = cli_main([
        "sleuth",
        "--sample", "PT_MEL",
        "--cancer-type", "LUAD",
        "--gene-expression", str(expr),
        "--trufflepig", str(tp_dir),
        "--output-dir", str(out_dir),
        "--json",
    ])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["schema"] == SLEUTH_REPORT_SCHEMA
    assert payload["verdict"] == "ALERT"
    assert payload["inferred_cancer_type"] == "SKCM"
    assert any(f["code"] == "CANCER_TYPE_MISMATCH" for f in payload["findings"])
    assert (out_dir / "PT_MEL.sleuth_report.json").is_file()
    md_text = (out_dir / "PT_MEL.sleuth_report.md").read_text(encoding="utf-8")
    assert "therapy recs excluded" in md_text
    assert "nivolumab" not in md_text

    # 3. Correctly annotated SKCM confirms cancer type
    rep_ok = run_holistic_sleuth(sample="PT_MEL", annotated_cancer_type="SKCM", gene_expression_tsv=expr, trufflepig_path=tp_dir)
    assert any(f.code == "CANCER_TYPE_CONFIRMED" for f in rep_ok.findings)


def test_pirlygenes_gene_list_integration_and_provenance(tmp_path):
    """Verify magnetar sleuth pulls every gene list from pirlygenes when available."""

    def _fake_tme(cell_type=None):
        table = {
            "T_cell": {"CD3D", "CD3E", "CD8A", "CD4"},
            "B_cell": {"CD19", "MS4A1"},
            "myeloid": {"CD14", "CD68"},
            "fibroblast": {"COL1A1", "FAP", "DCN"},
            "endothelial": {"PECAM1", "VWF"},
        }
        return table.get(cell_type, set())

    def _fake_get_data(name):
        if name == "gene-sets":
            return [
                {"Symbol": "HLA-A", "Category": "MHC1_presentation"},
                {"Symbol": "B2M", "Category": "MHC1_presentation"},
                {"Symbol": "TAP1", "Category": "MHC1_presentation"},
                {"Symbol": "NLRC5", "Category": "MHC1_presentation"},
                {"Symbol": "JAK1", "Category": "Interferon_response"},
                {"Symbol": "STAT1", "Category": "Interferon_response"},
                {"Symbol": "IFNGR1", "Category": "Interferon_response"},
                {"Symbol": "CTNNB1", "Category": "Oncogenes"},
                {"Symbol": "TP53", "Category": "Tumor_suppressors"},
            ]
        if name == "cancer-type-genes":
            return [
                {"Symbol": "CTNNB1", "Cancer_Type": "ACC", "Role": "driver"},
                {"Symbol": "TP53", "Cancer_Type": "ACC", "Role": "suppressor"},
                {"Symbol": "ZNRF3", "Cancer_Type": "ACC", "Role": "suppressor"},
            ]
        return []

    fake_pg = SimpleNamespace(
        __version__="5.19.0",
        lineage_genes_by_cancer_type=lambda direction="high": {
            "ACC": ["CYP11B1", "CYP11B2", "CYP21A2", "NR5A1", "STAR"],
            "LIHC": ["AFP", "ALB", "APOB", "CYP3A4", "F2", "HNF4A"],
            "SKCM": ["MLANA", "PMEL", "TYR", "SOX10"],
        },
        tme_marker_gene_names=_fake_tme,
        hemoglobin_gene_symbols=lambda: {"HBA1", "HBA2", "HBB", "HBD"},
        get_data=_fake_get_data,
        gene_sets_cancer=SimpleNamespace(
            resolve_cancer_type=lambda raw, strict=True: {
                "adrenocortical": "ACC",
                "melanoma": "SKCM",
            }.get(str(raw).lower(), str(raw).upper())
        ),
    )

    assert resolve_cancer_type_code("adrenocortical", pirlygenes_mod=fake_pg) == "ACC"
    panels = load_sleuth_gene_panels(pirlygenes_mod=fake_pg)
    assert panels.source == "pirlygenes"
    assert panels.pirlygenes_version == "5.19.0"
    assert "ACC" in panels.lineage_panels
    assert "AFP" not in panels.liver_background_markers
    assert "ALB" in panels.liver_background_markers
    assert "HBD" in panels.blood_background_markers
    assert "STAT1" in panels.immune_escape_genes
    assert "ZNRF3" in panels.cancer_type_expected_drivers["ACC"]
    assert panels.panel_sources["lineage_panels"] == "pirlygenes:lineage_genes_by_cancer_type"
    assert panels.panel_sources["cancer_type_expected_drivers"] == "pirlygenes:cancer-type-genes"

    # End-to-end ACC sample using pirlygenes panels (not present in minimal builtin fallback)
    acc_expr = tmp_path / "acc_expr.tsv"
    acc_expr.write_text(
        _lines(
            "gene_id\tgene_symbol\ttpm",
            "ENSG1\tCYP11B1\t250.0",
            "ENSG2\tCYP11B2\t190.0",
            "ENSG3\tCYP21A2\t310.0",
            "ENSG4\tNR5A1\t140.0",
            "ENSG5\tSTAR\t280.0",
            "ENSG6\tHBB\t500.0",
            "ENSG7\tHBA1\t420.0",
            "ENSG8\tHBA2\t410.0",
            "ENSG9\tHBD\t260.0",
        ),
        encoding="utf-8",
    )
    acc_vcf = tmp_path / "acc_primary.vcf"
    acc_vcf.write_text(
        _lines(
            "##fileformat=VCFv4.2",
            "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tT",
            "chr22\t29280000\t.\tC\tT\t.\tPASS\tGENE=ZNRF3\tGT:AF:DP\t0/1:0.45:80",
            "chr2\t191840000\t.\tG\tA\t.\tPASS\tGENE=STAT1\tGT:AF:DP\t0/1:0.32:70",
        ),
        encoding="utf-8",
    )

    rep = run_holistic_sleuth(
        sample="PT_ACC",
        annotated_cancer_type="ACC",
        site_vcfs={"primary": acc_vcf},
        gene_expression_tsv=acc_expr,
        gene_panels=panels,
    )
    assert rep.inferred_cancer_type == "ACC"
    assert rep.gene_list_metadata["source"] == "pirlygenes"
    assert rep.gene_list_metadata["pirlygenes_version"] == "5.19.0"
    assert any(f.code == "CANCER_TYPE_CONFIRMED" for f in rep.findings)
    assert any(f.code == "EXPECTED_DRIVERS_PRESENT" and "ZNRF3" in f.summary for f in rep.findings)
    assert any(f.code == "IMMUNE_ESCAPE_DRIVER_MUTATED" and "STAT1" in f.summary for f in rep.findings)
    assert any(f.code == "HIGH_GLOBIN_BLOOD_CONTENT" for f in rep.findings)
    md = rep.render_markdown()
    assert "pirlygenes (v5.19.0)" in md


def test_sleuth_filters_intronic_ann_passengers_and_maps_ensg_tpm_and_lineage_family(tmp_path):
    """Real WGS/CCLE regressions: ENSG-only TPM tables, melanocytic lineage family tie, and MODIFIER ANN filtering."""
    from magnetar.sleuth import SleuthGenePanels, _load_symbol_tpm

    # 1. ENSG-only TPM table resolves via mapping (stripping .N versions)
    ensg_tsv = tmp_path / "ccle.tpm.tsv"
    ensg_tsv.write_text(
        _lines(
            "gene_id\ttpm",
            "ENSG00000120215.10\t210.0",
            "ENSG00000185664\t215.0",
            "ENSG00000077498\t750.0",
            "ENSG00000080166\t480.0",
            "ENSG00000187098\t80.0",
        ),
        encoding="utf-8",
    )
    mapped = _load_symbol_tpm(
        ensg_tsv,
        ensg_to_symbol={
            "ENSG00000120215": "MLANA",
            "ENSG00000185664": "PMEL",
            "ENSG00000077498": "TYR",
            "ENSG00000080166": "DCT",
            "ENSG00000187098": "MITF",
        },
    )
    assert mapped["MLANA"] == 210.0
    assert mapped["TYR"] == 750.0

    # 2. Intronic MODIFIER UV passengers in JAK1 do not trigger false immune-escape warnings,
    #    while coding BRAF V600E + CDKN2A frameshift are detected even on single-site assay_somatic_vcfs.
    wgs_vcf = tmp_path / "colo_wgs.vcf"
    wgs_vcf.write_text(
        _lines(
            "##fileformat=VCFv4.2",
            "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tT",
            "chr1\t64973893\t.\tG\tA\t.\tPASS\tANN=A|intron_variant|MODIFIER|JAK1|ENSG00000162434\tGT:AF:DP\t0/1:0.95:60",
            "chr7\t140753336\t.\tA\tT\t.\tPASS\tANN=T|missense_variant|MODERATE|BRAF|ENSG00000157764\tGT:AF:DP\t0/1:0.74:70",
            "chr9\t21971154\t.\tCCG\tC\t.\tPASS\tANN=C|frameshift_variant|HIGH|CDKN2A|ENSG00000147889\tGT:AF:DP\t0/1:0.96:50",
        ),
        encoding="utf-8",
    )
    sym_expr = tmp_path / "colo_sym.tsv"
    sym_expr.write_text(
        _lines(
            "gene_symbol\ttpm",
            "MLANA\t210.0",
            "PMEL\t215.0",
            "TYR\t750.0",
            "DCT\t480.0",
            "MITF\t80.0",
            "SOX10\t305.0",
        ),
        encoding="utf-8",
    )
    # Two closely tied melanocytic panels (UVM slightly above SKCM) should still confirm annotated SKCM!
    mel_panels = SleuthGenePanels(
        source="pirlygenes",
        lineage_panels={
            "UVM": ("MLANA", "PMEL", "TYR", "DCT", "MITF", "SOX10"),
            "SKCM": ("MLANA", "PMEL", "TYR", "DCT", "MITF"),
            "LUAD": ("NKX2-1", "NAPSA", "SFTPB"),
        },
    )
    rep = run_holistic_sleuth(
        sample="COLO829",
        annotated_cancer_type="SKCM",
        specimen_type="cell_line",
        normal_specimen_type="lcl",
        assay_somatic_vcfs={"ont_wgs": wgs_vcf},
        gene_expression_tsv=sym_expr,
        gene_panels=mel_panels,
    )
    assert rep.verdict == "PASS"
    assert rep.inferred_cancer_type == "SKCM"
    assert any(f.code == "CANCER_TYPE_CONFIRMED" for f in rep.findings)
    assert any(f.code == "EXPECTED_DRIVERS_PRESENT" and "BRAF" in f.summary and "CDKN2A" in f.summary for f in rep.findings)
    assert not any(f.code == "IMMUNE_ESCAPE_DRIVER_MUTATED" for f in rep.findings)
    drv_genes = [d["gene"] for d in rep.multisite_clonality["drivers_detected"]]
    assert drv_genes == ["BRAF", "CDKN2A"]

def test_sleuth_requires_multiple_sites_with_calls_for_overlap(tmp_path):
    path = tmp_path / "one.vcf"
    header = _lines("##fileformat=VCFv4.2", "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO")
    path.write_text(header + "chr7\t140753336\t.\tA\tT\t.\tPASS\tGENE=BRAF\n")
    for report in (
        run_holistic_sleuth(site_vcfs={"first": path}),
        run_holistic_sleuth(assay_somatic_vcfs={"short": path, "long": path}),
    ):
        assert report.to_dict()["schema"] == "magnetar.sleuth_report.v2"
        summary = report.multisite_clonality
        assert summary["total_unique_mutations"] == 1
        assert not summary["sharing_assessed"]
        assert summary["clonal_inference_performed"] is False
        for key in (
            "shared_all_sites_count",
            "shared_subset_sites_count",
            "single_site_only_count",
            "shared_all_sites_fraction",
        ):
            assert summary[key] is None
        assert summary["drivers_detected"][0]["detection_sharing"] == "detected"
        assert summary["drivers_detected"][0]["clonality"] == "unassessed"
        md = report.render_markdown()
        assert "Cross-site sharing was not assessed" in md
        assert "BRAF" in md and "truncal" not in md.lower()
    path.write_text(header)
    summary, findings = analyze_multisite_clonality({"first": path, "second": path})
    assert not summary["sharing_assessed"]
    assert not any(f.code == "SITE_CALL_OVERLAP" for f in findings)
