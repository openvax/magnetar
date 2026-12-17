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

"""Unified single-command post-NGS orchestrator for ``magnetar``.

Replaces manual multi-command chaining (``magnetar consensus`` +
``magnetar sleuth`` + ``magnetar benchmark`` + ``magnetar assemble`` +
``vaxrank``) with one clean, repeatable pipeline step that:

1. Reconciles multi-assay somatic SNV/indel and SV VCFs when >1 VCF exists.
2. Runs holistic QC, lineage confirmation, driver/immune-escape audit, and
   bulk-RNA TME deconvolution (``magnetar.sleuth`` + ``pirlygenes``).
3. Benchmarks somatic SNV/indel and SV calls against truth VCFs automatically
   whenever a ``PatientManifest`` declares ``truth_somatic_vcf`` / ``truth_sv_vcf``.
4. Assembles canonical OpenVax / Vaxrank inputs (wiring patient HLA alleles,
   MHC allele status, cancer type, purity, germline VCF, SV VCF, fusions, TPM).
5. Optionally invokes ``vaxrank`` while automatically preserving standalone
   **Isovar** (``isovar/<sample>.isovar.csv``), **Topiary**
   (``topiary/<sample>.epitopes.tsv``, ``topiary/<sample>.neoepitopes.csv``),
   and **Vaxrank** (``vaxrank/`` + ``tumor_board_dossier.json``) outputs in a
   single unified pass.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .assemble import (
    AssembledVaxrankInputs,
    assemble_vaxrank_inputs,
    build_vaxrank_command,
    discover_outputs,
    run_vaxrank,
)
from .compare import benchmark_against_truth
from .manifest import PatientManifest, load_patient_manifest
from .planner import PipelineInputs
from .sleuth import run_holistic_sleuth

POSTPROCESS_SUMMARY_SCHEMA = "magnetar.postprocess_summary.v1"


@dataclass(frozen=True)
class PostprocessResult:
    """Consolidated receipt from the unified post-NGS -> Isovar/Topiary/Vaxrank chain."""

    schema: str = POSTPROCESS_SUMMARY_SCHEMA
    sample: str = "patient"
    output_dir: str = ""
    assembled: dict[str, Any] = field(default_factory=dict)
    sleuth_verdict: str | None = None
    sleuth_json_path: str | None = None
    sleuth_md_path: str | None = None
    benchmark_reports: dict[str, str] = field(default_factory=dict)
    vaxrank_command: tuple[str, ...] = field(default_factory=tuple)
    vaxrank_executed: bool = False
    isovar_csv_path: str | None = None
    topiary_epitopes_path: str | None = None
    topiary_neoepitopes_path: str | None = None
    vaxrank_output_dir: str | None = None
    summary_path: str | None = None
    warnings: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            **asdict(self),
            "vaxrank_command": list(self.vaxrank_command),
            "warnings": list(self.warnings),
        }


def run_postprocess_pipeline(
    output_dir: str | Path,
    *,
    sample: str | None = None,
    manifest: PatientManifest | str | Path | None = None,
    cancer_type: str | None = None,
    specimen_type: str | None = None,
    mhc_alleles: Sequence[str] = (),
    tumor_purity: float | None = None,
    truth_somatic_vcf: str | Path | None = None,
    truth_sv_vcf: str | Path | None = None,
    truth_regions_bed: str | Path | None = None,
    reconcile_vcfs: bool = True,
    run_sleuth: bool = True,
    execute_vaxrank: bool = False,
    preserve_isovar_topiary: bool = True,
    vaxrank_bin: str | None = None,
    vaxrank_output_dir: str | Path | None = None,
    vaxrank_extra_args: Sequence[str] = (),
    mhc_predictor: str | None = None,
) -> PostprocessResult:
    """Run consensus + sleuth + truth benchmark + assemble + optional Vaxrank in one call."""
    root = Path(output_dir).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    warnings_list: list[str] = []

    pm: PatientManifest | None = None
    if isinstance(manifest, PatientManifest):
        pm = manifest
    elif manifest is not None:
        pm = load_patient_manifest(manifest)

    eff_sample = sample or (pm.patient_id if pm is not None else "patient")
    eff_cancer = cancer_type or (pm.cancer_type if pm is not None else None)
    eff_specimen = specimen_type or (pm.specimen_type if pm is not None else None)
    eff_alleles = tuple(mhc_alleles) or (pm.existing_mhc_alleles if pm is not None else ())
    eff_purity = tumor_purity if tumor_purity is not None else (pm.tumor_purity if pm is not None else None)
    eff_truth_snv = truth_somatic_vcf or (pm.truth_somatic_vcf if pm is not None else None)
    eff_truth_sv = truth_sv_vcf or (pm.truth_sv_vcf if pm is not None else None)
    eff_truth_bed = truth_regions_bed or (pm.truth_regions_bed if pm is not None else None)

    existing = PipelineInputs(
        sample=eff_sample,
        cancer_type=eff_cancer,
        tumor_purity=eff_purity,
        existing_mhc_alleles=eff_alleles,
    )

    # 1. Assemble + auto-reconcile multi-assay somatic SNVs and SVs when >1 VCF present
    assembled: AssembledVaxrankInputs = assemble_vaxrank_inputs(
        root,
        sample=eff_sample,
        existing_inputs=existing,
        tumor_purity=eff_purity,
        cancer_type=eff_cancer,
        reconcile_multi_assay=reconcile_vcfs,
    )
    warnings_list.extend(assembled.warnings)

    discovered = discover_outputs(root)

    # 2. Holistic sleuth QC (lineage confirmation, coding drivers/immune escape, bulk TME deconvolution)
    sleuth_verdict: str | None = None
    sleuth_json_path: str | None = None
    sleuth_md_path: str | None = None
    if run_sleuth:
        assay_somatic = {
            f"{p.parent.name}_{i}": p for i, p in enumerate(discovered["somatic_vcf"], start=1)
        }
        germline_map = {
            f"{p.parent.name}_{i}": p for i, p in enumerate(discovered["germline_vcf"], start=1)
        }
        try:
            sleuth_dir = root / "sleuth"
            report = run_holistic_sleuth(
                sample=eff_sample,
                annotated_cancer_type=eff_cancer,
                specimen_type=eff_specimen or "tissue",
                germline_vcfs=germline_map or None,
                assay_somatic_vcfs=assay_somatic or None,
                gene_expression_tsv=assembled.gene_expression_table_path,
                output_dir=sleuth_dir,
            )
            sleuth_dir.mkdir(parents=True, exist_ok=True)
            s_json = sleuth_dir / f"{eff_sample}.sleuth.json"
            s_md = sleuth_dir / f"{eff_sample}.sleuth.md"
            s_json.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
            s_md.write_text(report.render_markdown(), encoding="utf-8")
            sleuth_verdict = report.verdict
            sleuth_json_path = str(s_json)
            sleuth_md_path = str(s_md)
        except (OSError, ValueError) as exc:
            warnings_list.append(f"Holistic sleuth QC skipped: {exc}")

    # 3. Truth-set benchmarking (only when local truth VCFs are configured & accessible)
    benchmark_reports: dict[str, str] = {}
    bm_dir = root / "benchmark"
    if eff_truth_snv and Path(str(eff_truth_snv)).is_file() and assembled.vcf_paths:
        try:
            bm_snv = benchmark_against_truth(
                assembled.vcf_paths[0],
                eff_truth_snv,
                truth_regions_bed=eff_truth_bed if eff_truth_bed and Path(str(eff_truth_bed)).is_file() else None,
                is_sv=False,
                label=f"{eff_sample}_somatic_snv",
            )
            bm_dir.mkdir(parents=True, exist_ok=True)
            snv_json = bm_dir / f"{eff_sample}.benchmark_snv.json"
            snv_md = bm_dir / f"{eff_sample}.benchmark_snv.md"
            snv_json.write_text(json.dumps(bm_snv.to_dict(), indent=2), encoding="utf-8")
            snv_md.write_text(bm_snv.render_markdown(), encoding="utf-8")
            benchmark_reports["somatic_snv"] = str(snv_json)
        except (OSError, ValueError) as exc:
            warnings_list.append(f"Somatic SNV truth benchmark skipped: {exc}")

    if eff_truth_sv and Path(str(eff_truth_sv)).is_file() and assembled.sv_vcf_path:
        try:
            bm_sv = benchmark_against_truth(
                assembled.sv_vcf_path,
                eff_truth_sv,
                is_sv=True,
                label=f"{eff_sample}_somatic_sv",
            )
            bm_dir.mkdir(parents=True, exist_ok=True)
            sv_json = bm_dir / f"{eff_sample}.benchmark_sv.json"
            sv_md = bm_dir / f"{eff_sample}.benchmark_sv.md"
            sv_json.write_text(json.dumps(bm_sv.to_dict(), indent=2), encoding="utf-8")
            sv_md.write_text(bm_sv.render_markdown(), encoding="utf-8")
            benchmark_reports["somatic_sv"] = str(sv_json)
        except (OSError, ValueError) as exc:
            warnings_list.append(f"Somatic SV truth benchmark skipped: {exc}")

    # 4. Build unified Vaxrank command that preserves standalone Isovar + Topiary + Vaxrank outputs
    vx_out_dir = Path(vaxrank_output_dir).expanduser().resolve() if vaxrank_output_dir else (root / "vaxrank")
    isovar_csv = root / "isovar" / f"{eff_sample}.isovar.csv"
    topiary_epitopes = root / "topiary" / f"{eff_sample}.epitopes.tsv"
    topiary_neoepitopes = root / "topiary" / f"{eff_sample}.neoepitopes.csv"

    extra_list = [str(tok) for tok in vaxrank_extra_args if str(tok)]
    if mhc_predictor and "--mhc-predictor" not in extra_list:
        extra_list.extend(["--mhc-predictor", mhc_predictor])
    elif (assembled.mhc_alleles or assembled.mhc_allele_status_path) and "--mhc-predictor" not in extra_list:
        extra_list.extend(["--mhc-predictor", "mhcflurry"])

    if preserve_isovar_topiary:
        if "--output-isovar-csv" not in extra_list:
            extra_list.extend(["--output-isovar-csv", str(isovar_csv)])
        if "--output-epitopes" not in extra_list and "--no-output-epitopes" not in extra_list:
            extra_list.extend(["--output-epitopes", str(topiary_epitopes)])
        if "--output-neoepitope-report" not in extra_list:
            extra_list.extend(["--output-neoepitope-report", str(topiary_neoepitopes)])
        if "--output-passing-variants-csv" not in extra_list:
            extra_list.extend(["--output-passing-variants-csv", str(vx_out_dir / f"{eff_sample}.passing_variants.csv")])
        if "--output-tumor-board-dossier" not in extra_list:
            extra_list.extend(
                ["--output-tumor-board-dossier", str(vx_out_dir / f"{eff_sample}.tumor_board_dossier.json")]
            )

    vx_cmd: tuple[str, ...] = ()
    vx_executed = False
    if assembled.recommended_vaxrank_flags:
        vx_cmd = build_vaxrank_command(
            assembled,
            vaxrank_bin=vaxrank_bin,
            output_dir=vx_out_dir,
            extra_args=extra_list,
        )
        if execute_vaxrank:
            isovar_csv.parent.mkdir(parents=True, exist_ok=True)
            topiary_epitopes.parent.mkdir(parents=True, exist_ok=True)
            vx_out_dir.mkdir(parents=True, exist_ok=True)
            run_vaxrank(
                assembled,
                vaxrank_bin=vaxrank_bin,
                output_dir=vx_out_dir,
                extra_args=extra_list,
                check=True,
            )
            vx_executed = True

    summary_path = root / f"{eff_sample}.postprocess_summary.json"
    result = PostprocessResult(
        sample=eff_sample,
        output_dir=str(root),
        assembled=assembled.to_dict(),
        sleuth_verdict=sleuth_verdict,
        sleuth_json_path=sleuth_json_path,
        sleuth_md_path=sleuth_md_path,
        benchmark_reports=benchmark_reports,
        vaxrank_command=vx_cmd,
        vaxrank_executed=vx_executed,
        isovar_csv_path=str(isovar_csv) if preserve_isovar_topiary else None,
        topiary_epitopes_path=str(topiary_epitopes) if preserve_isovar_topiary else None,
        topiary_neoepitopes_path=str(topiary_neoepitopes) if preserve_isovar_topiary else None,
        vaxrank_output_dir=str(vx_out_dir),
        summary_path=str(summary_path),
        warnings=tuple(warnings_list),
    )
    summary_path.write_text(json.dumps(result.to_dict(), indent=2), encoding="utf-8")
    return result


__all__ = [
    "POSTPROCESS_SUMMARY_SCHEMA",
    "PostprocessResult",
    "run_postprocess_pipeline",
]
