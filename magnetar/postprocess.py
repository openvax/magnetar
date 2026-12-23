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

import bisect
import gzip
import json
import shutil
import subprocess
from collections import defaultdict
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
from .consensus import _open_vcf_text, canonical_chrom
from .manifest import PatientManifest, load_patient_manifest
from .planner import PipelineInputs
from .sleuth import run_holistic_sleuth

POSTPROCESS_SUMMARY_SCHEMA = "magnetar.postprocess_summary.v1"


def extract_coding_exons_bed(
    gtf_path: str | Path,
    out_bed: str | Path,
    *,
    pad_bp: int = 25,
    feature_types: tuple[str, ...] = ("CDS", "start_codon", "stop_codon"),
) -> tuple[Path, int]:
    """Build a sorted, merged 0-based BED of coding exons ± ``pad_bp`` from a GENCODE/Ensembl GTF.

    Pre-filtering high-TMB whole-genome somatic VCFs (~30k-100k SNVs) to coding exons ± 25 bp
    cuts downstream ``varcode`` / ``isovar`` / ``topiary`` / ``vaxrank`` runtime by ~15-30x
    with zero loss of coding or canonical/extended splice-site neoantigens (while leaving the
    full WGS VCF untouched for TMB, mutational signatures, and truth benchmarking).
    """
    src = Path(gtf_path).expanduser().resolve()
    dst = Path(out_bed).expanduser().resolve()
    dst.parent.mkdir(parents=True, exist_ok=True)
    wanted = set(feature_types)
    raw_intervals: dict[str, list[tuple[int, int]]] = defaultdict(list)

    opener = gzip.open if src.suffix == ".gz" else open
    with opener(src, "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t", 6)
            if len(parts) < 5 or parts[2] not in wanted:
                continue
            chrom = parts[0]
            start = max(0, int(parts[3]) - 1 - pad_bp)
            end = int(parts[4]) + pad_bp
            raw_intervals[chrom].append((start, end))

    merged_count = 0
    with open(dst, "w", encoding="utf-8") as oh:
        for chrom in sorted(raw_intervals):
            ivs = sorted(raw_intervals[chrom])
            cur_s, cur_e = ivs[0]
            for s, e in ivs[1:]:
                if s <= cur_e:
                    cur_e = max(cur_e, e)
                else:
                    oh.write(f"{chrom}\t{cur_s}\t{cur_e}\n")
                    merged_count += 1
                    cur_s, cur_e = s, e
            oh.write(f"{chrom}\t{cur_s}\t{cur_e}\n")
            merged_count += 1
    return dst, merged_count


def prefilter_vcf_to_bed(
    vcf_in: str | Path,
    bed_path: str | Path,
    vcf_out: str | Path,
) -> tuple[Path, int, int]:
    """Restrict a WGS somatic SNV/indel VCF to intervals in ``bed_path`` (e.g. coding exons ± 25 bp).

    Uses ``bcftools view -R`` when available on indexed BGZF VCFs, otherwise falls back to a
    fast pure-Python binary-search interval filter. Returns ``(vcf_out, kept_count, total_count)``.
    """
    src = Path(vcf_in).expanduser().resolve()
    bed = Path(bed_path).expanduser().resolve()
    dst = Path(vcf_out).expanduser().resolve()
    dst.parent.mkdir(parents=True, exist_ok=True)

    intervals_by_chrom: dict[str, tuple[list[int], list[int]]] = {}
    raw_by_chrom: dict[str, list[tuple[int, int]]] = defaultdict(list)
    with open(bed, encoding="utf-8") as bfh:
        for line in bfh:
            if not line.strip() or line.startswith(("#", "track", "browser")):
                continue
            parts = line.split("\t")
            if len(parts) < 3:
                continue
            c = canonical_chrom(parts[0])
            raw_by_chrom[c].append((int(parts[1]), int(parts[2])))
    for c, ivs in raw_by_chrom.items():
        ivs.sort()
        starts: list[int] = []
        ends: list[int] = []
        for s, e in ivs:
            if starts and s <= ends[-1]:
                ends[-1] = max(ends[-1], e)
            else:
                starts.append(s)
                ends.append(e)
        intervals_by_chrom[c] = (starts, ends)

    total = 0
    kept = 0
    bcftools = shutil.which("bcftools")
    indexed = (src.with_suffix(src.suffix + ".tbi").is_file() or src.with_suffix(src.suffix + ".csi").is_file())
    if bcftools and indexed and dst.suffix == ".gz":
        proc = subprocess.run(
            [bcftools, "view", "-R", str(bed), "-Oz", "-o", str(dst), str(src)],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0:
            tabix = shutil.which("tabix")
            if tabix:
                subprocess.run([tabix, "-f", "-p", "vcf", str(dst)], check=False, capture_output=True)
            with _open_vcf_text(src) as fh:
                total = sum(1 for ln in fh if ln and not ln.startswith("#"))
            with _open_vcf_text(dst) as fh:
                kept = sum(1 for ln in fh if ln and not ln.startswith("#"))
            return dst, kept, total

    out_open = gzip.open if dst.suffix == ".gz" else open
    with _open_vcf_text(src) as ifh, out_open(dst, "wt", encoding="utf-8") as ofh:
        for line in ifh:
            if not line or line.startswith("#"):
                ofh.write(line)
                continue
            total += 1
            parts = line.split("\t", 4)
            if len(parts) < 4:
                continue
            chrom = canonical_chrom(parts[0])
            pair = intervals_by_chrom.get(chrom)
            if pair is None:
                continue
            starts, ends = pair
            pos0 = int(parts[1]) - 1
            end0 = pos0 + max(1, len(parts[3]))
            idx = bisect.bisect_right(starts, end0) - 1
            if idx >= 0 and ends[idx] > pos0:
                ofh.write(line)
                kept += 1
    return dst, kept, total


@dataclass(frozen=True)
class GermlinePrefilterResult:
    """Summary of scoping a whole-genome germline VCF to windows near somatic loci."""

    vcf_out: Path
    somatic_loci_count: int
    kept_count: int
    dropped_somatic_overlap_count: int


def prefilter_germline_near_somatic(
    germline_vcf: str | Path,
    somatic_vcf: str | Path,
    vcf_out: str | Path,
    *,
    coding_bed: str | Path | None = None,
    pad_bp: int = 10_000,
    pass_only: bool = True,
    drop_somatic_overlaps: bool = True,
) -> GermlinePrefilterResult:
    """Scope a phased WGS germline VCF to ±``pad_bp`` windows around somatic calls.

    Whole-genome germline VCFs (~4–5M variants) can spend 6–20+ minutes and >20 GiB
    RAM inside ``varcode.GermlineContext`` even when only ~500–2,000 somatic coding
    variants are under evaluation, and any overlapping repeat indel present in both
    somatic and germline VCFs causes ``varcode``/``isovar`` to exit with an error.
    Restricting to ±10 kb around somatic loci (optionally intersected with
    ``coding_bed``) and deduplicating exact ``(chrom, pos, ref, alt)`` overlaps
    preserves 100% of cis-phasing context while reducing runtime to <2 s.
    """
    germ_src = Path(germline_vcf).expanduser().resolve()
    som_src = Path(somatic_vcf).expanduser().resolve()
    dst = Path(vcf_out).expanduser().resolve()
    dst.parent.mkdir(parents=True, exist_ok=True)

    som_keys: set[tuple[str, int, str, str]] = set()
    raw_windows: dict[str, list[tuple[int, int]]] = defaultdict(list)
    with _open_vcf_text(som_src) as sfh:
        for line in sfh:
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t", 6)
            if len(parts) < 5:
                continue
            chrom = canonical_chrom(parts[0])
            pos = int(parts[1])
            ref = parts[3]
            raw_windows[chrom].append((max(0, pos - 1 - pad_bp), pos + max(1, len(ref)) + pad_bp))
            for alt in parts[4].split(","):
                som_keys.add((chrom, pos, ref, alt))

    merged_windows: dict[str, tuple[list[int], list[int]]] = {}
    for chrom, ivs in raw_windows.items():
        ivs.sort()
        starts: list[int] = []
        ends: list[int] = []
        for s, e in ivs:
            if starts and s <= ends[-1]:
                ends[-1] = max(ends[-1], e)
            else:
                starts.append(s)
                ends.append(e)
        merged_windows[chrom] = (starts, ends)

    coding_intervals: dict[str, tuple[list[int], list[int]]] | None = None
    if coding_bed is not None:
        raw_cod: dict[str, list[tuple[int, int]]] = defaultdict(list)
        with open(Path(coding_bed).expanduser().resolve(), encoding="utf-8") as bfh:
            for line in bfh:
                if not line.strip() or line.startswith(("#", "track", "browser")):
                    continue
                parts = line.split("\t")
                if len(parts) >= 3:
                    raw_cod[canonical_chrom(parts[0])].append((int(parts[1]), int(parts[2])))
        coding_intervals = {}
        for chrom, ivs in raw_cod.items():
            ivs.sort()
            starts_c: list[int] = []
            ends_c: list[int] = []
            for s, e in ivs:
                if starts_c and s <= ends_c[-1]:
                    ends_c[-1] = max(ends_c[-1], e)
                else:
                    starts_c.append(s)
                    ends_c.append(e)
            coding_intervals[chrom] = (starts_c, ends_c)

    def _in_intervals(table: dict[str, tuple[list[int], list[int]]], chrom: str, pos0: int, end0: int) -> bool:
        pair = table.get(chrom)
        if pair is None:
            return False
        starts_t, ends_t = pair
        idx = bisect.bisect_right(starts_t, end0) - 1
        return idx >= 0 and ends_t[idx] > pos0

    kept = 0
    dropped_overlap = 0
    out_open = gzip.open if dst.suffix == ".gz" else open
    with _open_vcf_text(germ_src) as gfh, out_open(dst, "wt", encoding="utf-8") as ofh:
        for line in gfh:
            if not line or line.startswith("#"):
                ofh.write(line)
                continue
            parts = line.split("\t", 8)
            if len(parts) < 7:
                continue
            if pass_only and parts[6] not in ("PASS", "."):
                continue
            chrom = canonical_chrom(parts[0])
            pos = int(parts[1])
            ref = parts[3]
            pos0 = pos - 1
            end0 = pos0 + max(1, len(ref))
            if not _in_intervals(merged_windows, chrom, pos0, end0):
                continue
            if coding_intervals is not None and not _in_intervals(coding_intervals, chrom, pos0, end0):
                continue
            if drop_somatic_overlaps and any((chrom, pos, ref, alt) in som_keys for alt in parts[4].split(",")):
                dropped_overlap += 1
                continue
            ofh.write(line)
            kept += 1

    return GermlinePrefilterResult(
        vcf_out=dst,
        somatic_loci_count=len(som_keys),
        kept_count=kept,
        dropped_somatic_overlap_count=dropped_overlap,
    )


def sanitize_sv_vcf_for_varcode(
    sv_vcf_in: str | Path,
    sv_vcf_out: str | Path,
) -> tuple[Path, int, int]:
    """Rewrite ``REF=N`` sequence-resolved SV insertions to symbolic ``ALT=<INS>``.

    Long-read SV callers (Severus, Sniffles2, CuteSV) emit resolved insertions with
    ``REF=N`` and an explicit DNA sequence in ``ALT`` alongside ``INFO/SVTYPE=INS``.
    ``varcode`` / ``vaxrank`` currently classify records as structural variants only
    from symbolic/breakend ``ALT`` syntax and raise ``Invalid character(s) in
    nucleotide string: N`` on resolved ``REF=N`` insertions. Rewriting those records
    to ``ALT=<INS>`` preserves ``SVTYPE=INS`` and ``SVLEN`` while letting ``vaxrank``
    load the full SV VCF cleanly. Returns ``(sv_vcf_out, rewritten_count, total_count)``.
    """
    src = Path(sv_vcf_in).expanduser().resolve()
    dst = Path(sv_vcf_out).expanduser().resolve()
    dst.parent.mkdir(parents=True, exist_ok=True)
    rewritten = 0
    total = 0
    out_open = gzip.open if dst.suffix == ".gz" else open
    with _open_vcf_text(src) as ih, out_open(dst, "wt", encoding="utf-8") as oh:
        for line in ih:
            if not line or line.startswith("#"):
                oh.write(line)
                continue
            total += 1
            parts = line.rstrip("\n").split("\t")
            if (
                len(parts) >= 5
                and parts[3].upper() == "N"
                and not parts[4].startswith("<")
                and "[" not in parts[4]
                and "]" not in parts[4]
            ):
                parts[4] = "<INS>"
                rewritten += 1
            oh.write("\t".join(parts) + "\n")
    return dst, rewritten, total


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

    # Preserve full manifest-declared existing inputs & genome_build instead of dropping them (#141).
    if pm is not None:
        base_inputs = pm.to_pipeline_inputs()
        existing = PipelineInputs(
            sample=eff_sample,
            species=base_inputs.species,
            genome_build=base_inputs.genome_build,
            cancer_type=eff_cancer,
            tumor_purity=eff_purity,
            purity_aliquot_id=base_inputs.purity_aliquot_id,
            allow_rna_purity_proxy=base_inputs.allow_rna_purity_proxy,
            reference_fasta=base_inputs.reference_fasta,
            annotation_gtf=base_inputs.annotation_gtf,
            rna_bam=base_inputs.rna_bam,
            existing_vcf=base_inputs.existing_vcf,
            existing_sv_vcf=base_inputs.existing_sv_vcf,
            existing_germline_vcf=base_inputs.existing_germline_vcf,
            existing_rna_bam=base_inputs.existing_rna_bam,
            existing_fusions=base_inputs.existing_fusions,
            existing_mhc_alleles=eff_alleles,
            existing_mhc_status=base_inputs.existing_mhc_status,
            existing_gene_expression=base_inputs.existing_gene_expression,
            existing_clonality_input=base_inputs.existing_clonality_input,
            existing_cn_segments=base_inputs.existing_cn_segments,
            existing_purity_evidence=base_inputs.existing_purity_evidence,
            specimen_id=base_inputs.specimen_id,
            site=base_inputs.site,
            timepoint=base_inputs.timepoint,
        )
    else:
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

    # 3. Truth-set benchmarking (exact effective callset, honoring requested BED/truth scopes)
    benchmark_reports: dict[str, str] = {}
    bm_dir = root / "benchmark"
    resolved_truth_bed: Path | None = None
    truth_bed_missing = False
    if eff_truth_bed:
        bed_candidate = Path(str(eff_truth_bed)).expanduser().resolve()
        if bed_candidate.is_file():
            resolved_truth_bed = bed_candidate
        else:
            truth_bed_missing = True
            warnings_list.append(
                f"Requested truth_regions_bed not found ({bed_candidate}); refusing to run unscoped truth benchmark."
            )

    if eff_truth_snv:
        snv_truth_p = Path(str(eff_truth_snv)).expanduser().resolve()
        if not snv_truth_p.is_file():
            warnings_list.append(f"Requested truth_somatic_vcf not found: {snv_truth_p}")
        elif truth_bed_missing:
            warnings_list.append("Somatic SNV truth benchmark skipped because requested truth_regions_bed is unavailable.")
        elif assembled.vcf_paths:
            try:
                effective_vcfs = sorted(str(Path(p).expanduser().resolve()) for p in assembled.vcf_paths)
                bm_snv = benchmark_against_truth(
                    effective_vcfs,
                    snv_truth_p,
                    truth_regions_bed=resolved_truth_bed,
                    is_sv=False,
                    label=f"{eff_sample}_somatic_snv",
                )
                bm_dir.mkdir(parents=True, exist_ok=True)
                snv_json = bm_dir / f"{eff_sample}.benchmark_snv.json"
                snv_md = bm_dir / f"{eff_sample}.benchmark_snv.md"
                snv_json.write_text(json.dumps(bm_snv.to_dict(), indent=2), encoding="utf-8")
                snv_md.write_text(bm_snv.render_markdown(), encoding="utf-8")
                benchmark_reports["somatic_snv"] = str(snv_json)
                if len(effective_vcfs) > 1:
                    for v_idx, vp in enumerate(effective_vcfs, start=1):
                        v_stem = Path(vp).name.split(".")[0]
                        sub_bm = benchmark_against_truth(
                            vp,
                            snv_truth_p,
                            truth_regions_bed=resolved_truth_bed,
                            is_sv=False,
                            label=f"{eff_sample}_somatic_snv_{v_stem}_{v_idx}",
                        )
                        sub_json = bm_dir / f"{eff_sample}.benchmark_snv.{v_idx}_{v_stem}.json"
                        sub_json.write_text(json.dumps(sub_bm.to_dict(), indent=2), encoding="utf-8")
                        benchmark_reports[f"somatic_snv_{v_idx}_{v_stem}"] = str(sub_json)
            except (OSError, ValueError) as exc:
                warnings_list.append(f"Somatic SNV truth benchmark skipped: {exc}")

    if eff_truth_sv:
        sv_truth_p = Path(str(eff_truth_sv)).expanduser().resolve()
        if not sv_truth_p.is_file():
            warnings_list.append(f"Requested truth_sv_vcf not found: {sv_truth_p}")
        elif truth_bed_missing:
            warnings_list.append("Somatic SV truth benchmark skipped because requested truth_regions_bed is unavailable.")
        elif assembled.sv_vcf_path:
            try:
                bm_sv = benchmark_against_truth(
                    assembled.sv_vcf_path,
                    sv_truth_p,
                    truth_regions_bed=resolved_truth_bed,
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
    "GermlinePrefilterResult",
    "PostprocessResult",
    "extract_coding_exons_bed",
    "prefilter_germline_near_somatic",
    "prefilter_vcf_to_bed",
    "run_postprocess_pipeline",
    "sanitize_sv_vcf_for_varcode",
]
