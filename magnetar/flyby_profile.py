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

"""Optional ``flyby`` (pirl-unc/flyby) integration for unified tumor-state profiling.

Delegates genome-wide copy number / purity / ploidy / WGD, full-WGS Parakeet
clonality, LINX-style SV-to-CN reconciliation, bulk RNA deconvolution, and
allele-specific HLA/immune-escape disruption profiling to ``flyby`` when
installed, while translating outputs cleanly into Magnetar's ``audit.yaml``,
``sample_report.{yaml,html}``, and Vaxrank 4.0+ input contracts.
"""

from __future__ import annotations

import importlib
import importlib.util
import logging
import shutil
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .tumor_profiler import (
    CopyNumberLohResult,
    CopyNumberSegment,
    DepthBin,
    load_imgt_hla_allele_sequences,
)

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class FlybyProfileOutput:
    """Normalized summary and artifact paths produced by a ``flyby`` profiling pass."""

    flyby_version: str
    output_dir: Path
    cn_result: CopyNumberLohResult | None
    cn_segments_tsv: Path | None
    purity_evidence_json: Path | None
    clonality_tsv: Path | None
    mhc_allele_status_json: Path | None
    sv_annotations_tsv: Path | None
    immune_genes_tsv: Path | None
    summary_md: Path | None
    tumor_state_yaml: Path | None
    copy_number_audit: dict[str, Any] | None
    clonality_audit: dict[str, Any] | None
    hla_apm_summary: dict[str, Any] | None
    flyby_audit: dict[str, Any]


def flyby_available() -> bool:
    """Return True when the optional ``flyby`` package is importable in this environment."""
    return importlib.util.find_spec("flyby") is not None


def convert_depth_bins_for_flyby(depth_bins: Sequence[DepthBin]) -> list[Any]:
    """Convert Magnetar :class:`DepthBin` records into ``flyby.DepthBin`` instances.

    Parameters
    ----------
    depth_bins : sequence of DepthBin
        Paired tumor/normal genomic depth and germline het-SNP BAF windows.

    Returns
    -------
    list[flyby.DepthBin]
        Converted bin list ready for ``flyby.run`` or ``flyby.profile_cn``.
    """
    flyby = importlib.import_module("flyby")
    return [
        flyby.DepthBin(
            chrom=b.chrom,
            start=int(b.start),
            end=int(b.end),
            tumor_depth=float(b.tumor_depth),
            normal_depth=float(b.normal_depth),
            gc_fraction=float(b.gc_fraction),
            minor_baf=None if b.minor_baf is None else float(b.minor_baf),
            n_het_snps=int(b.n_het_snps),
        )
        for b in depth_bins
    ]


def convert_flyby_cn_result(
    flyby_cn: Any,
    *,
    patient_id: str,
    specimen_id: str,
    genome_build: str,
    purity_obj: Any = None,
    cn_segments_tsv: Path | None = None,
    purity_evidence_json: Path | None = None,
) -> CopyNumberLohResult:
    """Convert a ``flyby.CopyNumberResult`` into Magnetar's :class:`CopyNumberLohResult`.

    Preserves exact segment coordinates, integer major/minor CN, LOH flags,
    purity/ploidy bounds, WGD flag, and sex karyotype so downstream HRD scar
    scoring and static HTML/YAML sample reports work unchanged.

    Parameters
    ----------
    flyby_cn : flyby.CopyNumberResult
        Copy-number result returned by ``flyby.run`` or ``flyby.profile_cn``.
    patient_id : str
        Patient identifier.
    specimen_id : str
        Specimen / tumor sample identifier.
    genome_build : str
        Reference genome build (``"GRCh38"`` or ``"GRCh37"``).
    purity_obj : flyby.Purity, optional
        Integrated purity estimate with sensitivity bounds.
    cn_segments_tsv : Path, optional
        Path to ``cn_segments.tsv`` written by ``flyby``.
    purity_evidence_json : Path, optional
        Path to ``purity_evidence.json`` written by ``flyby``.

    Returns
    -------
    CopyNumberLohResult
        Magnetar-native copy-number result dataclass.
    """
    segments: list[CopyNumberSegment] = []
    total_bp = 0
    loh_bp = 0
    for seg in getattr(flyby_cn, "segments", ()) or ():
        span = max(0, int(seg.end) - int(seg.start))
        total_bp += span
        is_loh = bool(getattr(seg, "loh", False))
        if is_loh:
            loh_bp += span
        cn_tot = int(seg.cn_total)
        cn_maj = int(seg.cn_major)
        cn_min = int(seg.cn_minor)
        sub_cn = getattr(seg, "subclonal_cn", None)
        cont_cn = float(sub_cn) if sub_cn is not None else float(cn_tot)
        segments.append(
            CopyNumberSegment(
                chrom=str(seg.chrom),
                start=int(seg.start),
                end=int(seg.end),
                log2_ratio=float(getattr(seg, "log2_ratio", 0.0)),
                minor_baf=None if seg.minor_baf is None else float(seg.minor_baf),
                n_bins=int(getattr(seg, "n_bins", 1)),
                n_het_snps=0,
                total_cn_continuous=cont_cn,
                total_cn=cn_tot,
                major_cn=cn_maj,
                minor_cn=cn_min,
                is_loh=is_loh,
                is_homozygous_deletion=(cn_tot == 0),
                is_amplification=(cn_tot >= 6),
            )
        )

    purity = float(
        purity_obj.estimate
        if (purity_obj is not None and getattr(purity_obj, "estimate", None) is not None)
        else flyby_cn.purity
    )
    prange = getattr(flyby_cn, "purity_range", None)
    p_lo = (
        float(purity_obj.lower)
        if (purity_obj is not None and getattr(purity_obj, "lower", None) is not None)
        else (float(prange[0]) if prange else purity)
    )
    p_hi = (
        float(purity_obj.upper)
        if (purity_obj is not None and getattr(purity_obj, "upper", None) is not None)
        else (float(prange[1]) if prange else purity)
    )
    ploidy = float(flyby_cn.ploidy)
    loh_frac = round(loh_bp / total_bp, 4) if total_bp > 0 else 0.0
    return CopyNumberLohResult(
        patient_id=patient_id,
        specimen_id=specimen_id,
        genome_build=genome_build,
        purity=purity,
        purity_lower=p_lo,
        purity_upper=p_hi,
        ploidy=ploidy,
        ploidy_lower=round(max(1.0, ploidy - 0.15), 3),
        ploidy_upper=round(ploidy + 0.15, 3),
        fit_score=0.0,
        backend_used=str(getattr(flyby_cn, "backend_used", "flyby")),
        segments=tuple(segments),
        loh_fraction=loh_frac,
        wgd_detected=bool(getattr(flyby_cn, "wgd", False)),
        wall_seconds=float(getattr(flyby_cn, "wall_seconds", 0.0)),
        inferred_sex=str(getattr(flyby_cn, "inferred_sex", "unknown")),
        excluded_zero_depth_bins=int(getattr(flyby_cn, "excluded_zero_depth_bins", 0)),
        cn_segments_tsv=cn_segments_tsv,
        loh_bed=None,
        purity_evidence_json=purity_evidence_json,
    )


def count_hla_reads_with_flyby(
    bam_path: str | Path,
    typed_alleles: Sequence[str],
    allele_fasta: str | Path,
    *,
    genome_build: str = "GRCh38",
    reference_fasta: str | Path | None = None,
    k: int = 21,
    backend: str = "auto",
) -> tuple[dict[str, int], str] | None:
    """Count allele-specific HLA reads from a BAM/CRAM using ``flyby``'s Parakeet 21-mer matcher.

    Fetches only the exact per-gene HLA regions (e.g., ~4 kb per locus) and scores
    reads using ``flyby``'s Parakeet ``FrozenHashTable`` 21-mer index. Returns
    ``None`` when ``flyby`` or ``pysam`` is unavailable so callers can fall back
    transparently to the built-in ``samtools`` scanner.

    Parameters
    ----------
    bam_path : str or Path
        Coordinate-sorted, indexed DNA or RNA BAM/CRAM file.
    typed_alleles : sequence of str
        Patient's typed HLA alleles.
    allele_fasta : str or Path
        IPD-IMGT/HLA nucleotide FASTA (``hla_nuc.fasta``).
    genome_build : str, default="GRCh38"
        Reference genome build (``"GRCh38"`` or ``"GRCh37"``).
    reference_fasta : str or Path, optional
        Reference FASTA (required for CRAM inputs).
    k : int, default=21
        Discriminating k-mer length.
    backend : str, default="auto"
        Flyby array backend (``"auto"``, ``"parakeet"``, ``"numpy"``).

    Returns
    -------
    tuple[dict[str, int], str] or None
        ``(counts_by_allele, backend_used)`` on success, or ``None`` if unavailable.
    """
    if not flyby_available() or not typed_alleles:
        return None
    bam = Path(bam_path)
    if not bam.is_file():
        return None
    allele_seqs = load_imgt_hla_allele_sequences(allele_fasta, typed_alleles)
    if not allele_seqs:
        return None
    try:
        flyby = importlib.import_module("flyby")
        counts, used = flyby.count_allele_reads_from_bam(
            bam,
            allele_seqs,
            genome_build=genome_build,
            reference_filename=reference_fasta,
            k=k,
            backend=backend,
        )
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        LOGGER.debug("flyby HLA BAM counting unavailable for %s (%s); falling back", bam.name, exc)
        return None
    if not counts:
        return None
    return {str(k_a): int(v_c) for k_a, v_c in counts.items()}, str(used)


def build_flyby_audit_payloads(
    profile: Any,
    *,
    patient_id: str,
    specimen_id: str,
    genome_build: str,
    output_dir: Path,
    cn_validation: Mapping[str, Any] | None = None,
) -> FlybyProfileOutput:
    """Build Magnetar-compatible audit dicts and artifact paths from a completed ``flyby.TumorProfile``.

    Parameters
    ----------
    profile : flyby.TumorProfile
        Completed profile returned by ``flyby.run``.
    patient_id : str
        Patient identifier.
    specimen_id : str
        Tumor specimen identifier.
    genome_build : str
        Reference genome build.
    output_dir : Path
        Directory where ``flyby.run`` wrote its deliverables.
    cn_validation : mapping, optional
        Optional shard CN-bin validation metadata attached to ``copy_number_audit``.

    Returns
    -------
    FlybyProfileOutput
        Structured bundle with converted CN result, paths, and audit dicts.
    """
    flyby_ver = str((getattr(profile, "metadata", None) or {}).get("version") or "unknown")
    cn_tsv = output_dir / "cn_segments.tsv"
    pe_json = output_dir / "purity_evidence.json"
    clone_tsv = output_dir / "clonality.tsv"
    mhc_json = output_dir / "mhc_allele_status.json"
    sv_tsv = output_dir / "sv_annotations.tsv"
    imm_tsv = output_dir / "immune_genes.tsv"
    summary_md = output_dir / "summary.md"
    state_yaml = output_dir / "tumor_state.yaml"

    cn_tsv_p = cn_tsv if cn_tsv.is_file() else None
    pe_json_p = pe_json if pe_json.is_file() else None
    clone_tsv_p = clone_tsv if clone_tsv.is_file() else None
    mhc_json_p = mhc_json if mhc_json.is_file() else None
    sv_tsv_p = sv_tsv if sv_tsv.is_file() else None
    imm_tsv_p = imm_tsv if imm_tsv.is_file() else None
    summary_md_p = summary_md if summary_md.is_file() else None
    state_yaml_p = state_yaml if state_yaml.is_file() else None

    cn_res: CopyNumberLohResult | None = None
    cn_audit: dict[str, Any] | None = None
    if getattr(profile, "cn", None) is not None:
        cn_res = convert_flyby_cn_result(
            profile.cn,
            patient_id=patient_id,
            specimen_id=specimen_id,
            genome_build=genome_build,
            purity_obj=getattr(profile, "purity", None),
            cn_segments_tsv=cn_tsv_p,
            purity_evidence_json=pe_json_p,
        )
        cn_audit = {
            **cn_res.to_dict(),
            "profiler": "flyby",
            "flyby_version": flyby_ver,
            **({"validation": dict(cn_validation)} if cn_validation is not None else {}),
        }

    clone_audit: dict[str, Any] | None = None
    cfit = getattr(profile, "clonality", None)
    if cfit is not None:
        clone_audit = {
            "profiler": "flyby",
            "flyby_version": flyby_ver,
            "backend_used": str(getattr(cfit, "backend_used", "unknown")),
            "active_clusters": int(getattr(cfit, "active_clusters", 0)),
            "variants_fit": len(getattr(cfit, "variants", ()) or ()),
            "wall_seconds": float(getattr(cfit, "wall_seconds", 0.0)),
            "elbo": float(getattr(cfit, "elbo", 0.0)),
            "converged": bool(getattr(cfit, "converged", False)),
            "fit_health": dict(getattr(cfit, "fit_health", None) or {}),
            "clonality_tsv": str(clone_tsv_p) if clone_tsv_p else None,
        }

    hla_summary: dict[str, Any] | None = None
    hla_imm = getattr(profile, "hla_immune", None)
    disrupted_genes: list[dict[str, Any]] = []
    if hla_imm is not None:
        alleles = tuple(getattr(hla_imm, "alleles", ()) or ())
        imm_genes = tuple(getattr(hla_imm, "immune_genes", ()) or ())
        b2m_loh = any(g.gene.upper() == "B2M" and bool(getattr(g, "loh", False)) for g in imm_genes)
        apm_tpm = {
            str(g.gene): round(float(g.rna_tpm), 3)
            for g in imm_genes
            if getattr(g, "rna_tpm", None) is not None
        }
        loh_alleles = [a.allele for a in alleles if a.status in ("lost_dna", "silenced_rna", "sv_disrupted_dna")]
        retained_alleles = [a.allele for a in alleles if a.status == "intact"]
        unassessed_alleles = [a.allele for a in alleles if a.status == "unassessed"]
        allele_rows = [
            {
                "gene": a.gene,
                "allele": a.allele,
                "dna_read_support": a.dna_reads,
                "dna_allele_fraction": a.dna_fraction,
                "dna_copy_number": a.allele_copy_number,
                "loh_lost": a.status == "lost_dna",
                "rna_read_support": a.rna_reads,
                "rna_allele_fraction": a.rna_fraction,
                "gene_tpm": apm_tpm.get(a.gene),
                "somatic_mutations": list(getattr(a, "somatic_variants", ()) or ()),
                "disrupting_svs": list(getattr(a, "disrupting_svs", ()) or ()),
                "status": a.status,
                "evidence_note": a.evidence_note,
            }
            for a in alleles
        ]
        somatic_vars: list[dict[str, Any]] = []
        for g in imm_genes:
            is_disrupted = bool(getattr(g, "potential_disruption", getattr(g, "disrupted", False)))
            svs = tuple(getattr(g, "disrupting_svs", ()) or ())
            muts = tuple(getattr(g, "somatic_variants", ()) or ())
            for mid in muts:
                somatic_vars.append({"gene": g.gene, "mutation_id": mid})
            if is_disrupted or svs:
                disrupted_genes.append(
                    {
                        "gene": g.gene,
                        "category": g.category,
                        "cn_major": g.cn_major,
                        "cn_minor": g.cn_minor,
                        "loh": bool(getattr(g, "loh", False)),
                        "homozygous_deletion": bool(getattr(g, "homozygous_deletion", False)),
                        "disrupting_svs": list(svs),
                        "somatic_variants": list(muts),
                        "rna_tpm": g.rna_tpm,
                        "summary": g.summary,
                    }
                )
        if alleles or imm_genes:
            hla_summary = {
                "profiler": "flyby",
                "flyby_version": flyby_ver,
                "cn_evidence_available": cn_res is not None,
                "chr6p_mhc_loh": bool(getattr(hla_imm, "chr6p_mhc_loh", False)),
                "b2m_loh": b2m_loh,
                "loh_alleles": loh_alleles,
                "retained_alleles": retained_alleles,
                "unassessed_alleles": unassessed_alleles,
                "allele_statuses": allele_rows,
                "apm_gene_tpm": apm_tpm,
                "somatic_variants": somatic_vars,
            }

    ann_svs = tuple(getattr(profile, "annotated_svs", ()) or ())
    rna_ctx = getattr(profile, "rna_context", None)
    pur = getattr(profile, "purity", None)
    # Flyby suppresses independent inference when the manifest conditions the model.
    # Preserve the separate cohort comparison, including weak and close results.
    references = (getattr(rna_ctx, "lineage", None) or {}).get("references") or {}
    matches = references.get("matches") or []
    flyby_audit: dict[str, Any] = {
        "version": flyby_ver,
        "purity_method": getattr(pur, "method", None) if pur is not None else None,
        "sv_total": len(ann_svs),
        "sv_cn_consistent": sum(1 for s in ann_svs if getattr(s, "cn_consistent", False) is True),
        "disrupted_immune_genes": disrupted_genes,
        "rna_source": getattr(rna_ctx, "source", None) if rna_ctx is not None else None,
        "rna_cancer_type_hint": getattr(rna_ctx, "cancer_type_hint", None),
        "rna_reference_status": references.get("status"),
        "rna_top_reference": matches[0].get("cohort") if matches else None,
        "rna_top_similarity": matches[0].get("similarity") if matches else None,
        "rna_inferred_cancer_type": getattr(rna_ctx, "inferred_cancer_type", None) if rna_ctx is not None else None,
        "rna_purity_estimate": getattr(rna_ctx, "rna_purity_estimate", None) if rna_ctx is not None else None,
        "rna_residual_fraction": getattr(rna_ctx, "residual_fraction", None) if rna_ctx is not None else None,
        "warnings": list(getattr(profile, "warnings", ()) or ()),
        "artifacts": {
            name: str(path.name)
            for name, path in (
                ("cn_segments_tsv", cn_tsv_p),
                ("purity_evidence_json", pe_json_p),
                ("clonality_tsv", clone_tsv_p),
                ("mhc_allele_status_json", mhc_json_p),
                ("sv_annotations_tsv", sv_tsv_p),
                ("immune_genes_tsv", imm_tsv_p),
                ("summary_md", summary_md_p),
                ("tumor_state_yaml", state_yaml_p),
            )
            if path is not None
        },
    }

    return FlybyProfileOutput(
        flyby_version=flyby_ver,
        output_dir=output_dir,
        cn_result=cn_res,
        cn_segments_tsv=cn_tsv_p,
        purity_evidence_json=pe_json_p,
        clonality_tsv=clone_tsv_p,
        mhc_allele_status_json=mhc_json_p,
        sv_annotations_tsv=sv_tsv_p,
        immune_genes_tsv=imm_tsv_p,
        summary_md=summary_md_p,
        tumor_state_yaml=state_yaml_p,
        copy_number_audit=cn_audit,
        clonality_audit=clone_audit,
        hla_apm_summary=hla_summary,
        flyby_audit=flyby_audit,
    )


def run_flyby_dna_profile(
    depth_bins: Sequence[DepthBin],
    *,
    patient_id: str,
    specimen_id: str,
    somatic_vcf: str | Path | None = None,
    coding_vcf: str | Path | None = None,
    genome_build: str = "GRCh38",
    output_dir: str | Path,
    cn_validation: Mapping[str, Any] | None = None,
    backend: str = "auto",
) -> FlybyProfileOutput:
    """Run Phase 1 DNA-only ``flyby`` profiling (CN/purity/ploidy/WGD + full-WGS clonality).

    Designed to finish before Vaxrank starts with zero RNA BAM dependency,
    writing ``cn_segments.tsv``, ``purity_evidence.json``, and ``clonality.tsv``
    directly into ``output_dir`` for downstream Vaxrank ranking.

    Parameters
    ----------
    depth_bins : sequence of DepthBin
        Validated paired tumor/normal depth and germline het-SNP BAF bins.
    patient_id : str
        Patient identifier.
    specimen_id : str
        Tumor specimen identifier.
    somatic_vcf : str or Path, optional
        Genome-wide somatic small-variant VCF.
    coding_vcf : str or Path, optional
        Coding-filtered somatic VCF so ``flyby`` marks coding mutations explicitly.
    genome_build : str, default="GRCh38"
        Reference genome build (``"GRCh38"`` or ``"GRCh37"``).
    output_dir : str or Path
        Target empty directory for DNA profiling outputs.
    cn_validation : mapping, optional
        Optional shard bin validation metadata for ``audit.yaml``.
    backend : str, default="auto"
        Flyby array backend (``"auto"``, ``"parakeet"``, ``"numpy"``).

    Returns
    -------
    FlybyProfileOutput
        Normalized CN result, Vaxrank artifact paths, and audit summaries.
    """
    flyby = importlib.import_module("flyby")
    out_path = Path(output_dir)
    if out_path.exists():
        shutil.rmtree(out_path)
    fb_bins = convert_depth_bins_for_flyby(depth_bins)
    kwargs: dict[str, Any] = {
        "patient_id": patient_id,
        "sample_id": specimen_id,
        "genome_build": genome_build,
        "depth_bins": fb_bins,
        "backend": backend,
        "output_dir": out_path,
    }
    if somatic_vcf is not None and Path(somatic_vcf).is_file():
        kwargs["somatic_vcf"] = Path(somatic_vcf)
    if coding_vcf is not None and Path(coding_vcf).is_file():
        kwargs["coding_vcf"] = Path(coding_vcf)
    profile = flyby.run(**kwargs)
    return build_flyby_audit_payloads(
        profile,
        patient_id=patient_id,
        specimen_id=specimen_id,
        genome_build=genome_build,
        output_dir=out_path,
        cn_validation=cn_validation,
    )


def run_flyby_integrated_profile(
    depth_bins: Sequence[DepthBin] | None,
    *,
    patient_id: str,
    specimen_id: str,
    somatic_vcf: str | Path | None = None,
    coding_vcf: str | Path | None = None,
    sv_vcf: str | Path | None = None,
    expression_tpm: str | Path | None = None,
    cancer_type_hint: str | None = None,
    typed_alleles: Sequence[str] = (),
    hla_dna_counts: Mapping[str, int] | None = None,
    normal_hla_dna_counts: Mapping[str, int] | None = None,
    hla_rna_counts: Mapping[str, int] | None = None,
    genome_build: str = "GRCh38",
    output_dir: str | Path,
    cn_validation: Mapping[str, Any] | None = None,
    backend: str = "auto",
) -> FlybyProfileOutput:
    """Run full integrated ``flyby`` profiling combining DNA CN, SNVs, SVs, RNA, and HLA.

    Produces all curated ``flyby`` deliverables (``tumor_state.yaml``, ``summary.md``,
    ``cn_segments.tsv``, ``clonality.tsv``, ``mhc_allele_status.json``,
    ``purity_evidence.json``, ``sv_annotations.tsv``, ``immune_genes.tsv``,
    ``hla.tsv``, ``mutations.tsv``, ``qc.json``) in ``output_dir``.

    Parameters
    ----------
    depth_bins : sequence of DepthBin or None
        Validated paired tumor/normal genomic depth/BAF bins.
    patient_id : str
        Patient identifier.
    specimen_id : str
        Tumor specimen identifier.
    somatic_vcf : str or Path, optional
        Somatic small-variant VCF.
    coding_vcf : str or Path, optional
        Coding somatic VCF for explicit coding-variant tracking.
    sv_vcf : str or Path, optional
        Merged somatic structural-variant VCF (intra-shard + cross-shard BNDs).
    expression_tpm : str or Path, optional
        Gene-level bulk RNA expression TPM TSV.
    cancer_type_hint : str, optional
        Annotated TCGA cancer type code (e.g., ``"SKCM"``) for fast RNA decomposition.
    typed_alleles : sequence of str, optional
        Patient's typed HLA alleles.
    hla_dna_counts : mapping, optional
        Tumor DNA allele-specific HLA 21-mer read counts.
    normal_hla_dna_counts : mapping, optional
        Matched-normal DNA allele-specific HLA 21-mer read counts.
    hla_rna_counts : mapping, optional
        Tumor RNA allele-specific HLA 21-mer read counts.
    genome_build : str, default="GRCh38"
        Reference genome build (``"GRCh38"`` or ``"GRCh37"``).
    output_dir : str or Path
        Target empty directory for integrated ``flyby`` outputs.
    cn_validation : mapping, optional
        Optional shard bin validation metadata.
    backend : str, default="auto"
        Flyby array backend (``"auto"``, ``"parakeet"``, ``"numpy"``).

    Returns
    -------
    FlybyProfileOutput
        Normalized outputs for ``audit.yaml`` and downstream Vaxrank consumers.
    """
    flyby = importlib.import_module("flyby")
    out_path = Path(output_dir)
    if out_path.exists():
        shutil.rmtree(out_path)
    kwargs: dict[str, Any] = {
        "patient_id": patient_id,
        "sample_id": specimen_id,
        "genome_build": genome_build,
        "backend": backend,
        "output_dir": out_path,
    }
    if depth_bins:
        kwargs["depth_bins"] = convert_depth_bins_for_flyby(depth_bins)
    if somatic_vcf is not None and Path(somatic_vcf).is_file():
        kwargs["somatic_vcf"] = Path(somatic_vcf)
    if coding_vcf is not None and Path(coding_vcf).is_file():
        kwargs["coding_vcf"] = Path(coding_vcf)
    if sv_vcf is not None and Path(sv_vcf).is_file():
        kwargs["sv_vcf"] = Path(sv_vcf)
    if expression_tpm is not None and Path(expression_tpm).is_file():
        kwargs["expression_tpm"] = Path(expression_tpm)
    if cancer_type_hint:
        kwargs["cancer_type_hint"] = str(cancer_type_hint)
    if typed_alleles:
        kwargs["typed_alleles"] = tuple(typed_alleles)
    if hla_dna_counts:
        kwargs["hla_dna_counts"] = dict(hla_dna_counts)
    if normal_hla_dna_counts:
        kwargs["normal_hla_dna_counts"] = dict(normal_hla_dna_counts)
    if hla_rna_counts:
        kwargs["hla_rna_counts"] = dict(hla_rna_counts)
    profile = flyby.run(**kwargs)
    return build_flyby_audit_payloads(
        profile,
        patient_id=patient_id,
        specimen_id=specimen_id,
        genome_build=genome_build,
        output_dir=out_path,
        cn_validation=cn_validation,
    )
