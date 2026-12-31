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

"""Unified high-throughput tumor profiler: CN, purity/ploidy, LOH, HLA/APM, and clonality.

Combines six historically fragmented Java/R/Perl/Numba stages into one fast,
zero-dependency-core, Parakeet-accelerated (CUDA/Metal/OpenMP) + NumPy + stdlib
engine operating directly on aligned tumor/normal DNA + RNA BAMs, phased
germline heterozygous SNPs, somatic VCFs, and gene TPM tables:

1. **Genome-wide & locus copy number, purity, ploidy, and LOH**
   - GC-normalized log2 tumor/normal depth ratio + germline het-SNP minor BAF
   - Joint piecewise-constant binary segmentation (detects copy-neutral LOH too)
   - Vectorized 2D maximum-likelihood ``(purity, ploidy)`` grid solver via
     Parakeet (``cuda`` / ``openmp`` / ``metal``) or NumPy / pure-Python fallback
   - Emits Vaxrank ``--cn-segments`` TSV, ``loh_regions.bed``, and
     ``openvax2.purity_evidence.v1`` JSON with profile-likelihood uncertainty
2. **Unified MHC / HLA & APM locus profiling (chr6p MHC + chr15q21 B2M + APM)**
   - **HLA typing**: fast k-mer / allele-likelihood scorer (or ingests C++ T1K / supplied alleles)
   - **HLA & APM somatic variant calling**: extracts somatic SNVs/indels across
     ``HLA-A/B/C``, ``B2M``, ``TAP1/2``, ``TAPBP``, ``NLRC5``, ``CIITA``, ``JAK1/2``
   - **Allele-specific HLA DNA CN & LOH**: combines phased germline het-SNPs +
     tumor/normal depth ratios + global purity/ploidy to call lost vs retained alleles
   - **Allele-specific HLA RNA expression (ASE) & APM TPM**: integrates RNA
     allele counts and gene-level TPM to detect transcriptional silencing
   - Emits Vaxrank-ready ``mhc_allele_status.json`` + ``--mhc-alleles`` + ``--mhc-loh-alleles``
3. **Variational clonal deconvolution**
   - Feeds directly into :func:`~magnetar.parakeet_clonality.run_parakeet_clonality_fit`
     using the inferred purity and allele-specific copy-number segments, emitting
     Vaxrank ``--clonality-input`` TSV (``ancestry_inferred=False``).
"""

from __future__ import annotations

import gzip
import hashlib
import itertools
import logging

logger = logging.getLogger(__name__)
import importlib
import json
import math
import os
import shutil
import statistics
import subprocess
import time
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from contextlib import suppress
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .compare import canonical_chrom
from .parakeet_clonality import (
    ParakeetClonalityConfig,
    ParakeetClonalityRunResult,
    resolve_parakeet_clonality_backend,
    run_parakeet_clonality_fit,
)
from .purity import (
    PurityEstimate,
    PurityEvidenceRecord,
    PurityMethod,
    PurityQC,
    PurityUncertainty,
    SpecimenIdentity,
    save_purity_evidence_record,
)
from .pyclone import (
    NUCLEAR_CONTIGS,
    ExcludedLocus,
    PyCloneVIMatrix,
    PyCloneVIMatrixRow,
    compute_matrix_sensitivity,
    normal_cn_for_contig,
)

np: Any
try:
    np = importlib.import_module("numpy")
except ImportError:  # pragma: no cover - zero-dep stdlib fallback
    np = None

TUMOR_PROFILER_SCHEMA = "magnetar.tumor_profile.v1"
TUMOR_PROFILER_SCHEMA_VERSION = 1

# GRCh38 coordinates for MHC Class I/II & core antigen-presentation machinery (APM) genes.
GRCH38_MHC_APM_REGIONS: dict[str, tuple[str, int, int]] = {
    "HLA-A": ("chr6", 29_941_260, 29_945_884),
    "HLA-B": ("chr6", 31_353_872, 31_357_187),
    "HLA-C": ("chr6", 31_268_749, 31_272_130),
    "HLA-DPA1": ("chr6", 33_064_569, 33_080_775),
    "HLA-DPB1": ("chr6", 33_075_990, 33_089_696),
    "HLA-DQA1": ("chr6", 32_637_406, 32_654_846),
    "HLA-DQB1": ("chr6", 32_659_467, 32_666_657),
    "HLA-DRB1": ("chr6", 32_578_769, 32_589_848),
    "TAP1": ("chr6", 32_845_209, 32_853_976),
    "TAP2": ("chr6", 32_821_833, 32_838_770),
    "TAPBP": ("chr6", 33_299_695, 33_314_574),
    "B2M": ("chr15", 44_711_477, 44_718_877),
    "NLRC5": ("chr16", 56_989_455, 57_083_531),
    "CIITA": ("chr16", 10_877_199, 10_924_976),
    "JAK1": ("chr1", 64_833_223, 65_067_754),
    "JAK2": ("chr9", 4_985_033, 5_128_183),
    "ERAP1": ("chr5", 96_760_810, 96_808_155),
    "ERAP2": ("chr5", 96_875_984, 96_919_703),
    "CALR": ("chr19", 12_938_578, 12_944_489),
}

GRCH37_MHC_APM_REGIONS: dict[str, tuple[str, int, int]] = {
    "HLA-A": ("6", 29_910_247, 29_913_661),
    "HLA-B": ("6", 31_321_649, 31_324_989),
    "HLA-C": ("6", 31_236_526, 31_239_913),
    "TAP1": ("6", 32_812_986, 32_821_755),
    "TAP2": ("6", 32_789_610, 32_806_547),
    "TAPBP": ("6", 33_267_472, 33_282_351),
    "B2M": ("15", 45_003_675, 45_011_075),
    "NLRC5": ("16", 57_023_368, 57_117_444),
    "CIITA": ("16", 10_971_055, 11_018_840),
    "JAK1": ("1", 65_298_906, 65_533_437),
    "JAK2": ("9", 4_985_033, 5_128_183),
}

GRCH38_MHC_LOCUS = ("chr6", 28_500_000, 33_600_000)
GRCH37_MHC_LOCUS = ("6", 28_000_000, 34_000_000)


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DepthBin:
    """One genomic depth + germline het-SNP BAF window for fast CN/purity/LOH."""

    chrom: str
    start: int
    end: int
    tumor_depth: float
    normal_depth: float
    gc_fraction: float = 0.42
    minor_baf: float | None = None
    n_het_snps: int = 0
    is_mhc_or_apm: bool = False

    def __post_init__(self) -> None:
        if self.end <= self.start or self.start < 0:
            raise ValueError(f"Invalid DepthBin coordinates: {self.chrom}:{self.start}-{self.end}")
        if self.tumor_depth < 0 or self.normal_depth < 0:
            raise ValueError("DepthBin depths must be >= 0")
        if self.minor_baf is not None and not (0.0 <= self.minor_baf <= 0.500001):
            raise ValueError(f"minor_baf must be in [0, 0.5]; got {self.minor_baf!r}")


@dataclass(frozen=True)
class CopyNumberSegment:
    """Allele-specific copy-number & LOH segment inferred by the unified profiler."""

    chrom: str
    start: int
    end: int
    log2_ratio: float
    minor_baf: float | None
    n_bins: int
    n_het_snps: int
    total_cn_continuous: float
    total_cn: int
    major_cn: int
    minor_cn: int
    is_loh: bool
    is_homozygous_deletion: bool
    is_amplification: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CopyNumberLohResult:
    """Genome-wide purity, ploidy, allele-specific CN segments, and LOH summary."""

    patient_id: str
    specimen_id: str
    genome_build: str
    purity: float
    purity_lower: float
    purity_upper: float
    ploidy: float
    ploidy_lower: float
    ploidy_upper: float
    fit_score: float
    backend_used: str
    segments: tuple[CopyNumberSegment, ...]
    loh_fraction: float
    wgd_detected: bool
    wall_seconds: float
    inferred_sex: str = "unknown"
    excluded_zero_depth_bins: int = 0
    cn_segments_tsv: Path | None = None
    loh_bed: Path | None = None
    purity_evidence_json: Path | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "patient_id": self.patient_id,
            "specimen_id": self.specimen_id,
            "genome_build": self.genome_build,
            "purity": self.purity,
            "purity_lower": self.purity_lower,
            "purity_upper": self.purity_upper,
            "ploidy": self.ploidy,
            "ploidy_lower": self.ploidy_lower,
            "ploidy_upper": self.ploidy_upper,
            "fit_score": self.fit_score,
            "backend_used": self.backend_used,
            "num_segments": len(self.segments),
            "loh_fraction": self.loh_fraction,
            "wgd_detected": self.wgd_detected,
            "inferred_sex": self.inferred_sex,
            "excluded_zero_depth_bins": self.excluded_zero_depth_bins,
            "wall_seconds": self.wall_seconds,
            "cn_segments_tsv": str(self.cn_segments_tsv) if self.cn_segments_tsv else None,
            "loh_bed": str(self.loh_bed) if self.loh_bed else None,
            "purity_evidence_json": str(self.purity_evidence_json) if self.purity_evidence_json else None,
        }


@dataclass(frozen=True)
class HlaAlleleObservation:
    """Per-allele DNA copy number, LOH status, somatic hits, and RNA expression."""

    gene: str
    allele: str
    dna_read_support: int = 0
    dna_allele_fraction: float | None = None
    dna_copy_number: float | None = None
    loh_lost: bool | None = False
    rna_read_support: int = 0
    rna_allele_fraction: float | None = None
    gene_tpm: float | None = None
    allele_estimated_tpm: float | None = None
    somatic_mutations: tuple[str, ...] = ()
    status: str = "intact"  # intact | lost_dna | silenced_rna | mutated | low_expression | unassessed

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class HlaSomaticVariant:
    """Somatic SNV or indel discovered inside an HLA or APM gene."""

    gene: str
    chrom: str
    pos: int
    ref: str
    alt: str
    tumor_vaf: float | None = None
    tumor_depth: int | None = None
    filter_status: str = "PASS"
    consequence_hint: str = "coding_or_splice"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class HlaApmProfile:
    """Unified HLA typing + somatic variants + DNA LOH + RNA ASE + APM summary."""

    patient_id: str
    genome_build: str
    typed_alleles: tuple[str, ...]
    typing_source: str
    allele_statuses: tuple[HlaAlleleObservation, ...]
    loh_alleles: tuple[str, ...]
    retained_alleles: tuple[str, ...]
    chr6p_mhc_loh: bool | None
    chr6p_mhc_minor_baf: float | None
    chr6p_mhc_total_cn: float | None
    chr6p_mhc_minor_cn: float | None
    b2m_loh: bool | None
    b2m_minor_baf: float | None
    somatic_variants: tuple[HlaSomaticVariant, ...]
    apm_gene_tpm: dict[str, float]
    mhc_status_json: Path | None = None
    wall_seconds: float = 0.0
    unassessed_alleles: tuple[str, ...] = ()
    cn_evidence_available: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "patient_id": self.patient_id,
            "genome_build": self.genome_build,
            "typed_alleles": list(self.typed_alleles),
            "typing_source": self.typing_source,
            "allele_statuses": [a.to_dict() for a in self.allele_statuses],
            "loh_alleles": list(self.loh_alleles),
            "retained_alleles": list(self.retained_alleles),
            "unassessed_alleles": list(self.unassessed_alleles),
            "cn_evidence_available": self.cn_evidence_available,
            "chr6p_mhc_loh": self.chr6p_mhc_loh,
            "chr6p_mhc_minor_baf": self.chr6p_mhc_minor_baf,
            "chr6p_mhc_total_cn": self.chr6p_mhc_total_cn,
            "chr6p_mhc_minor_cn": self.chr6p_mhc_minor_cn,
            "b2m_loh": self.b2m_loh,
            "b2m_minor_baf": self.b2m_minor_baf,
            "somatic_variants": [v.to_dict() for v in self.somatic_variants],
            "apm_gene_tpm": dict(self.apm_gene_tpm),
            "mhc_status_json": str(self.mhc_status_json) if self.mhc_status_json else None,
            "wall_seconds": self.wall_seconds,
        }


@dataclass(frozen=True)
class TumorProfilerConfig:
    """Configuration for the unified Parakeet-accelerated tumor profiler."""

    backend: str = "auto"
    purity_grid_points: int = 91  # 0.10 .. 1.00 step 0.01
    ploidy_grid_points: int = 81  # 1.20 .. 5.20 step 0.05
    min_purity: float = 0.10
    max_purity: float = 1.00
    min_ploidy: float = 1.20
    max_ploidy: float = 5.20
    segmentation_penalty: float = 0.08
    min_segment_bins: int = 2
    loh_minor_cn_threshold: float = 0.45
    loh_baf_threshold: float = 0.18
    hla_silenced_tpm_threshold: float = 5.0
    hla_low_ase_fraction: float = 0.12
    run_clonality: bool = True
    clonality_config: ParakeetClonalityConfig = field(default_factory=ParakeetClonalityConfig)

    def __post_init__(self) -> None:
        if not (0.01 <= self.min_purity <= self.max_purity <= 1.0):
            raise ValueError("Purity grid bounds must satisfy 0.01 <= min_purity <= max_purity <= 1.0")
        if not (0.5 <= self.min_ploidy <= self.max_ploidy <= 8.0):
            raise ValueError("Ploidy grid bounds must satisfy 0.5 <= min_ploidy <= max_ploidy <= 8.0")
        if self.purity_grid_points < 2 or self.ploidy_grid_points < 2:
            raise ValueError("purity_grid_points and ploidy_grid_points must be >= 2")


@dataclass(frozen=True)
class UnifiedTumorProfile:
    """Complete output bundle of one unified fast tumor profiling pass."""

    patient_id: str
    specimen_id: str
    genome_build: str
    backend_used: str
    copy_number: CopyNumberLohResult
    hla_apm: HlaApmProfile
    clonality: ParakeetClonalityRunResult | None
    total_wall_seconds: float
    summary_json: Path | None = None

    def recommended_vaxrank_flags(self, *, prefer_scalar_purity: bool = False) -> tuple[str, ...]:
        """Return Vaxrank CLI flags directly populated by this unified profile (#216).

        Vaxrank treats ``--purity-evidence`` and scalar ``--tumor-purity`` as mutually
        exclusive, so this method emits ``--purity-evidence`` when structured evidence is
        available and falls back to scalar ``--tumor-purity`` otherwise (unless
        ``prefer_scalar_purity=True`` is explicitly requested).
        """
        flags: list[str] = []
        if self.hla_apm.typed_alleles:
            flags.extend(["--mhc-alleles", ",".join(self.hla_apm.typed_alleles)])
        if self.hla_apm.loh_alleles:
            flags.extend(["--mhc-loh-alleles", ",".join(self.hla_apm.loh_alleles)])
        if self.hla_apm.mhc_status_json:
            flags.extend(["--mhc-allele-status", str(self.hla_apm.mhc_status_json)])
        if self.copy_number.purity_evidence_json and not prefer_scalar_purity:
            flags.extend(["--purity-evidence", str(self.copy_number.purity_evidence_json)])
        else:
            flags.extend(["--tumor-purity", f"{self.copy_number.purity:.4f}"])
        if self.copy_number.cn_segments_tsv:
            flags.extend(["--cn-segments", str(self.copy_number.cn_segments_tsv)])
        if self.clonality and self.clonality.vaxrank_export is not None:
            flags.extend(["--clonality-input", str(self.clonality.vaxrank_export.results_tsv)])
        return tuple(flags)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": TUMOR_PROFILER_SCHEMA,
            "schema_version": TUMOR_PROFILER_SCHEMA_VERSION,
            "patient_id": self.patient_id,
            "specimen_id": self.specimen_id,
            "genome_build": self.genome_build,
            "backend_used": self.backend_used,
            "total_wall_seconds": self.total_wall_seconds,
            "copy_number": self.copy_number.to_dict(),
            "hla_apm": self.hla_apm.to_dict(),
            "clonality": self.clonality.to_dict() if self.clonality else None,
            "recommended_vaxrank_flags": list(self.recommended_vaxrank_flags()),
            "summary_json": str(self.summary_json) if self.summary_json else None,
        }


# ---------------------------------------------------------------------------
# Parakeet-compilable 2D (purity x ploidy) CN/BAF grid-search kernels
# ---------------------------------------------------------------------------


def _cn_grid_loss_f64(
    ratio_pow2: Any,
    baf_obs: Any,
    has_baf: Any,
    weights: Any,
    purity_grid: Any,
    ploidy_grid: Any,
) -> Any:
    """Evaluate weighted integer CN + minor-allele fit loss on `[P, Q]` purity x ploidy grid.

    Shapes:
      - `ratio_pow2`, `baf_obs`, `has_baf`, `weights`: `[S, 1, 1]`
      - `purity_grid`: `[1, P, 1]`
      - `ploidy_grid`: `[1, 1, Q]`
    Returns loss matrix `[P, Q]`.
    """
    denom_mean = 2.0 * (1.0 - purity_grid) + purity_grid * ploidy_grid
    cn_tot = (ratio_pow2 * denom_mean - 2.0 * (1.0 - purity_grid)) / purity_grid
    cn_tot_pos = np.maximum(cn_tot, 0.0)
    cn_int = np.floor(cn_tot_pos + 0.5)
    neg_pen = np.maximum(-cn_tot, 0.0) * 4.0
    tot_err = (cn_tot_pos - cn_int) * (cn_tot_pos - cn_int) + neg_pen * neg_pen

    # Minor copy number from observed minor BAF: m = (baf * (2*(1-p) + p*C) - (1-p)) / p
    seg_denom = 2.0 * (1.0 - purity_grid) + purity_grid * cn_tot_pos
    cn_minor = (baf_obs * seg_denom - (1.0 - purity_grid)) / purity_grid
    cn_minor_clamped = np.minimum(np.maximum(cn_minor, 0.0), 0.5 * cn_int)
    minor_int = np.floor(cn_minor_clamped + 0.5)
    minor_neg = np.maximum(-cn_minor, 0.0) * 3.0
    minor_err = (cn_minor_clamped - minor_int) * (cn_minor_clamped - minor_int) + minor_neg * minor_neg

    # Also enforce BAF reconstruction error under rounded (cn_int, minor_int)
    rec_denom = np.maximum(2.0 * (1.0 - purity_grid) + purity_grid * cn_int, 1e-6)
    pred_baf = ((1.0 - purity_grid) + purity_grid * minor_int) / rec_denom
    baf_err = (baf_obs - pred_baf) * (baf_obs - pred_baf) * 12.0

    seg_loss = weights * (tot_err + has_baf * (minor_err + baf_err))
    total_loss = np.sum(seg_loss, axis=0)  # [P, Q]
    # Gentle biological prior favoring diploid (~2.0) when solutions are degenerate
    ploidy_reg = 0.015 * (ploidy_grid[0] - 2.0) * (ploidy_grid[0] - 2.0)
    return total_loss + ploidy_reg


def _cn_grid_loss_f32(
    ratio_pow2: Any,
    baf_obs: Any,
    has_baf: Any,
    weights: Any,
    purity_grid: Any,
    ploidy_grid: Any,
) -> Any:
    """Float32 variant of `_cn_grid_loss_f64` for Apple Metal GPUs."""
    one = np.float32(1.0)
    two = np.float32(2.0)
    half = np.float32(0.5)
    zero = np.float32(0.0)
    denom_mean = two * (one - purity_grid) + purity_grid * ploidy_grid
    cn_tot = (ratio_pow2 * denom_mean - two * (one - purity_grid)) / purity_grid
    cn_tot_pos = np.maximum(cn_tot, zero)
    cn_int = np.floor(cn_tot_pos + half)
    neg_pen = np.maximum(-cn_tot, zero) * np.float32(4.0)
    tot_err = (cn_tot_pos - cn_int) * (cn_tot_pos - cn_int) + neg_pen * neg_pen

    seg_denom = two * (one - purity_grid) + purity_grid * cn_tot_pos
    cn_minor = (baf_obs * seg_denom - (one - purity_grid)) / purity_grid
    cn_minor_clamped = np.minimum(np.maximum(cn_minor, zero), half * cn_int)
    minor_int = np.floor(cn_minor_clamped + half)
    minor_neg = np.maximum(-cn_minor, zero) * np.float32(3.0)
    minor_err = (cn_minor_clamped - minor_int) * (cn_minor_clamped - minor_int) + minor_neg * minor_neg

    rec_denom = np.maximum(two * (one - purity_grid) + purity_grid * cn_int, np.float32(1e-5))
    pred_baf = ((one - purity_grid) + purity_grid * minor_int) / rec_denom
    baf_err = (baf_obs - pred_baf) * (baf_obs - pred_baf) * np.float32(12.0)

    seg_loss = weights * (tot_err + has_baf * (minor_err + baf_err))
    total_loss = np.sum(seg_loss, axis=0)
    ploidy_reg = np.float32(0.015) * (ploidy_grid[0] - two) * (ploidy_grid[0] - two)
    return total_loss + ploidy_reg


_PROFILER_KERNEL_CACHE: dict[tuple[str, str], Any] = {}


def _get_compiled_kernel(sub_backend: str, fn: Any) -> Any:
    key = (sub_backend, fn.__name__)
    cached = _PROFILER_KERNEL_CACHE.get(key)
    if cached is not None:
        return cached
    par = importlib.import_module("parakeet")
    compiled = par.jit(fn, backend=sub_backend)
    _PROFILER_KERNEL_CACHE[key] = compiled
    return compiled


# ---------------------------------------------------------------------------
# 1. Fast GC normalization, joint binary segmentation, and 2D CN/purity/LOH
# ---------------------------------------------------------------------------


def _contig_sex_class(chrom: str) -> str:
    norm = canonical_chrom(chrom).removeprefix("chr").upper()
    if norm == "X":
        return "X"
    if norm == "Y":
        return "Y"
    if norm.isdigit():
        return "autosome"
    return "other"


def infer_normal_sex_karyotype(bins: Sequence[DepthBin]) -> str:
    """Infer matched-normal sex karyotype (``'XY'``, ``'XX'``, or ``'unknown'``) from depth bins (#314).

    Parameters
    ----------
    bins : Sequence[DepthBin]
        Genome-wide or multi-chromosome depth bins carrying matched-normal depth.

    Returns
    -------
    str
        ``"XY"`` for male normals (hemizygous X and/or present Y), ``"XX"`` for
        female normals (diploid X and absent Y), or ``"unknown"`` when autosomal
        or sex-chromosome coverage is insufficient.
    """
    auto_n = [b.normal_depth for b in bins if b.normal_depth > 0 and _contig_sex_class(b.chrom) == "autosome"]
    if not auto_n:
        return "unknown"
    med_auto = statistics.median(auto_n)
    if med_auto <= 0:
        return "unknown"

    # Prefer non-PAR interior bins on chrX/chrY when available; fall back to all callable sex-chr bins.
    x_all = [b for b in bins if b.normal_depth > 0 and _contig_sex_class(b.chrom) == "X"]
    x_nonpar = [b.normal_depth for b in x_all if b.start >= 2_800_000 and b.end <= 155_700_000]
    x_depths = x_nonpar or [b.normal_depth for b in x_all]

    y_all = [b for b in bins if b.normal_depth > 0 and _contig_sex_class(b.chrom) == "Y"]
    y_nonpar = [b.normal_depth for b in y_all if b.start >= 2_800_000 and b.end <= 56_800_000]
    y_depths = y_nonpar or [b.normal_depth for b in y_all]

    x_ratio = (statistics.median(x_depths) / med_auto) if x_depths else None
    y_ratio = (statistics.median(y_depths) / med_auto) if y_depths else None

    if x_ratio is not None:
        if x_ratio < 0.75:
            return "XY"
        if y_ratio is not None and y_ratio >= 0.15 and x_ratio < 0.85:
            return "XY"
        if y_ratio is None or y_ratio < 0.15:
            return "XX"
    if y_ratio is not None:
        if y_ratio >= 0.15:
            return "XY"
        if y_ratio < 0.05:
            return "XX"
    return "unknown"


def _gc_normalize_log2_ratios(bins: Sequence[DepthBin]) -> list[float]:
    """Compute global-depth- and GC-normalized log2 tumor/normal depth ratios.

    Depth scaling, GC-bucket bias, and global median centering are anchored on
    autosomal callable bins whenever present so hemizygous sex chromosomes do
    not bias diploid baseline calibration (#314).
    """
    auto_valid = [
        b for b in bins if b.normal_depth > 0 and b.tumor_depth > 0 and _contig_sex_class(b.chrom) == "autosome"
    ]
    ref_valid = auto_valid or [b for b in bins if b.normal_depth > 0 and b.tumor_depth > 0]
    if not ref_valid:
        return [0.0 for _ in bins]
    med_t = statistics.median([b.tumor_depth for b in ref_valid])
    med_n = statistics.median([b.normal_depth for b in ref_valid])
    scale = (med_n / med_t) if med_t > 0 else 1.0

    raw: list[float] = []
    gc_buckets: dict[int, list[float]] = {}
    auto_indices: list[int] = []
    for idx, b in enumerate(bins):
        if b.normal_depth <= 0:
            lr = 0.0
        elif b.tumor_depth <= 0:
            lr = -4.0
        else:
            lr = math.log2(max(1e-4, (b.tumor_depth * scale) / b.normal_depth))
        raw.append(lr)
        is_auto = _contig_sex_class(b.chrom) == "autosome"
        if is_auto and b.normal_depth > 0:
            auto_indices.append(idx)
        if b.normal_depth > 0 and (is_auto or not auto_valid):
            bucket = round(max(0.20, min(0.75, b.gc_fraction)) * 20)
            gc_buckets.setdefault(bucket, []).append(lr)

    # Only subtract GC bucket median when a bucket has enough bins to estimate GC bias stably.
    bucket_bias = {k: statistics.median(vals) for k, vals in gc_buckets.items() if len(vals) >= 10}
    center_indices = auto_indices or [i for i, b in enumerate(bins) if b.normal_depth > 0] or list(range(len(bins)))
    if not bucket_bias:
        global_med = statistics.median([raw[i] for i in center_indices])
        return [r - global_med for r in raw]
    corrected = [
        r - bucket_bias.get(round(max(0.20, min(0.75, b.gc_fraction)) * 20), 0.0)
        for r, b in zip(raw, bins, strict=True)
    ]
    global_med = statistics.median([corrected[i] for i in center_indices])
    return [r - global_med for r in corrected]


def _segment_chromosome_bins(
    log2rs: Sequence[float],
    bafs: Sequence[float | None],
    *,
    penalty: float,
    min_bins: int,
) -> list[tuple[int, int]]:
    """Fast exact prefix-sum joint binary segmentation over `(log2r, minor_baf)`."""
    n = len(log2rs)
    if n <= min_bins:
        return [(0, n)]

    # Prefix sums for O(1) variance computation of log2r and BAF deviation (0.5 - minor_baf).
    p_lr = [0.0] * (n + 1)
    p_lr2 = [0.0] * (n + 1)
    p_bd = [0.0] * (n + 1)
    p_bd2 = [0.0] * (n + 1)
    p_bn = [0] * (n + 1)
    for i in range(n):
        x = log2rs[i]
        p_lr[i + 1] = p_lr[i] + x
        p_lr2[i + 1] = p_lr2[i] + x * x
        b = bafs[i]
        if b is not None:
            d = 0.5 - b
            p_bd[i + 1] = p_bd[i] + d
            p_bd2[i + 1] = p_bd2[i] + d * d
            p_bn[i + 1] = p_bn[i] + 1
        else:
            p_bd[i + 1] = p_bd[i]
            p_bd2[i + 1] = p_bd2[i]
            p_bn[i + 1] = p_bn[i]

    def _sse(lo: int, hi: int) -> float:
        m = hi - lo
        s1 = p_lr[hi] - p_lr[lo]
        s2 = p_lr2[hi] - p_lr2[lo]
        sse_lr = max(0.0, s2 - (s1 * s1) / max(1, m))
        bn = p_bn[hi] - p_bn[lo]
        if bn > 0:
            b1 = p_bd[hi] - p_bd[lo]
            b2 = p_bd2[hi] - p_bd2[lo]
            # Weight BAF shifts strongly (x8) so copy-neutral LOH triggers a crisp split.
            sse_baf = 8.0 * max(0.0, b2 - (b1 * b1) / bn)
        else:
            sse_baf = 0.0
        return sse_lr + sse_baf

    out: list[tuple[int, int]] = []

    def _recurse(lo: int, hi: int) -> None:
        if hi - lo < 2 * min_bins:
            out.append((lo, hi))
            return
        base = _sse(lo, hi)
        best_gain = 0.0
        best_mid = -1
        for mid in range(lo + min_bins, hi - min_bins + 1):
            gain = base - (_sse(lo, mid) + _sse(mid, hi))
            if gain > best_gain:
                best_gain = gain
                best_mid = mid
        # Require gain to exceed BIC-like penalty scaled by segment length.
        thresh = penalty * max(1.0, math.log(hi - lo + 1))
        if best_mid != -1 and best_gain > thresh:
            _recurse(lo, best_mid)
            _recurse(best_mid, hi)
        else:
            out.append((lo, hi))

    _recurse(0, n)
    return out


def _solve_purity_ploidy_grid(
    seg_log2r: Sequence[float],
    seg_baf: Sequence[float | None],
    seg_weights: Sequence[float],
    cfg: TumorProfilerConfig,
    backend_used: str,
) -> tuple[float, float, float, float, float, float, float]:
    """Solve joint `(purity, ploidy)` + uncertainty bounds via Parakeet, NumPy, or stdlib."""
    p_vals = [
        cfg.min_purity + (cfg.max_purity - cfg.min_purity) * i / (cfg.purity_grid_points - 1)
        for i in range(cfg.purity_grid_points)
    ]
    q_vals = [
        cfg.min_ploidy + (cfg.max_ploidy - cfg.min_ploidy) * j / (cfg.ploidy_grid_points - 1)
        for j in range(cfg.ploidy_grid_points)
    ]
    w_sum = max(1e-9, sum(seg_weights))
    norm_w = [w / w_sum for w in seg_weights]

    if backend_used != "python" and np is not None:
        use_parakeet = backend_used.startswith("parakeet:")
        sub = backend_used.split(":", 1)[1] if use_parakeet else ""
        use_f32 = sub == "metal"
        dtype = np.float32 if use_f32 else np.float64

        r2 = np.array([2.0 ** float(x) for x in seg_log2r], dtype=dtype).reshape((-1, 1, 1))
        bo = np.array([float(b) if b is not None else 0.5 for b in seg_baf], dtype=dtype).reshape((-1, 1, 1))
        hb = np.array([1.0 if b is not None else 0.0 for b in seg_baf], dtype=dtype).reshape((-1, 1, 1))
        wt = np.array(norm_w, dtype=dtype).reshape((-1, 1, 1))
        pg = np.array(p_vals, dtype=dtype).reshape((1, -1, 1))
        qg = np.array(q_vals, dtype=dtype).reshape((1, 1, -1))

        impl = _cn_grid_loss_f32 if use_f32 else _cn_grid_loss_f64
        if use_parakeet:
            try:
                fn = _get_compiled_kernel(sub, impl)
                loss_mat = np.asarray(fn(r2, bo, hb, wt, pg, qg), dtype=np.float64)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Parakeet CN grid kernel failed (%s); falling back to NumPy", exc)
                loss_mat = np.asarray(impl(r2, bo, hb, wt, pg, qg), dtype=np.float64)
        else:
            loss_mat = np.asarray(impl(r2, bo, hb, wt, pg, qg), dtype=np.float64)
        flat_idx = int(np.argmin(loss_mat))
        best_i, best_j = divmod(flat_idx, len(q_vals))
        best_loss = float(loss_mat[best_i, best_j])
        tol = best_loss + max(0.015, best_loss * 0.25)
        good_p = [p_vals[i] for i in range(len(p_vals)) if float(np.min(loss_mat[i, :])) <= tol]
        good_q = [q_vals[j] for j in range(len(q_vals)) if float(np.min(loss_mat[:, j])) <= tol]
    else:
        # Pure-Python exact fallback
        r2_py = [2.0 ** float(x) for x in seg_log2r]
        loss_grid: list[list[float]] = []
        best_loss = math.inf
        best_i, best_j = 0, 0
        for i, p in enumerate(p_vals):
            row: list[float] = []
            for j, q in enumerate(q_vals):
                denom_mean = 2.0 * (1.0 - p) + p * q
                acc = 0.015 * (q - 2.0) ** 2
                for r2v, baf_v, wv in zip(r2_py, seg_baf, norm_w, strict=True):
                    cn_tot = (r2v * denom_mean - 2.0 * (1.0 - p)) / p
                    cn_pos = max(0.0, cn_tot)
                    cn_int = float(int(cn_pos + 0.5))
                    neg_pen = max(0.0, -cn_tot) * 4.0
                    tot_err = (cn_pos - cn_int) ** 2 + neg_pen * neg_pen
                    if baf_v is not None:
                        seg_denom = 2.0 * (1.0 - p) + p * cn_pos
                        cn_m = (baf_v * seg_denom - (1.0 - p)) / p
                        cn_mc = min(max(0.0, cn_m), 0.5 * cn_int)
                        m_int = float(int(cn_mc + 0.5))
                        m_neg = max(0.0, -cn_m) * 3.0
                        m_err = (cn_mc - m_int) ** 2 + m_neg * m_neg
                        rec_d = max(1e-6, 2.0 * (1.0 - p) + p * cn_int)
                        pred_b = ((1.0 - p) + p * m_int) / rec_d
                        b_err = 12.0 * (baf_v - pred_b) ** 2
                        acc += wv * (tot_err + m_err + b_err)
                    else:
                        acc += wv * tot_err
                row.append(acc)
                if acc < best_loss:
                    best_loss = acc
                    best_i, best_j = i, j
            loss_grid.append(row)
        tol = best_loss + max(0.015, best_loss * 0.25)
        good_p = [p_vals[i] for i in range(len(p_vals)) if min(loss_grid[i]) <= tol]
        good_q = [
            q_vals[j]
            for j in range(len(q_vals))
            if min(loss_grid[i][j] for i in range(len(p_vals))) <= tol
        ]

    purity = round(p_vals[best_i], 4)
    ploidy = round(q_vals[best_j], 4)
    p_lo = round(min(good_p) if good_p else max(cfg.min_purity, purity - 0.05), 4)
    p_hi = round(max(good_p) if good_p else min(cfg.max_purity, purity + 0.05), 4)
    q_lo = round(min(good_q) if good_q else max(cfg.min_ploidy, ploidy - 0.15), 4)
    q_hi = round(max(good_q) if good_q else min(cfg.max_ploidy, ploidy + 0.15), 4)
    return purity, p_lo, p_hi, ploidy, q_lo, q_hi, round(best_loss, 6)


def profile_copy_number_and_loh(
    bins: Sequence[DepthBin],
    *,
    patient_id: str,
    specimen_id: str | None = None,
    genome_build: str = "GRCh38",
    normal_sex: str | None = None,
    config: TumorProfilerConfig | None = None,
    output_dir: str | Path | None = None,
) -> CopyNumberLohResult:
    """Infer genome-wide copy number, purity, ploidy, and LOH from depth + het-SNP BAF bins."""
    if not bins:
        raise ValueError("profile_copy_number_and_loh requires at least one DepthBin")
    callable_bins = [b for b in bins if b.normal_depth > 0]
    excluded_zero = len(bins) - len(callable_bins)
    if not callable_bins:
        raise ValueError("profile_copy_number_and_loh requires at least one bin with normal_depth > 0")
    cfg = config or TumorProfilerConfig()
    spec_id = specimen_id or patient_id
    backend_used = resolve_parakeet_clonality_backend(cfg.backend)
    t0 = time.perf_counter()

    if normal_sex and str(normal_sex).strip().lower() in {"xy", "male", "m"}:
        resolved_sex = "XY"
    elif normal_sex and str(normal_sex).strip().lower() in {"xx", "female", "f"}:
        resolved_sex = "XX"
    else:
        resolved_sex = infer_normal_sex_karyotype(callable_bins)

    norm_log2r = _gc_normalize_log2_ratios(callable_bins)
    by_chrom: dict[str, list[tuple[DepthBin, float]]] = {}
    chrom_order: list[str] = []
    for b, lr in zip(callable_bins, norm_log2r, strict=True):
        if b.chrom not in by_chrom:
            chrom_order.append(b.chrom)
            by_chrom[b.chrom] = []
        by_chrom[b.chrom].append((b, lr))

    raw_segments: list[tuple[str, int, int, float, float | None, int, int]] = []
    for chrom in chrom_order:
        if resolved_sex == "XX" and _contig_sex_class(chrom) == "Y":
            continue
        items = sorted(by_chrom[chrom], key=lambda item: item[0].start)
        # Split across large unmapped gaps (e.g., centromeres / chrY heterochromatin) so gaps never bridge segments (#314).
        runs: list[list[tuple[DepthBin, float]]] = [[items[0]]]
        for prev_item, cur_item in itertools.pairwise(items):
            bin_span = max(1, prev_item[0].end - prev_item[0].start)
            gap_bp = cur_item[0].start - prev_item[0].end
            if gap_bp > max(5_000_000, 2 * bin_span):
                runs.append([cur_item])
            else:
                runs[-1].append(cur_item)

        for run_items in runs:
            lrs = [lr for _, lr in run_items]
            bafs = [b.minor_baf for b, _ in run_items]
            spans = _segment_chromosome_bins(
                lrs, bafs, penalty=cfg.segmentation_penalty, min_bins=cfg.min_segment_bins
            )
            for lo, hi in spans:
                sub = run_items[lo:hi]
                seg_lr = statistics.median([lr for _, lr in sub])
                seg_bafs = [b.minor_baf for b, _ in sub if b.minor_baf is not None]
                seg_baf = statistics.median(seg_bafs) if seg_bafs else None
                n_hets = sum(max(1, b.n_het_snps) if b.minor_baf is not None else 0 for b, _ in sub)
                raw_segments.append((chrom, sub[0][0].start, sub[-1][0].end, seg_lr, seg_baf, len(sub), n_hets))

    # Fit global diploid-anchored (purity, ploidy) on autosomal segments whenever present (#314).
    auto_raw = [s for s in raw_segments if _contig_sex_class(s[0]) == "autosome"]
    fit_raw = auto_raw or raw_segments
    seg_lrs = [s[3] for s in fit_raw]
    seg_bafs = [s[4] for s in fit_raw]
    seg_weights = [float(max(1, s[2] - s[1])) for s in fit_raw]
    purity, p_lo, p_hi, ploidy, q_lo, q_hi, fit_score = _solve_purity_ploidy_grid(
        seg_lrs, seg_bafs, seg_weights, cfg, backend_used
    )

    denom_mean = 2.0 * (1.0 - purity) + purity * ploidy
    segments: list[CopyNumberSegment] = []
    auto_total_bp = 0
    auto_loh_bp = 0
    auto_major_ge2_bp = 0
    all_total_bp = 0
    all_loh_bp = 0
    all_major_ge2_bp = 0
    for chrom, start, end, lr, baf, n_bins, n_hets in raw_segments:
        try:
            c_n = normal_cn_for_contig(chrom, sex=None if resolved_sex == "unknown" else resolved_sex)
        except ValueError:
            c_n = 2
        if c_n <= 0:
            continue
        cn_scale = c_n / 2.0
        cn_cont = max(0.0, cn_scale * (((2.0**lr) * denom_mean - 2.0 * (1.0 - purity)) / purity))
        cn_int = round(cn_cont)
        if c_n == 1:
            # Hemizygous normal chromosome (male chrX/chrY): single parental copy; LOH is undefined.
            minor_int = 0
            major_int = max(0, cn_int)
            is_loh = False
        elif baf is not None:
            seg_denom = 2.0 * (1.0 - purity) + purity * cn_cont
            minor_cont = max(0.0, (baf * seg_denom - (1.0 - purity)) / purity)
            minor_int = min(cn_int // 2, round(minor_cont))
            major_int = max(0, cn_int - minor_int)
            is_loh = (
                cn_int >= 1
                and (minor_cont < cfg.loh_minor_cn_threshold or baf <= cfg.loh_baf_threshold)
                and minor_int == 0
            )
        else:
            minor_int = cn_int // 2
            major_int = cn_int - minor_int
            is_loh = cn_int == 1
        seg = CopyNumberSegment(
            chrom=chrom,
            start=start,
            end=end,
            log2_ratio=round(lr, 4),
            minor_baf=round(baf, 4) if baf is not None else None,
            n_bins=n_bins,
            n_het_snps=n_hets,
            total_cn_continuous=round(cn_cont, 3),
            total_cn=cn_int,
            major_cn=major_int,
            minor_cn=minor_int,
            is_loh=is_loh,
            is_homozygous_deletion=(cn_int == 0),
            is_amplification=(cn_cont >= max(4.0, 2.0 * ploidy * cn_scale)),
        )
        segments.append(seg)
        span = end - start
        all_total_bp += span
        if is_loh:
            all_loh_bp += span
        if major_int >= 2:
            all_major_ge2_bp += span
        if _contig_sex_class(chrom) == "autosome":
            auto_total_bp += span
            if is_loh:
                auto_loh_bp += span
            if major_int >= 2:
                auto_major_ge2_bp += span

    stat_total_bp = auto_total_bp or all_total_bp
    stat_loh_bp = auto_loh_bp if auto_total_bp else all_loh_bp
    stat_major_ge2_bp = auto_major_ge2_bp if auto_total_bp else all_major_ge2_bp
    loh_fraction = round(stat_loh_bp / max(1, stat_total_bp), 4)
    wgd_detected = (stat_major_ge2_bp / max(1, stat_total_bp)) >= 0.50 and ploidy >= 2.7
    wall_s = round(max(time.perf_counter() - t0, 1e-9), 6)

    cn_tsv_path: Path | None = None
    loh_bed_path: Path | None = None
    purity_json_path: Path | None = None
    if output_dir is not None:
        out_root = Path(output_dir)
        out_root.mkdir(parents=True, exist_ok=True)
        cn_tsv_path = out_root / f"{patient_id}.cn_segments.tsv"
        # Use Vaxrank-native cn_major/cn_minor/cn_total headers and 1-based inclusive start (#314).
        lines = ["chromosome\tstart\tend\tcn_major\tcn_minor\tcn_total\tminor_baf\tlog2_ratio\tloh"]
        for s in segments:
            baf_s = f"{s.minor_baf:.4f}" if s.minor_baf is not None else "NA"
            tsv_start = s.start + 1
            lines.append(
                f"{s.chrom}\t{tsv_start}\t{s.end}\t{s.major_cn}\t{s.minor_cn}\t{s.total_cn}\t"
                f"{baf_s}\t{s.log2_ratio:.4f}\t{'true' if s.is_loh else 'false'}"
            )
        cn_tsv_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

        loh_bed_path = out_root / f"{patient_id}.loh_regions.bed"
        bed_lines = [
            f"{s.chrom}\t{s.start}\t{s.end}\tLOH_CN{s.total_cn}_M{s.major_cn}_m{s.minor_cn}\t"
            f"{s.minor_baf if s.minor_baf is not None else 0.0:.4f}"
            for s in segments
            if s.is_loh
        ]
        loh_bed_path.write_text("\n".join(bed_lines) + ("\n" if bed_lines else ""), encoding="utf-8")

        purity_json_path = out_root / f"{patient_id}.purity_evidence.json"
        rec = PurityEvidenceRecord(
            specimen_id=spec_id,
            estimates=(
                PurityEstimate(
                    estimate_id=f"parakeet_profiler_{spec_id}",
                    specimen=SpecimenIdentity(specimen_id=spec_id, aliquot_id=spec_id),
                    assay="dna_wgs",
                    modality="dna",
                    quantity="dna_tumor_cell_fraction",
                    units="fraction_of_cells",
                    point_estimate=purity,
                    uncertainty=PurityUncertainty(
                        status="interval",
                        lower=p_lo,
                        upper=p_hi,
                        interval_type="model_range",
                        confidence_level=None,
                        is_calibrated_ci=False,
                        notes=f"ploidy={ploidy:.2f} [{q_lo:.2f}, {q_hi:.2f}], fit_score={fit_score:.4f}",
                    ),
                    method=PurityMethod(name="parakeet_profiler", version="1.0.0"),
                    qc=PurityQC(
                        status="pass" if fit_score < 0.35 else "warn",
                        flags=(),
                        caveats=(),
                    ),
                ),
            ),
        )
        save_purity_evidence_record(rec, purity_json_path)

    return CopyNumberLohResult(
        patient_id=patient_id,
        specimen_id=spec_id,
        genome_build=genome_build,
        purity=purity,
        purity_lower=p_lo,
        purity_upper=p_hi,
        ploidy=ploidy,
        ploidy_lower=q_lo,
        ploidy_upper=q_hi,
        fit_score=fit_score,
        backend_used=backend_used,
        segments=tuple(segments),
        loh_fraction=loh_fraction,
        wgd_detected=wgd_detected,
        wall_seconds=wall_s,
        inferred_sex=resolved_sex,
        excluded_zero_depth_bins=excluded_zero,
        cn_segments_tsv=cn_tsv_path,
        loh_bed=loh_bed_path,
        purity_evidence_json=purity_json_path,
    )


# ---------------------------------------------------------------------------
# 2. Fast Unified HLA Typing + Somatic Variants + DNA LOH + RNA ASE + APM
# ---------------------------------------------------------------------------

IMGTHLA_RELEASE = "3650"
IMGTHLA_NUC_FASTA_URL = f"https://raw.githubusercontent.com/ANHIG/IMGTHLA/{IMGTHLA_RELEASE}/fasta/hla_nuc.fasta"
IMGTHLA_NUC_FASTA_SHA256 = "6fc5723d51a650c75ffd631245f1a49e2eead70752cc3bb06f738b027366752a"

_DNA_COMPLEMENT = str.maketrans("ACGTNacgtn", "TGCANtgcan")


def _hla_gene_from_allele(allele: str) -> str:
    """Resolve MHC gene name using ``mhcgnomes`` when installed (never HLA-only hacks)."""
    clean = allele.strip()
    with suppress(ImportError, AttributeError, TypeError, ValueError):
        mhc = importlib.import_module("mhcgnomes")
        parsed = mhc.parse(clean, raise_on_error=False)
        if isinstance(parsed, mhc.Allele) and parsed.gene is not None:
            return parsed.gene.to_string().upper()
    if "*" in clean:
        prefix = clean.split("*", 1)[0].upper()
        if prefix.startswith("HLA-"):
            return prefix
        if "-" in prefix:
            return prefix
        return f"HLA-{prefix}"
    return clean.upper()


def normalize_mhc_allele_two_field(allele: str) -> str:
    """Normalize an MHC allele name to canonical 2-field protein resolution.

    Uses :mod:`mhcgnomes` whenever installed (handling human and non-human MHC
    alleles cleanly), falling back to a stdlib 2-field parser otherwise.

    Parameters
    ----------
    allele : str
        Raw allele name such as ``"HLA-B*08:01:01:01"`` or ``"B*08:01"``.

    Returns
    -------
    str
        Canonical 2-field allele string such as ``"HLA-B*08:01"``.
    """
    clean = allele.strip()
    with suppress(ImportError, AttributeError, TypeError, ValueError):
        mhc = importlib.import_module("mhcgnomes")
        parsed = mhc.parse(clean, raise_on_error=False)
        if isinstance(parsed, mhc.Allele):
            if len(parsed.allele_fields) > 2:
                parsed = parsed.restrict_allele_fields(2)
            return str(parsed.to_string())
    if "*" not in clean:
        return clean
    gene_raw, fields_raw = clean.split("*", 1)
    gene = gene_raw.upper()
    if "-" not in gene:
        gene = f"HLA-{gene}"
    parts = fields_raw.split(":")
    two_field = ":".join(parts[:2]) if len(parts) >= 2 else fields_raw
    return f"{gene}*{two_field}"


def discover_imgt_hla_fasta(explicit_path: str | Path | None = None) -> Path | None:
    """Locate a local IPD-IMGT/HLA nucleotide FASTA (``hla_nuc.fasta``) if present.

    Checks ``explicit_path``, ``MAGNETAR_HLA_NUC_FASTA``,
    ``$MAGNETAR_PREBAKED_DIR/hla_nuc.fasta``, and ``/opt/magnetar-prebaked/hla_nuc.fasta``.
    """
    candidates: list[Path] = []
    if explicit_path is not None:
        candidates.append(Path(explicit_path))
    env_fa = os.environ.get("MAGNETAR_HLA_NUC_FASTA", "").strip()
    if env_fa:
        candidates.append(Path(env_fa))
    prebaked = os.environ.get("MAGNETAR_PREBAKED_DIR", "").strip()
    if prebaked:
        candidates.append(Path(prebaked) / "hla_nuc.fasta")
        candidates.append(Path(prebaked) / "hla_nuc.fasta.gz")
    candidates.extend([Path("/opt/magnetar-prebaked/hla_nuc.fasta"), Path("/opt/magnetar-prebaked/hla_nuc.fasta.gz")])
    for cand in candidates:
        if cand.is_file() and cand.stat().st_size > 0:
            return cand
    return None


def load_imgt_hla_allele_sequences(
    fasta_path: str | Path,
    typed_alleles: Sequence[str],
) -> dict[str, str]:
    """Load canonical IPD-IMGT/HLA nucleotide reference sequences for ``typed_alleles``.

    Parses standard IPD-IMGT/HLA FASTA headers (e.g.
    ``>HLA:HLA00146 B*08:01:01:01 1089 bp``) and maps each allele in
    ``typed_alleles`` to its canonical full-length coding nucleotide sequence.

    Parameters
    ----------
    fasta_path : str or Path
        Path to IPD-IMGT/HLA ``hla_nuc.fasta`` (or ``.gz``).
    typed_alleles : sequence of str
        Patient typed alleles (e.g. ``("HLA-A*01:01", "HLA-B*08:01", "HLA-B*40:02")``).

    Returns
    -------
    dict[str, str]
        Mapping from caller-supplied allele label to uppercase nucleotide sequence.
    """
    p = Path(fasta_path)
    if not p.is_file() or not typed_alleles:
        return {}
    wanted_by_norm: dict[str, list[str]] = {}
    for raw in typed_alleles:
        norm = normalize_mhc_allele_two_field(raw)
        wanted_by_norm.setdefault(norm, []).append(raw)

    # Select canonical representative per 2-field allele: prefer longest coding sequence,
    # breaking ties by canonical low-numbered sub-allele (:01:01 before :01:02).
    best_by_norm: dict[str, tuple[int, tuple[int, ...], str, str]] = {}

    def _suballele_rank(raw_token: str) -> tuple[int, ...]:
        parts = raw_token.split("*", 1)[-1].split(":")
        ranks: list[int] = []
        for tok in parts[2:]:
            digits = "".join(ch for ch in tok if ch.isdigit())
            ranks.append(int(digits) if digits else 9999)
        return tuple(ranks) if ranks else (0,)

    def _commit(raw_tok: str | None, norm_key: str | None, seq_chunks: list[str]) -> None:
        if not raw_tok or not norm_key or norm_key not in wanted_by_norm:
            return
        seq = "".join(seq_chunks).upper().replace(" ", "")
        if not seq:
            return
        cand = (-len(seq), _suballele_rank(raw_tok), raw_tok, seq)
        prev = best_by_norm.get(norm_key)
        if prev is None or cand[:3] < prev[:3]:
            best_by_norm[norm_key] = cand

    opener = gzip.open if str(p).endswith(".gz") else open
    cur_raw: str | None = None
    cur_norm: str | None = None
    cur_chunks: list[str] = []
    with opener(p, "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith(">"):
                _commit(cur_raw, cur_norm, cur_chunks)
                parts = line[1:].strip().split()
                token = parts[1] if len(parts) >= 2 and "*" in parts[1] else (parts[0] if parts else "")
                norm = normalize_mhc_allele_two_field(token) if "*" in token else ""
                if norm in wanted_by_norm:
                    cur_raw = token
                    cur_norm = norm
                    cur_chunks = []
                else:
                    cur_raw = None
                    cur_norm = None
                    cur_chunks = []
            elif cur_norm is not None:
                cur_chunks.append(line.strip())
    _commit(cur_raw, cur_norm, cur_chunks)

    resolved: dict[str, str] = {}
    for norm, originals in wanted_by_norm.items():
        found = best_by_norm.get(norm)
        if found is None:
            continue
        for orig in originals:
            resolved[orig] = found[3]
    return resolved


def count_allele_specific_hla_reads(
    read_sequences: Iterable[str],
    typed_alleles: Sequence[str],
    allele_reference_seqs: Mapping[str, str],
    *,
    k: int = 21,
    min_unique_hits: int = 1,
) -> dict[str, int]:
    """Count reads unambiguously supporting each typed HLA allele via unique k-mers (#289).

    Excludes every k-mer shared with any other typed allele (sister allele or
    paralogous HLA locus), evaluates both forward and reverse-complement strands,
    and requires a >=2x margin over any competing allele so sequencing errors and
    multi-mapping across ``HLA-A``/``B``/``C`` do not fabricate allele support.

    Parameters
    ----------
    read_sequences : iterable of str
        DNA or RNA read nucleotide sequences overlapping the MHC locus.
    typed_alleles : sequence of str
        Patient's inherited typed alleles.
    allele_reference_seqs : mapping of str to str
        Mapping from allele name to coding/genomic reference nucleotide sequence.
    k : int, default=21
        Discriminating k-mer length.
    min_unique_hits : int, default=1
        Minimum unique discriminating k-mer matches required to assign a read.

    Returns
    -------
    dict[str, int]
        Per-allele unambiguous read support counts for every allele in ``typed_alleles``
        present in ``allele_reference_seqs``.
    """
    unique_typed = list(dict.fromkeys(typed_alleles))
    seqs: dict[str, str] = {}
    for allele in unique_typed:
        ref = allele_reference_seqs.get(allele)
        if ref is None:
            norm = normalize_mhc_allele_two_field(allele)
            for cand_a, cand_s in allele_reference_seqs.items():
                if normalize_mhc_allele_two_field(cand_a) == norm:
                    ref = cand_s
                    break
        if ref and len(ref.strip()) >= k:
            seqs[allele] = ref.upper().strip()
    if not seqs:
        return {}

    # Build k-mer sets per allele and retain ONLY k-mers unique to a single allele
    # across all typed loci (eliminating sister-allele and paralogous cross-talk).
    kmer_owners: dict[str, str | None] = {}
    for allele, ref_seq in seqs.items():
        seen_local: set[str] = set()
        for i in range(len(ref_seq) - k + 1):
            km = ref_seq[i : i + k]
            if "N" in km or km in seen_local:
                continue
            seen_local.add(km)
            if km not in kmer_owners:
                kmer_owners[km] = allele
            else:
                kmer_owners[km] = None
            rc = km.translate(_DNA_COMPLEMENT)[::-1]
            if rc != km:
                if rc not in kmer_owners:
                    kmer_owners[rc] = allele
                elif kmer_owners[rc] != allele:
                    kmer_owners[rc] = None

    unique_index: dict[str, str] = {km: owner for km, owner in kmer_owners.items() if owner is not None}
    counts: dict[str, int] = dict.fromkeys(seqs, 0)
    if not unique_index:
        return counts

    for raw_seq in read_sequences:
        seq = raw_seq.upper().strip()
        n = len(seq)
        if n < k:
            continue
        hits: dict[str, int] = {}
        # Dense scan for short reads (<= 300 bp); stride-2 scan for long reads (> 1 kb)
        # still samples 100+ discriminating k-mers across exons 2-3 while staying ~2x faster.
        step = 2 if n > 1000 else 1
        for i in range(0, n - k + 1, step):
            owner = unique_index.get(seq[i : i + k])
            if owner is not None:
                hits[owner] = hits.get(owner, 0) + 1
        if not hits:
            continue
        ranked = sorted(hits.items(), key=lambda kv: (-kv[1], kv[0]))
        best_allele, best_hits = ranked[0]
        second_hits = ranked[1][1] if len(ranked) > 1 else 0
        if best_hits >= min_unique_hits and (second_hits == 0 or best_hits >= 2 * second_hits):
            counts[best_allele] += 1
    return counts


def count_hla_allele_reads_from_bam(
    bam_path: str | Path,
    typed_alleles: Sequence[str],
    allele_fasta: str | Path,
    *,
    genome_build: str = "GRCh38",
    reference_fasta: str | Path | None = None,
    k: int = 21,
    min_unique_hits: int = 2,
    threads: int = 4,
) -> dict[str, int]:
    """Stream primary MHC-locus reads from an indexed BAM/CRAM and count per-allele support (#289).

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
        Reference FASTA (required when ``bam_path`` is CRAM).
    k : int, default=21
        Discriminating k-mer length.
    min_unique_hits : int, default=2
        Minimum unique k-mer hits per read.
    threads : int, default=4
        Threads passed to ``samtools view``.

    Returns
    -------
    dict[str, int]
        Unambiguous read counts per typed allele.
    """
    bam = Path(bam_path)
    if not bam.is_file() or not typed_alleles:
        return {}
    if min_unique_hits == 2:
        from .flyby_profile import count_hla_reads_with_flyby

        fb_res = count_hla_reads_with_flyby(
            bam,
            typed_alleles,
            allele_fasta,
            genome_build=genome_build,
            reference_fasta=reference_fasta,
            k=k,
        )
        if fb_res is not None:
            return fb_res[0]
    if not shutil.which("samtools"):
        return {}
    allele_seqs = load_imgt_hla_allele_sequences(allele_fasta, typed_alleles)
    if not allele_seqs:
        return {}

    mhc_c, mhc_s, mhc_e = GRCH38_MHC_LOCUS if genome_build == "GRCh38" else GRCH37_MHC_LOCUS
    hdr_cmd = ["samtools", "view", "-H"]
    if reference_fasta is not None:
        hdr_cmd.extend(["-T", str(reference_fasta)])
    hdr_cmd.append(str(bam))
    header = subprocess.check_output(hdr_cmd, text=True, stderr=subprocess.DEVNULL)
    contigs = {
        tok[3:]
        for line in header.splitlines()
        if line.startswith("@SQ\t")
        for tok in line.split("\t")
        if tok.startswith("SN:")
    }
    chrom = mhc_c if mhc_c in contigs else (mhc_c.removeprefix("chr") if mhc_c.removeprefix("chr") in contigs else None)
    if chrom is None:
        return {}

    region = f"{chrom}:{mhc_s}-{mhc_e}"
    # -F 0xF04 excludes unmapped (0x4), secondary (0x100), QC-fail (0x200), duplicate (0x400), supplementary (0x800).
    view_cmd = ["samtools", "view", "-@", str(max(1, threads)), "-F", "0xF04"]
    if reference_fasta is not None:
        view_cmd.extend(["-T", str(reference_fasta)])
    view_cmd.extend([str(bam), region])

    proc = subprocess.Popen(view_cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    assert proc.stdout is not None

    def _iter_seqs() -> Iterable[str]:
        assert proc.stdout is not None
        for line in proc.stdout:
            cols = line.split("\t", 11)
            if len(cols) >= 10 and cols[9] and cols[9] != "*":
                yield cols[9]

    try:
        counts = count_allele_specific_hla_reads(
            _iter_seqs(),
            typed_alleles,
            allele_seqs,
            k=k,
            min_unique_hits=min_unique_hits,
        )
    finally:
        proc.stdout.close()
        rc = proc.wait()
        if rc != 0:
            logger.warning("samtools view %s %s exited with status %d during HLA allele counting", bam.name, region, rc)
    return counts


def score_hla_alleles_from_kmers(
    read_sequences: Sequence[str],
    allele_reference_seqs: Mapping[str, str],
    *,
    k: int = 25,
    max_alleles_per_gene: int = 2,
) -> tuple[str, ...]:
    """Fast k-mer EM HLA Class I/II typing directly from MHC-sliced DNA or RNA reads.

    Assigns every read k-mer matching the IMGT/HLA allele dictionary via rapid
    EM disambiguation (O(reads * read_len)), returning up to 2 alleles per gene.
    """
    if not read_sequences or not allele_reference_seqs:
        return ()
    # Build inverted k-mer index -> set of alleles per gene
    by_gene: dict[str, list[str]] = {}
    kmer_to_alleles: dict[str, list[str]] = {}
    allele_len: dict[str, int] = {}
    for allele, seq in allele_reference_seqs.items():
        s = seq.upper().strip()
        if len(s) < k:
            continue
        gene = _hla_gene_from_allele(allele)
        by_gene.setdefault(gene, []).append(allele)
        allele_len[allele] = max(1, len(s) - k + 1)
        seen_kmers: set[str] = set()
        for i in range(len(s) - k + 1):
            km = s[i : i + k]
            if "N" in km or km in seen_kmers:
                continue
            seen_kmers.add(km)
            kmer_to_alleles.setdefault(km, []).append(allele)

    # Tally read-level candidate allele sets
    read_hits: list[tuple[str, ...]] = []
    for raw in read_sequences:
        seq = raw.upper().strip()
        if len(seq) < k:
            continue
        counts: dict[str, int] = {}
        step = max(1, (len(seq) - k) // 16)
        for i in range(0, len(seq) - k + 1, step):
            hits = kmer_to_alleles.get(seq[i : i + k])
            if hits:
                for a in hits:
                    counts[a] = counts.get(a, 0) + 1
        if not counts:
            continue
        best = max(counts.values())
        top = tuple(sorted(a for a, c in counts.items() if c >= max(1, int(best * 0.85))))
        read_hits.append(top)

    if not read_hits:
        return ()

    # Per-gene 10-iteration EM abundance resolution
    called: list[str] = []
    for gene in sorted(by_gene):
        candidates = sorted(set(by_gene[gene]))
        gene_hits = [tuple(a for a in h if a in candidates) for h in read_hits]
        gene_hits = [h for h in gene_hits if h]
        if not gene_hits:
            continue
        abund = {a: 1.0 / len(candidates) for a in candidates}
        for _ in range(10):
            nxt = dict.fromkeys(candidates, 0.0)
            for h in gene_hits:
                denom = sum(abund[a] for a in h)
                if denom <= 0:
                    continue
                for a in h:
                    nxt[a] += abund[a] / denom
            tot = sum(nxt.values())
            if tot <= 0:
                break
            abund = {a: v / tot for a, v in nxt.items()}
        ranked = sorted(candidates, key=lambda a: (-abund[a], a))
        primary = ranked[0]
        if abund[primary] >= 0.05:
            called.append(primary)
        if max_alleles_per_gene >= 2 and len(ranked) > 1 and abund[ranked[1]] >= 0.20 * abund[primary]:
            called.append(ranked[1])
    return tuple(called)


def _lookup_segment_at(
    segments: Sequence[CopyNumberSegment],
    chrom: str,
    start: int,
    end: int,
) -> CopyNumberSegment | None:
    best: CopyNumberSegment | None = None
    best_overlap = 0
    c_norm = chrom.removeprefix("chr")
    for s in segments:
        if s.chrom.removeprefix("chr") != c_norm:
            continue
        ov = min(end, s.end) - max(start, s.start)
        if ov > best_overlap:
            best_overlap = ov
            best = s
    return best


def resolve_vcf_tumor_sample_index(
    header_samples: Sequence[str],
    *,
    tumor_sample: str | None = None,
    normal_sample: str | None = None,
    fallback_sample_id: str | None = None,
) -> tuple[int, str]:
    """Resolve the 0-based tumor sample column index from a VCF ``#CHROM`` sample list (#136).

    Handles single-sample VCFs cleanly and fails loudly on missing or ambiguous multi-sample
    identity rather than blindly indexing ``cols[-1]``.
    """
    samples = [str(s).strip() for s in header_samples]
    if not samples:
        raise ValueError("VCF contains no sample columns in #CHROM header.")

    if len(samples) == 1:
        only = samples[0]
        if normal_sample and only.lower() == normal_sample.strip().lower():
            raise ValueError(
                f"Single-sample VCF contains only normal sample {only!r}; no tumor sample column found."
            )
        if tumor_sample and only != tumor_sample.strip() and only.lower() != tumor_sample.strip().lower():
            raise ValueError(
                f"Requested tumor_sample={tumor_sample!r} does not match single VCF sample {only!r}."
            )
        return 0, only

    # Multi-sample VCF: resolve explicitly by sample name first.
    def _find_exact_or_ci(target: str) -> int | None:
        t = target.strip()
        if t in samples:
            return samples.index(t)
        ci_matches = [i for i, s in enumerate(samples) if s.lower() == t.lower()]
        if len(ci_matches) == 1:
            return ci_matches[0]
        return None

    if tumor_sample:
        idx = _find_exact_or_ci(tumor_sample)
        if idx is None:
            raise ValueError(
                f"Requested tumor_sample={tumor_sample!r} not found in multi-sample VCF columns {samples}."
            )
        return idx, samples[idx]

    if fallback_sample_id:
        idx = _find_exact_or_ci(fallback_sample_id)
        if idx is not None:
            return idx, samples[idx]

    if normal_sample:
        n_idx = _find_exact_or_ci(normal_sample)
        if n_idx is None:
            raise ValueError(
                f"Requested normal_sample={normal_sample!r} not found in multi-sample VCF columns {samples}."
            )
        others = [i for i in range(len(samples)) if i != n_idx]
        if len(others) == 1:
            return others[0], samples[others[0]]
        raise ValueError(
            f"Ambiguous multi-sample VCF columns {samples} after excluding normal_sample={normal_sample!r}; "
            "specify tumor_sample explicitly."
        )

    # Unambiguous standard tumor/normal naming fallback (only when unique)
    tum_tokens = ("tumor", "tumour", "_t", "-t")
    norm_tokens = ("normal", "germline", "blood", "lcl", "_n", "-n")

    def _looks_tumor(name: str) -> bool:
        low = name.lower()
        return low in ("tumor", "tumour") or any(low.endswith(tok) for tok in ("_t", "-t", "_tumor", "-tumor", "_tumour", "-tumour"))

    def _looks_normal(name: str) -> bool:
        low = name.lower()
        return low in ("normal", "germline", "blood", "lcl") or any(
            low.endswith(tok) for tok in ("_n", "-n", "_normal", "-normal", "_germline", "-germline", "_lcl", "-lcl")
        )

    tum_hits = [i for i, s in enumerate(samples) if _looks_tumor(s) and not _looks_normal(s)]
    norm_hits = [i for i, s in enumerate(samples) if _looks_normal(s) and not _looks_tumor(s)]
    if len(tum_hits) == 1:
        return tum_hits[0], samples[tum_hits[0]]
    if len(samples) == 2 and len(norm_hits) == 1:
        other = 1 - norm_hits[0]
        return other, samples[other]
    _ = (tum_tokens, norm_tokens)
    raise ValueError(
        f"Ambiguous multi-sample VCF columns {samples}: pass tumor_sample (or normal_sample) explicitly."
    )


def extract_sample_allele_counts(
    fmt_keys: Sequence[str],
    sample_vals: Sequence[str],
    *,
    alt_index: int = 1,
) -> tuple[int | None, int | None, int | None, float | None]:
    """Extract ``(ref_count, alt_count, depth, vaf)`` for a 1-based ``alt_index`` from one FORMAT sample."""
    fmap = dict(zip(fmt_keys, sample_vals, strict=False))
    dp: int | None = int(fmap["DP"]) if "DP" in fmap and fmap["DP"].isdigit() else None
    ref_c: int | None = None
    alt_c: int | None = None
    vaf: float | None = None

    if "AD" in fmap:
        parts = fmap["AD"].split(",")
        if len(parts) > alt_index and parts[0].isdigit() and parts[alt_index].isdigit():
            ref_c = int(parts[0])
            alt_c = int(parts[alt_index])
            tot_ad = sum(int(x) for x in parts if x.isdigit())
            if dp is None and tot_ad > 0:
                dp = tot_ad
            denom = tot_ad if tot_ad > 0 else (ref_c + alt_c)
            if denom > 0:
                vaf = alt_c / denom

    for tag in ("VAF", "AF"):
        if tag in fmap:
            v_parts = fmap[tag].split(",")
            idx0 = alt_index - 1
            if 0 <= idx0 < len(v_parts):
                try:
                    parsed_vaf = float(v_parts[idx0])
                except ValueError:
                    parsed_vaf = None
                if parsed_vaf is not None and 0.0 <= parsed_vaf <= 1.0:
                    if vaf is None:
                        vaf = parsed_vaf
                    if ref_c is None and alt_c is None and dp is not None and dp > 0:
                        alt_c = round(dp * parsed_vaf)
                        ref_c = max(0, dp - alt_c)
                    break

    return ref_c, alt_c, dp, vaf


def _extract_hla_apm_somatic_variants(
    somatic_vcf: str | Path | None,
    regions: Mapping[str, tuple[str, int, int]],
    *,
    tumor_sample: str | None = None,
    normal_sample: str | None = None,
) -> tuple[HlaSomaticVariant, ...]:
    """Scan a somatic VCF (plain or .vcf.gz) for PASS variants overlapping HLA & APM genes."""
    if somatic_vcf is None:
        return ()
    p = Path(somatic_vcf)
    if not p.is_file():
        return ()
    by_chrom: dict[str, list[tuple[str, int, int]]] = {}
    for gene, (c, s, e) in regions.items():
        by_chrom.setdefault(c.removeprefix("chr"), []).append((gene, s, e))

    hits: list[HlaSomaticVariant] = []
    tumor_col_offset: int | None = None
    opener = gzip.open if p.suffix == ".gz" else open
    with opener(p, "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if not line:
                continue
            if line.startswith("#CHROM"):
                hdr_cols = line.rstrip("\r\n").split("\t")
                if len(hdr_cols) >= 10:
                    tumor_col_offset, _ = resolve_vcf_tumor_sample_index(
                        hdr_cols[9:],
                        tumor_sample=tumor_sample,
                        normal_sample=normal_sample,
                    )
                continue
            if line.startswith("#"):
                continue
            cols = line.rstrip("\r\n").split("\t")
            if len(cols) < 8:
                continue
            chrom = cols[0]
            c_norm = chrom.removeprefix("chr")
            genes_here = by_chrom.get(c_norm)
            if not genes_here:
                continue
            pos = int(cols[1])
            ref, alt_field, filt = cols[3], cols[4], cols[6]
            if filt not in ("PASS", "."):
                continue
            matched_gene = next((g for g, s, e in genes_here if s <= pos <= e), None)
            if matched_gene is None:
                continue
            fmt = cols[8].split(":") if len(cols) >= 10 else []
            sample_vals: list[str] = []
            if len(cols) >= 10:
                if tumor_col_offset is None:
                    if len(cols) == 10:
                        tumor_col_offset = 0
                    else:
                        raise ValueError(
                            f"Multi-sample VCF {p} is missing a #CHROM header row; cannot resolve tumor column safely."
                        )
                sample_vals = cols[9 + tumor_col_offset].split(":")
            alts = alt_field.split(",")
            for alt_i, alt in enumerate(alts, start=1):
                vaf: float | None = None
                dp: int | None = None
                if fmt and sample_vals:
                    _r_c, _a_c, dp, raw_vaf = extract_sample_allele_counts(fmt, sample_vals, alt_index=alt_i)
                    vaf = round(raw_vaf, 4) if raw_vaf is not None else None
                hint = "indel_frameshift_or_inframe" if len(ref) != len(alt) else "snv_substitution"
                hits.append(
                    HlaSomaticVariant(
                        gene=matched_gene,
                        chrom=chrom,
                        pos=pos,
                        ref=ref,
                        alt=alt,
                        tumor_vaf=vaf,
                        tumor_depth=dp,
                        filter_status=filt,
                        consequence_hint=hint,
                    )
                )
    return tuple(hits)


def _load_gene_tpm_map(gene_expression_tsv: str | Path | None) -> dict[str, float]:
    """Load gene_symbol -> TPM mapping from a tab-separated expression table."""
    if gene_expression_tsv is None:
        return {}
    p = Path(gene_expression_tsv)
    if not p.is_file():
        return {}
    out: dict[str, float] = {}
    with p.open("r", encoding="utf-8", errors="replace") as fh:
        header_line = fh.readline()
        if not header_line:
            return {}
        cols = [c.strip().lower() for c in header_line.rstrip("\r\n").split("\t")]
        sym_idx = next((i for i, c in enumerate(cols) if c in ("gene_symbol", "gene_name", "symbol", "gene")), 0)
        tpm_idx = next((i for i, c in enumerate(cols) if c in ("tpm", "expression", "fpkm")), len(cols) - 1)
        for line in fh:
            parts = line.rstrip("\r\n").split("\t")
            if len(parts) <= max(sym_idx, tpm_idx):
                continue
            sym = parts[sym_idx].strip().upper()
            if not sym:
                continue
            try:
                val = float(parts[tpm_idx])
            except ValueError:
                continue
            out[sym] = max(out.get(sym, 0.0), val)
    return out


def profile_hla_and_apm(
    *,
    patient_id: str,
    copy_number: CopyNumberLohResult | None,
    genome_build: str = "GRCh38",
    typed_alleles: Sequence[str] = (),
    typing_source: str = "supplied",
    hla_dna_allele_counts: Mapping[str, int] | None = None,
    normal_dna_allele_counts: Mapping[str, int] | None = None,
    hla_rna_allele_counts: Mapping[str, int] | None = None,
    somatic_vcf: str | Path | None = None,
    tumor_sample: str | None = None,
    normal_sample: str | None = None,
    gene_expression_tsv: str | Path | None = None,
    config: TumorProfilerConfig | None = None,
    output_dir: str | Path | None = None,
) -> HlaApmProfile:
    """Profile HLA typing, somatic HLA/APM variants, allele-specific DNA LOH, and RNA ASE.

    Propagates missing CN segments or missing allele-specific DNA/RNA counts as ``unassessed``
    / ``None`` rather than fabricating intact/retained allele calls (#137).
    """
    t0 = time.perf_counter()
    cfg = config or TumorProfilerConfig()
    regions = GRCH38_MHC_APM_REGIONS if genome_build == "GRCh38" else GRCH37_MHC_APM_REGIONS
    mhc_c, mhc_s, mhc_e = GRCH38_MHC_LOCUS if genome_build == "GRCh38" else GRCH37_MHC_LOCUS

    cn_segments = copy_number.segments if copy_number is not None else ()
    has_cn_evidence = bool(cn_segments)

    mhc_seg = _lookup_segment_at(cn_segments, mhc_c, mhc_s, mhc_e) if has_cn_evidence else None
    chr6p_loh: bool | None = bool(mhc_seg.is_loh) if mhc_seg else None
    chr6p_baf = mhc_seg.minor_baf if mhc_seg else None
    chr6p_tot_cn = mhc_seg.total_cn_continuous if mhc_seg else None
    chr6p_min_cn = float(mhc_seg.minor_cn) if mhc_seg else None

    b2m_c, b2m_s, b2m_e = regions["B2M"]
    b2m_seg = _lookup_segment_at(cn_segments, b2m_c, b2m_s, b2m_e) if has_cn_evidence else None
    b2m_loh: bool | None = bool(b2m_seg.is_loh) if b2m_seg else None
    b2m_baf = b2m_seg.minor_baf if b2m_seg else None

    somatic_hits = _extract_hla_apm_somatic_variants(
        somatic_vcf,
        regions,
        tumor_sample=tumor_sample,
        normal_sample=normal_sample,
    )
    somatic_by_gene: dict[str, list[str]] = {}
    for v in somatic_hits:
        somatic_by_gene.setdefault(v.gene, []).append(f"{v.chrom}:{v.pos}:{v.ref}>{v.alt}")

    tpm_all = _load_gene_tpm_map(gene_expression_tsv)
    apm_tpm = {gene: round(tpm_all[gene], 3) for gene in regions if gene in tpm_all}

    dna_counts = dict(hla_dna_allele_counts or {})
    norm_dna_counts = dict(normal_dna_allele_counts or {})
    rna_counts = dict(hla_rna_allele_counts or {})

    # Group alleles by HLA gene to call allele-specific LOH & RNA ASE within heterozygous pairs.
    by_gene: dict[str, list[str]] = {}
    for allele in typed_alleles:
        by_gene.setdefault(_hla_gene_from_allele(allele), []).append(allele)

    allele_obs: list[HlaAlleleObservation] = []
    loh_alleles: list[str] = []
    retained_alleles: list[str] = []
    unassessed_alleles: list[str] = []

    for gene, alleles in sorted(by_gene.items()):
        g_reg = regions.get(gene)
        g_seg = (_lookup_segment_at(cn_segments, *g_reg) if g_reg else mhc_seg) if has_cn_evidence else None
        g_tot_cn: float | None = g_seg.total_cn_continuous if g_seg else chr6p_tot_cn
        g_is_loh: bool | None = bool(g_seg.is_loh) if g_seg else chr6p_loh
        g_tpm = apm_tpm.get(gene)
        g_muts = tuple(somatic_by_gene.get(gene, ()))

        dna_tot = sum(dna_counts.get(a, 0) for a in alleles)
        rna_tot = sum(rna_counts.get(a, 0) for a in alleles)
        is_het = len(set(alleles)) >= 2

        # Calibrate tumor DNA allelic fractions against matched-normal allele balance when
        # all alleles in a heterozygous pair have >=10 normal reads (removes GRCh38 ref bias).
        norm_weights: dict[str, float] = {}
        if is_het and norm_dna_counts and all(norm_dna_counts.get(a, 0) >= 10 for a in alleles):
            mean_norm = sum(norm_dna_counts[a] for a in alleles) / len(alleles)
            if mean_norm > 0:
                for a in alleles:
                    norm_weights[a] = min(4.0, max(0.25, norm_dna_counts[a] / mean_norm))
        adj_dna_tot = sum(dna_counts.get(a, 0) / norm_weights.get(a, 1.0) for a in alleles) if dna_tot > 0 else 0.0

        for a in alleles:
            d_cnt = dna_counts.get(a, 0)
            r_cnt = rna_counts.get(a, 0)
            d_frac = (
                round((d_cnt / norm_weights.get(a, 1.0)) / adj_dna_tot, 4)
                if adj_dna_tot > 0
                else None
            )
            r_frac = round(r_cnt / rna_tot, 4) if rna_tot > 0 else None

            # Estimate per-allele DNA copy number only when allele-specific DNA counts AND CN exist (#137).
            a_cn: float | None = None
            a_lost: bool | None = None
            if d_frac is not None and copy_number is not None and g_tot_cn is not None:
                p = copy_number.purity
                # Expected tumor+normal allele copy sum for this allele:
                # f_obs = ((1-p)*1 + p*c_a) / ((1-p)*2 + p*C_tot)
                c_a = max(0.0, (d_frac * (2.0 * (1.0 - p) + p * g_tot_cn) - (1.0 - p)) / max(p, 1e-4))
                a_cn = round(c_a, 3)
                a_lost = bool(is_het and (c_a < cfg.loh_minor_cn_threshold or (bool(g_is_loh) and d_frac < 0.25)))
            elif not is_het and g_seg is not None and g_tot_cn is not None:
                # Homozygous locus: total CN applies unambiguously to the single allele
                a_cn = round(g_tot_cn, 3)
                a_lost = bool(g_seg.is_homozygous_deletion)

            # Never distribute gene-level TPM equally across heterozygous alleles without RNA ASE counts (#137).
            if g_tpm is not None and r_frac is not None:
                a_tpm: float | None = round(g_tpm * r_frac, 3)
            elif g_tpm is not None and not is_het:
                a_tpm = round(g_tpm, 3)
            else:
                a_tpm = None

            if a_lost is True:
                status = "lost_dna"
                loh_alleles.append(a)
            elif g_muts:
                status = "mutated"
                retained_alleles.append(a)
            elif (r_frac is not None and is_het and r_frac < cfg.hla_low_ase_fraction) or (
                a_tpm is not None and a_tpm < cfg.hla_silenced_tpm_threshold
            ):
                status = "silenced_rna" if (a_tpm is not None and a_tpm < 1.0) else "low_expression"
                retained_alleles.append(a)
            elif d_frac is None and r_frac is None and (is_het or g_seg is None):
                status = "unassessed"
                unassessed_alleles.append(a)
            elif d_frac is None and g_is_loh is True and is_het:
                # chr6p LOH detected at locus level, but without DNA allelic counts we cannot tell which allele was lost
                status = "unassessed"
                unassessed_alleles.append(a)
            else:
                status = "intact"
                retained_alleles.append(a)

            allele_obs.append(
                HlaAlleleObservation(
                    gene=gene,
                    allele=a,
                    dna_read_support=d_cnt,
                    dna_allele_fraction=d_frac,
                    dna_copy_number=a_cn,
                    loh_lost=a_lost,
                    rna_read_support=r_cnt,
                    rna_allele_fraction=r_frac,
                    gene_tpm=g_tpm,
                    allele_estimated_tpm=a_tpm,
                    somatic_mutations=g_muts,
                    status=status,
                )
            )

    wall_s = round(max(time.perf_counter() - t0, 1e-9), 6)
    status_json_path: Path | None = None
    if output_dir is not None:
        out_root = Path(output_dir)
        out_root.mkdir(parents=True, exist_ok=True)
        status_json_path = out_root / f"{patient_id}.mhc_allele_status.json"
        _vaxrank_status_map = {
            "lost_dna": "lost",
            "silenced_rna": "silenced",
            "intact": "retained",
            "low_expression": "retained",
            "mutated": "retained",
            "unassessed": "unknown",
        }
        purity_val = copy_number.purity if copy_number is not None else None
        vaxrank_allele_rows: list[dict[str, Any]] = []
        for obs in allele_obs:
            vx_status = _vaxrank_status_map.get(obs.status, "unknown")
            notes_parts: list[str] = []
            if obs.status != vx_status:
                notes_parts.append(f"magnetar_status={obs.status}")
            if obs.somatic_mutations:
                notes_parts.append(f"somatic_mutations={','.join(obs.somatic_mutations)}")
            vx_row: dict[str, Any] = {
                **obs.to_dict(),
                "magnetar_status": obs.status,
                "status": vx_status,
                "dna_loh": obs.loh_lost,
                "dna_somatic_variants": [{"variant": m, "gene": obs.gene} for m in obs.somatic_mutations],
                "bulk_rna_tpm": obs.allele_estimated_tpm if obs.allele_estimated_tpm is not None else obs.gene_tpm,
                "bulk_rna_allele_ratio": obs.rna_allele_fraction,
                "tumor_purity": purity_val,
                "assay_source": typing_source,
                "notes": "; ".join(notes_parts),
            }
            vaxrank_allele_rows.append(vx_row)
        b2m_somatic = [v for v in somatic_hits if v.gene == "B2M"]
        b2m_status = "unknown"
        if b2m_somatic and b2m_loh:
            b2m_status = "biallelic_loss"
        elif b2m_somatic:
            b2m_status = "mutated"
        elif b2m_loh is True:
            b2m_status = "loh"
        elif has_cn_evidence:
            b2m_status = "intact"
        payload = {
            "schema": "magnetar.mhc_allele_status.v1",
            "patient_id": patient_id,
            "genome_build": genome_build,
            "typing_source": typing_source,
            "cn_evidence_available": has_cn_evidence,
            "typed_alleles": list(typed_alleles),
            "loh_alleles": loh_alleles,
            "retained_alleles": retained_alleles,
            "unassessed_alleles": unassessed_alleles,
            "chr6p_mhc_loh": chr6p_loh,
            "chr6p_mhc_minor_baf": chr6p_baf,
            "b2m_loh": b2m_loh,
            "b2m_minor_baf": b2m_baf,
            "alleles": vaxrank_allele_rows,
            "apm": {
                "b2m_status": b2m_status,
                "notes": f"magnetar tumor_profiler ({typing_source})",
            },
            "somatic_variants": [v.to_dict() for v in somatic_hits],
            "apm_gene_tpm": apm_tpm,
        }
        status_json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    return HlaApmProfile(
        patient_id=patient_id,
        genome_build=genome_build,
        typed_alleles=tuple(typed_alleles),
        typing_source=typing_source,
        allele_statuses=tuple(allele_obs),
        loh_alleles=tuple(loh_alleles),
        retained_alleles=tuple(retained_alleles),
        unassessed_alleles=tuple(unassessed_alleles),
        cn_evidence_available=has_cn_evidence,
        chr6p_mhc_loh=chr6p_loh,
        chr6p_mhc_minor_baf=chr6p_baf,
        chr6p_mhc_total_cn=chr6p_tot_cn,
        chr6p_mhc_minor_cn=chr6p_min_cn,
        b2m_loh=b2m_loh,
        b2m_minor_baf=b2m_baf,
        somatic_variants=somatic_hits,
        apm_gene_tpm=apm_tpm,
        mhc_status_json=status_json_path,
        wall_seconds=wall_s,
    )


# ---------------------------------------------------------------------------
# 3. Direct BAM / VCF / TPM fast extraction + one-shot unified profiler
# ---------------------------------------------------------------------------


def validate_cn_depth_bins(
    bins: Sequence[DepthBin],
    *,
    expected_chroms: Sequence[str] | None = None,
    max_bin_size_bp: int = 2_000_000,
    require_chr6p_mhc: bool = True,
    genome_build: str = "GRCh38",
) -> dict[str, Any]:
    """Validate depth-bin coverage, resolution, and chr6p MHC presence before CN/HLA/clonality (#137)."""
    issues: list[str] = []
    if not bins:
        return {"valid": False, "bin_count": 0, "chroms_present": [], "issues": ["empty_depth_bins"]}

    by_chrom: dict[str, list[DepthBin]] = defaultdict(list)
    max_span = 0
    for b in bins:
        by_chrom[canonical_chrom(b.chrom)].append(b)
        max_span = max(max_span, b.end - b.start)

    if max_span > max_bin_size_bp:
        issues.append(f"coarse_bin_resolution(max_bin_bp={max_span} > {max_bin_size_bp})")

    if expected_chroms:
        exp_norm = {canonical_chrom(c) for c in expected_chroms}
        missing_c = sorted(exp_norm - set(by_chrom))
        if missing_c:
            issues.append(f"missing_chromosomes({','.join(missing_c)})")

    mhc_c, mhc_s, mhc_e = GRCH38_MHC_LOCUS if genome_build == "GRCh38" else GRCH37_MHC_LOCUS
    mhc_bins = [b for b in by_chrom.get(canonical_chrom(mhc_c), ()) if b.end > mhc_s and b.start < mhc_e]
    if require_chr6p_mhc and not mhc_bins:
        issues.append("missing_chr6p_mhc_bins")

    return {
        "valid": len(issues) == 0,
        "bin_count": len(bins),
        "chroms_present": sorted(by_chrom),
        "max_bin_bp": max_span,
        "chr6p_mhc_bins": len(mhc_bins),
        "issues": issues,
    }


def extract_depth_bins_from_idxstats_and_vcf(
    *,
    tumor_bam: str | Path,
    normal_bam: str | Path,
    phased_germline_vcf: str | Path | None = None,
    bin_size_bp: int = 1_000_000,
    genome_build: str = "GRCh38",
    max_het_snps_per_chrom: int = 2000,
    chroms: Sequence[str] | None = None,
    reference_fasta: str | Path | None = None,
    use_native_scanner: bool = True,
    threads: int = 4,
    allow_chromosome_fallback: bool = False,
) -> list[DepthBin]:
    """Build genome-wide depth + minor-BAF bins from BAM or CRAM alignments.

    Prefers the compiled single-pass C99+``htslib`` ``align_profile_scan`` binary
    (handling both BAM and CRAM with zero ``pysam.pileup`` overhead), falling back
    cleanly to ``pysam`` or ``samtools idxstats`` when ``htslib`` is unavailable.
    """
    if use_native_scanner:
        try:
            from .align_scanner import ensure_align_profile_scan, scan_alignments_single_pass

            scanner = ensure_align_profile_scan()
            if scanner is not None:
                scan = scan_alignments_single_pass(
                    tumor_bam,
                    normal_align=normal_bam,
                    reference_fasta=reference_fasta,
                    phased_germline_vcf=phased_germline_vcf,
                    bin_size_bp=bin_size_bp,
                    chroms=chroms,
                    threads=threads,
                    scanner_binary=scanner,
                )
                if scan.bins:
                    return list(scan.bins)
        except (OSError, RuntimeError, ValueError, subprocess.SubprocessError):
            pass

    def _idxstats(bam_p: Path) -> dict[str, tuple[int, int]]:
        raw = subprocess.check_output(["samtools", "idxstats", str(bam_p)], text=True)
        out: dict[str, tuple[int, int]] = {}
        for line in raw.splitlines():
            parts = line.split("\t")
            if len(parts) >= 3 and parts[0] != "*":
                out[parts[0]] = (int(parts[1]), int(parts[2]))
        return out

    tum_p = Path(tumor_bam)
    norm_p = Path(normal_bam)
    t_idx = _idxstats(tum_p)
    n_idx = _idxstats(norm_p)

    has_chr = any(k.startswith("chr") for k in t_idx)
    primary = (
        [*(f"chr{i}" for i in range(1, 23)), "chrX", "chrY"]
        if has_chr
        else [*(str(i) for i in range(1, 23)), "X", "Y"]
    )
    if chroms is not None:
        valid_chroms = [
            c for c in chroms
            if c in t_idx and c in n_idx and t_idx[c][0] > 0
        ]
    else:
        valid_chroms = [
            c for c in primary
            if c in t_idx and c in n_idx and t_idx[c][0] > 0
        ]

    # Collect binned tumor/normal counts and germline het-SNP BAFs via pysam when available.
    try:
        pysam = importlib.import_module("pysam")
    except ImportError:
        pysam = None

    bins: list[DepthBin] = []
    if pysam is not None:
        t_bam = pysam.AlignmentFile(str(tum_p), "rb")
        n_bam = pysam.AlignmentFile(str(norm_p), "rb")
        het_positions: dict[str, list[tuple[int, str, str]]] = {}
        if phased_germline_vcf and Path(phased_germline_vcf).is_file():
            try:
                vf = pysam.VariantFile(str(phased_germline_vcf))
                for chrom in valid_chroms:
                    pts: list[tuple[int, str, str]] = []
                    try:
                        for rec in vf.fetch(chrom):
                            if not rec.ref or len(rec.ref) != 1 or not rec.alts or len(rec.alts[0]) != 1:
                                continue
                            if rec.filter and "PASS" not in rec.filter:
                                continue
                            gt = rec.samples[0].get("GT") if rec.samples else None
                            if gt in ((0, 1), (1, 0)):
                                pts.append((rec.pos - 1, rec.ref.upper(), rec.alts[0].upper()))
                    except ValueError:
                        continue
                    if len(pts) > max_het_snps_per_chrom:
                        step = max(1, len(pts) // max_het_snps_per_chrom)
                        pts = pts[::step]
                    het_positions[chrom] = pts
                vf.close()
            except (OSError, ValueError, RuntimeError):
                het_positions = {}

        try:
            for chrom in valid_chroms:
                clen = t_idx[chrom][0]
                hets = het_positions.get(chrom, [])
                het_by_bin: dict[int, list[tuple[int, str, str]]] = {}
                for pos0, r_b, a_b in hets:
                    het_by_bin.setdefault(pos0 // bin_size_bp, []).append((pos0, r_b, a_b))

                for start in range(0, clen, bin_size_bp):
                    end = min(clen, start + bin_size_bp)
                    t_cnt = float(t_bam.count(chrom, start, end))
                    n_cnt = float(n_bam.count(chrom, start, end))
                    b_idx = start // bin_size_bp
                    sub_hets = het_by_bin.get(b_idx, ())
                    minor_bafs: list[float] = []
                    for pos0, r_b, a_b in sub_hets[:25]:
                        r_n = a_n = 0
                        for col in t_bam.pileup(chrom, pos0, pos0 + 1, truncate=True, stepper="nofilter"):
                            if col.reference_pos != pos0:
                                continue
                            for pr in col.pileups:
                                if pr.is_del or pr.is_refskip or pr.query_position is None:
                                    continue
                                seq = pr.alignment.query_sequence
                                if not seq:
                                    continue
                                base = seq[pr.query_position].upper()
                                if base == r_b:
                                    r_n += 1
                                elif base == a_b:
                                    a_n += 1
                        dp = r_n + a_n
                        if dp >= 10:
                            vaf = a_n / dp
                            minor_bafs.append(min(vaf, 1.0 - vaf))
                    bins.append(
                        DepthBin(
                            chrom=chrom,
                            start=start,
                            end=end,
                            tumor_depth=t_cnt,
                            normal_depth=n_cnt,
                            minor_baf=round(statistics.median(minor_bafs), 4) if minor_bafs else None,
                            n_het_snps=len(minor_bafs),
                        )
                    )
        finally:
            t_bam.close()
            n_bam.close()
        return bins

    # Refuse silent chromosome-resolution fallback in place of binned depth unless explicitly requested (#137).
    if not allow_chromosome_fallback:
        raise RuntimeError(
            "Unable to extract binned CN depth profiles: neither native align_profile_scan nor pysam is available "
            "(pass allow_chromosome_fallback=True to opt into coarse chromosome-level idxstats bins)."
        )
    for chrom in valid_chroms:
        clen, t_reads = t_idx[chrom]
        _, n_reads = n_idx[chrom]
        bins.append(
            DepthBin(
                chrom=chrom,
                start=0,
                end=clen,
                tumor_depth=float(t_reads) / max(1.0, clen / 1e6),
                normal_depth=float(n_reads) / max(1.0, clen / 1e6),
            )
        )
    return bins


def build_clonality_matrix_from_somatic_vcf(
    somatic_vcf: str | Path,
    *,
    patient_id: str,
    sample_id: str,
    copy_number: CopyNumberLohResult,
    genome_build: str = "GRCh38",
    max_snvs: int | None = 5000,
    min_depth: int = 15,
    tumor_sample: str | None = None,
    normal_sample: str | None = None,
) -> PyCloneVIMatrix | None:
    """Build a Parakeet/PyClone-VI matrix directly from a somatic VCF + inferred CN & purity.

    Resolves the tumor FORMAT column by VCF ``#CHROM`` sample identity (#136), accounts for
    multiallelic ALT alleles, scans the entire VCF without early genomic-order truncation, and
    performs deterministic contig-order-invariant genome-wide stratified sampling when
    ``max_snvs`` is exceeded (#138).
    """
    p = Path(somatic_vcf)
    if not p.is_file():
        return None
    opener = gzip.open if p.suffix == ".gz" else open

    header_samples: list[str] = []
    tumor_col_offset: int | None = None
    resolved_sample_name: str = sample_id

    total_union_loci = 0
    exclusion_counts: dict[str, int] = defaultdict(int)
    excluded_loci: list[ExcludedLocus] = []
    eligible_by_chrom: dict[str, list[tuple[str, str, PyCloneVIMatrixRow]]] = defaultdict(list)
    seen: set[str] = set()

    def _record_excl(mid: str, chrom: str, pos: int, ref: str, alt: str, reason: str, detail: str = "") -> None:
        exclusion_counts[reason] += 1
        if len(excluded_loci) < 500:
            excluded_loci.append(
                ExcludedLocus(
                    mutation_id=mid,
                    contig=chrom,
                    pos=pos,
                    ref=ref,
                    alt=alt,
                    reason=reason,
                    detail=detail or reason,
                    sample_id=sample_id,
                    affected_samples=(sample_id,),
                )
            )

    with opener(p, "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if not line:
                continue
            if line.startswith("#CHROM"):
                hdr_cols = line.rstrip("\r\n").split("\t")
                if len(hdr_cols) >= 10:
                    header_samples = hdr_cols[9:]
                    tumor_col_offset, resolved_sample_name = resolve_vcf_tumor_sample_index(
                        header_samples,
                        tumor_sample=tumor_sample,
                        normal_sample=normal_sample,
                        fallback_sample_id=sample_id,
                    )
                continue
            if line.startswith("#"):
                continue
            cols = line.rstrip("\r\n").split("\t")
            if len(cols) < 10:
                continue
            if tumor_col_offset is None:
                if len(cols) == 10:
                    tumor_col_offset = 0
                else:
                    raise ValueError(
                        f"Multi-sample VCF {p} is missing a #CHROM header row; cannot resolve tumor column safely."
                    )
            chrom, pos_s, _, ref, alt_field, _, filt, _, fmt_s = cols[:9]
            pos = int(pos_s)
            fmt = fmt_s.split(":")
            sample_vals = cols[9 + tumor_col_offset].split(":")
            c_norm = canonical_chrom(chrom)
            alts = alt_field.split(",")

            for alt_i, alt_allele in enumerate(alts, start=1):
                total_union_loci += 1
                mid = f"{chrom}:{pos}:{ref}:{alt_allele}"
                if filt not in ("PASS", "."):
                    _record_excl(mid, chrom, pos, ref, alt_allele, "non_pass_filter", f"FILTER={filt}")
                    continue
                if len(ref) != 1 or len(alt_allele) != 1 or ref.upper() == alt_allele.upper():
                    _record_excl(mid, chrom, pos, ref, alt_allele, "non_snv", f"{ref}>{alt_allele}")
                    continue
                if c_norm.removeprefix("chr").upper() not in NUCLEAR_CONTIGS:
                    _record_excl(mid, chrom, pos, ref, alt_allele, "non_nuclear_contig", f"contig={chrom}")
                    continue
                if mid in seen:
                    _record_excl(mid, chrom, pos, ref, alt_allele, "duplicate_locus")
                    continue
                seen.add(mid)

                ref_c, alt_c, _dp, _vaf = extract_sample_allele_counts(fmt, sample_vals, alt_index=alt_i)
                if ref_c is None or alt_c is None:
                    _record_excl(mid, chrom, pos, ref, alt_allele, "missing_coverage_uncalled", "missing AD/VAF")
                    continue
                if ref_c + alt_c < min_depth:
                    _record_excl(mid, chrom, pos, ref, alt_allele, "low_depth", f"depth={ref_c + alt_c} < {min_depth}")
                    continue
                if alt_c < 2:
                    _record_excl(mid, chrom, pos, ref, alt_allele, "low_alt_count", f"alt={alt_c} < 2")
                    continue

                seg = _lookup_segment_at(copy_number.segments, chrom, pos - 1, pos)
                maj_cn = max(1, seg.major_cn) if seg else 1
                min_cn = max(0, seg.minor_cn) if seg else 1
                sex_arg = None if copy_number.inferred_sex == "unknown" else copy_number.inferred_sex
                row = PyCloneVIMatrixRow(
                    mutation_id=mid,
                    sample_id=sample_id,
                    ref_counts=ref_c,
                    alt_counts=alt_c,
                    major_cn=maj_cn,
                    minor_cn=min_cn,
                    normal_cn=normal_cn_for_contig(chrom, sex=sex_arg),
                    tumour_content=copy_number.purity,
                )
                canon_key = f"{c_norm}:{pos}:{ref.upper()}:{alt_allele.upper()}"
                sort_hash = hashlib.sha256(canon_key.encode("utf-8")).hexdigest()
                eligible_by_chrom[c_norm].append((sort_hash, canon_key, row))

    total_eligible = sum(len(v) for v in eligible_by_chrom.values())
    if total_eligible == 0:
        return None

    # Deterministic, contig-order-invariant genome-wide stratified sampling when > max_snvs (#138).
    selected_items: list[tuple[str, PyCloneVIMatrixRow]] = []
    retention_by_chrom: dict[str, dict[str, int]] = {}
    if max_snvs is not None and total_eligible > max_snvs:
        sampling_policy = f"stratified_hash_genome_wide(max_snvs={max_snvs})"
        chroms_sorted = sorted(eligible_by_chrom)
        n_chroms = len(chroms_sorted)
        # Allocate proportionally across chromosomes with floor >= 1 when budget permits
        quotas: dict[str, int] = {}
        remainders: list[tuple[float, str]] = []
        for c in chroms_sorted:
            exact = (len(eligible_by_chrom[c]) / total_eligible) * max_snvs
            base = math.floor(exact)
            if base == 0 and max_snvs >= n_chroms:
                base = 1
            quotas[c] = min(base, len(eligible_by_chrom[c]))
            remainders.append((exact - base, c))
        # Adjust sum of quotas to match max_snvs deterministically
        assigned = sum(quotas.values())
        if assigned < max_snvs:
            for _rem, c in sorted(remainders, key=lambda x: (-x[0], x[1])):
                if assigned >= max_snvs:
                    break
                if quotas[c] < len(eligible_by_chrom[c]):
                    quotas[c] += 1
                    assigned += 1
        elif assigned > max_snvs:
            for _rem, c in sorted(remainders, key=lambda x: (x[0], x[1])):
                if assigned <= max_snvs:
                    break
                if quotas[c] > 1:
                    quotas[c] -= 1
                    assigned -= 1

        for c in chroms_sorted:
            bucket = sorted(eligible_by_chrom[c], key=lambda item: (item[0], item[1]))
            k = quotas[c]
            for _h, ck, r in bucket[:k]:
                selected_items.append((ck, r))
            dropped_k = len(bucket) - k
            if dropped_k > 0:
                exclusion_counts["subsampled_genome_wide"] += dropped_k
            retention_by_chrom[c] = {"eligible": len(bucket), "retained": k}
    else:
        sampling_policy = "all_eligible"
        for c in sorted(eligible_by_chrom):
            bucket = sorted(eligible_by_chrom[c], key=lambda item: (item[1], item[0]))
            for _h, ck, r in bucket:
                selected_items.append((ck, r))
            retention_by_chrom[c] = {"eligible": len(bucket), "retained": len(bucket)}

    # Canonical deterministic row ordering independent of input VCF contig order (#138)
    selected_items.sort(key=lambda item: item[0])
    rows = [r for _ck, r in selected_items]
    retained = [r.mutation_id for r in rows]
    total_excluded = total_union_loci - len(rows)

    return PyCloneVIMatrix(
        patient_id=patient_id,
        genome_build=genome_build,
        sample_ids=(sample_id,),
        retained_mutation_ids=tuple(sorted(retained)),
        rows=tuple(rows),
        excluded_loci=tuple(excluded_loci),
        exclusion_counts_by_reason=dict(sorted(exclusion_counts.items())),
        callable_site_summary={
            "total_union_loci": total_union_loci,
            "eligible_loci": total_eligible,
            "callable_loci": len(rows),
            "excluded_loci": total_excluded,
            "sampling_policy": sampling_policy,
            "retention_by_chrom": retention_by_chrom,
        },
        sensitivity=compute_matrix_sensitivity(rows),
        validation_errors=(),
        input_provenance={
            "source_vcf": str(p),
            "purity": copy_number.purity,
            "ploidy": copy_number.ploidy,
            "vcf_samples": header_samples,
            "resolved_tumor_sample": resolved_sample_name,
            "sampling_policy": sampling_policy,
        },
    )


def run_unified_tumor_profile(
    bins: Sequence[DepthBin],
    *,
    patient_id: str,
    specimen_id: str | None = None,
    genome_build: str = "GRCh38",
    typed_alleles: Sequence[str] = (),
    typing_source: str = "supplied",
    hla_dna_allele_counts: Mapping[str, int] | None = None,
    normal_dna_allele_counts: Mapping[str, int] | None = None,
    hla_rna_allele_counts: Mapping[str, int] | None = None,
    tumor_dna_bam: str | Path | None = None,
    normal_dna_bam: str | Path | None = None,
    rna_bam: str | Path | None = None,
    reference_fasta: str | Path | None = None,
    hla_allele_fasta: str | Path | None = None,
    somatic_vcf: str | Path | None = None,
    gene_expression_tsv: str | Path | None = None,
    clonality_matrix: PyCloneVIMatrix | None = None,
    config: TumorProfilerConfig | None = None,
    output_dir: str | Path | None = None,
) -> UnifiedTumorProfile:
    """Run CN/purity/ploidy/LOH + HLA/APM + Parakeet clonality in one unified fast pass."""
    t0 = time.perf_counter()
    cfg = config or TumorProfilerConfig()
    spec_id = specimen_id or patient_id
    backend_used = resolve_parakeet_clonality_backend(cfg.backend)

    eff_dna_counts = dict(hla_dna_allele_counts) if hla_dna_allele_counts is not None else None
    eff_norm_counts = dict(normal_dna_allele_counts) if normal_dna_allele_counts is not None else None
    eff_rna_counts = dict(hla_rna_allele_counts) if hla_rna_allele_counts is not None else None
    if typed_alleles and (eff_dna_counts is None or eff_rna_counts is None):
        resolved_hla_fa = discover_imgt_hla_fasta(hla_allele_fasta)
        if resolved_hla_fa is not None:
            if eff_dna_counts is None and tumor_dna_bam is not None:
                measured = count_hla_allele_reads_from_bam(
                    tumor_dna_bam,
                    typed_alleles,
                    resolved_hla_fa,
                    genome_build=genome_build,
                    reference_fasta=reference_fasta,
                )
                if measured:
                    eff_dna_counts = measured
            if eff_norm_counts is None and normal_dna_bam is not None:
                measured_n = count_hla_allele_reads_from_bam(
                    normal_dna_bam,
                    typed_alleles,
                    resolved_hla_fa,
                    genome_build=genome_build,
                    reference_fasta=reference_fasta,
                )
                if measured_n:
                    eff_norm_counts = measured_n
            if eff_rna_counts is None and rna_bam is not None:
                measured_r = count_hla_allele_reads_from_bam(
                    rna_bam,
                    typed_alleles,
                    resolved_hla_fa,
                    genome_build=genome_build,
                    reference_fasta=reference_fasta,
                )
                if measured_r:
                    eff_rna_counts = measured_r

    cn_res = profile_copy_number_and_loh(
        bins,
        patient_id=patient_id,
        specimen_id=spec_id,
        genome_build=genome_build,
        config=cfg,
        output_dir=output_dir,
    )
    hla_res = profile_hla_and_apm(
        patient_id=patient_id,
        copy_number=cn_res,
        genome_build=genome_build,
        typed_alleles=typed_alleles,
        typing_source=typing_source,
        hla_dna_allele_counts=eff_dna_counts,
        normal_dna_allele_counts=eff_norm_counts,
        hla_rna_allele_counts=eff_rna_counts,
        somatic_vcf=somatic_vcf,
        gene_expression_tsv=gene_expression_tsv,
        config=cfg,
        output_dir=output_dir,
    )

    clonality_res: ParakeetClonalityRunResult | None = None
    if cfg.run_clonality:
        matrix = clonality_matrix
        if matrix is None and somatic_vcf is not None:
            matrix = build_clonality_matrix_from_somatic_vcf(
                somatic_vcf,
                patient_id=patient_id,
                sample_id=spec_id,
                copy_number=cn_res,
                genome_build=genome_build,
            )
        if matrix is not None:
            clone_cfg = ParakeetClonalityConfig(
                num_clusters=cfg.clonality_config.num_clusters,
                num_restarts=cfg.clonality_config.num_restarts,
                num_grid_points=cfg.clonality_config.num_grid_points,
                max_iters=cfg.clonality_config.max_iters,
                convergence_tol=cfg.clonality_config.convergence_tol,
                density=cfg.clonality_config.density,
                beta_binomial_precision=cfg.clonality_config.beta_binomial_precision,
                dirichlet_alpha=cfg.clonality_config.dirichlet_alpha,
                error_rate=cfg.clonality_config.error_rate,
                seed=cfg.clonality_config.seed,
                backend=cfg.backend,
            )
            clonality_res = run_parakeet_clonality_fit(
                matrix,
                config=clone_cfg,
                output_dir=output_dir,
                export_vaxrank=True,
            )

    total_wall = round(max(time.perf_counter() - t0, 1e-9), 6)
    summary_path: Path | None = None
    profile = UnifiedTumorProfile(
        patient_id=patient_id,
        specimen_id=spec_id,
        genome_build=genome_build,
        backend_used=backend_used,
        copy_number=cn_res,
        hla_apm=hla_res,
        clonality=clonality_res,
        total_wall_seconds=total_wall,
        summary_json=None,
    )
    if output_dir is not None:
        out_root = Path(output_dir)
        out_root.mkdir(parents=True, exist_ok=True)
        summary_path = out_root / f"{patient_id}.tumor_profile.json"
        profile = UnifiedTumorProfile(
            patient_id=profile.patient_id,
            specimen_id=profile.specimen_id,
            genome_build=profile.genome_build,
            backend_used=profile.backend_used,
            copy_number=profile.copy_number,
            hla_apm=profile.hla_apm,
            clonality=profile.clonality,
            total_wall_seconds=profile.total_wall_seconds,
            summary_json=summary_path,
        )
        summary_path.write_text(json.dumps(profile.to_dict(), indent=2) + "\n", encoding="utf-8")
    return profile
