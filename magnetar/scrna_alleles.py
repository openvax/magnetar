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

"""Per-malignant-cell and per-molecule allele counting for barcoded long-read scRNA (#39).

Counts DNA-confirmed somatic SNVs in corrected, aligned, barcoded PacBio Kinnex
and ONT single-cell RNA BAM/SAM libraries while preserving strict scientific and
statistical boundaries:

1. **Assay & cell-assignment contract**: requires explicit barcode and molecule
   (UMI) SAM tags, non-empty sample/library IDs, barcode-corrected single-cell
   input, per-cell QC status, and a validated malignant-cell assignment.
   Indeterminate cells and doublets are preserved in dedicated buckets; bulk
   inputs (such as COLO829 bulk FLNC) are rejected for cell-fraction estimation.
   All cell and molecule keys are strictly scoped by ``(library_id, cell_barcode)``
   so bare barcodes are never merged across libraries.
2. **Single-pass CIGAR-aware alignment walker**: inspects each alignment once
   against normalized SNV loci, rejecting unmapped, secondary, supplementary,
   QC-fail, duplicate, low-MAPQ, and ambiguous multi-mapping records, checking
   base quality, orientation/strand, insertions, deletions, and spliced
   reference skips (``N``), and collapsing duplicate reads sharing
   ``(library_id, cell_barcode, umi)`` into molecules while preserving
   conflicting UMIs explicitly as ``ambiguous``.
3. **Sparse cell-level counts, power/uncertainty, and Vaxrank compatibility**:
   emits sparse ``ref``/``alt``/``other``/``ambiguous`` molecule counts with
   read-established isoform and phased-haplotype support, reports all malignant
   cells, callable malignant cells, alt-positive cells, detection power,
   Wilson/dropout uncertainty, allele-specific expression (ASE) imbalance, and
   malignant-subcluster pseudobulk fallback. Missing coverage is reported as
   ``unassessed`` (never zero-alt-as-absent).
4. **Bounded per-contig batches, parallel local reduction, and spillable sorted
   merge**: supports both a sequential streaming path and bounded parallel
   execution with external k-way sorted merge, guaranteeing identical counts
   across worker counts, shard boundaries, and spill thresholds, and failing
   loudly on truncated SAM/BAM streams.
5. **Descriptive separation from DNA CCF**: all outputs are explicitly tagged as
   descriptive RNA expressed-allele evidence (``used_in_ranking=False``) and
   never substituted for DNA cancer-cell fraction (CCF).
"""

from __future__ import annotations

import bisect
import contextlib
import csv
import gzip
import hashlib
import heapq
import importlib
import io
import json
import math
import re
import struct
import tempfile
import zlib
from collections.abc import Generator, Iterable, Iterator, Mapping, Sequence
from concurrent.futures import Future, ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal, TextIO

from .consensus import normalize_allele

SCRNA_ALLELE_COUNTS_SCHEMA = "magnetar.scrna_allele_counts.v1"
SCRNA_ALLELE_COUNTS_SCHEMA_VERSION = 1
VAXRANK_TUMOR_SINGLE_CELL_SCHEMA = "vaxrank.tumor_single_cell_report.v1"

VALID_CELL_STATUSES: tuple[str, ...] = (
    "malignant",
    "non_malignant",
    "indeterminate",
    "doublet",
)
VALID_SINGLE_CELL_PLATFORMS: tuple[str, ...] = (
    "long_read_pacbio",
    "long_read_ont",
    "short_read_5prime",
    "short_read_3prime",
    "scrna_generic",
)
BULK_PLATFORMS: tuple[str, ...] = (
    "bulk_long_read",
    "bulk_short_read",
    "bulk_flnc",
)
_PLATFORM_ALIASES: dict[str, str] = {
    "kinnex": "long_read_pacbio",
    "pacbio_kinnex": "long_read_pacbio",
    "pacbio_isoseq": "long_read_pacbio",
    "pacbio_hifi": "long_read_pacbio",
    "mas_seq": "long_read_pacbio",
    "long_read_pacbio": "long_read_pacbio",
    "ont": "long_read_ont",
    "ont_scrna": "long_read_ont",
    "nanopore": "long_read_ont",
    "long_read_ont": "long_read_ont",
    "10x_5prime": "short_read_5prime",
    "short_read_5prime": "short_read_5prime",
    "10x_3prime": "short_read_3prime",
    "short_read_3prime": "short_read_3prime",
    "scrna_generic": "scrna_generic",
    "bulk_long_read": "bulk_long_read",
    "bulk_short_read": "bulk_short_read",
    "bulk_flnc": "bulk_flnc",
    "bulk": "bulk_long_read",
}
CD45_SORT_ONLY_METHODS: frozenset[str] = frozenset({
    "cd45_negative_sort",
    "cd45_sort_only",
    "sort_only",
    "facs_only",
})
DNA_CCF_SEPARATION_NOTE = (
    "Descriptive single-cell RNA expressed-allele summary only; distinct from DNA "
    "cancer-cell fraction (CCF) and subject to allele-specific expression (ASE), "
    "transcriptional silencing/NMD, and molecular capture dropout. Validate against "
    "a public matched dataset before any ranking change."
)

_BGZF_EOF_BLOCK = bytes.fromhex(
    "1f8b08040000000000ff0600424302001b0003000000000000000000"
)
_SAM_TAG_RE = re.compile(r"^[A-Za-z][A-Za-z0-9]$")
_CIGAR_TOKEN_RE = re.compile(r"(\d+)([MIDNSHP=X])")
_DNA_BASES = frozenset({"A", "C", "G", "T"})
_BAM_CIGAR_OPS = "MIDNSHP=X"
_BAM_SEQ_BASES = "=ACMGRSVTWYHKDBN"
_BAM_ARRAY_STRUCT: dict[str, tuple[str, int]] = {
    "c": ("b", 1),
    "C": ("B", 1),
    "s": ("h", 2),
    "S": ("H", 2),
    "i": ("i", 4),
    "I": ("I", 4),
    "f": ("f", 4),
}
_AMBIGUOUS_ISOFORM_VALUES = frozenset({
    "",
    ".",
    "-",
    "na",
    "none",
    "null",
    "ambiguous",
    "unassigned",
    "unknown",
    "noninformative",
    "intergenic",
})

# SAM bitflags
_FLAG_UNMAPPED = 0x4
_FLAG_REVERSE = 0x10
_FLAG_SECONDARY = 0x100
_FLAG_QC_FAIL = 0x200
_FLAG_DUPLICATE = 0x400
_FLAG_SUPPLEMENTARY = 0x800


class BulkInputRejectedError(ValueError):
    """Raised when bulk RNA input is supplied for single-cell fraction estimation."""


class TruncatedStreamError(ValueError):
    """Raised when a SAM or BAM input stream is truncated or structurally malformed."""


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _clean_str(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()


def canonical_contig_name(contig: str) -> str:
    """Normalize chromosome/contig name for matching (e.g. ``chr7`` -> ``7``, ``chrM`` -> ``MT``)."""
    text = _clean_str(contig)
    if not text:
        return ""
    stripped = text[3:] if text.lower().startswith("chr") else text
    upper = stripped.upper()
    if upper in ("M", "MT", "MITO"):
        return "MT"
    return upper


def normalize_snv_locus(contig: str, pos: int, ref: str, alt: str) -> tuple[str, int, str, str]:
    """Normalize a DNA-confirmed SNV locus to minimal representation and validate SNV alleles."""
    contig_clean = _clean_str(contig)
    if not contig_clean:
        raise ValueError("SNV contig must be non-empty.")
    if isinstance(pos, bool) or not isinstance(pos, int) or pos <= 0:
        raise ValueError(f"SNV position must be a 1-based positive integer, got {pos!r}.")
    c_out, p_out, r_out, a_out = normalize_allele(contig_clean, pos, _clean_str(ref), _clean_str(alt))
    if len(r_out) != 1 or len(a_out) != 1 or r_out not in _DNA_BASES or a_out not in _DNA_BASES or r_out == a_out:
        raise ValueError(
            f"DnaConfirmedSnv requires a normalized single-nucleotide substitution (A/C/G/T); "
            f"got {contig_clean}:{pos}:{ref}>{alt} (normalized to {c_out}:{p_out}:{r_out}>{a_out})."
        )
    return c_out, p_out, r_out, a_out


def wilson_score_interval(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """95% Wilson score confidence interval for binomial proportion ``k / n``."""
    if n <= 0:
        return (0.0, 1.0)
    k_clamped = max(0, min(int(k), int(n)))
    p = k_clamped / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)) / denom
    return (_clamp01(center - half), _clamp01(center + half))


def exact_binomial_two_sided_pvalue(k: int, n: int, p: float = 0.5) -> float:
    """Exact two-sided binomial p-value computed stably in log-space (stdlib-only)."""
    if n <= 0:
        return 1.0
    if not (0.0 < p < 1.0):
        raise ValueError(f"p must be in (0, 1), got {p!r}")
    k_clamped = max(0, min(int(k), int(n)))
    log_p = math.log(p)
    log_q = math.log(1.0 - p)
    log_n_fact = math.lgamma(n + 1)

    def _pmf(i: int) -> float:
        log_prob = log_n_fact - math.lgamma(i + 1) - math.lgamma(n - i + 1) + i * log_p + (n - i) * log_q
        return math.exp(log_prob)

    if abs(p - 0.5) < 1e-12:
        tail = min(k_clamped, n - k_clamped)
        if 2 * tail == n:
            return 1.0
        half_p = sum(_pmf(i) for i in range(tail + 1))
        return min(1.0, 2.0 * half_p)

    obs = _pmf(k_clamped)
    tol = obs * (1.0 + 1e-12)
    total = sum(_pmf(i) for i in range(n + 1) if _pmf(i) <= tol)
    return min(1.0, total)


def _validate_sam_tag_name(tag: str, field_name: str) -> str:
    clean = _clean_str(tag)
    if not _SAM_TAG_RE.match(clean):
        raise ValueError(
            f"{field_name} must be a valid 2-character SAM tag (e.g. 'CB', 'XM', 'UB'), got {tag!r}."
        )
    return clean


# ---------------------------------------------------------------------------
# Contracts & Input Data Models
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SingleCellAssayContract:
    """Explicit assay-specific barcode/molecule contract for a single-cell RNA library.

    Rejects bulk inputs (``is_single_cell=False`` or bulk platforms) and
    uncorrected libraries when validated for single-cell fraction estimation.
    """

    sample_id: str
    library_id: str
    assay_platform: str = "long_read_pacbio"
    barcode_tag: str = ""
    umi_tag: str = ""
    is_single_cell: bool = True
    is_barcode_corrected: bool = True
    specimen_id: str = ""
    timepoint: str = "T0"
    timepoint_order: int | None = None
    region_id: str = ""
    sorted_fraction: str = "unsorted"
    library_strandedness: str = "unstranded"  # unstranded | forward | reverse
    fallback_barcode_tags: tuple[str, ...] = ()
    fallback_umi_tags: tuple[str, ...] = ()
    haplotype_tag: str = "HP"
    phase_set_tag: str = "PS"
    isoform_tags: tuple[str, ...] = ("XT", "TX", "TR", "IS")
    source_receipt: str = ""

    def __post_init__(self) -> None:
        sample = _clean_str(self.sample_id)
        if not sample:
            raise ValueError("SingleCellAssayContract requires a non-empty sample_id.")
        library = _clean_str(self.library_id)
        if not library:
            raise ValueError("SingleCellAssayContract requires a non-empty library_id.")
        raw_plat = _clean_str(self.assay_platform).lower()
        plat = _PLATFORM_ALIASES.get(raw_plat, raw_plat)
        if plat not in VALID_SINGLE_CELL_PLATFORMS and plat not in BULK_PLATFORMS:
            raise ValueError(
                f"Unsupported assay_platform {self.assay_platform!r}; expected one of "
                f"{VALID_SINGLE_CELL_PLATFORMS} (or bulk platform {BULK_PLATFORMS} for explicit rejection)."
            )
        strand_mode = _clean_str(self.library_strandedness).lower() or "unstranded"
        if strand_mode not in ("unstranded", "forward", "reverse"):
            raise ValueError(
                f"library_strandedness must be 'unstranded', 'forward', or 'reverse'; got {self.library_strandedness!r}."
            )
        object.__setattr__(self, "sample_id", sample)
        object.__setattr__(self, "library_id", library)
        object.__setattr__(self, "assay_platform", plat)
        object.__setattr__(self, "specimen_id", _clean_str(self.specimen_id) or sample)
        object.__setattr__(self, "timepoint", _clean_str(self.timepoint) or "T0")
        object.__setattr__(self, "region_id", _clean_str(self.region_id))
        object.__setattr__(self, "sorted_fraction", _clean_str(self.sorted_fraction) or "unsorted")
        object.__setattr__(self, "library_strandedness", strand_mode)
        object.__setattr__(self, "source_receipt", _clean_str(self.source_receipt))

        if plat in BULK_PLATFORMS:
            object.__setattr__(self, "is_single_cell", False)

        if self.is_single_cell:
            bc_tag = _validate_sam_tag_name(self.barcode_tag, "barcode_tag")
            umi_tag = _validate_sam_tag_name(self.umi_tag, "umi_tag")
            if bc_tag == umi_tag:
                raise ValueError(f"barcode_tag and umi_tag must be distinct SAM tags; both are {bc_tag!r}.")
            fb_bc = tuple(_validate_sam_tag_name(t, "fallback_barcode_tags") for t in self.fallback_barcode_tags)
            fb_umi = tuple(_validate_sam_tag_name(t, "fallback_umi_tags") for t in self.fallback_umi_tags)
            hp_tag = _validate_sam_tag_name(self.haplotype_tag, "haplotype_tag") if _clean_str(self.haplotype_tag) else ""
            ps_tag = _validate_sam_tag_name(self.phase_set_tag, "phase_set_tag") if _clean_str(self.phase_set_tag) else ""
            iso_tags = tuple(_validate_sam_tag_name(t, "isoform_tags") for t in self.isoform_tags)
            object.__setattr__(self, "barcode_tag", bc_tag)
            object.__setattr__(self, "umi_tag", umi_tag)
            object.__setattr__(self, "fallback_barcode_tags", fb_bc)
            object.__setattr__(self, "fallback_umi_tags", fb_umi)
            object.__setattr__(self, "haplotype_tag", hp_tag)
            object.__setattr__(self, "phase_set_tag", ps_tag)
            object.__setattr__(self, "isoform_tags", iso_tags)
        else:
            object.__setattr__(self, "barcode_tag", _clean_str(self.barcode_tag))
            object.__setattr__(self, "umi_tag", _clean_str(self.umi_tag))
            object.__setattr__(self, "fallback_barcode_tags", tuple(_clean_str(t) for t in self.fallback_barcode_tags if _clean_str(t)))
            object.__setattr__(self, "fallback_umi_tags", tuple(_clean_str(t) for t in self.fallback_umi_tags if _clean_str(t)))
            object.__setattr__(self, "isoform_tags", tuple(_clean_str(t) for t in self.isoform_tags if _clean_str(t)))

    @classmethod
    def kinnex(
        cls,
        *,
        sample_id: str,
        library_id: str,
        barcode_tag: str = "CB",
        umi_tag: str = "XM",
        is_barcode_corrected: bool = True,
        **kwargs: Any,
    ) -> SingleCellAssayContract:
        """Construct a PacBio Kinnex / Iso-Seq barcoded single-cell RNA contract."""
        return cls(
            sample_id=sample_id,
            library_id=library_id,
            assay_platform="long_read_pacbio",
            barcode_tag=barcode_tag,
            umi_tag=umi_tag,
            is_single_cell=True,
            is_barcode_corrected=is_barcode_corrected,
            **kwargs,
        )

    @classmethod
    def ont(
        cls,
        *,
        sample_id: str,
        library_id: str,
        barcode_tag: str = "CB",
        umi_tag: str = "UB",
        is_barcode_corrected: bool = True,
        **kwargs: Any,
    ) -> SingleCellAssayContract:
        """Construct an ONT barcoded single-cell long-read RNA contract."""
        return cls(
            sample_id=sample_id,
            library_id=library_id,
            assay_platform="long_read_ont",
            barcode_tag=barcode_tag,
            umi_tag=umi_tag,
            is_single_cell=True,
            is_barcode_corrected=is_barcode_corrected,
            **kwargs,
        )

    @property
    def is_bulk(self) -> bool:
        return (not self.is_single_cell) or (self.assay_platform in BULK_PLATFORMS)

    @property
    def vaxrank_assay_label(self) -> str:
        mapping = {
            "long_read_pacbio": "scrna_long_read_pacbio",
            "long_read_ont": "scrna_long_read_ont",
            "short_read_5prime": "scrna_short_read",
            "short_read_3prime": "scrna_short_read",
            "scrna_generic": "scrna_generic",
        }
        return mapping.get(self.assay_platform, self.assay_platform)

    def validate_for_cell_fraction(self) -> None:
        """Strictly reject bulk or uncorrected libraries for cell-fraction estimation."""
        if self.is_bulk:
            raise BulkInputRejectedError(
                f"Library {self.library_id!r} (sample={self.sample_id!r}, platform={self.assay_platform!r}) "
                f"is bulk RNA (is_single_cell={self.is_single_cell}); bulk libraries have no single-cell "
                f"denominator and cannot be used for malignant cell-fraction estimation."
            )
        if not self.is_barcode_corrected:
            raise ValueError(
                f"Library {self.library_id!r} has is_barcode_corrected=False; single-cell allele "
                f"counting requires barcode-corrected alignments."
            )
        if not self.barcode_tag or not self.umi_tag:
            raise ValueError(
                f"Library {self.library_id!r} must declare explicit barcode_tag and umi_tag."
            )

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["fallback_barcode_tags"] = list(self.fallback_barcode_tags)
        d["fallback_umi_tags"] = list(self.fallback_umi_tags)
        d["isoform_tags"] = list(self.isoform_tags)
        return d

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SingleCellAssayContract:
        return cls(
            sample_id=str(data.get("sample_id") or ""),
            library_id=str(data.get("library_id") or ""),
            assay_platform=str(data.get("assay_platform") or "long_read_pacbio"),
            barcode_tag=str(data.get("barcode_tag") or ""),
            umi_tag=str(data.get("umi_tag") or ""),
            is_single_cell=bool(data.get("is_single_cell", True)),
            is_barcode_corrected=bool(data.get("is_barcode_corrected", True)),
            specimen_id=str(data.get("specimen_id") or ""),
            timepoint=str(data.get("timepoint") or "T0"),
            timepoint_order=data.get("timepoint_order"),
            region_id=str(data.get("region_id") or ""),
            sorted_fraction=str(data.get("sorted_fraction") or "unsorted"),
            library_strandedness=str(data.get("library_strandedness") or "unstranded"),
            fallback_barcode_tags=tuple(data.get("fallback_barcode_tags") or ()),
            fallback_umi_tags=tuple(data.get("fallback_umi_tags") or ()),
            haplotype_tag=str(data.get("haplotype_tag") or "HP"),
            phase_set_tag=str(data.get("phase_set_tag") or "PS"),
            isoform_tags=tuple(data.get("isoform_tags") or ("XT", "TX", "TR", "IS")),
            source_receipt=str(data.get("source_receipt") or ""),
        )


@dataclass(frozen=True)
class CellAnnotation:
    """Validated per-cell QC and malignant status scoped strictly to one library."""

    cell_barcode: str
    library_id: str
    status: str
    passed_qc: bool
    subcluster: str | None = None
    sample_id: str | None = None
    qc_failure_reasons: tuple[str, ...] = ()
    assignment_confidence: float | None = None

    def __post_init__(self) -> None:
        bc = _clean_str(self.cell_barcode)
        if not bc:
            raise ValueError("CellAnnotation requires a non-empty cell_barcode.")
        lib = _clean_str(self.library_id)
        if not lib:
            raise ValueError(
                f"CellAnnotation for barcode {bc!r} requires a non-empty library_id "
                "(bare barcodes must never be joined across libraries)."
            )
        st = _clean_str(self.status).lower()
        if st not in VALID_CELL_STATUSES:
            raise ValueError(
                f"Invalid cell status {self.status!r}; expected one of {VALID_CELL_STATUSES}."
            )
        if not isinstance(self.passed_qc, bool):
            raise TypeError(f"passed_qc must be a bool, got {type(self.passed_qc).__name__}.")
        if self.assignment_confidence is not None:
            conf = float(self.assignment_confidence)
            if not math.isfinite(conf) or not (0.0 <= conf <= 1.0):
                raise ValueError(f"assignment_confidence must be in [0.0, 1.0], got {self.assignment_confidence!r}.")
            object.__setattr__(self, "assignment_confidence", conf)
        sub = _clean_str(self.subcluster) or None
        samp = _clean_str(self.sample_id) or None
        reasons = tuple(_clean_str(r) for r in self.qc_failure_reasons if _clean_str(r))
        object.__setattr__(self, "cell_barcode", bc)
        object.__setattr__(self, "library_id", lib)
        object.__setattr__(self, "status", st)
        object.__setattr__(self, "subcluster", sub)
        object.__setattr__(self, "sample_id", samp)
        object.__setattr__(self, "qc_failure_reasons", reasons)

    @property
    def cell_key(self) -> tuple[str, str]:
        """Library-scoped cell identifier ``(library_id, cell_barcode)``."""
        return (self.library_id, self.cell_barcode)

    @property
    def qualified_cell_id(self) -> str:
        """Collision-proof string cell ID ``'{library_id}::{cell_barcode}'``."""
        return f"{self.library_id}::{self.cell_barcode}"

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["qc_failure_reasons"] = list(self.qc_failure_reasons)
        return d


@dataclass(frozen=True)
class CellAnnotationTable:
    """Validated cell QC and malignant-cell assignment table across one or more libraries."""

    annotations: tuple[CellAnnotation, ...]
    assignment_method: str
    validated: bool = True
    qc_summary: str = ""
    source_receipt: str = ""
    _by_key: dict[tuple[str, str], CellAnnotation] = field(init=False, repr=False, compare=False)
    _by_library: dict[str, tuple[CellAnnotation, ...]] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        method = _clean_str(self.assignment_method)
        if not method:
            raise ValueError("CellAnnotationTable requires a non-empty assignment_method.")
        if method.lower() in CD45_SORT_ONLY_METHODS:
            raise ValueError(
                f"assignment_method={method!r} is a CD45-negative sort alone and does NOT "
                "constitute a validated malignant-cell assignment (stromal, endothelial, and "
                "normal parenchymal cells remain)."
            )
        if not isinstance(self.validated, bool):
            raise TypeError(f"validated must be a bool, got {type(self.validated).__name__}.")
        ann_tuple = tuple(self.annotations)
        by_key: dict[tuple[str, str], CellAnnotation] = {}
        by_lib_lists: dict[str, list[CellAnnotation]] = {}
        for ann in ann_tuple:
            key = ann.cell_key
            if key in by_key:
                raise ValueError(
                    f"Duplicate cell annotation for library_id={ann.library_id!r}, "
                    f"cell_barcode={ann.cell_barcode!r}."
                )
            by_key[key] = ann
            by_lib_lists.setdefault(ann.library_id, []).append(ann)

        object.__setattr__(self, "annotations", ann_tuple)
        object.__setattr__(self, "assignment_method", method)
        object.__setattr__(self, "qc_summary", _clean_str(self.qc_summary))
        object.__setattr__(self, "source_receipt", _clean_str(self.source_receipt))
        object.__setattr__(self, "_by_key", by_key)
        object.__setattr__(self, "_by_library", {k: tuple(v) for k, v in by_lib_lists.items()})

    def validate_for_libraries(self, library_ids: Sequence[str]) -> None:
        """Require validated malignant-cell annotations covering every requested library."""
        if not self.validated:
            raise ValueError(
                f"CellAnnotationTable (method={self.assignment_method!r}) is marked validated=False; "
                "malignant cell-fraction estimation requires a validated malignant-cell assignment."
            )
        for lib_id in library_ids:
            if lib_id not in self._by_library or not self._by_library[lib_id]:
                raise ValueError(
                    f"No cell annotations found for library_id={lib_id!r}; bare barcodes from "
                    "other libraries are never reused."
                )

    def lookup(self, library_id: str, cell_barcode: str) -> CellAnnotation | None:
        return self._by_key.get((library_id, cell_barcode))

    def annotations_for_library(self, library_id: str) -> tuple[CellAnnotation, ...]:
        return self._by_library.get(library_id, ())

    def status_totals(self, library_ids: Sequence[str] | None = None) -> dict[str, int]:
        """Count QC-passing cells by status plus QC-failed cells over selected libraries."""
        libs = tuple(library_ids) if library_ids is not None else tuple(self._by_library.keys())
        totals = {
            "total_annotated_barcodes": 0,
            "qc_failed": 0,
            "malignant": 0,
            "non_malignant": 0,
            "indeterminate": 0,
            "doublet": 0,
        }
        for lib_id in libs:
            for ann in self._by_library.get(lib_id, ()):
                totals["total_annotated_barcodes"] += 1
                if not ann.passed_qc:
                    totals["qc_failed"] += 1
                else:
                    totals[ann.status] += 1
        return totals

    def malignant_subclusters(self, library_ids: Sequence[str] | None = None) -> tuple[str, ...]:
        libs = tuple(library_ids) if library_ids is not None else tuple(self._by_library.keys())
        subs: set[str] = set()
        for lib_id in libs:
            for ann in self._by_library.get(lib_id, ()):
                if ann.passed_qc and ann.status == "malignant" and ann.subcluster:
                    subs.add(ann.subcluster)
        return tuple(sorted(subs))

    def sha256(self, library_ids: Sequence[str] | None = None) -> str:
        """Deterministic SHA-256 provenance digest of cell assignments."""
        libs = sorted(library_ids) if library_ids is not None else sorted(self._by_library.keys())
        h = hashlib.sha256()
        for lib_id in libs:
            for ann in sorted(self._by_library.get(lib_id, ()), key=lambda a: a.cell_barcode):
                line = f"{ann.library_id}\t{ann.cell_barcode}\t{ann.status}\t{int(ann.passed_qc)}\t{ann.subcluster or ''}\n"
                h.update(line.encode("utf-8"))
        return h.hexdigest()


@dataclass(frozen=True)
class DnaConfirmedSnv:
    """Normalized DNA-confirmed somatic SNV target locus."""

    contig: str
    pos: int
    ref: str
    alt: str
    target_id: str = ""
    gene_name: str = ""
    dna_confirmed: bool = True
    expected_transcript_strand: str | None = None  # '+' | '-' | None
    reference_dna_ccf: float | None = None
    canonical_contig: str = field(init=False)

    def __post_init__(self) -> None:
        if not self.dna_confirmed:
            raise ValueError(
                f"Target {self.contig}:{self.pos}:{self.ref}>{self.alt} has dna_confirmed=False; "
                "long-read scRNA allele counting starts from DNA-confirmed SNVs."
            )
        c_norm, p_norm, r_norm, a_norm = normalize_snv_locus(self.contig, self.pos, self.ref, self.alt)
        can_c = canonical_contig_name(c_norm)
        tid = _clean_str(self.target_id) or f"{can_c}:{p_norm}:{r_norm}:{a_norm}"
        strand = _clean_str(self.expected_transcript_strand) or None
        if strand is not None and strand not in ("+", "-"):
            raise ValueError(f"expected_transcript_strand must be '+', '-', or None; got {strand!r}.")
        dna_ccf = self.reference_dna_ccf
        if dna_ccf is not None:
            f_ccf = float(dna_ccf)
            if not math.isfinite(f_ccf) or not (0.0 <= f_ccf <= 1.0):
                raise ValueError(f"reference_dna_ccf must be in [0.0, 1.0], got {dna_ccf!r}.")
            dna_ccf = f_ccf
        object.__setattr__(self, "contig", c_norm)
        object.__setattr__(self, "canonical_contig", can_c)
        object.__setattr__(self, "pos", p_norm)
        object.__setattr__(self, "ref", r_norm)
        object.__setattr__(self, "alt", a_norm)
        object.__setattr__(self, "target_id", tid)
        object.__setattr__(self, "gene_name", _clean_str(self.gene_name))
        object.__setattr__(self, "expected_transcript_strand", strand)
        object.__setattr__(self, "reference_dna_ccf", dna_ccf)

    @property
    def normalized_locus_key(self) -> tuple[str, int, str, str]:
        return (self.canonical_contig, self.pos, self.ref, self.alt)

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_id": self.target_id,
            "contig": self.contig,
            "canonical_contig": self.canonical_contig,
            "pos": self.pos,
            "ref": self.ref,
            "alt": self.alt,
            "gene_name": self.gene_name,
            "dna_confirmed": self.dna_confirmed,
            "expected_transcript_strand": self.expected_transcript_strand,
            "reference_dna_ccf": self.reference_dna_ccf,
        }


@dataclass(frozen=True)
class AlignmentRecord:
    """Pure-Python SAM/BAM alignment record."""

    qname: str
    flag: int
    contig: str
    pos: int  # 1-based leftmost mapping position (0 if unmapped)
    mapq: int
    cigar: str
    seq: str
    qual: str = "*"
    tags: dict[str, Any] = field(default_factory=dict)

    @property
    def is_unmapped(self) -> bool:
        return bool(self.flag & _FLAG_UNMAPPED) or self.contig in ("", "*") or self.pos <= 0

    @property
    def is_reverse(self) -> bool:
        return bool(self.flag & _FLAG_REVERSE)

    @property
    def is_secondary(self) -> bool:
        return bool(self.flag & _FLAG_SECONDARY)

    @property
    def is_qc_fail(self) -> bool:
        return bool(self.flag & _FLAG_QC_FAIL)

    @property
    def is_duplicate(self) -> bool:
        return bool(self.flag & _FLAG_DUPLICATE)

    @property
    def is_supplementary(self) -> bool:
        return bool(self.flag & _FLAG_SUPPLEMENTARY)


@dataclass(frozen=True)
class AlleleCountingConfig:
    """Filtering, batching, spilling, and statistical parameters for scRNA allele counting."""

    min_mapq: int = 20
    min_base_quality: int = 20
    allow_missing_base_quality: bool = False
    count_deletions_as_other: bool = True
    enforce_transcript_strand: bool = False
    infer_splice_chain_isoform: bool = True
    min_callable_molecules: int = 1
    min_alt_molecules: int = 1
    min_covered_malignant_cells: int = 5
    min_detection_power: float = 0.50
    min_subcluster_power: float = 0.90
    min_subcluster_alt_molecules: int = 2
    expected_allelic_fraction: float | None = None
    ase_min_molecules: int = 10
    ase_pvalue_threshold: float = 0.01
    batch_size: int = 4096
    spill_threshold_records: int = 50000
    require_bgzf_eof: bool = True

    def __post_init__(self) -> None:
        if self.min_mapq < 0:
            raise ValueError(f"min_mapq must be >= 0, got {self.min_mapq}")
        if self.min_base_quality < 0:
            raise ValueError(f"min_base_quality must be >= 0, got {self.min_base_quality}")
        if self.min_callable_molecules < 1:
            raise ValueError(f"min_callable_molecules must be >= 1, got {self.min_callable_molecules}")
        if self.min_alt_molecules < 1:
            raise ValueError(f"min_alt_molecules must be >= 1, got {self.min_alt_molecules}")
        if self.min_covered_malignant_cells < 1:
            raise ValueError(f"min_covered_malignant_cells must be >= 1, got {self.min_covered_malignant_cells}")
        if not (0.0 <= self.min_detection_power <= 1.0):
            raise ValueError(f"min_detection_power must be in [0, 1], got {self.min_detection_power}")
        if not (0.0 <= self.min_subcluster_power <= 1.0):
            raise ValueError(f"min_subcluster_power must be in [0, 1], got {self.min_subcluster_power}")
        if self.expected_allelic_fraction is not None and not (0.0 < self.expected_allelic_fraction < 1.0):
            raise ValueError(
                f"expected_allelic_fraction must be in (0, 1), got {self.expected_allelic_fraction}"
            )
        if self.batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {self.batch_size}")
        if self.spill_threshold_records < 1:
            raise ValueError(f"spill_threshold_records must be >= 1, got {self.spill_threshold_records}")


@dataclass(frozen=True)
class LibraryAlignmentInput:
    """Pairs one assay contract with an alignment source (file path, records, or SAM lines)."""

    contract: SingleCellAssayContract
    path: str | Path | None = None
    records: Iterable[AlignmentRecord] | None = None
    sam_lines: Iterable[str] | None = None
    use_pysam: bool = False

    def __post_init__(self) -> None:
        supplied = sum(x is not None for x in (self.path, self.records, self.sam_lines))
        if supplied != 1:
            raise ValueError(
                f"LibraryAlignmentInput for {self.contract.library_id!r} must provide exactly one of "
                "path, records, or sam_lines."
            )


# ---------------------------------------------------------------------------
# CIGAR, SAM & Pure-Stdlib BAM Parsers
# ---------------------------------------------------------------------------


def parse_cigar(cigar: str) -> tuple[tuple[int, str], ...]:
    """Parse and strictly validate a SAM CIGAR string."""
    if not cigar or cigar == "*":
        return ()
    ops: list[tuple[int, str]] = []
    pos = 0
    for match in _CIGAR_TOKEN_RE.finditer(cigar):
        if match.start() != pos:
            raise TruncatedStreamError(f"Malformed CIGAR string {cigar!r} at offset {pos}.")
        length = int(match.group(1))
        if length <= 0:
            raise TruncatedStreamError(f"Non-positive CIGAR operation length in {cigar!r}.")
        ops.append((length, match.group(2)))
        pos = match.end()
    if pos != len(cigar):
        raise TruncatedStreamError(f"Truncated or malformed trailing CIGAR string {cigar!r} at offset {pos}.")
    return tuple(ops)


def _validate_alignment_geometry(
    cigar_ops: Sequence[tuple[int, str]],
    seq: str,
    qual: str,
    qname: str,
) -> None:
    if seq != "*" and qual != "*" and len(qual) != len(seq):
        raise TruncatedStreamError(
            f"Truncated alignment record {qname!r}: QUAL length ({len(qual)}) != SEQ length ({len(seq)})."
        )
    if seq != "*" and cigar_ops:
        q_len = sum(length for length, op in cigar_ops if op in ("M", "=", "X", "I", "S"))
        if q_len != len(seq):
            raise TruncatedStreamError(
                f"Truncated or inconsistent alignment record {qname!r}: "
                f"CIGAR query length ({q_len}) != SEQ length ({len(seq)})."
            )


def _parse_sam_tag(token: str, line_no: int) -> tuple[str, Any]:
    parts = token.split(":", 2)
    if len(parts) != 3:
        raise TruncatedStreamError(f"Truncated SAM auxiliary tag {token!r} at line {line_no}.")
    tag, vtype, raw_val = parts
    if len(tag) != 2 or len(vtype) != 1:
        raise TruncatedStreamError(f"Malformed SAM auxiliary tag {token!r} at line {line_no}.")
    if vtype == "i":
        try:
            return tag, int(raw_val)
        except ValueError as exc:
            raise TruncatedStreamError(f"Invalid integer SAM tag {token!r} at line {line_no}.") from exc
    if vtype == "f":
        try:
            return tag, float(raw_val)
        except ValueError as exc:
            raise TruncatedStreamError(f"Invalid float SAM tag {token!r} at line {line_no}.") from exc
    if vtype in ("A", "Z", "H"):
        if vtype == "A" and len(raw_val) != 1:
            raise TruncatedStreamError(f"Invalid char SAM tag {token!r} at line {line_no}.")
        return tag, raw_val
    if vtype == "B":
        sub_parts = raw_val.split(",")
        if not sub_parts or len(sub_parts[0]) != 1:
            raise TruncatedStreamError(f"Invalid array SAM tag {token!r} at line {line_no}.")
        sub_t = sub_parts[0]
        vals = sub_parts[1:]
        try:
            if sub_t == "f":
                return tag, tuple(float(v) for v in vals if v != "")
            return tag, tuple(int(v) for v in vals if v != "")
        except ValueError as exc:
            raise TruncatedStreamError(f"Invalid array values in SAM tag {token!r} at line {line_no}.") from exc
    raise TruncatedStreamError(f"Unsupported SAM tag type {vtype!r} in {token!r} at line {line_no}.")


@contextlib.contextmanager
def _open_maybe_gzip_text(path: Path) -> Generator[TextIO, None, None]:
    with path.open("rb") as raw:
        magic = raw.read(2)
    if magic == b"\x1f\x8b":
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            yield fh
    else:
        with path.open("r", encoding="utf-8") as fh:
            yield fh


def iter_sam_records(
    source: str | Path | Iterable[str] | TextIO,
    *,
    strict: bool = True,
) -> Iterator[AlignmentRecord]:
    """Stream SAM alignment records (plain ``.sam``, ``.sam.gz``, or line iterable).

    Raises :class:`TruncatedStreamError` on truncated gzip streams, incomplete
    fields, mismatched SEQ/QUAL/CIGAR lengths, or malformed tags.
    """
    with contextlib.ExitStack() as stack:
        lines: Iterable[str]
        if isinstance(source, (str, Path)):
            p = Path(source)
            if not p.is_file():
                raise FileNotFoundError(f"SAM file not found: {p}")
            lines = stack.enter_context(_open_maybe_gzip_text(p))
        else:
            lines = source

        try:
            for line_no, raw_line in enumerate(lines, start=1):
                if not raw_line or raw_line.startswith("@"):
                    continue
                stripped = raw_line.rstrip("\r\n")
                if not stripped:
                    continue
                cols = stripped.split("\t")
                if len(cols) < 11:
                    raise TruncatedStreamError(
                        f"Truncated SAM record at line {line_no}: expected >= 11 tab-separated columns, got {len(cols)}."
                    )
                qname = cols[0]
                try:
                    flag = int(cols[1])
                    pos = int(cols[3])
                    mapq = int(cols[4])
                except ValueError as exc:
                    raise TruncatedStreamError(f"Malformed numeric SAM field at line {line_no}.") from exc
                contig = cols[2]
                cigar = cols[5]
                seq = cols[9]
                qual = cols[10]
                if strict and not (flag & _FLAG_UNMAPPED) and cigar != "*":
                    ops = parse_cigar(cigar)
                    _validate_alignment_geometry(ops, seq, qual, qname)
                tags: dict[str, Any] = {}
                for tok in cols[11:]:
                    if tok:
                        k, v = _parse_sam_tag(tok, line_no)
                        tags[k] = v
                yield AlignmentRecord(
                    qname=qname,
                    flag=flag,
                    contig=contig,
                    pos=pos,
                    mapq=mapq,
                    cigar=cigar,
                    seq=seq,
                    qual=qual,
                    tags=tags,
                )
        except (EOFError, zlib.error, OSError) as exc:
            raise TruncatedStreamError(f"Truncated or corrupt compressed SAM stream: {exc}") from exc


def _check_bam_bgzf_eof(path: Path) -> None:
    size = path.stat().st_size
    if size == 0:
        raise TruncatedStreamError(f"BAM file is empty (0 bytes): {path}")
    with path.open("rb") as fh:
        head = fh.read(16)
        if len(head) < 2 or head[:2] != b"\x1f\x8b":
            raise TruncatedStreamError(f"BAM file missing gzip/BGZF magic bytes: {path}")
        is_bgzf = len(head) >= 14 and bool(head[3] & 0x04) and head[12:14] == b"BC"
        if is_bgzf:
            if size < len(_BGZF_EOF_BLOCK):
                raise TruncatedStreamError(
                    f"Truncated BGZF BAM file (smaller than 28-byte EOF block): {path}"
                )
            fh.seek(-len(_BGZF_EOF_BLOCK), io.SEEK_END)
            tail = fh.read(len(_BGZF_EOF_BLOCK))
            if tail != _BGZF_EOF_BLOCK:
                raise TruncatedStreamError(
                    f"Truncated BAM file missing standard 28-byte BGZF EOF marker: {path}"
                )


def _read_exact(stream: Any, n: int, label: str) -> bytes:
    data = stream.read(n)
    if len(data) < n:
        raise TruncatedStreamError(f"Truncated BAM stream while reading {label}: expected {n} bytes, got {len(data)}.")
    return data


def _decode_bam_aux_tags(rec: bytes, offset: int) -> dict[str, Any]:
    tags: dict[str, Any] = {}
    end = len(rec)
    while offset < end:
        if offset + 3 > end:
            raise TruncatedStreamError("Truncated BAM auxiliary tag header.")
        tag = rec[offset : offset + 2].decode("ascii", errors="strict")
        vtype = chr(rec[offset + 2])
        offset += 3
        if vtype == "A":
            if offset + 1 > end:
                raise TruncatedStreamError(f"Truncated BAM 'A' tag {tag!r}.")
            tags[tag] = chr(rec[offset])
            offset += 1
        elif vtype == "c":
            if offset + 1 > end:
                raise TruncatedStreamError(f"Truncated BAM 'c' tag {tag!r}.")
            tags[tag] = struct.unpack_from("<b", rec, offset)[0]
            offset += 1
        elif vtype == "C":
            if offset + 1 > end:
                raise TruncatedStreamError(f"Truncated BAM 'C' tag {tag!r}.")
            tags[tag] = rec[offset]
            offset += 1
        elif vtype == "s":
            if offset + 2 > end:
                raise TruncatedStreamError(f"Truncated BAM 's' tag {tag!r}.")
            tags[tag] = struct.unpack_from("<h", rec, offset)[0]
            offset += 2
        elif vtype == "S":
            if offset + 2 > end:
                raise TruncatedStreamError(f"Truncated BAM 'S' tag {tag!r}.")
            tags[tag] = struct.unpack_from("<H", rec, offset)[0]
            offset += 2
        elif vtype == "i":
            if offset + 4 > end:
                raise TruncatedStreamError(f"Truncated BAM 'i' tag {tag!r}.")
            tags[tag] = struct.unpack_from("<i", rec, offset)[0]
            offset += 4
        elif vtype == "I":
            if offset + 4 > end:
                raise TruncatedStreamError(f"Truncated BAM 'I' tag {tag!r}.")
            tags[tag] = struct.unpack_from("<I", rec, offset)[0]
            offset += 4
        elif vtype == "f":
            if offset + 4 > end:
                raise TruncatedStreamError(f"Truncated BAM 'f' tag {tag!r}.")
            tags[tag] = struct.unpack_from("<f", rec, offset)[0]
            offset += 4
        elif vtype in ("Z", "H"):
            nul = rec.find(0, offset)
            if nul == -1:
                raise TruncatedStreamError(f"Unterminated BAM '{vtype}' tag {tag!r}.")
            tags[tag] = rec[offset:nul].decode("utf-8", errors="replace")
            offset = nul + 1
        elif vtype == "B":
            if offset + 5 > end:
                raise TruncatedStreamError(f"Truncated BAM 'B' array header for tag {tag!r}.")
            sub_t = chr(rec[offset])
            count = struct.unpack_from("<I", rec, offset + 1)[0]
            offset += 5
            spec = _BAM_ARRAY_STRUCT.get(sub_t)
            if spec is None:
                raise TruncatedStreamError(f"Unsupported BAM 'B' subtype {sub_t!r} for tag {tag!r}.")
            fmt_ch, item_sz = spec
            nbytes = count * item_sz
            if offset + nbytes > end:
                raise TruncatedStreamError(f"Truncated BAM 'B' array body for tag {tag!r}.")
            tags[tag] = struct.unpack_from(f"<{count}{fmt_ch}", rec, offset)
            offset += nbytes
        else:
            raise TruncatedStreamError(f"Unsupported BAM auxiliary tag type {vtype!r} for tag {tag!r}.")
    return tags


def iter_bam_records(
    path: str | Path,
    *,
    require_bgzf_eof: bool = True,
    use_pysam: bool = False,
) -> Iterator[AlignmentRecord]:
    """Stream alignment records from a BAM file (pure Python stdlib, optional ``pysam``).

    Detects truncated BGZF files (missing 28-byte EOF marker or mid-record
    truncation) and raises :class:`TruncatedStreamError`.
    """
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"BAM file not found: {p}")
    if require_bgzf_eof:
        _check_bam_bgzf_eof(p)

    if use_pysam:
        try:
            pysam: Any = importlib.import_module("pysam")
        except ImportError:
            use_pysam = False
        else:
            try:
                with pysam.AlignmentFile(str(p), "rb") as bam:
                    for aln in bam.fetch(until_eof=True):
                        qseq = aln.query_sequence or "*"
                        qqual = (
                            "".join(chr(q + 33) for q in aln.query_qualities)
                            if aln.query_qualities is not None
                            else "*"
                        )
                        yield AlignmentRecord(
                            qname=aln.query_name or "",
                            flag=int(aln.flag),
                            contig=aln.reference_name or "*",
                            pos=(int(aln.reference_start) + 1) if aln.reference_start >= 0 else 0,
                            mapq=int(aln.mapping_quality),
                            cigar=aln.cigarstring or "*",
                            seq=qseq,
                            qual=qqual,
                            tags=dict(aln.get_tags()),
                        )
            except (OSError, ValueError) as exc:
                raise TruncatedStreamError(f"Truncated or corrupt BAM stream via pysam: {exc}") from exc
            return

    try:
        with gzip.open(p, "rb") as gz:
            magic = _read_exact(gz, 4, "BAM magic")
            if magic != b"BAM\x01":
                raise TruncatedStreamError(f"Invalid BAM magic bytes in {p}: expected b'BAM\\x01', got {magic!r}.")
            l_text = struct.unpack("<i", _read_exact(gz, 4, "header length"))[0]
            if l_text < 0 or l_text > 128 * 1024 * 1024:
                raise TruncatedStreamError(f"Invalid BAM header text length {l_text} in {p}.")
            _read_exact(gz, l_text, "header text")
            n_ref = struct.unpack("<i", _read_exact(gz, 4, "reference count"))[0]
            if n_ref < 0:
                raise TruncatedStreamError(f"Invalid BAM reference count {n_ref} in {p}.")
            ref_names: list[str] = []
            for _ in range(n_ref):
                l_name = struct.unpack("<I", _read_exact(gz, 4, "ref name length"))[0]
                if l_name == 0:
                    raise TruncatedStreamError(f"Invalid 0-length BAM reference name in {p}.")
                raw_name = _read_exact(gz, l_name, "ref name")
                _read_exact(gz, 4, "ref length")
                ref_names.append(raw_name.rstrip(b"\x00").decode("ascii", errors="replace"))

            while True:
                size_bytes = gz.read(4)
                if not size_bytes:
                    break
                if len(size_bytes) < 4:
                    raise TruncatedStreamError(f"Truncated BAM record size prefix in {p}.")
                block_size = struct.unpack("<I", size_bytes)[0]
                if block_size < 32:
                    raise TruncatedStreamError(f"Truncated BAM record (block_size={block_size} < 32) in {p}.")
                rec = _read_exact(gz, block_size, "BAM alignment record")
                (
                    ref_id,
                    pos_0,
                    l_read_name,
                    mapq,
                    _bin,
                    n_cigar_op,
                    flag,
                    l_seq,
                    _next_ref_id,
                    _next_pos,
                    _tlen,
                ) = struct.unpack_from("<iiBBHHHiiii", rec, 0)
                if l_read_name == 0 or l_seq < 0:
                    raise TruncatedStreamError(f"Malformed BAM core header in {p}.")
                off = 32
                name_end = off + l_read_name
                cigar_end = name_end + 4 * n_cigar_op
                seq_bytes_len = (l_seq + 1) // 2
                seq_end = cigar_end + seq_bytes_len
                qual_end = seq_end + l_seq
                if qual_end > block_size:
                    raise TruncatedStreamError(
                        f"Truncated BAM alignment body (needs {qual_end} bytes, block_size={block_size}) in {p}."
                    )
                qname = rec[off:name_end].rstrip(b"\x00").decode("ascii", errors="replace")
                if n_cigar_op > 0:
                    cigar_ints = struct.unpack_from(f"<{n_cigar_op}I", rec, name_end)
                    cigar_parts: list[str] = []
                    cigar_ops: list[tuple[int, str]] = []
                    for ci in cigar_ints:
                        op_idx = ci & 0xF
                        op_len = ci >> 4
                        if op_idx >= len(_BAM_CIGAR_OPS) or op_len == 0:
                            raise TruncatedStreamError(f"Malformed BAM CIGAR op {ci} in {qname!r}.")
                        op_ch = _BAM_CIGAR_OPS[op_idx]
                        cigar_parts.append(f"{op_len}{op_ch}")
                        cigar_ops.append((op_len, op_ch))
                    cigar = "".join(cigar_parts)
                else:
                    cigar = "*"
                    cigar_ops = []

                if l_seq > 0:
                    raw_seq = rec[cigar_end:seq_end]
                    bases: list[str] = []
                    for idx in range(l_seq):
                        b = raw_seq[idx >> 1]
                        nibble = (b >> 4) if (idx & 1) == 0 else (b & 0xF)
                        bases.append(_BAM_SEQ_BASES[nibble])
                    seq = "".join(bases)
                    raw_qual = rec[seq_end:qual_end]
                    if all(b == 0xFF for b in raw_qual):
                        qual = "*"
                    else:
                        qual = bytes(min(126, b + 33) for b in raw_qual).decode("ascii")
                else:
                    seq = "*"
                    qual = "*"

                if not (flag & _FLAG_UNMAPPED) and cigar_ops:
                    _validate_alignment_geometry(cigar_ops, seq, qual, qname)

                tags = _decode_bam_aux_tags(rec, qual_end)
                if 0 <= ref_id < len(ref_names):
                    contig = ref_names[ref_id]
                elif ref_id == -1:
                    contig = "*"
                else:
                    raise TruncatedStreamError(f"Invalid BAM refID {ref_id} (n_ref={len(ref_names)}) in {p}.")
                pos = (pos_0 + 1) if pos_0 >= 0 else 0
                yield AlignmentRecord(
                    qname=qname,
                    flag=flag,
                    contig=contig,
                    pos=pos,
                    mapq=mapq,
                    cigar=cigar,
                    seq=seq,
                    qual=qual,
                    tags=tags,
                )
    except (EOFError, zlib.error, OSError) as exc:
        raise TruncatedStreamError(f"Truncated or corrupt BAM stream in {p}: {exc}") from exc


def iter_alignment_records(
    source: LibraryAlignmentInput,
    *,
    require_bgzf_eof: bool = True,
) -> Iterator[AlignmentRecord]:
    """Stream :class:`AlignmentRecord` items from a :class:`LibraryAlignmentInput`."""
    if source.records is not None:
        yield from source.records
        return
    if source.sam_lines is not None:
        yield from iter_sam_records(source.sam_lines)
        return
    assert source.path is not None
    p = Path(source.path)
    low = p.name.lower()
    if low.endswith((".bam", ".ubam")):
        yield from iter_bam_records(p, require_bgzf_eof=require_bgzf_eof, use_pysam=source.use_pysam)
    else:
        yield from iter_sam_records(p)


# ---------------------------------------------------------------------------
# Loaders & Prepared-BAM / Kinnex Command Validators
# ---------------------------------------------------------------------------


def load_dna_confirmed_snvs_vcf(
    path: str | Path,
    *,
    pass_only: bool = True,
    gene_info_keys: Sequence[str] = ("GENE", "SYMBOL", "ANN"),
) -> tuple[DnaConfirmedSnv, ...]:
    """Load DNA-confirmed somatic SNVs from a plain or gzipped VCF."""
    p = Path(path)
    snvs: list[DnaConfirmedSnv] = []
    seen_loci: set[tuple[str, int, str, str]] = set()
    with _open_maybe_gzip_text(p) as fh:
        for line in fh:
            if not line or line.startswith("#"):
                continue
            cols = line.rstrip("\r\n").split("\t")
            if len(cols) < 5:
                continue
            chrom = cols[0].strip()
            try:
                pos = int(cols[1])
            except ValueError:
                continue
            ref = cols[3].strip().upper()
            alts = [a.strip().upper() for a in cols[4].split(",") if a.strip()]
            flt = cols[6].strip() if len(cols) >= 7 else "PASS"
            if pass_only and flt not in ("PASS", "."):
                continue
            info_str = cols[7].strip() if len(cols) >= 8 else ""
            info: dict[str, str] = {}
            for item in info_str.split(";"):
                if "=" in item:
                    k, v = item.split("=", 1)
                    info[k] = v
            gene = ""
            for gk in gene_info_keys:
                raw_g = info.get(gk)
                if raw_g:
                    gene = raw_g.split("|")[3] if (gk == "ANN" and len(raw_g.split("|")) >= 4) else raw_g.split(",")[0]
                    break
            for alt in alts:
                try:
                    c_n, p_n, r_n, a_n = normalize_snv_locus(chrom, pos, ref, alt)
                except ValueError:
                    continue
                key = (canonical_contig_name(c_n), p_n, r_n, a_n)
                if key in seen_loci:
                    continue
                seen_loci.add(key)
                snvs.append(
                    DnaConfirmedSnv(
                        contig=c_n,
                        pos=p_n,
                        ref=r_n,
                        alt=a_n,
                        gene_name=gene,
                        dna_confirmed=True,
                    )
                )
    return tuple(snvs)


def load_cell_annotations_tsv(
    path: str | Path,
    *,
    assignment_method: str,
    validated: bool = True,
    qc_summary: str = "",
    source_receipt: str = "",
) -> CellAnnotationTable:
    """Load validated per-cell QC & malignant status annotations from TSV/TSV.gz.

    Required columns: ``library_id``, ``cell_barcode``, ``status``, ``passed_qc``.
    Optional columns: ``subcluster``, ``sample_id``, ``qc_failure_reasons``, ``assignment_confidence``.
    """
    p = Path(path)
    rows: list[CellAnnotation] = []
    with _open_maybe_gzip_text(p) as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        if reader.fieldnames is None:
            raise ValueError(f"Empty cell annotation TSV: {p}")
        required = {"library_id", "cell_barcode", "status", "passed_qc"}
        missing = required - set(reader.fieldnames)
        if missing:
            raise ValueError(
                f"Cell annotation TSV {p} is missing required column(s): {sorted(missing)}."
            )
        for row in reader:
            raw_qc = _clean_str(row.get("passed_qc")).lower()
            if raw_qc in ("true", "1", "yes", "pass"):
                passed = True
            elif raw_qc in ("false", "0", "no", "fail"):
                passed = False
            else:
                raise ValueError(f"Invalid passed_qc value {row.get('passed_qc')!r} in {p}.")
            raw_conf = _clean_str(row.get("assignment_confidence"))
            conf = float(raw_conf) if raw_conf else None
            raw_reasons = _clean_str(row.get("qc_failure_reasons"))
            reasons = tuple(r.strip() for r in raw_reasons.split(";") if r.strip()) if raw_reasons else ()
            rows.append(
                CellAnnotation(
                    cell_barcode=_clean_str(row.get("cell_barcode")),
                    library_id=_clean_str(row.get("library_id")),
                    status=_clean_str(row.get("status")),
                    passed_qc=passed,
                    subcluster=_clean_str(row.get("subcluster")) or None,
                    sample_id=_clean_str(row.get("sample_id")) or None,
                    qc_failure_reasons=reasons,
                    assignment_confidence=conf,
                )
            )
    return CellAnnotationTable(
        annotations=tuple(rows),
        assignment_method=assignment_method,
        validated=validated,
        qc_summary=qc_summary,
        source_receipt=source_receipt or str(p),
    )


@dataclass(frozen=True)
class BamContractCheckResult:
    """Preflight audit result for a prepared single-cell SAM/BAM file."""

    ok: bool
    library_id: str
    sampled_primary_mapped_reads: int
    reads_with_barcode_tag: int
    reads_with_umi_tag: int
    reads_with_both_tags: int
    issues: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["issues"] = list(self.issues)
        return d


def validate_prepared_scrna_bam(
    path: str | Path,
    contract: SingleCellAssayContract,
    *,
    sample_records: int = 200,
    require_bgzf_eof: bool = True,
) -> BamContractCheckResult:
    """Verify an already-prepared BAM/SAM carries the contract's barcode & UMI tags."""
    contract.validate_for_cell_fraction()
    inp = LibraryAlignmentInput(contract=contract, path=path)
    primary_mapped = 0
    with_bc = 0
    with_umi = 0
    with_both = 0
    bc_tags = (contract.barcode_tag, *contract.fallback_barcode_tags)
    umi_tags = (contract.umi_tag, *contract.fallback_umi_tags)

    for rec in iter_alignment_records(inp, require_bgzf_eof=require_bgzf_eof):
        if rec.is_unmapped or rec.is_secondary or rec.is_supplementary:
            continue
        primary_mapped += 1
        has_bc = _extract_first_tag_str(rec.tags, bc_tags) is not None
        has_umi = _extract_first_tag_str(rec.tags, umi_tags) is not None
        if has_bc:
            with_bc += 1
        if has_umi:
            with_umi += 1
        if has_bc and has_umi:
            with_both += 1
        if primary_mapped >= sample_records:
            break

    issues: list[str] = []
    if primary_mapped == 0:
        issues.append("No primary mapped alignments observed in prepared BAM/SAM.")
    else:
        if with_bc == 0:
            issues.append(
                f"0/{primary_mapped} sampled primary alignments carry barcode tag "
                f"{contract.barcode_tag!r} (possible bulk BAM or tag-stripped alignment)."
            )
        if with_umi == 0:
            issues.append(
                f"0/{primary_mapped} sampled primary alignments carry UMI tag "
                f"{contract.umi_tag!r} (possible bulk BAM or tag-stripped alignment)."
            )
    return BamContractCheckResult(
        ok=len(issues) == 0,
        library_id=contract.library_id,
        sampled_primary_mapped_reads=primary_mapped,
        reads_with_barcode_tag=with_bc,
        reads_with_umi_tag=with_umi,
        reads_with_both_tags=with_both,
        issues=tuple(issues),
    )


@dataclass(frozen=True)
class CommandAuditFinding:
    """Audit finding on generated PacBio Kinnex ``skera`` / ``isoseq`` command pipelines."""

    severity: str  # error | warning | info
    code: str
    message: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def audit_kinnex_isoseq_commands(commands: Sequence[str]) -> tuple[CommandAuditFinding, ...]:
    """Validate generated PacBio Kinnex ``skera``/``isoseq`` alignment commands separately (#39).

    Specifically checks whether ``samtools fastq ... | minimap2 ...`` pipelines
    preserve single-cell barcode/UMI SAM tags (requiring ``samtools fastq -T``
    and ``minimap2 -y``) or align BAM-directly via ``pbmm2``.
    """
    joined = "\n".join(str(c) for c in commands)
    findings: list[CommandAuditFinding] = []
    has_samtools_fastq = "samtools fastq" in joined
    has_minimap2 = "minimap2" in joined
    has_pbmm2 = "pbmm2" in joined

    if has_samtools_fastq and has_minimap2:
        if not re.search(r"samtools\s+fastq[^\n]*\s-T\b", joined):
            findings.append(
                CommandAuditFinding(
                    severity="error",
                    code="SAMTOOLS_FASTQ_MISSING_TAG_COPY",
                    message=(
                        "samtools fastq command omits '-T' (e.g. '-T CB,XM' or '-T *'), "
                        "which strips single-cell barcode/UMI tags before minimap2 alignment."
                    ),
                )
            )
        if not re.search(r"minimap2[^\n]*\s-y\b", joined):
            findings.append(
                CommandAuditFinding(
                    severity="error",
                    code="MINIMAP2_MISSING_TAG_PROPAGATION",
                    message=(
                        "minimap2 command omits '-y', so FASTQ comment SAM tags (CB/XM/UB) "
                        "will not be copied into the aligned BAM."
                    ),
                )
            )
    elif has_pbmm2:
        findings.append(
            CommandAuditFinding(
                severity="info",
                code="PBMM2_PRESERVES_BAM_TAGS",
                message="pbmm2 aligns BAM input directly and preserves auxiliary barcode/UMI tags.",
            )
        )

    if "isoseq" in joined and "correct" in joined and "--barcodes" not in joined:
        findings.append(
            CommandAuditFinding(
                severity="error",
                code="ISOSEQ_CORRECT_MISSING_BARCODES",
                message="isoseq correct command must supply --barcodes whitelist.",
            )
        )
    if "isoseq" in joined and "groupdedup" not in joined:
        findings.append(
            CommandAuditFinding(
                severity="warning",
                code="ISOSEQ_MISSING_GROUPDEDUP",
                message="isoseq pipeline does not run groupdedup; molecule UMI deduplication must happen downstream.",
            )
        )
    return tuple(findings)


# ---------------------------------------------------------------------------
# Single-Pass CIGAR Alignment Walker & Local Batch Reduction
# ---------------------------------------------------------------------------


@dataclass
class ReadFilterStats:
    """Auditable counts of alignments and read-target observations filtered."""

    total_reads: int = 0
    passing_reads: int = 0
    unmapped: int = 0
    secondary: int = 0
    supplementary: int = 0
    qc_fail: int = 0
    duplicate_flag: int = 0
    low_mapq: int = 0
    ambiguous_multimap: int = 0
    wrong_orientation: int = 0
    missing_barcode: int = 0
    missing_umi: int = 0
    no_overlapping_target: int = 0
    ref_skip_spliced: int = 0
    low_base_quality: int = 0
    missing_base_quality: int = 0

    def merge_from(self, other: ReadFilterStats) -> None:
        self.total_reads += other.total_reads
        self.passing_reads += other.passing_reads
        self.unmapped += other.unmapped
        self.secondary += other.secondary
        self.supplementary += other.supplementary
        self.qc_fail += other.qc_fail
        self.duplicate_flag += other.duplicate_flag
        self.low_mapq += other.low_mapq
        self.ambiguous_multimap += other.ambiguous_multimap
        self.wrong_orientation += other.wrong_orientation
        self.missing_barcode += other.missing_barcode
        self.missing_umi += other.missing_umi
        self.no_overlapping_target += other.no_overlapping_target
        self.ref_skip_spliced += other.ref_skip_spliced
        self.low_base_quality += other.low_base_quality
        self.missing_base_quality += other.missing_base_quality

    def to_dict(self) -> dict[str, int]:
        return asdict(self)


@dataclass(frozen=True)
class ExecutionStats:
    """Execution telemetry for sequential vs parallel spillable counting."""

    mode: str
    workers: int
    parallel_backend: str
    batches_processed: int
    spill_runs: int
    unique_molecules_merged: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class _PartialMolecule:
    """Associative, commutative per-molecule partial accumulator across batches/shards."""

    ref_reads: int = 0
    alt_reads: int = 0
    other_reads: int = 0
    ambiguous_reads: int = 0
    forward_reads: int = 0
    reverse_reads: int = 0
    isoforms: tuple[str, ...] = ()
    isoform_conflict: bool = False
    haplotypes: tuple[str, ...] = ()
    haplotype_conflict: bool = False

    def add_observation(
        self,
        allele: str,
        *,
        is_reverse: bool,
        isoform: str | None,
        haplotype: str | None,
    ) -> None:
        if allele == "ref":
            self.ref_reads += 1
        elif allele == "alt":
            self.alt_reads += 1
        elif allele == "other":
            self.other_reads += 1
        else:
            self.ambiguous_reads += 1
        if is_reverse:
            self.reverse_reads += 1
        else:
            self.forward_reads += 1
        if isoform is not None and not self.isoform_conflict:
            if not self.isoforms:
                self.isoforms = (isoform,)
            elif isoform not in self.isoforms:
                self.isoforms = ()
                self.isoform_conflict = True
        if haplotype is not None and not self.haplotype_conflict:
            if not self.haplotypes:
                self.haplotypes = (haplotype,)
            elif haplotype not in self.haplotypes:
                self.haplotypes = ()
                self.haplotype_conflict = True

    def merge_from(self, other: _PartialMolecule) -> None:
        self.ref_reads += other.ref_reads
        self.alt_reads += other.alt_reads
        self.other_reads += other.other_reads
        self.ambiguous_reads += other.ambiguous_reads
        self.forward_reads += other.forward_reads
        self.reverse_reads += other.reverse_reads
        if self.isoform_conflict or other.isoform_conflict:
            self.isoforms = ()
            self.isoform_conflict = True
        elif other.isoforms:
            merged_iso = tuple(sorted(set(self.isoforms) | set(other.isoforms)))
            if len(merged_iso) > 1:
                self.isoforms = ()
                self.isoform_conflict = True
            else:
                self.isoforms = merged_iso
        if self.haplotype_conflict or other.haplotype_conflict:
            self.haplotypes = ()
            self.haplotype_conflict = True
        elif other.haplotypes:
            merged_hap = tuple(sorted(set(self.haplotypes) | set(other.haplotypes)))
            if len(merged_hap) > 1:
                self.haplotypes = ()
                self.haplotype_conflict = True
            else:
                self.haplotypes = merged_hap

    def resolve_molecule_call(self) -> tuple[str, bool, str | None, str | None]:
        """Collapse molecule reads into ``(allele_class, is_conflict, isoform, haplotype)``.

        Never picks a majority allele when reads of the same UMI disagree:
        any intra-molecule disagreement is preserved explicitly as
        ``("ambiguous", True, ...)``.
        """
        nonzero_classes: list[str] = []
        if self.ref_reads > 0:
            nonzero_classes.append("ref")
        if self.alt_reads > 0:
            nonzero_classes.append("alt")
        if self.other_reads > 0:
            nonzero_classes.append("other")

        if len(nonzero_classes) > 1:
            call = "ambiguous"
            conflict = True
        elif self.ambiguous_reads > 0:
            call = "ambiguous"
            conflict = len(nonzero_classes) >= 1
        elif len(nonzero_classes) == 1:
            call = nonzero_classes[0]
            conflict = False
        else:
            call = "ambiguous"
            conflict = False

        iso = self.isoforms[0] if (not self.isoform_conflict and len(self.isoforms) == 1) else None
        hap = self.haplotypes[0] if (not self.haplotype_conflict and len(self.haplotypes) == 1) else None
        return call, conflict, iso, hap

    def to_compact_list(self) -> list[Any]:
        return [
            self.ref_reads,
            self.alt_reads,
            self.other_reads,
            self.ambiguous_reads,
            self.forward_reads,
            self.reverse_reads,
            list(self.isoforms),
            self.isoform_conflict,
            list(self.haplotypes),
            self.haplotype_conflict,
        ]

    @classmethod
    def from_compact_list(cls, raw: Sequence[Any]) -> _PartialMolecule:
        return cls(
            ref_reads=int(raw[0]),
            alt_reads=int(raw[1]),
            other_reads=int(raw[2]),
            ambiguous_reads=int(raw[3]),
            forward_reads=int(raw[4]),
            reverse_reads=int(raw[5]),
            isoforms=tuple(str(x) for x in raw[6]),
            isoform_conflict=bool(raw[7]),
            haplotypes=tuple(str(x) for x in raw[8]),
            haplotype_conflict=bool(raw[9]),
        )


def _extract_first_tag_str(tags: Mapping[str, Any], names: Sequence[str]) -> str | None:
    for name in names:
        if not name or name not in tags:
            continue
        val = tags[name]
        if val is None or isinstance(val, bool):
            continue
        text = str(val).strip()
        if text and text not in (".", "-"):
            return text
    return None


def _is_ambiguous_mapping(tags: Mapping[str, Any]) -> bool:
    nh = tags.get("NH")
    if isinstance(nh, int) and not isinstance(nh, bool) and nh > 1:
        return True
    as_score = tags.get("AS")
    xs_score = tags.get("XS")
    # Note: STAR/HISAT2 use XS:A:+/- for splice strand; only compare numeric alignment scores.
    if (
        isinstance(as_score, (int, float))
        and not isinstance(as_score, bool)
        and isinstance(xs_score, (int, float))
        and not isinstance(xs_score, bool)
        and xs_score >= as_score
    ):
        return True
    s1 = tags.get("s1")
    s2 = tags.get("s2")
    return bool(
        isinstance(s1, (int, float))
        and not isinstance(s1, bool)
        and isinstance(s2, (int, float))
        and not isinstance(s2, bool)
        and s1 > 0
        and s2 >= s1
    )


def _infer_transcript_strand(rec: AlignmentRecord, library_strandedness: str) -> str | None:
    """Infer genomic transcript strand ('+' or '-') from splice tags or library strandedness."""
    xs = rec.tags.get("XS")
    if isinstance(xs, str) and xs in ("+", "-"):
        return xs
    ts = rec.tags.get("ts")
    if isinstance(ts, str) and ts in ("+", "-"):
        # Per minimap2 spec, ts is relative to original read sequence before revcomp.
        if rec.is_reverse:
            return "-" if ts == "+" else "+"
        return ts
    if library_strandedness == "forward":
        return "-" if rec.is_reverse else "+"
    if library_strandedness == "reverse":
        return "+" if rec.is_reverse else "-"
    return None


def _extract_haplotype_label(tags: Mapping[str, Any], hp_tag: str, ps_tag: str) -> str | None:
    if not hp_tag or hp_tag not in tags:
        return None
    raw_hp = tags[hp_tag]
    if raw_hp is None or isinstance(raw_hp, bool):
        return None
    hp_text = str(raw_hp).strip()
    if not hp_text or hp_text in (".", "-", "0"):
        return None
    hp_label = hp_text if hp_text.upper().startswith("HP") else f"HP{hp_text}"
    if ps_tag and ps_tag in tags:
        raw_ps = tags[ps_tag]
        if raw_ps is not None and not isinstance(raw_ps, bool):
            ps_text = str(raw_ps).strip()
            if ps_text and ps_text not in (".", "-", "0"):
                return f"PS{ps_text}:{hp_label}"
    return hp_label


def _extract_explicit_isoform(tags: Mapping[str, Any], isoform_tags: Sequence[str]) -> str | None:
    for tag in isoform_tags:
        if not tag or tag not in tags:
            continue
        raw = tags[tag]
        if raw is None or isinstance(raw, bool):
            continue
        text = str(raw).strip()
        if text.lower() in _AMBIGUOUS_ISOFORM_VALUES:
            continue
        # Multi-isoform comma/semicolon lists do not uniquely establish one isoform.
        if "," in text or ";" in text:
            continue
        return text
    return None


def _reduce_batch_worker(
    args: tuple[
        tuple[AlignmentRecord, ...],
        tuple[DnaConfirmedSnv, ...],
        SingleCellAssayContract,
        AlleleCountingConfig,
    ],
) -> tuple[dict[tuple[str, str, str, str], _PartialMolecule], ReadFilterStats]:
    """Stateless, picklable single-pass CIGAR reducer for one bounded per-contig batch."""
    batch_records, contig_targets, contract, config = args
    stats = ReadFilterStats()
    partials: dict[tuple[str, str, str, str], _PartialMolecule] = {}

    if not batch_records:
        return partials, stats

    target_positions = [t.pos for t in contig_targets]
    bc_tags = (contract.barcode_tag, *contract.fallback_barcode_tags)
    umi_tags = (contract.umi_tag, *contract.fallback_umi_tags)
    lib_id = contract.library_id

    for rec in batch_records:
        stats.total_reads += 1
        if rec.is_unmapped or rec.cigar in ("", "*"):
            stats.unmapped += 1
            continue
        if rec.is_secondary:
            stats.secondary += 1
            continue
        if rec.is_supplementary:
            stats.supplementary += 1
            continue
        if rec.is_qc_fail:
            stats.qc_fail += 1
            continue
        if rec.is_duplicate:
            stats.duplicate_flag += 1
            continue
        if rec.mapq < config.min_mapq:
            stats.low_mapq += 1
            continue
        if _is_ambiguous_mapping(rec.tags):
            stats.ambiguous_multimap += 1
            continue

        cigar_ops = parse_cigar(rec.cigar)
        _validate_alignment_geometry(cigar_ops, rec.seq, rec.qual, rec.qname)

        ref_span = sum(length for length, op in cigar_ops if op in ("M", "=", "X", "D", "N"))
        if ref_span <= 0:
            stats.no_overlapping_target += 1
            continue
        ref_start = rec.pos
        ref_end = ref_start + ref_span - 1

        lo_idx = bisect.bisect_left(target_positions, ref_start)
        hi_idx = bisect.bisect_right(target_positions, ref_end)
        if lo_idx >= hi_idx:
            stats.no_overlapping_target += 1
            continue

        barcode = _extract_first_tag_str(rec.tags, bc_tags)
        if barcode is None:
            stats.missing_barcode += 1
            continue
        umi = _extract_first_tag_str(rec.tags, umi_tags)
        if umi is None:
            stats.missing_umi += 1
            continue

        stats.passing_reads += 1
        inferred_strand = _infer_transcript_strand(rec, contract.library_strandedness)
        explicit_iso = _extract_explicit_isoform(rec.tags, contract.isoform_tags)
        haplotype = _extract_haplotype_label(rec.tags, contract.haplotype_tag, contract.phase_set_tag)
        has_qual = rec.qual != "*" and len(rec.qual) == len(rec.seq)

        # Single-pass CIGAR traversal with monotonic target pointer
        ref_pos = ref_start
        q_pos = 0
        t_idx = lo_idx
        junctions: list[tuple[int, int]] = []
        observed_hits: list[tuple[DnaConfirmedSnv, str]] = []

        for op_len, op in cigar_ops:
            if op in ("H", "P"):
                continue
            if op in ("S", "I"):
                q_pos += op_len
                continue
            if op == "N":
                intron_start = ref_pos
                intron_end = ref_pos + op_len - 1
                junctions.append((intron_start, intron_end))
                while t_idx < hi_idx and target_positions[t_idx] <= intron_end:
                    stats.ref_skip_spliced += 1
                    t_idx += 1
                ref_pos += op_len
                continue
            if op == "D":
                del_end = ref_pos + op_len - 1
                while t_idx < hi_idx and target_positions[t_idx] <= del_end:
                    target = contig_targets[t_idx]
                    t_idx += 1
                    if not config.count_deletions_as_other:
                        continue
                    if (
                        config.enforce_transcript_strand
                        and target.expected_transcript_strand is not None
                        and inferred_strand is not None
                        and inferred_strand != target.expected_transcript_strand
                    ):
                        stats.wrong_orientation += 1
                        continue
                    if has_qual:
                        flank_qs: list[int] = []
                        if q_pos > 0:
                            flank_qs.append(ord(rec.qual[q_pos - 1]) - 33)
                        if q_pos < len(rec.qual):
                            flank_qs.append(ord(rec.qual[q_pos]) - 33)
                        if flank_qs and min(flank_qs) < config.min_base_quality:
                            stats.low_base_quality += 1
                            continue
                    elif not config.allow_missing_base_quality:
                        stats.missing_base_quality += 1
                        continue
                    observed_hits.append((target, "other"))
                ref_pos += op_len
                continue
            # Alignment match/mismatch: M, =, X
            block_end = ref_pos + op_len - 1
            while t_idx < hi_idx and target_positions[t_idx] <= block_end:
                target = contig_targets[t_idx]
                t_idx += 1
                if (
                    config.enforce_transcript_strand
                    and target.expected_transcript_strand is not None
                    and inferred_strand is not None
                    and inferred_strand != target.expected_transcript_strand
                ):
                    stats.wrong_orientation += 1
                    continue
                offset = target.pos - ref_pos
                read_idx = q_pos + offset
                if rec.seq == "*" or read_idx >= len(rec.seq):
                    raise TruncatedStreamError(
                        f"Alignment {rec.qname!r} SEQ too short for CIGAR match at {target.contig}:{target.pos}."
                    )
                if has_qual:
                    bq = ord(rec.qual[read_idx]) - 33
                    if bq < config.min_base_quality:
                        stats.low_base_quality += 1
                        continue
                elif not config.allow_missing_base_quality:
                    stats.missing_base_quality += 1
                    continue
                base = rec.seq[read_idx].upper()
                if base == target.ref:
                    allele = "ref"
                elif base == target.alt:
                    allele = "alt"
                elif base in _DNA_BASES:
                    allele = "other"
                else:
                    allele = "ambiguous"
                observed_hits.append((target, allele))
            ref_pos += op_len
            q_pos += op_len

        if not observed_hits:
            continue

        isoform = explicit_iso
        if isoform is None and config.infer_splice_chain_isoform and junctions:
            isoform = "SJ:" + ";".join(f"{s}-{e}" for s, e in junctions)

        for target, allele in observed_hits:
            mol_key = (target.target_id, lib_id, barcode, umi)
            pm = partials.get(mol_key)
            if pm is None:
                pm = _PartialMolecule()
                partials[mol_key] = pm
            pm.add_observation(
                allele,
                is_reverse=rec.is_reverse,
                isoform=isoform,
                haplotype=haplotype,
            )

    return partials, stats


# ---------------------------------------------------------------------------
# Spillable External Sorted Merge
# ---------------------------------------------------------------------------


class _SpillableMoleculeMerger:
    """Memory-bounded external k-way sorted merger for partial molecule reductions."""

    def __init__(self, spill_threshold_records: int) -> None:
        self.spill_threshold_records = max(1, int(spill_threshold_records))
        self._buffer: dict[tuple[str, str, str, str], _PartialMolecule] = {}
        self._tmpdir: tempfile.TemporaryDirectory[str] | None = None
        self._spill_paths: list[Path] = []
        self.spill_runs: int = 0

    def add_partials(self, partials: Mapping[tuple[str, str, str, str], _PartialMolecule]) -> None:
        for key, pm in partials.items():
            existing = self._buffer.get(key)
            if existing is None:
                self._buffer[key] = pm
            else:
                existing.merge_from(pm)
        if len(self._buffer) >= self.spill_threshold_records:
            self._spill_buffer()

    def _spill_buffer(self) -> None:
        if not self._buffer:
            return
        if self._tmpdir is None:
            self._tmpdir = tempfile.TemporaryDirectory(prefix="magnetar_scrna_spill_")
        run_idx = len(self._spill_paths)
        run_path = Path(self._tmpdir.name) / f"run_{run_idx:05d}.jsonl"
        with run_path.open("w", encoding="utf-8") as fh:
            for key in sorted(self._buffer.keys()):
                pm = self._buffer[key]
                fh.write(json.dumps([list(key), pm.to_compact_list()], separators=(",", ":")) + "\n")
        self._spill_paths.append(run_path)
        self.spill_runs += 1
        self._buffer.clear()

    @staticmethod
    def _iter_spill_file(path: Path) -> Iterator[tuple[tuple[str, str, str, str], _PartialMolecule]]:
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                raw_key, raw_pm = json.loads(line)
                key = (str(raw_key[0]), str(raw_key[1]), str(raw_key[2]), str(raw_key[3]))
                yield key, _PartialMolecule.from_compact_list(raw_pm)

    def iter_merged_molecules(self) -> Iterator[tuple[tuple[str, str, str, str], _PartialMolecule]]:
        """Yield fully merged ``(molecule_key, partial)`` pairs in canonical sorted order."""
        try:
            if not self._spill_paths:
                for key in sorted(self._buffer.keys()):
                    yield key, self._buffer[key]
                return

            if self._buffer:
                self._spill_buffer()

            iterators = [self._iter_spill_file(p) for p in self._spill_paths]
            merged_stream = heapq.merge(*iterators, key=lambda item: item[0])

            current_key: tuple[str, str, str, str] | None = None
            current_pm: _PartialMolecule | None = None
            for key, pm in merged_stream:
                if key == current_key:
                    assert current_pm is not None
                    current_pm.merge_from(pm)
                else:
                    if current_key is not None and current_pm is not None:
                        yield current_key, current_pm
                    current_key = key
                    current_pm = pm
            if current_key is not None and current_pm is not None:
                yield current_key, current_pm
        finally:
            self.cleanup()

    def cleanup(self) -> None:
        self._buffer.clear()
        if self._tmpdir is not None:
            self._tmpdir.cleanup()
            self._tmpdir = None
        self._spill_paths.clear()


# ---------------------------------------------------------------------------
# Output Data Models (Sparse Cell Counts, Summaries, Reports)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SparseCellAlleleCount:
    """Sparse molecule-level allele count for one ``(target_id, library_id, cell_barcode)``."""

    target_id: str
    contig: str
    pos: int
    ref: str
    alt: str
    sample_id: str
    library_id: str
    cell_barcode: str
    cell_status: str  # malignant | non_malignant | indeterminate | doublet | qc_failed | unannotated
    passed_qc: bool
    subcluster: str | None = None
    ref_molecules: int = 0
    alt_molecules: int = 0
    other_molecules: int = 0
    ambiguous_molecules: int = 0
    conflicting_molecules: int = 0
    total_reads: int = 0
    ref_reads: int = 0
    alt_reads: int = 0
    other_reads: int = 0
    ambiguous_reads: int = 0
    forward_reads: int = 0
    reverse_reads: int = 0
    isoform_support: dict[str, dict[str, int]] = field(default_factory=dict)
    haplotype_support: dict[str, dict[str, int]] = field(default_factory=dict)

    @property
    def qualified_cell_id(self) -> str:
        return f"{self.library_id}::{self.cell_barcode}"

    @property
    def total_molecules(self) -> int:
        return self.ref_molecules + self.alt_molecules + self.other_molecules + self.ambiguous_molecules

    @property
    def ref_plus_alt_molecules(self) -> int:
        return self.ref_molecules + self.alt_molecules

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_id": self.target_id,
            "contig": self.contig,
            "pos": self.pos,
            "ref": self.ref,
            "alt": self.alt,
            "sample_id": self.sample_id,
            "library_id": self.library_id,
            "cell_barcode": self.cell_barcode,
            "qualified_cell_id": self.qualified_cell_id,
            "cell_status": self.cell_status,
            "passed_qc": self.passed_qc,
            "subcluster": self.subcluster,
            "ref_molecules": self.ref_molecules,
            "alt_molecules": self.alt_molecules,
            "other_molecules": self.other_molecules,
            "ambiguous_molecules": self.ambiguous_molecules,
            "conflicting_molecules": self.conflicting_molecules,
            "total_molecules": self.total_molecules,
            "total_reads": self.total_reads,
            "ref_reads": self.ref_reads,
            "alt_reads": self.alt_reads,
            "other_reads": self.other_reads,
            "ambiguous_reads": self.ambiguous_reads,
            "forward_reads": self.forward_reads,
            "reverse_reads": self.reverse_reads,
            "isoform_support": {k: dict(v) for k, v in sorted(self.isoform_support.items())},
            "haplotype_support": {k: dict(v) for k, v in sorted(self.haplotype_support.items())},
        }


@dataclass(frozen=True)
class TargetCellSummary:
    """Descriptive malignant-cell expressed-allele summary for one DNA-confirmed SNV."""

    target_id: str
    contig: str
    pos: int
    ref: str
    alt: str
    gene_name: str
    library_ids: tuple[str, ...]
    # Malignant cell denominator & assessment breakdown
    all_malignant_cells: int
    callable_malignant_cells: int
    unassessed_malignant_cells: int
    alt_positive_malignant_cells: int
    ref_only_malignant_cells: int
    other_only_malignant_cells: int
    ambiguous_only_malignant_cells: int
    # Non-malignant, indeterminate, doublet & QC buckets kept strictly separate
    all_indeterminate_cells: int
    indeterminate_callable_cells: int
    indeterminate_alt_positive_cells: int
    all_doublet_cells: int
    doublet_callable_cells: int
    doublet_alt_positive_cells: int
    all_non_malignant_cells: int
    non_malignant_callable_cells: int
    non_malignant_alt_positive_cells: int
    qc_failed_cells_seen: int
    unannotated_barcodes_seen: int
    total_barcodes_with_molecules: int
    # Assessment status, fractions, power & uncertainty
    assessment_status: str  # unassessed | per_cell_assessed | subcluster_pseudobulk_fallback | low_power_uncertain
    selected_scale: str  # per_cell | subcluster_pseudobulk | unassessed
    locus_coverage_fraction: float | None
    detected_alt_cell_fraction: float | None
    detected_ci_lower: float | None
    detected_ci_upper: float | None
    estimated_allelic_fraction: float | None
    detection_power: float | None
    dropout_adjusted_fraction: float | None
    dropout_ci_lower: float | None
    dropout_ci_upper: float | None
    expressed_fraction_estimate: float | None
    expressed_fraction_ci_lower: float | None
    expressed_fraction_ci_upper: float | None
    abundance_confounded: bool
    # Malignant-subcluster pseudobulk fallback
    n_powered_subclusters: int
    n_expressing_subclusters: int
    subcluster_pseudobulk_fraction: float | None
    subcluster_pseudobulk_details: dict[str, dict[str, Any]]
    # Malignant pseudobulk molecule totals & ASE
    pseudobulk_ref_molecules: int
    pseudobulk_alt_molecules: int
    pseudobulk_other_molecules: int
    pseudobulk_ambiguous_molecules: int
    pseudobulk_conflicting_molecules: int
    pseudobulk_total_reads: int
    pseudobulk_vaf: float | None
    pseudobulk_vaf_ci_lower: float | None
    pseudobulk_vaf_ci_upper: float | None
    allele_specific_expression_imbalance: bool
    ase_p_value: float | None
    # Read-established isoform & phased-haplotype summaries across malignant cells
    isoform_molecule_counts: dict[str, dict[str, int]]
    haplotype_molecule_counts: dict[str, dict[str, int]]
    # Descriptive-only separation from DNA CCF
    reference_dna_ccf: float | None = None
    evidence_type: str = "scrna_expressed_allele"
    is_descriptive_only: bool = True
    used_in_ranking: bool = False
    distinct_from_dna_ccf: bool = True
    dna_ccf_note: str = DNA_CCF_SEPARATION_NOTE
    caveats: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["library_ids"] = list(self.library_ids)
        d["caveats"] = list(self.caveats)
        return d


@dataclass(frozen=True)
class ScRnaAlleleCountReport:
    """Complete long-read scRNA expressed-allele counting report."""

    patient_id: str
    contracts: tuple[SingleCellAssayContract, ...]
    targets: tuple[DnaConfirmedSnv, ...]
    assignment_method: str
    assignment_qc_summary: str
    assignment_source_receipt: str
    assignment_sha256: str
    cell_status_totals: dict[str, int]
    per_library_cell_status_totals: dict[str, dict[str, int]]
    per_library_assignment_sha256: dict[str, str]
    malignant_subclusters: tuple[str, ...]
    per_library_malignant_subclusters: dict[str, tuple[str, ...]]
    sparse_counts: tuple[SparseCellAlleleCount, ...]
    target_summaries: tuple[TargetCellSummary, ...]
    per_library_target_summaries: dict[str, tuple[TargetCellSummary, ...]]
    read_filter_stats: ReadFilterStats
    execution_stats: ExecutionStats
    schema: str = SCRNA_ALLELE_COUNTS_SCHEMA
    schema_version: int = SCRNA_ALLELE_COUNTS_SCHEMA_VERSION
    evidence_type: str = "scrna_expressed_allele"
    is_descriptive_only: bool = True
    used_in_ranking: bool = False
    distinct_from_dna_ccf: bool = True
    dna_ccf_note: str = DNA_CCF_SEPARATION_NOTE

    def summary_by_target(self) -> dict[str, TargetCellSummary]:
        return {s.target_id: s for s in self.target_summaries}

    def to_vaxrank_allele_count_maps(
        self,
        *,
        library_id: str | None = None,
    ) -> dict[str, dict[str, tuple[int, int]]]:
        """Return ``target_id -> {qualified_cell_id: (alt_molecules, ref_molecules)}`` for malignant cells.

        Keys use ``'{library_id}::{cell_barcode}'`` so barcodes across libraries
        can never collide when passed to Vaxrank's
        ``estimate_scrna_allele_expressional_clonality``.
        """
        out: dict[str, dict[str, tuple[int, int]]] = {t.target_id: {} for t in self.targets}
        for row in self.sparse_counts:
            if library_id is not None and row.library_id != library_id:
                continue
            if not row.passed_qc or row.cell_status != "malignant":
                continue
            if row.ref_plus_alt_molecules <= 0:
                continue
            out[row.target_id][row.qualified_cell_id] = (row.alt_molecules, row.ref_molecules)
        return out

    def to_vaxrank_tumor_single_cell_report(
        self,
        *,
        expected_visits: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        """Export a Vaxrank ``vaxrank.tumor_single_cell_report.v1`` JSON-compatible payload."""
        return export_vaxrank_tumor_single_cell_report(self, expected_visits=expected_visits)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "schema_version": self.schema_version,
            "patient_id": self.patient_id,
            "evidence_type": self.evidence_type,
            "is_descriptive_only": self.is_descriptive_only,
            "used_in_ranking": self.used_in_ranking,
            "distinct_from_dna_ccf": self.distinct_from_dna_ccf,
            "dna_ccf_note": self.dna_ccf_note,
            "contracts": [c.to_dict() for c in self.contracts],
            "targets": [t.to_dict() for t in self.targets],
            "malignant_assignment_provenance": {
                "assignment_method": self.assignment_method,
                "qc_summary": self.assignment_qc_summary,
                "source_receipt": self.assignment_source_receipt,
                "sha256": self.assignment_sha256,
                "cell_status_totals": dict(self.cell_status_totals),
                "per_library_cell_status_totals": {
                    k: dict(v) for k, v in sorted(self.per_library_cell_status_totals.items())
                },
                "malignant_subclusters": list(self.malignant_subclusters),
            },
            "read_filter_stats": self.read_filter_stats.to_dict(),
            "execution_stats": self.execution_stats.to_dict(),
            "target_summaries": [s.to_dict() for s in self.target_summaries],
            "per_library_target_summaries": {
                lib_id: [s.to_dict() for s in sums]
                for lib_id, sums in sorted(self.per_library_target_summaries.items())
            },
            "sparse_counts": [row.to_dict() for row in self.sparse_counts],
        }

    def to_json(self, *, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, sort_keys=True) + "\n"

    def save_json(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(self.to_json(), encoding="utf-8")
        return out

    def write_sparse_tsv(self, path: str | Path) -> Path:
        """Write sparse per-(target, library, cell) molecule counts to TSV."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = [
            "target_id",
            "contig",
            "pos",
            "ref",
            "alt",
            "sample_id",
            "library_id",
            "cell_barcode",
            "qualified_cell_id",
            "cell_status",
            "passed_qc",
            "subcluster",
            "ref_molecules",
            "alt_molecules",
            "other_molecules",
            "ambiguous_molecules",
            "conflicting_molecules",
            "total_reads",
            "forward_reads",
            "reverse_reads",
            "isoform_support_json",
            "haplotype_support_json",
        ]
        with out.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames, delimiter="\t")
            writer.writeheader()
            for row in self.sparse_counts:
                writer.writerow({
                    "target_id": row.target_id,
                    "contig": row.contig,
                    "pos": row.pos,
                    "ref": row.ref,
                    "alt": row.alt,
                    "sample_id": row.sample_id,
                    "library_id": row.library_id,
                    "cell_barcode": row.cell_barcode,
                    "qualified_cell_id": row.qualified_cell_id,
                    "cell_status": row.cell_status,
                    "passed_qc": str(row.passed_qc).lower(),
                    "subcluster": row.subcluster or "",
                    "ref_molecules": row.ref_molecules,
                    "alt_molecules": row.alt_molecules,
                    "other_molecules": row.other_molecules,
                    "ambiguous_molecules": row.ambiguous_molecules,
                    "conflicting_molecules": row.conflicting_molecules,
                    "total_reads": row.total_reads,
                    "forward_reads": row.forward_reads,
                    "reverse_reads": row.reverse_reads,
                    "isoform_support_json": json.dumps(row.isoform_support, sort_keys=True),
                    "haplotype_support_json": json.dumps(row.haplotype_support, sort_keys=True),
                })
        return out

    def write_summary_tsv(self, path: str | Path) -> Path:
        """Write descriptive per-target malignant cell summaries to TSV."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = [
            "target_id",
            "contig",
            "pos",
            "ref",
            "alt",
            "gene_name",
            "evidence_type",
            "used_in_ranking",
            "assessment_status",
            "selected_scale",
            "all_malignant_cells",
            "callable_malignant_cells",
            "unassessed_malignant_cells",
            "alt_positive_malignant_cells",
            "ref_only_malignant_cells",
            "indeterminate_callable_cells",
            "doublet_callable_cells",
            "detected_alt_cell_fraction",
            "detection_power",
            "expressed_fraction_estimate",
            "expressed_fraction_ci_lower",
            "expressed_fraction_ci_upper",
            "pseudobulk_ref_molecules",
            "pseudobulk_alt_molecules",
            "pseudobulk_ambiguous_molecules",
            "pseudobulk_conflicting_molecules",
            "pseudobulk_vaf",
            "allele_specific_expression_imbalance",
            "ase_p_value",
            "caveats",
        ]
        with out.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames, delimiter="\t")
            writer.writeheader()
            for s in self.target_summaries:
                writer.writerow({
                    "target_id": s.target_id,
                    "contig": s.contig,
                    "pos": s.pos,
                    "ref": s.ref,
                    "alt": s.alt,
                    "gene_name": s.gene_name,
                    "evidence_type": s.evidence_type,
                    "used_in_ranking": str(s.used_in_ranking).lower(),
                    "assessment_status": s.assessment_status,
                    "selected_scale": s.selected_scale,
                    "all_malignant_cells": s.all_malignant_cells,
                    "callable_malignant_cells": s.callable_malignant_cells,
                    "unassessed_malignant_cells": s.unassessed_malignant_cells,
                    "alt_positive_malignant_cells": s.alt_positive_malignant_cells,
                    "ref_only_malignant_cells": s.ref_only_malignant_cells,
                    "indeterminate_callable_cells": s.indeterminate_callable_cells,
                    "doublet_callable_cells": s.doublet_callable_cells,
                    "detected_alt_cell_fraction": "" if s.detected_alt_cell_fraction is None else s.detected_alt_cell_fraction,
                    "detection_power": "" if s.detection_power is None else s.detection_power,
                    "expressed_fraction_estimate": "" if s.expressed_fraction_estimate is None else s.expressed_fraction_estimate,
                    "expressed_fraction_ci_lower": "" if s.expressed_fraction_ci_lower is None else s.expressed_fraction_ci_lower,
                    "expressed_fraction_ci_upper": "" if s.expressed_fraction_ci_upper is None else s.expressed_fraction_ci_upper,
                    "pseudobulk_ref_molecules": s.pseudobulk_ref_molecules,
                    "pseudobulk_alt_molecules": s.pseudobulk_alt_molecules,
                    "pseudobulk_ambiguous_molecules": s.pseudobulk_ambiguous_molecules,
                    "pseudobulk_conflicting_molecules": s.pseudobulk_conflicting_molecules,
                    "pseudobulk_vaf": "" if s.pseudobulk_vaf is None else s.pseudobulk_vaf,
                    "allele_specific_expression_imbalance": str(s.allele_specific_expression_imbalance).lower(),
                    "ase_p_value": "" if s.ase_p_value is None else s.ase_p_value,
                    "caveats": ";".join(s.caveats),
                })
        return out


# ---------------------------------------------------------------------------
# Summary Computation (Matching Vaxrank Allele Estimator & Subcluster Fallback)
# ---------------------------------------------------------------------------


def _summarize_target(
    target: DnaConfirmedSnv,
    cell_rows: Sequence[SparseCellAlleleCount],
    *,
    library_ids: tuple[str, ...],
    annotations: CellAnnotationTable,
    config: AlleleCountingConfig,
) -> TargetCellSummary:
    totals = annotations.status_totals(library_ids)
    all_mal = totals["malignant"]
    all_indet = totals["indeterminate"]
    all_doublet = totals["doublet"]
    all_non_mal = totals["non_malignant"]

    mal_callable_rows: list[SparseCellAlleleCount] = []
    other_only_mal = 0
    amb_only_mal = 0

    indet_callable = 0
    indet_alt_pos = 0
    doublet_callable = 0
    doublet_alt_pos = 0
    non_mal_callable = 0
    non_mal_alt_pos = 0
    qc_failed_seen = 0
    unannotated_seen = 0

    pb_ref = 0
    pb_alt = 0
    pb_other = 0
    pb_amb = 0
    pb_conflict = 0
    pb_reads = 0

    iso_agg: dict[str, dict[str, int]] = {}
    hap_agg: dict[str, dict[str, int]] = {}

    for row in cell_rows:
        is_callable = row.ref_plus_alt_molecules >= config.min_callable_molecules
        is_alt_pos = row.alt_molecules >= config.min_alt_molecules
        if row.cell_status == "unannotated":
            unannotated_seen += 1
            continue
        if not row.passed_qc or row.cell_status == "qc_failed":
            qc_failed_seen += 1
            continue
        if row.cell_status == "indeterminate":
            if is_callable:
                indet_callable += 1
                if is_alt_pos:
                    indet_alt_pos += 1
            continue
        if row.cell_status == "doublet":
            if is_callable:
                doublet_callable += 1
                if is_alt_pos:
                    doublet_alt_pos += 1
            continue
        if row.cell_status == "non_malignant":
            if is_callable:
                non_mal_callable += 1
                if is_alt_pos:
                    non_mal_alt_pos += 1
            continue

        # QC-passing malignant cell
        pb_ref += row.ref_molecules
        pb_alt += row.alt_molecules
        pb_other += row.other_molecules
        pb_amb += row.ambiguous_molecules
        pb_conflict += row.conflicting_molecules
        pb_reads += row.total_reads

        if is_callable:
            mal_callable_rows.append(row)
        elif row.other_molecules > 0:
            other_only_mal += 1
        elif row.ambiguous_molecules > 0:
            amb_only_mal += 1

        for iso_id, counts in row.isoform_support.items():
            bucket = iso_agg.setdefault(
                iso_id,
                {"ref": 0, "alt": 0, "other": 0, "ambiguous": 0, "callable_cells": 0, "alt_positive_cells": 0},
            )
            bucket["ref"] += counts.get("ref", 0)
            bucket["alt"] += counts.get("alt", 0)
            bucket["other"] += counts.get("other", 0)
            bucket["ambiguous"] += counts.get("ambiguous", 0)
            if counts.get("ref", 0) + counts.get("alt", 0) >= config.min_callable_molecules:
                bucket["callable_cells"] += 1
                if counts.get("alt", 0) >= config.min_alt_molecules:
                    bucket["alt_positive_cells"] += 1

        for hap_id, counts in row.haplotype_support.items():
            bucket = hap_agg.setdefault(
                hap_id,
                {"ref": 0, "alt": 0, "other": 0, "ambiguous": 0, "callable_cells": 0, "alt_positive_cells": 0},
            )
            bucket["ref"] += counts.get("ref", 0)
            bucket["alt"] += counts.get("alt", 0)
            bucket["other"] += counts.get("other", 0)
            bucket["ambiguous"] += counts.get("ambiguous", 0)
            if counts.get("ref", 0) + counts.get("alt", 0) >= config.min_callable_molecules:
                bucket["callable_cells"] += 1
                if counts.get("alt", 0) >= config.min_alt_molecules:
                    bucket["alt_positive_cells"] += 1

    n_cov = len(mal_callable_rows)
    unassessed_mal = max(0, all_mal - n_cov)
    pos_rows = [r for r in mal_callable_rows if r.alt_molecules >= config.min_alt_molecules]
    n_pos = len(pos_rows)
    ref_only_mal = sum(1 for r in mal_callable_rows if r.alt_molecules == 0 and r.ref_molecules > 0)
    locus_cov_frac = round(n_cov / all_mal, 4) if all_mal > 0 else None

    pb_depth = pb_ref + pb_alt
    if pb_depth > 0:
        pb_vaf: float | None = round(pb_alt / pb_depth, 4)
        pb_lo_raw, pb_hi_raw = wilson_score_interval(pb_alt, pb_depth)
        pb_vaf_lo: float | None = round(pb_lo_raw, 4)
        pb_vaf_hi: float | None = round(pb_hi_raw, 4)
        ase_p: float | None = round(exact_binomial_two_sided_pvalue(pb_alt, pb_depth, p=0.5), 6)
        ase_imbalance = pb_depth >= config.ase_min_molecules and ase_p < config.ase_pvalue_threshold
    else:
        pb_vaf = None
        pb_vaf_lo = None
        pb_vaf_hi = None
        ase_p = None
        ase_imbalance = False

    caveats: list[str] = []
    if pb_conflict > 0:
        caveats.append("conflicting_umi_molecules_preserved_as_ambiguous")
    if non_mal_alt_pos > 0:
        caveats.append("alt_molecules_observed_in_non_malignant_cells")
    if ase_imbalance:
        caveats.append(
            "allele_specific_expression_skew_ref_biased"
            if pb_alt < pb_ref
            else "allele_specific_expression_skew_alt_biased"
        )

    if n_cov == 0:
        caveats.append("missing_locus_coverage_unassessed")
        return TargetCellSummary(
            target_id=target.target_id,
            contig=target.contig,
            pos=target.pos,
            ref=target.ref,
            alt=target.alt,
            gene_name=target.gene_name,
            library_ids=library_ids,
            all_malignant_cells=all_mal,
            callable_malignant_cells=0,
            unassessed_malignant_cells=unassessed_mal,
            alt_positive_malignant_cells=0,
            ref_only_malignant_cells=0,
            other_only_malignant_cells=other_only_mal,
            ambiguous_only_malignant_cells=amb_only_mal,
            all_indeterminate_cells=all_indet,
            indeterminate_callable_cells=indet_callable,
            indeterminate_alt_positive_cells=indet_alt_pos,
            all_doublet_cells=all_doublet,
            doublet_callable_cells=doublet_callable,
            doublet_alt_positive_cells=doublet_alt_pos,
            all_non_malignant_cells=all_non_mal,
            non_malignant_callable_cells=non_mal_callable,
            non_malignant_alt_positive_cells=non_mal_alt_pos,
            qc_failed_cells_seen=qc_failed_seen,
            unannotated_barcodes_seen=unannotated_seen,
            total_barcodes_with_molecules=len(cell_rows),
            assessment_status="unassessed",
            selected_scale="unassessed",
            locus_coverage_fraction=locus_cov_frac,
            detected_alt_cell_fraction=None,
            detected_ci_lower=None,
            detected_ci_upper=None,
            estimated_allelic_fraction=None,
            detection_power=None,
            dropout_adjusted_fraction=None,
            dropout_ci_lower=None,
            dropout_ci_upper=None,
            expressed_fraction_estimate=None,
            expressed_fraction_ci_lower=None,
            expressed_fraction_ci_upper=None,
            abundance_confounded=True,
            n_powered_subclusters=0,
            n_expressing_subclusters=0,
            subcluster_pseudobulk_fraction=None,
            subcluster_pseudobulk_details={},
            pseudobulk_ref_molecules=pb_ref,
            pseudobulk_alt_molecules=pb_alt,
            pseudobulk_other_molecules=pb_other,
            pseudobulk_ambiguous_molecules=pb_amb,
            pseudobulk_conflicting_molecules=pb_conflict,
            pseudobulk_total_reads=pb_reads,
            pseudobulk_vaf=pb_vaf,
            pseudobulk_vaf_ci_lower=pb_vaf_lo,
            pseudobulk_vaf_ci_upper=pb_vaf_hi,
            allele_specific_expression_imbalance=ase_imbalance,
            ase_p_value=ase_p,
            isoform_molecule_counts=dict(sorted(iso_agg.items())),
            haplotype_molecule_counts=dict(sorted(hap_agg.items())),
            reference_dna_ccf=target.reference_dna_ccf,
            caveats=tuple(sorted(set(caveats))),
        )

    f_cov = n_pos / n_cov
    w_lo, w_hi = wilson_score_interval(n_pos, n_cov)

    # Estimate allelic expression fraction p_alt matching Vaxrank's
    # estimate_scrna_allele_expressional_clonality:
    # use multi-molecule positive cells (d >= 2) to avoid d=1 conditioning bias.
    if config.expected_allelic_fraction is not None:
        p_alt = max(0.05, min(0.99, float(config.expected_allelic_fraction)))
    else:
        deep_pos = [(r.alt_molecules, r.ref_plus_alt_molecules) for r in pos_rows if r.ref_plus_alt_molecules >= 2]
        if deep_pos:
            sum_a = sum(a for a, _ in deep_pos)
            sum_d = sum(d for _, d in deep_pos)
            p_alt = max(0.10, min(0.95, sum_a / sum_d))
        else:
            p_alt = 0.50

    per_cell_powers = [1.0 - ((1.0 - p_alt) ** r.ref_plus_alt_molecules) for r in mal_callable_rows]
    mean_power = sum(per_cell_powers) / n_cov

    adj: float | None = _clamp01(f_cov / mean_power) if mean_power >= 0.05 else None
    adj_lo: float | None = _clamp01(w_lo / mean_power) if mean_power >= 0.05 else None
    adj_hi: float | None = _clamp01(w_hi / mean_power) if mean_power >= 0.05 else None

    coverage_limited = (n_cov < config.min_covered_malignant_cells) or (mean_power < config.min_detection_power)
    if n_cov < config.min_covered_malignant_cells:
        caveats.append("low_callable_malignant_cell_count")
    if mean_power < config.min_detection_power:
        caveats.append("low_allelic_detection_power")
    if locus_cov_frac is not None and locus_cov_frac < 0.10:
        caveats.append("sparse_locus_coverage_across_malignant_cells")
    if n_pos == 0:
        caveats.append("zero_alt_molecules_observed_in_callable_malignant_cells")

    # Malignant-subcluster pseudobulk fallback (exact Vaxrank subcluster pooling semantics)
    by_sub: dict[str, list[SparseCellAlleleCount]] = {}
    for row in mal_callable_rows:
        if row.subcluster:
            by_sub.setdefault(row.subcluster, []).append(row)

    sub_details: dict[str, dict[str, Any]] = {}
    n_powered_sub = 0
    n_expr_sub = 0
    powered_cells = 0
    expr_cells = 0
    for sub_name, sub_rows in sorted(by_sub.items()):
        s_alt = sum(r.alt_molecules for r in sub_rows)
        s_ref = sum(r.ref_molecules for r in sub_rows)
        s_other = sum(r.other_molecules for r in sub_rows)
        s_amb = sum(r.ambiguous_molecules for r in sub_rows)
        s_depth = s_alt + s_ref
        s_power = (1.0 - ((1.0 - p_alt) ** s_depth)) if s_depth > 0 else 0.0
        is_powered = s_power >= config.min_subcluster_power
        is_expr = is_powered and (s_alt >= config.min_subcluster_alt_molecules)
        sub_details[sub_name] = {
            "callable_malignant_cells": len(sub_rows),
            "ref_molecules": s_ref,
            "alt_molecules": s_alt,
            "other_molecules": s_other,
            "ambiguous_molecules": s_amb,
            "pseudobulk_vaf": round(s_alt / s_depth, 4) if s_depth > 0 else None,
            "pooled_detection_power": round(s_power, 4),
            "powered": is_powered,
            "alt_positive": is_expr,
        }
        if is_powered:
            n_powered_sub += 1
            powered_cells += len(sub_rows)
            if is_expr:
                n_expr_sub += 1
                expr_cells += len(sub_rows)

    sub_frac: float | None = (expr_cells / powered_cells) if powered_cells > 0 else None

    if not coverage_limited and adj is not None:
        selected: float | None = round(adj, 4)
        sel_lo: float | None = round(adj_lo, 4) if adj_lo is not None else None
        sel_hi: float | None = round(adj_hi, 4) if adj_hi is not None else None
        scale = "per_cell"
        status = "per_cell_assessed"
    elif sub_frac is not None and n_powered_sub >= 1:
        selected = round(_clamp01(sub_frac), 4)
        s_lo, s_hi = wilson_score_interval(n_expr_sub, n_powered_sub)
        sel_lo, sel_hi = round(s_lo, 4), round(s_hi, 4)
        scale = "subcluster_pseudobulk"
        status = "subcluster_pseudobulk_fallback"
        caveats.append("used_malignant_subcluster_pseudobulk_due_to_per_cell_dropout")
    else:
        selected = None
        sel_lo, sel_hi = None, None
        scale = "unassessed"
        status = "low_power_uncertain"

    if (
        target.reference_dna_ccf is not None
        and selected is not None
        and target.reference_dna_ccf >= 0.85
        and selected < 0.30
    ):
        caveats.append("rna_expressed_fraction_below_reference_dna_ccf_possible_ase_or_silencing")

    return TargetCellSummary(
        target_id=target.target_id,
        contig=target.contig,
        pos=target.pos,
        ref=target.ref,
        alt=target.alt,
        gene_name=target.gene_name,
        library_ids=library_ids,
        all_malignant_cells=all_mal,
        callable_malignant_cells=n_cov,
        unassessed_malignant_cells=unassessed_mal,
        alt_positive_malignant_cells=n_pos,
        ref_only_malignant_cells=ref_only_mal,
        other_only_malignant_cells=other_only_mal,
        ambiguous_only_malignant_cells=amb_only_mal,
        all_indeterminate_cells=all_indet,
        indeterminate_callable_cells=indet_callable,
        indeterminate_alt_positive_cells=indet_alt_pos,
        all_doublet_cells=all_doublet,
        doublet_callable_cells=doublet_callable,
        doublet_alt_positive_cells=doublet_alt_pos,
        all_non_malignant_cells=all_non_mal,
        non_malignant_callable_cells=non_mal_callable,
        non_malignant_alt_positive_cells=non_mal_alt_pos,
        qc_failed_cells_seen=qc_failed_seen,
        unannotated_barcodes_seen=unannotated_seen,
        total_barcodes_with_molecules=len(cell_rows),
        assessment_status=status,
        selected_scale=scale,
        locus_coverage_fraction=locus_cov_frac,
        detected_alt_cell_fraction=round(f_cov, 4),
        detected_ci_lower=round(w_lo, 4),
        detected_ci_upper=round(w_hi, 4),
        estimated_allelic_fraction=round(p_alt, 4),
        detection_power=round(mean_power, 4),
        dropout_adjusted_fraction=round(adj, 4) if adj is not None else None,
        dropout_ci_lower=round(adj_lo, 4) if adj_lo is not None else None,
        dropout_ci_upper=round(adj_hi, 4) if adj_hi is not None else None,
        expressed_fraction_estimate=selected,
        expressed_fraction_ci_lower=sel_lo,
        expressed_fraction_ci_upper=sel_hi,
        abundance_confounded=coverage_limited,
        n_powered_subclusters=n_powered_sub,
        n_expressing_subclusters=n_expr_sub,
        subcluster_pseudobulk_fraction=round(sub_frac, 4) if sub_frac is not None else None,
        subcluster_pseudobulk_details=sub_details,
        pseudobulk_ref_molecules=pb_ref,
        pseudobulk_alt_molecules=pb_alt,
        pseudobulk_other_molecules=pb_other,
        pseudobulk_ambiguous_molecules=pb_amb,
        pseudobulk_conflicting_molecules=pb_conflict,
        pseudobulk_total_reads=pb_reads,
        pseudobulk_vaf=pb_vaf,
        pseudobulk_vaf_ci_lower=pb_vaf_lo,
        pseudobulk_vaf_ci_upper=pb_vaf_hi,
        allele_specific_expression_imbalance=ase_imbalance,
        ase_p_value=ase_p,
        isoform_molecule_counts=dict(sorted(iso_agg.items())),
        haplotype_molecule_counts=dict(sorted(hap_agg.items())),
        reference_dna_ccf=target.reference_dna_ccf,
        caveats=tuple(sorted(set(caveats))),
    )


# ---------------------------------------------------------------------------
# Bounded Per-Contig Batching, Sequential & Parallel Drivers
# ---------------------------------------------------------------------------


def _prepare_targets(targets: Sequence[DnaConfirmedSnv]) -> tuple[tuple[DnaConfirmedSnv, ...], dict[str, tuple[DnaConfirmedSnv, ...]]]:
    if not targets:
        raise ValueError("At least one DNA-confirmed SNV target is required.")
    seen_loci: dict[tuple[str, int, str, str], str] = {}
    seen_ids: set[str] = set()
    by_contig: dict[str, list[DnaConfirmedSnv]] = {}
    for target in targets:
        if not isinstance(target, DnaConfirmedSnv):
            raise TypeError(f"Expected DnaConfirmedSnv, got {type(target).__name__}.")
        if target.target_id in seen_ids:
            raise ValueError(f"Duplicate target_id {target.target_id!r}.")
        seen_ids.add(target.target_id)
        loc = target.normalized_locus_key
        if loc in seen_loci:
            raise ValueError(
                f"Duplicate normalized SNV locus {loc} shared by targets "
                f"{seen_loci[loc]!r} and {target.target_id!r}."
            )
        seen_loci[loc] = target.target_id
        by_contig.setdefault(target.canonical_contig, []).append(target)

    sorted_by_contig: dict[str, tuple[DnaConfirmedSnv, ...]] = {
        c: tuple(sorted(items, key=lambda t: (t.pos, t.target_id)))
        for c, items in sorted(by_contig.items())
    }
    ordered_targets = tuple(sorted(targets, key=lambda t: (t.canonical_contig, t.pos, t.target_id)))
    return ordered_targets, sorted_by_contig


def _iter_contig_batches(
    lib_input: LibraryAlignmentInput,
    targets_by_contig: Mapping[str, tuple[DnaConfirmedSnv, ...]],
    config: AlleleCountingConfig,
    pre_stats: ReadFilterStats,
) -> Iterator[tuple[tuple[AlignmentRecord, ...], tuple[DnaConfirmedSnv, ...], SingleCellAssayContract]]:
    """Yield bounded per-contig alignment batches while keeping memory O(batch_size)."""
    batch_size = config.batch_size
    current_contig: str | None = None
    current_batch: list[AlignmentRecord] = []

    for rec in iter_alignment_records(lib_input, require_bgzf_eof=config.require_bgzf_eof):
        if rec.is_unmapped or rec.cigar in ("", "*"):
            pre_stats.total_reads += 1
            pre_stats.unmapped += 1
            continue
        can_contig = canonical_contig_name(rec.contig)
        if can_contig not in targets_by_contig:
            pre_stats.total_reads += 1
            pre_stats.no_overlapping_target += 1
            continue
        if current_contig is not None and can_contig != current_contig and current_batch:
            yield tuple(current_batch), targets_by_contig[current_contig], lib_input.contract
            current_batch = []
        current_contig = can_contig
        current_batch.append(rec)
        if len(current_batch) >= batch_size:
            yield tuple(current_batch), targets_by_contig[current_contig], lib_input.contract
            current_batch = []

    if current_contig is not None and current_batch:
        yield tuple(current_batch), targets_by_contig[current_contig], lib_input.contract


def _finalize_report(
    *,
    patient_id: str,
    contracts: tuple[SingleCellAssayContract, ...],
    ordered_targets: tuple[DnaConfirmedSnv, ...],
    annotations: CellAnnotationTable,
    config: AlleleCountingConfig,
    merger: _SpillableMoleculeMerger,
    read_filter_stats: ReadFilterStats,
    mode: str,
    workers: int,
    parallel_backend: str,
    batches_processed: int,
) -> ScRnaAlleleCountReport:
    target_by_id = {t.target_id: t for t in ordered_targets}
    contract_by_lib = {c.library_id: c for c in contracts}

    sparse_rows: list[SparseCellAlleleCount] = []
    rows_by_target: dict[str, list[SparseCellAlleleCount]] = {t.target_id: [] for t in ordered_targets}
    rows_by_lib_target: dict[tuple[str, str], list[SparseCellAlleleCount]] = {
        (c.library_id, t.target_id): [] for c in contracts for t in ordered_targets
    }

    unique_molecules = 0
    current_cell_key: tuple[str, str, str] | None = None
    ref_m = alt_m = other_m = amb_m = conflict_m = 0
    tot_r = ref_r = alt_r = other_r = amb_r = fwd_r = rev_r = 0
    iso_sup: dict[str, dict[str, int]] = {}
    hap_sup: dict[str, dict[str, int]] = {}

    def _flush_cell() -> None:
        if current_cell_key is None:
            return
        tid, lib_id, bc = current_cell_key
        target = target_by_id[tid]
        contract = contract_by_lib[lib_id]
        ann = annotations.lookup(lib_id, bc)
        if ann is None:
            c_status = "unannotated"
            c_qc = False
            c_sub: str | None = None
        else:
            c_status = ann.status if ann.passed_qc else "qc_failed"
            c_qc = ann.passed_qc
            c_sub = ann.subcluster
        row = SparseCellAlleleCount(
            target_id=tid,
            contig=target.contig,
            pos=target.pos,
            ref=target.ref,
            alt=target.alt,
            sample_id=contract.sample_id,
            library_id=lib_id,
            cell_barcode=bc,
            cell_status=c_status,
            passed_qc=c_qc,
            subcluster=c_sub,
            ref_molecules=ref_m,
            alt_molecules=alt_m,
            other_molecules=other_m,
            ambiguous_molecules=amb_m,
            conflicting_molecules=conflict_m,
            total_reads=tot_r,
            ref_reads=ref_r,
            alt_reads=alt_r,
            other_reads=other_r,
            ambiguous_reads=amb_r,
            forward_reads=fwd_r,
            reverse_reads=rev_r,
            isoform_support={k: dict(v) for k, v in sorted(iso_sup.items())},
            haplotype_support={k: dict(v) for k, v in sorted(hap_sup.items())},
        )
        sparse_rows.append(row)
        rows_by_target[tid].append(row)
        rows_by_lib_target[(lib_id, tid)].append(row)

    for (tid, lib_id, bc, _umi), pm in merger.iter_merged_molecules():
        unique_molecules += 1
        cell_key = (tid, lib_id, bc)
        if cell_key != current_cell_key:
            _flush_cell()
            current_cell_key = cell_key
            ref_m = alt_m = other_m = amb_m = conflict_m = 0
            tot_r = ref_r = alt_r = other_r = amb_r = fwd_r = rev_r = 0
            iso_sup = {}
            hap_sup = {}

        call, conflict, iso, hap = pm.resolve_molecule_call()
        if call == "ref":
            ref_m += 1
        elif call == "alt":
            alt_m += 1
        elif call == "other":
            other_m += 1
        else:
            amb_m += 1
        if conflict:
            conflict_m += 1
        ref_r += pm.ref_reads
        alt_r += pm.alt_reads
        other_r += pm.other_reads
        amb_r += pm.ambiguous_reads
        tot_r += pm.ref_reads + pm.alt_reads + pm.other_reads + pm.ambiguous_reads
        fwd_r += pm.forward_reads
        rev_r += pm.reverse_reads

        if iso is not None:
            ib = iso_sup.setdefault(iso, {"ref": 0, "alt": 0, "other": 0, "ambiguous": 0})
            ib[call] += 1
        if hap is not None:
            hb = hap_sup.setdefault(hap, {"ref": 0, "alt": 0, "other": 0, "ambiguous": 0})
            hb[call] += 1

    _flush_cell()

    all_lib_ids = tuple(c.library_id for c in contracts)
    target_summaries = tuple(
        _summarize_target(
            target,
            rows_by_target[target.target_id],
            library_ids=all_lib_ids,
            annotations=annotations,
            config=config,
        )
        for target in ordered_targets
    )
    per_lib_summaries: dict[str, tuple[TargetCellSummary, ...]] = {
        c.library_id: tuple(
            _summarize_target(
                target,
                rows_by_lib_target[(c.library_id, target.target_id)],
                library_ids=(c.library_id,),
                annotations=annotations,
                config=config,
            )
            for target in ordered_targets
        )
        for c in contracts
    }

    exec_stats = ExecutionStats(
        mode=mode,
        workers=workers,
        parallel_backend=parallel_backend,
        batches_processed=batches_processed,
        spill_runs=merger.spill_runs,
        unique_molecules_merged=unique_molecules,
    )
    return ScRnaAlleleCountReport(
        patient_id=_clean_str(patient_id),
        contracts=contracts,
        targets=ordered_targets,
        assignment_method=annotations.assignment_method,
        assignment_qc_summary=annotations.qc_summary,
        assignment_source_receipt=annotations.source_receipt,
        assignment_sha256=annotations.sha256(all_lib_ids),
        cell_status_totals=annotations.status_totals(all_lib_ids),
        per_library_cell_status_totals={c.library_id: annotations.status_totals((c.library_id,)) for c in contracts},
        per_library_assignment_sha256={c.library_id: annotations.sha256((c.library_id,)) for c in contracts},
        malignant_subclusters=annotations.malignant_subclusters(all_lib_ids),
        per_library_malignant_subclusters={
            c.library_id: annotations.malignant_subclusters((c.library_id,)) for c in contracts
        },
        sparse_counts=tuple(sparse_rows),
        target_summaries=target_summaries,
        per_library_target_summaries=per_lib_summaries,
        read_filter_stats=read_filter_stats,
        execution_stats=exec_stats,
    )


def _validate_inputs(
    inputs: Sequence[LibraryAlignmentInput],
    annotations: CellAnnotationTable,
) -> tuple[SingleCellAssayContract, ...]:
    if not inputs:
        raise ValueError("At least one LibraryAlignmentInput is required.")
    seen_libs: set[str] = set()
    contracts: list[SingleCellAssayContract] = []
    for lib_in in inputs:
        lib_in.contract.validate_for_cell_fraction()
        if lib_in.contract.library_id in seen_libs:
            raise ValueError(
                f"Duplicate library_id {lib_in.contract.library_id!r} across LibraryAlignmentInput entries."
            )
        seen_libs.add(lib_in.contract.library_id)
        contracts.append(lib_in.contract)
    annotations.validate_for_libraries([c.library_id for c in contracts])
    return tuple(contracts)


def count_alleles_sequential(
    inputs: Sequence[LibraryAlignmentInput],
    *,
    targets: Sequence[DnaConfirmedSnv],
    annotations: CellAnnotationTable,
    config: AlleleCountingConfig | None = None,
    patient_id: str = "",
) -> ScRnaAlleleCountReport:
    """Sequential streaming allele counting with bounded batches and spillable sorted merge."""
    cfg = config or AlleleCountingConfig()
    contracts = _validate_inputs(inputs, annotations)
    ordered_targets, targets_by_contig = _prepare_targets(targets)

    total_stats = ReadFilterStats()
    merger = _SpillableMoleculeMerger(cfg.spill_threshold_records)
    batches_processed = 0
    try:
        for lib_in in inputs:
            for batch_recs, contig_targets, contract in _iter_contig_batches(
                lib_in, targets_by_contig, cfg, total_stats
            ):
                partials, batch_stats = _reduce_batch_worker((batch_recs, contig_targets, contract, cfg))
                total_stats.merge_from(batch_stats)
                merger.add_partials(partials)
                batches_processed += 1
        return _finalize_report(
            patient_id=patient_id,
            contracts=contracts,
            ordered_targets=ordered_targets,
            annotations=annotations,
            config=cfg,
            merger=merger,
            read_filter_stats=total_stats,
            mode="sequential",
            workers=1,
            parallel_backend="none",
            batches_processed=batches_processed,
        )
    except Exception:
        merger.cleanup()
        raise


def count_alleles_parallel(
    inputs: Sequence[LibraryAlignmentInput],
    *,
    targets: Sequence[DnaConfirmedSnv],
    annotations: CellAnnotationTable,
    config: AlleleCountingConfig | None = None,
    workers: int = 4,
    parallel_backend: Literal["process", "thread"] = "process",
    patient_id: str = "",
) -> ScRnaAlleleCountReport:
    """Bounded-memory parallel per-contig allele counting with spillable sorted merge.

    Guarantees identical cell counts, molecule counts, target summaries, and
    read filter statistics to :func:`count_alleles_sequential` for any
    ``workers >= 1``, ``batch_size``, and ``spill_threshold_records``.
    """
    if workers < 1:
        raise ValueError(f"workers must be >= 1, got {workers}")
    if parallel_backend not in ("process", "thread"):
        raise ValueError(f"parallel_backend must be 'process' or 'thread', got {parallel_backend!r}")
    if workers == 1:
        return count_alleles_sequential(
            inputs,
            targets=targets,
            annotations=annotations,
            config=config,
            patient_id=patient_id,
        )

    cfg = config or AlleleCountingConfig()
    contracts = _validate_inputs(inputs, annotations)
    ordered_targets, targets_by_contig = _prepare_targets(targets)

    total_stats = ReadFilterStats()
    merger = _SpillableMoleculeMerger(cfg.spill_threshold_records)
    batches_processed = 0
    max_in_flight = max(2, workers * 2)

    executor_cls = ProcessPoolExecutor if parallel_backend == "process" else ThreadPoolExecutor
    pending: list[Future[tuple[dict[tuple[str, str, str, str], _PartialMolecule], ReadFilterStats]]] = []

    def _drain_one() -> None:
        fut = pending.pop(0)
        partials, batch_stats = fut.result()
        total_stats.merge_from(batch_stats)
        merger.add_partials(partials)

    try:
        with executor_cls(max_workers=workers) as pool:
            for lib_in in inputs:
                for batch_recs, contig_targets, contract in _iter_contig_batches(
                    lib_in, targets_by_contig, cfg, total_stats
                ):
                    pending.append(
                        pool.submit(_reduce_batch_worker, (batch_recs, contig_targets, contract, cfg))
                    )
                    batches_processed += 1
                    if len(pending) >= max_in_flight:
                        _drain_one()
            while pending:
                _drain_one()

        return _finalize_report(
            patient_id=patient_id,
            contracts=contracts,
            ordered_targets=ordered_targets,
            annotations=annotations,
            config=cfg,
            merger=merger,
            read_filter_stats=total_stats,
            mode="parallel",
            workers=workers,
            parallel_backend=parallel_backend,
            batches_processed=batches_processed,
        )
    except Exception:
        for fut in pending:
            fut.cancel()
        merger.cleanup()
        raise


def count_alleles_in_records(
    records: Iterable[AlignmentRecord],
    *,
    targets: Sequence[DnaConfirmedSnv],
    contract: SingleCellAssayContract,
    annotations: CellAnnotationTable,
    config: AlleleCountingConfig | None = None,
    patient_id: str = "",
) -> ScRnaAlleleCountReport:
    """Convenience single-library sequential counter over an alignment record iterable."""
    return count_alleles_sequential(
        (LibraryAlignmentInput(contract=contract, records=records),),
        targets=targets,
        annotations=annotations,
        config=config,
        patient_id=patient_id,
    )


# ---------------------------------------------------------------------------
# Vaxrank Exporters & Estimator Compatibility Bridge
# ---------------------------------------------------------------------------


def evaluate_with_vaxrank_estimator(
    report: ScRnaAlleleCountReport,
    target_id: str,
    *,
    library_id: str | None = None,
    expected_allelic_fraction: float | None = None,
    min_scrna_covered_cells: int = 5,
    min_scrna_detection_power: float = 0.50,
    min_subcluster_alt_reads: int = 2,
) -> dict[str, Any]:
    """Evaluate a counted target through Vaxrank's ``estimate_scrna_allele_expressional_clonality``.

    Uses Vaxrank directly when ``vaxrank`` is installed in the environment, and
    falls back to the mathematically identical stdlib implementation when
    ``vaxrank`` is absent (keeping ``magnetar`` zero-dependency).
    """
    allele_maps = report.to_vaxrank_allele_count_maps(library_id=library_id)
    if target_id not in allele_maps:
        raise KeyError(f"Unknown target_id {target_id!r} in report.")
    cell_alt_ref = allele_maps[target_id]

    scoped_libs = (
        (library_id,) if library_id is not None else tuple(c.library_id for c in report.contracts)
    )
    n_total_tumor = sum(report.per_library_cell_status_totals[lib]["malignant"] for lib in scoped_libs)
    cell_to_sub: dict[str, str] = {}
    for row in report.sparse_counts:
        if row.target_id != target_id:
            continue
        if library_id is not None and row.library_id != library_id:
            continue
        if row.passed_qc and row.cell_status == "malignant" and row.subcluster:
            cell_to_sub[row.qualified_cell_id] = row.subcluster

    platforms = {c.assay_platform for c in report.contracts if c.library_id in scoped_libs}
    platform = next(iter(platforms)) if len(platforms) == 1 else "scrna_generic"

    try:
        vaxrank_clonality: Any = importlib.import_module("vaxrank.clonality")
    except ImportError:
        # Pure-stdlib exact mirror of vaxrank.clonality.estimate_scrna_allele_expressional_clonality
        covered = {
            bc: (max(0, int(a)), max(0, int(r)))
            for bc, (a, r) in cell_alt_ref.items()
            if (max(0, int(a)) + max(0, int(r))) >= 1
        }
        n_total = max(int(n_total_tumor), len(covered))
        n_cov = len(covered)
        locus_cov_frac = (n_cov / n_total) if n_total > 0 else 0.0
        caveats: list[str] = []
        if n_cov == 0:
            caveats.append("zero_locus_covered_tumor_cells")
            return {
                "backend": "magnetar_stdlib_mirror",
                "assay_platform": platform,
                "measurement_level": "allele_or_junction",
                "n_tumor_cells": n_total,
                "n_covered_tumor_cells": 0,
                "n_expressing_tumor_cells": 0,
                "locus_coverage_fraction": 0.0,
                "detected_cell_fraction": None,
                "detected_ci_lower": None,
                "detected_ci_upper": None,
                "mean_umi_or_depth_positive": None,
                "estimated_allelic_fraction": None,
                "detection_power": None,
                "dropout_adjusted_clonality": None,
                "dropout_ci_lower": None,
                "dropout_ci_upper": None,
                "expressing_subcluster_fraction": None,
                "n_powered_subclusters": 0,
                "n_expressing_subclusters": 0,
                "selected_clonality": None,
                "selected_ci_lower": None,
                "selected_ci_upper": None,
                "selected_scale": "unassessed",
                "abundance_confounded": True,
                "caveats": caveats,
                "used_in_ranking": False,
            }

        pos_cells = {bc: counts for bc, counts in covered.items() if counts[0] >= 1}
        n_pos = len(pos_cells)
        f_cov = n_pos / n_cov
        w_lo, w_hi = wilson_score_interval(n_pos, n_cov)

        if expected_allelic_fraction is not None:
            p_alt = max(0.05, min(0.99, float(expected_allelic_fraction)))
        else:
            deep_pos = [(a, a + r) for a, r in pos_cells.values() if (a + r) >= 2]
            if deep_pos:
                p_alt = max(0.10, min(0.95, sum(a for a, _ in deep_pos) / sum(d for _, d in deep_pos)))
            else:
                p_alt = 0.50

        depths = [a + r for a, r in covered.values()]
        mean_power = sum(1.0 - ((1.0 - p_alt) ** d) for d in depths) / n_cov
        mean_depth_pos = (sum(a + r for a, r in pos_cells.values()) / n_pos) if n_pos > 0 else 0.0

        adj = _clamp01(f_cov / mean_power) if mean_power >= 0.05 else None
        adj_lo = _clamp01(w_lo / mean_power) if mean_power >= 0.05 else None
        adj_hi = _clamp01(w_hi / mean_power) if mean_power >= 0.05 else None

        coverage_limited = (n_cov < min_scrna_covered_cells) or (mean_power < min_scrna_detection_power)
        if n_cov < min_scrna_covered_cells:
            caveats.append("low_covered_tumor_cell_count")
        if mean_power < min_scrna_detection_power:
            caveats.append("low_allelic_detection_power")
        if locus_cov_frac < 0.10:
            caveats.append("sparse_locus_coverage_across_tumor_cells")

        sub_frac: float | None = None
        n_powered_sub = 0
        n_expr_sub = 0
        if cell_to_sub:
            by_sub: dict[str, list[tuple[int, int]]] = {}
            for bc, counts in covered.items():
                sub = cell_to_sub.get(bc)
                if sub:
                    by_sub.setdefault(sub, []).append(counts)
            powered_cells = 0
            expr_cells = 0
            for cell_list in by_sub.values():
                tot_alt = sum(a for a, _ in cell_list)
                tot_depth = sum(a + r for a, r in cell_list)
                sub_power = (1.0 - ((1.0 - p_alt) ** tot_depth)) if tot_depth > 0 else 0.0
                if sub_power < 0.90:
                    continue
                n_powered_sub += 1
                powered_cells += len(cell_list)
                if tot_alt >= min_subcluster_alt_reads:
                    n_expr_sub += 1
                    expr_cells += len(cell_list)
            if powered_cells > 0:
                sub_frac = expr_cells / powered_cells

        if not coverage_limited and adj is not None:
            selected: float | None = round(adj, 4)
            sel_lo: float | None = round(adj_lo, 4) if adj_lo is not None else None
            sel_hi: float | None = round(adj_hi, 4) if adj_hi is not None else None
            scale = "per_cell"
        elif sub_frac is not None and n_powered_sub >= 1:
            selected = round(_clamp01(sub_frac), 4)
            s_lo, s_hi = wilson_score_interval(n_expr_sub, n_powered_sub)
            sel_lo, sel_hi = round(s_lo, 4), round(s_hi, 4)
            scale = "subcluster_pseudobulk"
            caveats.append("used_malignant_subcluster_pseudobulk_due_to_per_cell_dropout")
        else:
            selected = None
            sel_lo = None
            sel_hi = None
            scale = "unassessed"

        return {
            "backend": "magnetar_stdlib_mirror",
            "assay_platform": platform,
            "measurement_level": "allele_or_junction",
            "n_tumor_cells": n_total,
            "n_covered_tumor_cells": n_cov,
            "n_expressing_tumor_cells": n_pos,
            "locus_coverage_fraction": round(locus_cov_frac, 4),
            "detected_cell_fraction": round(f_cov, 4),
            "detected_ci_lower": round(w_lo, 4),
            "detected_ci_upper": round(w_hi, 4),
            "mean_umi_or_depth_positive": round(mean_depth_pos, 4),
            "estimated_allelic_fraction": round(p_alt, 4),
            "detection_power": round(mean_power, 4),
            "dropout_adjusted_clonality": round(adj, 4) if adj is not None else None,
            "dropout_ci_lower": round(adj_lo, 4) if adj_lo is not None else None,
            "dropout_ci_upper": round(adj_hi, 4) if adj_hi is not None else None,
            "expressing_subcluster_fraction": round(sub_frac, 4) if sub_frac is not None else None,
            "n_powered_subclusters": n_powered_sub,
            "n_expressing_subclusters": n_expr_sub,
            "selected_clonality": selected,
            "selected_ci_lower": sel_lo,
            "selected_ci_upper": sel_hi,
            "selected_scale": scale,
            "abundance_confounded": coverage_limited,
            "caveats": caveats,
            "used_in_ranking": False,
        }

    policy = vaxrank_clonality.ClonalityPolicy(
        min_scrna_covered_cells=min_scrna_covered_cells,
        min_scrna_detection_power=min_scrna_detection_power,
        min_subcluster_alt_reads=min_subcluster_alt_reads,
    )
    est = vaxrank_clonality.estimate_scrna_allele_expressional_clonality(
        cell_alt_ref,
        n_total_tumor_cells=n_total_tumor,
        cell_to_subcluster=cell_to_sub or None,
        assay_platform=platform,
        measurement_level="allele_or_junction",
        expected_allelic_fraction=expected_allelic_fraction,
        policy=policy,
    )
    payload = est.to_dict()
    payload["backend"] = "vaxrank"
    payload["used_in_ranking"] = False
    return payload


def export_vaxrank_tumor_single_cell_report(
    report: ScRnaAlleleCountReport,
    *,
    expected_visits: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Emit a Vaxrank-compatible ``vaxrank.tumor_single_cell_report.v1`` JSON payload.

    Always sets ``used_in_ranking=False`` on every specimen and target record
    and keeps long-read read, molecule, barcode, and malignant-cell counts
    strictly distinct.
    """
    visits = (
        list(expected_visits)
        if expected_visits is not None
        else list(dict.fromkeys(c.timepoint for c in report.contracts))
    )

    inventory: list[dict[str, Any]] = []
    malignant_assignments: list[dict[str, Any]] = []
    target_evidence: list[dict[str, Any]] = []

    for contract in report.contracts:
        lib_id = contract.library_id
        lib_totals = report.per_library_cell_status_totals[lib_id]
        inventory.append({
            "specimen_id": contract.specimen_id,
            "timepoint": contract.timepoint,
            "assay": contract.vaxrank_assay_label,
            "sorted_fraction": contract.sorted_fraction,
            "status": "analyzed",
            "used_in_ranking": False,
            "status_reason": "",
            "timepoint_order": contract.timepoint_order,
            "region_id": contract.region_id,
            "library_id": lib_id,
            "source_receipt": contract.source_receipt,
            "limitations": [DNA_CCF_SEPARATION_NOTE],
        })

        ambiguous_cells = lib_totals["indeterminate"] + lib_totals["doublet"]
        malignant_assignments.append({
            "specimen_id": contract.specimen_id,
            "timepoint": contract.timepoint,
            "sorted_fraction": contract.sorted_fraction,
            "annotation_available": True,
            "annotation_method": report.assignment_method,
            "qc_summary": report.assignment_qc_summary or (
                f"qc_passed={lib_totals['total_annotated_barcodes'] - lib_totals['qc_failed']}, "
                f"qc_failed={lib_totals['qc_failed']}"
            ),
            "total_assayed_barcodes": lib_totals["total_annotated_barcodes"],
            "evaluable_malignant_cells": lib_totals["malignant"],
            "ambiguous_cells": ambiguous_cells,
            "non_malignant_cells": lib_totals["non_malignant"],
            "malignant_subclusters": list(report.per_library_malignant_subclusters[lib_id]),
            "ambiguity_notes": [
                f"indeterminate_cells={lib_totals['indeterminate']}",
                f"doublet_cells={lib_totals['doublet']}",
                f"qc_failed_cells={lib_totals['qc_failed']}",
            ],
            "limitation": "",
            "assay_level_summary": "",
            "barcode_assignment_sha256": report.per_library_assignment_sha256[lib_id],
        })

        for summary in report.per_library_target_summaries[lib_id]:
            est_level = (
                "subcluster_pseudobulk"
                if summary.selected_scale == "subcluster_pseudobulk"
                else "cell_level"
            )
            sub_pb_vals = {
                sub: float(info["pseudobulk_vaf"])
                for sub, info in summary.subcluster_pseudobulk_details.items()
                if info.get("pseudobulk_vaf") is not None
            }
            total_lr_molecules = (
                summary.pseudobulk_ref_molecules
                + summary.pseudobulk_alt_molecules
                + summary.pseudobulk_other_molecules
                + summary.pseudobulk_ambiguous_molecules
            )
            notes = list(summary.caveats)
            if summary.indeterminate_callable_cells > 0:
                notes.append(
                    f"indeterminate_callable_cells={summary.indeterminate_callable_cells} "
                    f"(alt_positive={summary.indeterminate_alt_positive_cells})"
                )
            if summary.doublet_callable_cells > 0:
                notes.append(
                    f"doublet_callable_cells={summary.doublet_callable_cells} "
                    f"(alt_positive={summary.doublet_alt_positive_cells})"
                )
            if summary.isoform_molecule_counts:
                notes.append(f"isoforms_observed={len(summary.isoform_molecule_counts)}")
            if summary.haplotype_molecule_counts:
                notes.append(f"phased_haplotypes_observed={len(summary.haplotype_molecule_counts)}")

            uncertainty_note = (
                "unassessed: missing locus coverage across malignant cells"
                if summary.assessment_status == "unassessed"
                else (
                    "low per-cell detection power; descriptive only"
                    if summary.assessment_status == "low_power_uncertain"
                    else "descriptive expressed-allele count (separate from DNA CCF)"
                )
            )
            target_evidence.append({
                "target_id": summary.target_id,
                "gene_name": summary.gene_name or summary.target_id,
                "target_kind": "mutation",
                "timepoint": contract.timepoint,
                "specimen_id": contract.specimen_id,
                "assay": contract.vaxrank_assay_label,
                "sorted_fraction": contract.sorted_fraction,
                "region_id": contract.region_id,
                "library_id": lib_id,
                "timepoint_order": contract.timepoint_order,
                "estimation_level": est_level,
                "used_in_ranking": False,
                "expressing_malignant_cells": (
                    summary.alt_positive_malignant_cells if summary.callable_malignant_cells > 0 else None
                ),
                "evaluable_malignant_cells": summary.callable_malignant_cells,
                "detection_power": summary.detection_power,
                "ci_lower": summary.expressed_fraction_ci_lower,
                "ci_upper": summary.expressed_fraction_ci_upper,
                "uncertainty_note": uncertainty_note,
                "malignant_subclusters_supporting": (
                    summary.n_expressing_subclusters if summary.n_powered_subclusters > 0 else None
                ),
                "malignant_subclusters_total": (
                    summary.n_powered_subclusters if summary.n_powered_subclusters > 0 else None
                ),
                "subcluster_pseudobulk_values": sub_pb_vals,
                "subcluster_pseudobulk_unit": "molecule_vaf" if sub_pb_vals else "",
                "paralog_ambiguous": False,
                "multimapping_ambiguous": False,
                "ambiguity_notes": notes,
                "shared_product_genes": [],
                "whole_gene_expressing_cells": None,
                "exact_alt_supporting_cells": (
                    summary.alt_positive_malignant_cells if summary.callable_malignant_cells > 0 else None
                ),
                "exact_alt_evaluable_cells": summary.callable_malignant_cells,
                "long_read_resolution": "barcoded_single_cell_molecule",
                "long_read_reads": summary.pseudobulk_total_reads,
                "long_read_molecules": total_lr_molecules,
                "long_read_barcodes": summary.total_barcodes_with_molecules,
                "long_read_malignant_cells": summary.callable_malignant_cells,
                "physical_regions_positive": None,
                "physical_regions_assessed": None,
            })

    return {
        "schema": VAXRANK_TUMOR_SINGLE_CELL_SCHEMA,
        "patient_id": report.patient_id,
        "expected_visits": visits,
        "archived_scope_note": DNA_CCF_SEPARATION_NOTE,
        "limitations": [DNA_CCF_SEPARATION_NOTE],
        "inventory": inventory,
        "malignant_assignments": malignant_assignments,
        "target_evidence": target_evidence,
        "design_comparison": None,
    }
