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

"""Specimen-scoped purity and longitudinal observation export to Vaxrank (#38).

Reuses Magnetar's ``openvax2.purity_evidence.v1`` contract (:mod:`magnetar.purity`)
and Vaxrank's ``AssayObservation`` / repeatable canonical ``--clonality-input``
contracts to export committed, identity-verified multi-region and multi-visit
evidence offline without external dependencies.

Core invariants:
1. Strict join identity across patient, reference build, normalized target,
   explicitly ordered timepoint, anatomic site/region, specimen, aliquot,
   sorted fraction, library, matched normal, and pipeline group. Unknown or
   cross-patient identity matches are refused.
2. Only committed evidence carrying run receipts is consumed.
3. Discordant same-aliquot estimates are retained verbatim and require an
   explicit resolution rather than silent averaging. RNA purity proxies stay
   strictly opt-in (``allow_rna_proxy=False`` by default).
4. Technical reruns of the same molecules collapse without double-counting
   while preserving distinct libraries, matched normals, sorted fractions, and
   biological samples.
5. Multi-region observations within a visit aggregate symmetrically, visits are
   ordered explicitly, purity is never averaged across visits, and an absent
   VCF entry can never demonstrate biological absence (``unassessed``, never
   ``assessed_below_threshold``).
6. Ingestion partitions per specimen with bounded external k-way sorted merges
   that are bit-for-bit equivalent to a serial in-memory reference pass.
"""

from __future__ import annotations

import csv
import heapq
import itertools
import json
import math
import re
import tempfile
import time
import tracemalloc
from collections import defaultdict
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from .consensus import normalize_allele
from .purity import (
    DEFAULT_DNA_METHOD_PRECEDENCE,
    PurityEstimate,
    PurityEvidenceRecord,
    PuritySelectionResult,
    SpecimenIdentity,
    detect_purity_conflicts,
    load_purity_evidence_record,
    save_purity_evidence_record,
    select_purity_for_dna_ccf,
)

LONGITUDINAL_OBSERVATIONS_SCHEMA = "magnetar.longitudinal_observations.v1"
SCOPED_CLONALITY_INPUT_SCHEMA = "magnetar.scoped_clonality_input.v1"
LONGITUDINAL_SCHEMA_VERSION = 1
VAXRANK_COMPATIBLE_MIN_VERSION = "3.140.1"

OBS_STATE_DETECTED = "detected"
OBS_STATE_BELOW_THRESHOLD = "assessed_below_threshold"
OBS_STATE_UNASSESSED = "unassessed"
OBS_STATE_DISCORDANT = "discordant"

VALID_OBS_STATES: frozenset[str] = frozenset({
    OBS_STATE_DETECTED,
    OBS_STATE_BELOW_THRESHOLD,
    OBS_STATE_UNASSESSED,
    OBS_STATE_DISCORDANT,
})

# Matches Vaxrank's UNSORTED_FRACTIONS plus Magnetar's "unsorted_bulk" alias.
UNSORTED_FRACTION_ALIASES: frozenset[str] = frozenset({
    "unsorted",
    "unsorted_bulk",
    "bulk",
    "whole",
    "whole_tumor",
})

UNKNOWN_IDENTITY_TOKENS: frozenset[str] = frozenset({
    "",
    "unknown",
    "unspecified",
    "na",
    "n/a",
    "nan",
    "none",
    "null",
    ".",
    "?",
    "tbd",
})

VALID_TARGET_RESOLUTIONS: frozenset[str] = frozenset({
    "allele",
    "variant",
    "sv",
    "fusion",
    "gene",
    "transcript",
    "isoform",
    "exact_window",
    "shared_sequence",
    "allele_or_junction",
    "viral_transcript",
    "mt_transcript",
})

VALID_PURITY_RESOLUTION_POLICIES: frozenset[str] = frozenset({
    "fail_unresolved",
    "explicit_estimate_id",
    "precedence",
})

VALID_QC_STATUSES: frozenset[str] = frozenset({"pass", "warn", "fail", "unassessed", "unknown"})
MITOCHONDRIAL_CONTIGS: frozenset[str] = frozenset({"MT", "CHRM", "CHRMT", "M", "MITO", "CHRMITO"})
DNA_ASSAYS: frozenset[str] = frozenset({
    "bulk_dna",
    "dna",
    "dna_wgs",
    "dna_wes",
    "dna_targeted_panel",
    "dna_long_read",
})
DEFAULT_MIN_DNA_DEPTH = 20.0
DEFAULT_MIN_SCRNA_POWER = 0.50

_REF_BUILD_ALIASES: dict[str, str] = {
    "grch38": "GRCh38",
    "hg38": "GRCh38",
    "b38": "GRCh38",
    "grch37": "GRCh37",
    "hg19": "GRCh37",
    "b37": "GRCh37",
    "chm13": "T2T-CHM13",
    "t2t-chm13": "T2T-CHM13",
    "t2t": "T2T-CHM13",
    "grcm38": "GRCm38",
    "mm10": "GRCm38",
    "grcm39": "GRCm39",
    "mm39": "GRCm39",
    "canfam3": "CanFam3.1",
    "canfam3.1": "CanFam3.1",
    "canfam4": "CanFam4",
}

_ENSEMBL_NUM_VER_RE = re.compile(r"^(ENS[A-Z0-9]*?)\.\d+(?=$|_)", re.IGNORECASE)
_VARIANT_COLON_RE = re.compile(r"^([^:\s]+):(\d+):([A-Za-z*<>\[\].]+)(?::|>)([A-Za-z*<>\[\].]+)$")
_SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


class LongitudinalIdentityError(ValueError):
    """Raised when a required identity field is missing, unknown, or malformed."""


class CrossPatientError(LongitudinalIdentityError):
    """Raised when evidence from multiple patients is mixed."""


class ReferenceBuildMismatchError(LongitudinalIdentityError):
    """Raised when evidence spans incompatible reference genome builds."""


class UncommittedEvidenceError(ValueError):
    """Raised when uncommitted or unverified evidence is presented for export."""


class UnresolvedDiscordanceError(ValueError):
    """Raised when discordant same-aliquot estimates lack an explicit resolution."""


def _require_identity(value: Any, *, field_name: str) -> str:
    text = str(value or "").strip()
    if text.lower() in UNKNOWN_IDENTITY_TOKENS:
        raise LongitudinalIdentityError(
            f"Refusing unknown or missing identity value for {field_name!r}: {value!r}"
        )
    return text


def _opt_str(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text if text else None


def _opt_float(value: Any, *, field_name: str) -> float | None:
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        raise TypeError(f"{field_name} must be a finite number, not bool")
    try:
        num = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} must be a finite float, got {value!r}") from exc
    if not math.isfinite(num):
        raise ValueError(f"{field_name} must be finite, got {value!r}")
    return num


def _opt_int(value: Any, *, field_name: str) -> int | None:
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        raise TypeError(f"{field_name} must be an integer, not bool")
    if isinstance(value, int):
        return value
    num = _opt_float(value, field_name=field_name)
    if num is None:
        return None
    if not float(num).is_integer():
        raise ValueError(f"{field_name} must be an integer, got {value!r}")
    return int(num)


def _str_tuple(values: Sequence[Any] | None) -> tuple[str, ...]:
    if not values:
        return ()
    if isinstance(values, (str, bytes)):
        parts = [p.strip() for p in str(values).split(";") if p.strip()]
        return tuple(dict.fromkeys(parts))
    out: list[str] = []
    seen: set[str] = set()
    for item in values:
        tok = str(item or "").strip()
        if tok and tok not in seen:
            seen.add(tok)
            out.append(tok)
    return tuple(out)


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def normalize_reference_build(value: Any) -> str:
    """Normalize reference genome assembly names and reject unknown builds."""
    raw = _require_identity(value, field_name="reference_build")
    return _REF_BUILD_ALIASES.get(raw.lower(), raw)


def normalize_sorted_fraction(value: Any) -> str:
    """Normalize sorted/enrichment fraction labels for Vaxrank compatibility.

    Maps unsorted aliases (including ``unsorted_bulk``) to ``"unsorted"`` so
    Vaxrank never confuses unsorted bulk tissue with an enriched fraction,
    while preserving distinct sorted fractions (e.g. ``"epcam_flow_sorted_tumor"``).
    """
    raw = _require_identity(value, field_name="sorted_fraction")
    low = raw.lower()
    if low in UNSORTED_FRACTION_ALIASES:
        return "unsorted"
    return low


def is_enriched_fraction(sorted_fraction: str) -> bool:
    """Return True when ``sorted_fraction`` represents an enriched/sorted subpopulation."""
    return str(sorted_fraction or "").strip().lower() not in (UNSORTED_FRACTION_ALIASES | {""})


def normalize_contig_for_vaxrank(contig: str) -> str:
    """Normalize contig names to Vaxrank's canonical key format (no ``chr`` prefix)."""
    raw = str(contig or "").strip()
    if not raw:
        raise LongitudinalIdentityError("Refusing empty contig")
    body = raw[3:] if raw.lower().startswith("chr") else raw
    up = body.upper()
    if up in ("M", "MT"):
        return "MT"
    return up


def is_mitochondrial_contig(contig: str | None) -> bool:
    if not contig:
        return False
    raw = str(contig).strip().upper()
    body = raw.removeprefix("CHR")
    return raw in MITOCHONDRIAL_CONTIGS or body in MITOCHONDRIAL_CONTIGS


def normalize_genomic_target(contig: str, position: int, ref: str, alt: str) -> tuple[str, str, int, str, str]:
    """Normalize a genomic SNV/indel to Vaxrank's minimal ``CONTIG:POS:REF:ALT`` target key."""
    norm_c = normalize_contig_for_vaxrank(contig)
    n_chrom, n_pos, n_ref, n_alt = normalize_allele(norm_c, int(position), str(ref), str(alt))
    if n_pos <= 0 or not n_ref or not n_alt:
        raise LongitudinalIdentityError(
            f"Invalid genomic target coordinates: {contig}:{position}:{ref}:{alt}"
        )
    return f"{n_chrom}:{n_pos}:{n_ref}:{n_alt}", n_chrom, n_pos, n_ref, n_alt


def normalize_target_id(
    target_id: str,
    *,
    target_resolution: str = "allele",
    contig: str | None = None,
    position: int | None = None,
    ref: str | None = None,
    alt: str | None = None,
) -> tuple[str, str | None, int | None, str | None, str | None]:
    """Normalize a target identifier according to its biological resolution."""
    res = str(target_resolution or "allele").strip().lower()
    if res not in VALID_TARGET_RESOLUTIONS:
        raise LongitudinalIdentityError(
            f"Unsupported target_resolution {target_resolution!r}; expected one of {sorted(VALID_TARGET_RESOLUTIONS)}"
        )
    if contig and position is not None and ref and alt:
        norm_id, n_chrom, n_pos, n_ref, n_alt = normalize_genomic_target(contig, position, ref, alt)
        return norm_id, n_chrom, n_pos, n_ref, n_alt

    raw_id = _require_identity(target_id, field_name="target_id")
    if res in ("allele", "variant"):
        match = _VARIANT_COLON_RE.match(raw_id)
        if match:
            m_chrom, m_pos, m_ref, m_alt = match.groups()
            norm_id, n_chrom, n_pos, n_ref, n_alt = normalize_genomic_target(
                m_chrom, int(m_pos), m_ref, m_alt
            )
            return norm_id, n_chrom, n_pos, n_ref, n_alt
    if res == "gene":
        cleaned = raw_id.upper()
        if cleaned.startswith("ENS"):
            cleaned = _ENSEMBL_NUM_VER_RE.sub(r"\1", cleaned)
        return cleaned, contig, position, ref, alt
    if res in ("exact_window", "shared_sequence"):
        return raw_id.upper(), contig, position, ref, alt
    return raw_id, contig, position, ref, alt


def compute_binomial_detection_power(
    depth: int | None,
    *,
    target_vaf: float = 0.05,
    min_alt_reads: int = 2,
) -> float | None:
    """Compute exact binomial detection power ``P(X >= min_alt_reads | n=depth, p=target_vaf)``."""
    if depth is None:
        return None
    n = int(depth)
    if n < 0:
        raise ValueError(f"depth must be >= 0; got {depth!r}")
    if not (0.0 < target_vaf <= 1.0):
        raise ValueError(f"target_vaf must be in (0.0, 1.0]; got {target_vaf!r}")
    if min_alt_reads <= 0:
        return 1.0
    if n < min_alt_reads:
        return 0.0
    if target_vaf >= 1.0:
        return 1.0
    log_p = math.log(target_vaf)
    log_q = math.log1p(-target_vaf)
    log_n_fact = math.lgamma(n + 1)
    miss_prob = 0.0
    for k in range(min_alt_reads):
        log_term = (
            log_n_fact
            - math.lgamma(k + 1)
            - math.lgamma(n - k + 1)
            + k * log_p
            + (n - k) * log_q
        )
        miss_prob += math.exp(log_term)
    return round(_clamp01(1.0 - miss_prob), 6)


def _estimate_direct_nuclear_ccf(
    *,
    alt_reads: int,
    total_depth: int,
    purity: float,
    purity_interval: tuple[float, float] | None = None,
    cn_total: float = 2.0,
    cn_normal: float = 2.0,
    multiplicity: float = 1.0,
    clonal_threshold: float = 0.85,
    grid_points: int = 201,
    seq_error_rate: float = 1e-3,
) -> tuple[float, float, float, float]:
    """Direct Binomial grid CCF posterior (point mean, 95% CI low/high, clonal prob)."""
    def _posterior(p_val: float) -> tuple[float, float, float, float]:
        denom_cn = p_val * cn_total + (1.0 - p_val) * cn_normal
        grid = [i / (grid_points - 1) for i in range(grid_points)]
        log_liks: list[float] = []
        for ccf in grid:
            expected_p = (p_val * multiplicity * ccf) / denom_cn
            p_obs = max(seq_error_rate, min(1.0 - seq_error_rate, expected_p))
            ll = alt_reads * math.log(p_obs) + (total_depth - alt_reads) * math.log(1.0 - p_obs)
            log_liks.append(ll)
        max_ll = max(log_liks)
        weights = [math.exp(ll - max_ll) for ll in log_liks]
        tot = sum(weights)
        post = [w / tot for w in weights]
        mean_ccf = sum(c * w for c, w in zip(grid, post, strict=True))
        clonal_p = sum(w for c, w in zip(grid, post, strict=True) if c >= clonal_threshold)
        cdf = 0.0
        lo = 0.0
        hi = 1.0
        found_lo = False
        for c, w in zip(grid, post, strict=True):
            cdf += w
            if not found_lo and cdf >= 0.025:
                lo = c
                found_lo = True
            if cdf >= 0.975:
                hi = c
                break
        return mean_ccf, lo, hi, clonal_p

    mean_pt, lo_pt, hi_pt, cl_pt = _posterior(purity)
    if purity_interval is not None:
        p_lo, p_hi = purity_interval
        if p_lo > 0.0 and p_hi > 0.0:
            _, lo_a, hi_a, _ = _posterior(p_lo)
            _, lo_b, hi_b, _ = _posterior(p_hi)
            lo_pt = min(lo_pt, lo_a, lo_b)
            hi_pt = max(hi_pt, hi_a, hi_b)
    return (
        round(_clamp01(mean_pt), 4),
        round(_clamp01(lo_pt), 4),
        round(_clamp01(hi_pt), 4),
        round(_clamp01(cl_pt), 4),
    )


@dataclass(frozen=True)
class RunReceipt:
    """Committed execution receipt tying an evidence record to a verified run artifact."""

    run_id: str
    stage_id: str
    uri: str
    committed: bool = True
    sha256: str | None = None
    tool_name: str | None = None
    tool_version: str | None = None
    attempt_id: str | None = None
    generated_at: str | None = None
    status: str = "committed"

    def __post_init__(self) -> None:
        object.__setattr__(self, "run_id", _require_identity(self.run_id, field_name="run_receipt.run_id"))
        object.__setattr__(self, "stage_id", _require_identity(self.stage_id, field_name="run_receipt.stage_id"))
        object.__setattr__(self, "uri", _require_identity(self.uri, field_name="run_receipt.uri"))
        object.__setattr__(self, "committed", bool(self.committed))
        object.__setattr__(self, "sha256", _opt_str(self.sha256))
        object.__setattr__(self, "tool_name", _opt_str(self.tool_name))
        object.__setattr__(self, "tool_version", _opt_str(self.tool_version))
        object.__setattr__(self, "attempt_id", _opt_str(self.attempt_id))
        object.__setattr__(self, "generated_at", _opt_str(self.generated_at))
        status_norm = str(self.status or ("committed" if self.committed else "uncommitted")).strip().lower()
        object.__setattr__(self, "status", status_norm)

    @property
    def is_committed(self) -> bool:
        return self.committed and self.status in ("committed", "succeeded")

    def receipt_string(self) -> str:
        digest_or_uri = self.sha256 if self.sha256 else self.uri
        return f"{self.run_id}:{self.stage_id}:{digest_or_uri}"

    def sort_key(self) -> tuple[str, str, str, str]:
        return (self.generated_at or "", self.run_id, self.stage_id, self.attempt_id or "")

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "stage_id": self.stage_id,
            "uri": self.uri,
            "committed": self.committed,
            "sha256": self.sha256,
            "tool_name": self.tool_name,
            "tool_version": self.tool_version,
            "attempt_id": self.attempt_id,
            "generated_at": self.generated_at,
            "status": self.status,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RunReceipt:
        if not isinstance(data, Mapping):
            raise TypeError("run_receipt must be a mapping")
        return cls(
            run_id=str(data.get("run_id") or ""),
            stage_id=str(data.get("stage_id") or ""),
            uri=str(data.get("uri") or ""),
            committed=bool(data.get("committed", False)),
            sha256=_opt_str(data.get("sha256")),
            tool_name=_opt_str(data.get("tool_name")),
            tool_version=_opt_str(data.get("tool_version")),
            attempt_id=_opt_str(data.get("attempt_id")),
            generated_at=_opt_str(data.get("generated_at")),
            status=str(data.get("status") or ("committed" if data.get("committed") else "uncommitted")),
        )


@dataclass(frozen=True)
class SpecimenScope:
    """Full strict join identity for one specimen/aliquot/library/pipeline measurement."""

    patient_id: str
    reference_build: str
    timepoint_id: str
    timepoint_index: int
    region_id: str
    specimen_id: str
    aliquot_id: str
    library_id: str
    pipeline_group: str
    sorted_fraction: str = "unsorted"
    matched_normal_id: str | None = None
    biological_sample_id: str | None = None
    molecule_source_id: str | None = None

    def __post_init__(self) -> None:
        pid = _require_identity(self.patient_id, field_name="patient_id")
        ref = normalize_reference_build(self.reference_build)
        tp_id = _require_identity(self.timepoint_id, field_name="timepoint_id")
        tp_idx = _opt_int(self.timepoint_index, field_name="timepoint_index")
        if tp_idx is None:
            raise LongitudinalIdentityError("timepoint_index must be an explicit integer")
        reg = _require_identity(self.region_id, field_name="region_id")
        spec = _require_identity(self.specimen_id, field_name="specimen_id")
        alq = _require_identity(self.aliquot_id, field_name="aliquot_id")
        frac = normalize_sorted_fraction(self.sorted_fraction)
        lib = _require_identity(self.library_id, field_name="library_id")
        pg = _require_identity(self.pipeline_group, field_name="pipeline_group")

        norm_id = _opt_str(self.matched_normal_id)
        if norm_id is not None and norm_id.lower() in UNKNOWN_IDENTITY_TOKENS:
            raise LongitudinalIdentityError(
                f"Refusing unknown matched_normal_id value: {self.matched_normal_id!r}"
            )
        bio_id = _opt_str(self.biological_sample_id) or f"{spec}:{reg}:{tp_id}"
        mol_id = (
            _opt_str(self.molecule_source_id)
            or f"{spec}:{alq}:{frac}:{lib}:{norm_id or 'tumor_only'}"
        )

        object.__setattr__(self, "patient_id", pid)
        object.__setattr__(self, "reference_build", ref)
        object.__setattr__(self, "timepoint_id", tp_id)
        object.__setattr__(self, "timepoint_index", tp_idx)
        object.__setattr__(self, "region_id", reg)
        object.__setattr__(self, "specimen_id", spec)
        object.__setattr__(self, "aliquot_id", alq)
        object.__setattr__(self, "sorted_fraction", frac)
        object.__setattr__(self, "library_id", lib)
        object.__setattr__(self, "pipeline_group", pg)
        object.__setattr__(self, "matched_normal_id", norm_id)
        object.__setattr__(self, "biological_sample_id", bio_id)
        object.__setattr__(self, "molecule_source_id", mol_id)

    def specimen_partition_key(self) -> tuple[str, str, str]:
        return (self.patient_id, self.reference_build, self.specimen_id)

    def aliquot_join_key(self) -> tuple[str, str, str, str, str, str]:
        return (
            self.patient_id,
            self.specimen_id,
            self.aliquot_id,
            self.sorted_fraction,
            self.timepoint_id,
            self.region_id,
        )

    def specimen_visit_fraction_key(self) -> tuple[str, str, str, str, str]:
        return (
            self.patient_id,
            self.specimen_id,
            self.sorted_fraction,
            self.timepoint_id,
            self.region_id,
        )

    def to_purity_specimen(self) -> SpecimenIdentity:
        return SpecimenIdentity(
            specimen_id=self.specimen_id,
            aliquot_id=self.aliquot_id,
            fraction=self.sorted_fraction,
            collection_timepoint=self.timepoint_id,
            anatomic_region=self.region_id,
            patient_id=self.patient_id,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "patient_id": self.patient_id,
            "reference_build": self.reference_build,
            "timepoint_id": self.timepoint_id,
            "timepoint_index": self.timepoint_index,
            "region_id": self.region_id,
            "specimen_id": self.specimen_id,
            "aliquot_id": self.aliquot_id,
            "sorted_fraction": self.sorted_fraction,
            "library_id": self.library_id,
            "pipeline_group": self.pipeline_group,
            "matched_normal_id": self.matched_normal_id,
            "biological_sample_id": self.biological_sample_id,
            "molecule_source_id": self.molecule_source_id,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SpecimenScope:
        if not isinstance(data, Mapping):
            raise TypeError("scope must be a mapping")
        return cls(
            patient_id=str(data.get("patient_id") or ""),
            reference_build=str(data.get("reference_build") or ""),
            timepoint_id=str(data.get("timepoint_id") or ""),
            timepoint_index=int(data["timepoint_index"]) if data.get("timepoint_index") is not None else -1,
            region_id=str(data.get("region_id") or ""),
            specimen_id=str(data.get("specimen_id") or ""),
            aliquot_id=str(data.get("aliquot_id") or ""),
            sorted_fraction=str(data.get("sorted_fraction") or "unsorted"),
            library_id=str(data.get("library_id") or ""),
            pipeline_group=str(data.get("pipeline_group") or ""),
            matched_normal_id=_opt_str(data.get("matched_normal_id")),
            biological_sample_id=_opt_str(data.get("biological_sample_id")),
            molecule_source_id=_opt_str(data.get("molecule_source_id")),
        )


@dataclass(frozen=True)
class PurityResolution:
    """Explicit resolution policy for discordant same-aliquot purity or RNA proxy opt-in."""

    policy: str = "fail_unresolved"
    selected_estimate_id: str | None = None
    preferred_dna_methods: tuple[str, ...] = DEFAULT_DNA_METHOD_PRECEDENCE
    allow_rna_proxy: bool = False
    reason: str = ""
    resolved_by: str | None = None
    discordance_threshold: float = 0.15

    def __post_init__(self) -> None:
        pol = str(self.policy or "fail_unresolved").strip().lower()
        if pol not in VALID_PURITY_RESOLUTION_POLICIES:
            raise ValueError(
                f"PurityResolution.policy must be one of {sorted(VALID_PURITY_RESOLUTION_POLICIES)}; got {self.policy!r}"
            )
        sel_id = _opt_str(self.selected_estimate_id)
        reason_clean = str(self.reason or "").strip()
        if pol == "explicit_estimate_id":
            if not sel_id:
                raise ValueError("PurityResolution(policy='explicit_estimate_id') requires selected_estimate_id")
            if not reason_clean:
                raise ValueError("PurityResolution(policy='explicit_estimate_id') requires a non-empty reason")
        if pol == "precedence" and not reason_clean:
            raise ValueError("PurityResolution(policy='precedence') requires a non-empty reason")
        thresh = _opt_float(self.discordance_threshold, field_name="discordance_threshold")
        if thresh is None or not (0.0 < thresh <= 1.0):
            raise ValueError(f"discordance_threshold must be in (0.0, 1.0]; got {self.discordance_threshold!r}")
        object.__setattr__(self, "policy", pol)
        object.__setattr__(self, "selected_estimate_id", sel_id)
        object.__setattr__(
            self,
            "preferred_dna_methods",
            tuple(str(m).strip().lower() for m in self.preferred_dna_methods if str(m).strip()),
        )
        object.__setattr__(self, "allow_rna_proxy", bool(self.allow_rna_proxy))
        object.__setattr__(self, "reason", reason_clean)
        object.__setattr__(self, "resolved_by", _opt_str(self.resolved_by))
        object.__setattr__(self, "discordance_threshold", thresh)

    def to_dict(self) -> dict[str, Any]:
        return {
            "policy": self.policy,
            "selected_estimate_id": self.selected_estimate_id,
            "preferred_dna_methods": list(self.preferred_dna_methods),
            "allow_rna_proxy": self.allow_rna_proxy,
            "reason": self.reason,
            "resolved_by": self.resolved_by,
            "discordance_threshold": self.discordance_threshold,
        }


@dataclass(frozen=True)
class DiscordantEstimate:
    """Explicit record of discordant same-aliquot purity estimates or rerun observations."""

    kind: str
    patient_id: str
    specimen_id: str
    aliquot_id: str
    sorted_fraction: str
    timepoint_id: str
    region_id: str
    target_id: str | None = None
    competing_ids: tuple[str, ...] = field(default_factory=tuple)
    competing_values: tuple[dict[str, Any], ...] = field(default_factory=tuple)
    max_difference: float | None = None
    resolved: bool = False
    resolution_policy: str | None = None
    selected_id: str | None = None
    resolution_reason: str | None = None
    resolved_by: str | None = None
    summary: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "patient_id": self.patient_id,
            "specimen_id": self.specimen_id,
            "aliquot_id": self.aliquot_id,
            "sorted_fraction": self.sorted_fraction,
            "timepoint_id": self.timepoint_id,
            "region_id": self.region_id,
            "target_id": self.target_id,
            "competing_ids": list(self.competing_ids),
            "competing_values": [dict(v) for v in self.competing_values],
            "max_difference": self.max_difference,
            "resolved": self.resolved,
            "resolution_policy": self.resolution_policy,
            "selected_id": self.selected_id,
            "resolution_reason": self.resolution_reason,
            "resolved_by": self.resolved_by,
            "summary": self.summary,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> DiscordantEstimate:
        return cls(
            kind=str(data.get("kind") or ""),
            patient_id=str(data.get("patient_id") or ""),
            specimen_id=str(data.get("specimen_id") or ""),
            aliquot_id=str(data.get("aliquot_id") or ""),
            sorted_fraction=str(data.get("sorted_fraction") or ""),
            timepoint_id=str(data.get("timepoint_id") or ""),
            region_id=str(data.get("region_id") or ""),
            target_id=_opt_str(data.get("target_id")),
            competing_ids=_str_tuple(data.get("competing_ids")),
            competing_values=tuple(dict(v) for v in (data.get("competing_values") or ())),
            max_difference=_opt_float(data.get("max_difference"), field_name="max_difference"),
            resolved=bool(data.get("resolved", False)),
            resolution_policy=_opt_str(data.get("resolution_policy")),
            selected_id=_opt_str(data.get("selected_id")),
            resolution_reason=_opt_str(data.get("resolution_reason")),
            resolved_by=_opt_str(data.get("resolved_by")),
            summary=str(data.get("summary") or ""),
        )


@dataclass(frozen=True)
class LongitudinalEvidenceItem:
    """One committed, specimen/aliquot/library-scoped measurement ready for export."""

    scope: SpecimenScope
    target_id: str
    run_receipt: RunReceipt
    assay: str = "bulk_dna"
    target_resolution: str = "allele"
    antigen_kind: str = "mutation"
    measurement_type: str = "dna_ccf"
    unit: str = "fraction"
    contig: str | None = None
    position: int | None = None
    ref: str | None = None
    alt: str | None = None
    ref_count: int | None = None
    alt_count: int | None = None
    depth: int | None = None
    value: float | None = None
    numerator: float | None = None
    denominator: float | None = None
    detection_power: float | None = None
    coverage_or_power: float | None = None
    minimum_power: float | None = None
    adequately_powered: bool | None = None
    threshold: float | None = None
    ci_lower: float | None = None
    ci_upper: float | None = None
    interval_type: str | None = None
    is_calibrated_ci: bool = False
    clonal_probability: float | None = None
    multiplicity: float | None = None
    local_cn_total: float | None = None
    local_cn_minor: float | None = None
    cluster_id: str | None = None
    source_tool: str = "canonical"
    compartment: str | None = None
    mt_heteroplasmy_tumor: float | None = None
    mt_heteroplasmy_normal: float | None = None
    vcf_only_absent: bool = False
    explicit_state: str = ""
    qc_status: str = "pass"
    qc_flags: tuple[str, ...] = field(default_factory=tuple)
    uncertainty_notes: tuple[str, ...] = field(default_factory=tuple)
    scrna_clonality: float | None = None
    scrna_power: float | None = None
    scrna_platform: str | None = None
    scrna_level: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.scope, SpecimenScope):
            raise TypeError("scope must be a SpecimenScope")
        if not isinstance(self.run_receipt, RunReceipt):
            raise TypeError("run_receipt must be a RunReceipt")

        assay_norm = _require_identity(self.assay, field_name="assay").lower()
        res_norm = str(self.target_resolution or "allele").strip().lower()
        pos_i = _opt_int(self.position, field_name="position")
        norm_tid, norm_c, norm_p, norm_r, norm_a = normalize_target_id(
            self.target_id,
            target_resolution=res_norm,
            contig=_opt_str(self.contig),
            position=pos_i,
            ref=_opt_str(self.ref),
            alt=_opt_str(self.alt),
        )
        mtype = _require_identity(self.measurement_type, field_name="measurement_type")
        unit_norm = str(self.unit or "").strip()
        kind_norm = str(self.antigen_kind or "mutation").strip().lower()

        ref_c = _opt_int(self.ref_count, field_name="ref_count")
        alt_c = _opt_int(self.alt_count, field_name="alt_count")
        dep = _opt_int(self.depth, field_name="depth")
        if ref_c is not None and ref_c < 0:
            raise ValueError(f"ref_count must be >= 0; got {ref_c}")
        if alt_c is not None and alt_c < 0:
            raise ValueError(f"alt_count must be >= 0; got {alt_c}")
        if dep is not None and dep < 0:
            raise ValueError(f"depth must be >= 0; got {dep}")
        if dep is None and ref_c is not None and alt_c is not None:
            dep = ref_c + alt_c
        if ref_c is None and dep is not None and alt_c is not None and dep >= alt_c:
            ref_c = dep - alt_c

        val = _opt_float(self.value, field_name="value")
        num = _opt_float(self.numerator, field_name="numerator")
        den = _opt_float(self.denominator, field_name="denominator")
        if num is None and alt_c is not None:
            num = float(alt_c)
        if den is None and dep is not None:
            den = float(dep)

        dpow = _opt_float(self.detection_power, field_name="detection_power")
        if dpow is not None and not (0.0 <= dpow <= 1.0):
            raise ValueError(f"detection_power must be in [0.0, 1.0]; got {dpow}")
        cov_pow = _opt_float(self.coverage_or_power, field_name="coverage_or_power")
        min_pow = _opt_float(self.minimum_power, field_name="minimum_power")
        thresh = _opt_float(self.threshold, field_name="threshold")
        ci_lo = _opt_float(self.ci_lower, field_name="ci_lower")
        ci_hi = _opt_float(self.ci_upper, field_name="ci_upper")
        if ci_lo is not None and ci_hi is not None and ci_lo > ci_hi + 1e-9:
            raise ValueError(f"ci_lower ({ci_lo}) cannot exceed ci_upper ({ci_hi})")

        exp_state = str(self.explicit_state or "").strip().lower()
        if exp_state and exp_state not in VALID_OBS_STATES:
            raise ValueError(f"explicit_state must be one of {sorted(VALID_OBS_STATES)}; got {self.explicit_state!r}")

        qc_st = str(self.qc_status or "pass").strip().lower()
        if qc_st not in VALID_QC_STATUSES:
            raise ValueError(f"qc_status must be one of {sorted(VALID_QC_STATUSES)}; got {self.qc_status!r}")

        comp = _opt_str(self.compartment)
        if comp is None:
            comp = "mitochondrial" if is_mitochondrial_contig(norm_c) else "nuclear"
        else:
            comp = comp.lower()

        if comp == "mitochondrial" and mtype == "dna_ccf":
            mtype = "heteroplasmy"

        meta_clean = dict(self.metadata) if self.metadata else {}
        json.dumps(meta_clean)

        object.__setattr__(self, "target_id", norm_tid)
        object.__setattr__(self, "assay", assay_norm)
        object.__setattr__(self, "target_resolution", res_norm)
        object.__setattr__(self, "antigen_kind", kind_norm)
        object.__setattr__(self, "measurement_type", mtype)
        object.__setattr__(self, "unit", unit_norm)
        object.__setattr__(self, "contig", norm_c)
        object.__setattr__(self, "position", norm_p)
        object.__setattr__(self, "ref", norm_r)
        object.__setattr__(self, "alt", norm_a)
        object.__setattr__(self, "ref_count", ref_c)
        object.__setattr__(self, "alt_count", alt_c)
        object.__setattr__(self, "depth", dep)
        object.__setattr__(self, "value", val)
        object.__setattr__(self, "numerator", num)
        object.__setattr__(self, "denominator", den)
        object.__setattr__(self, "detection_power", dpow)
        object.__setattr__(self, "coverage_or_power", cov_pow)
        object.__setattr__(self, "minimum_power", min_pow)
        object.__setattr__(self, "threshold", thresh)
        object.__setattr__(self, "ci_lower", ci_lo)
        object.__setattr__(self, "ci_upper", ci_hi)
        object.__setattr__(self, "interval_type", _opt_str(self.interval_type))
        object.__setattr__(self, "is_calibrated_ci", bool(self.is_calibrated_ci))
        object.__setattr__(self, "clonal_probability", _opt_float(self.clonal_probability, field_name="clonal_probability"))
        object.__setattr__(self, "multiplicity", _opt_float(self.multiplicity, field_name="multiplicity"))
        object.__setattr__(self, "local_cn_total", _opt_float(self.local_cn_total, field_name="local_cn_total"))
        object.__setattr__(self, "local_cn_minor", _opt_float(self.local_cn_minor, field_name="local_cn_minor"))
        object.__setattr__(self, "cluster_id", _opt_str(self.cluster_id))
        object.__setattr__(self, "source_tool", str(self.source_tool or "canonical").strip().lower())
        object.__setattr__(self, "compartment", comp)
        object.__setattr__(self, "mt_heteroplasmy_tumor", _opt_float(self.mt_heteroplasmy_tumor, field_name="mt_heteroplasmy_tumor"))
        object.__setattr__(self, "mt_heteroplasmy_normal", _opt_float(self.mt_heteroplasmy_normal, field_name="mt_heteroplasmy_normal"))
        object.__setattr__(self, "vcf_only_absent", bool(self.vcf_only_absent))
        object.__setattr__(self, "explicit_state", exp_state)
        object.__setattr__(self, "qc_status", qc_st)
        object.__setattr__(self, "qc_flags", _str_tuple(self.qc_flags))
        object.__setattr__(self, "uncertainty_notes", _str_tuple(self.uncertainty_notes))
        object.__setattr__(self, "scrna_clonality", _opt_float(self.scrna_clonality, field_name="scrna_clonality"))
        object.__setattr__(self, "scrna_power", _opt_float(self.scrna_power, field_name="scrna_power"))
        object.__setattr__(self, "scrna_platform", _opt_str(self.scrna_platform))
        object.__setattr__(self, "scrna_level", _opt_str(self.scrna_level))
        object.__setattr__(self, "metadata", meta_clean)

    def rerun_collapse_key(self) -> tuple[Any, ...]:
        """Key identifying technical reruns of the exact same molecules & pipeline."""
        return (
            self.target_id,
            self.target_resolution,
            self.assay,
            self.measurement_type,
            self.unit,
            self.scope.timepoint_index,
            self.scope.timepoint_id,
            self.scope.region_id,
            self.scope.specimen_id,
            self.scope.aliquot_id,
            self.scope.sorted_fraction,
            self.scope.library_id,
            self.scope.matched_normal_id or "",
            self.scope.pipeline_group,
            self.scope.molecule_source_id or "",
        )

    def merge_sort_key(self) -> tuple[Any, ...]:
        """Total deterministic sort key used across bounded external k-way merges."""
        return (
            *self.rerun_collapse_key(),
            *self.run_receipt.sort_key(),
            self.run_receipt.uri,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "scope": self.scope.to_dict(),
            "target_id": self.target_id,
            "run_receipt": self.run_receipt.to_dict(),
            "assay": self.assay,
            "target_resolution": self.target_resolution,
            "antigen_kind": self.antigen_kind,
            "measurement_type": self.measurement_type,
            "unit": self.unit,
            "contig": self.contig,
            "position": self.position,
            "ref": self.ref,
            "alt": self.alt,
            "ref_count": self.ref_count,
            "alt_count": self.alt_count,
            "depth": self.depth,
            "value": self.value,
            "numerator": self.numerator,
            "denominator": self.denominator,
            "detection_power": self.detection_power,
            "coverage_or_power": self.coverage_or_power,
            "minimum_power": self.minimum_power,
            "adequately_powered": self.adequately_powered,
            "threshold": self.threshold,
            "ci_lower": self.ci_lower,
            "ci_upper": self.ci_upper,
            "interval_type": self.interval_type,
            "is_calibrated_ci": self.is_calibrated_ci,
            "clonal_probability": self.clonal_probability,
            "multiplicity": self.multiplicity,
            "local_cn_total": self.local_cn_total,
            "local_cn_minor": self.local_cn_minor,
            "cluster_id": self.cluster_id,
            "source_tool": self.source_tool,
            "compartment": self.compartment,
            "mt_heteroplasmy_tumor": self.mt_heteroplasmy_tumor,
            "mt_heteroplasmy_normal": self.mt_heteroplasmy_normal,
            "vcf_only_absent": self.vcf_only_absent,
            "explicit_state": self.explicit_state,
            "qc_status": self.qc_status,
            "qc_flags": list(self.qc_flags),
            "uncertainty_notes": list(self.uncertainty_notes),
            "scrna_clonality": self.scrna_clonality,
            "scrna_power": self.scrna_power,
            "scrna_platform": self.scrna_platform,
            "scrna_level": self.scrna_level,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> LongitudinalEvidenceItem:
        return cls(
            scope=SpecimenScope.from_dict(data["scope"]),
            target_id=str(data.get("target_id") or ""),
            run_receipt=RunReceipt.from_dict(data["run_receipt"]),
            assay=str(data.get("assay") or "bulk_dna"),
            target_resolution=str(data.get("target_resolution") or "allele"),
            antigen_kind=str(data.get("antigen_kind") or "mutation"),
            measurement_type=str(data.get("measurement_type") or "dna_ccf"),
            unit=str(data.get("unit") or "fraction"),
            contig=_opt_str(data.get("contig")),
            position=_opt_int(data.get("position"), field_name="position"),
            ref=_opt_str(data.get("ref")),
            alt=_opt_str(data.get("alt")),
            ref_count=_opt_int(data.get("ref_count"), field_name="ref_count"),
            alt_count=_opt_int(data.get("alt_count"), field_name="alt_count"),
            depth=_opt_int(data.get("depth"), field_name="depth"),
            value=_opt_float(data.get("value"), field_name="value"),
            numerator=_opt_float(data.get("numerator"), field_name="numerator"),
            denominator=_opt_float(data.get("denominator"), field_name="denominator"),
            detection_power=_opt_float(data.get("detection_power"), field_name="detection_power"),
            coverage_or_power=_opt_float(data.get("coverage_or_power"), field_name="coverage_or_power"),
            minimum_power=_opt_float(data.get("minimum_power"), field_name="minimum_power"),
            adequately_powered=data.get("adequately_powered"),
            threshold=_opt_float(data.get("threshold"), field_name="threshold"),
            ci_lower=_opt_float(data.get("ci_lower"), field_name="ci_lower"),
            ci_upper=_opt_float(data.get("ci_upper"), field_name="ci_upper"),
            interval_type=_opt_str(data.get("interval_type")),
            is_calibrated_ci=bool(data.get("is_calibrated_ci", False)),
            clonal_probability=_opt_float(data.get("clonal_probability"), field_name="clonal_probability"),
            multiplicity=_opt_float(data.get("multiplicity"), field_name="multiplicity"),
            local_cn_total=_opt_float(data.get("local_cn_total"), field_name="local_cn_total"),
            local_cn_minor=_opt_float(data.get("local_cn_minor"), field_name="local_cn_minor"),
            cluster_id=_opt_str(data.get("cluster_id")),
            source_tool=str(data.get("source_tool") or "canonical"),
            compartment=_opt_str(data.get("compartment")),
            mt_heteroplasmy_tumor=_opt_float(data.get("mt_heteroplasmy_tumor"), field_name="mt_heteroplasmy_tumor"),
            mt_heteroplasmy_normal=_opt_float(data.get("mt_heteroplasmy_normal"), field_name="mt_heteroplasmy_normal"),
            vcf_only_absent=bool(data.get("vcf_only_absent", False)),
            explicit_state=str(data.get("explicit_state") or ""),
            qc_status=str(data.get("qc_status") or "pass"),
            qc_flags=_str_tuple(data.get("qc_flags")),
            uncertainty_notes=_str_tuple(data.get("uncertainty_notes")),
            scrna_clonality=_opt_float(data.get("scrna_clonality"), field_name="scrna_clonality"),
            scrna_power=_opt_float(data.get("scrna_power"), field_name="scrna_power"),
            scrna_platform=_opt_str(data.get("scrna_platform")),
            scrna_level=_opt_str(data.get("scrna_level")),
            metadata=dict(data.get("metadata") or {}),
        )


@dataclass(frozen=True)
class IngestionMetrics:
    """Throughput, memory, and merge-structure metrics for partitioned vs. serial ingestion."""

    mode: str
    items_ingested: int
    items_emitted: int
    reruns_collapsed: int
    uncommitted_rejected: int
    specimen_partitions: int
    spill_files_created: int
    merge_passes: int
    max_buffer_items: int
    max_merge_fanin: int
    elapsed_seconds: float
    throughput_items_per_sec: float
    peak_memory_bytes: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "items_ingested": self.items_ingested,
            "items_emitted": self.items_emitted,
            "reruns_collapsed": self.reruns_collapsed,
            "uncommitted_rejected": self.uncommitted_rejected,
            "specimen_partitions": self.specimen_partitions,
            "spill_files_created": self.spill_files_created,
            "merge_passes": self.merge_passes,
            "max_buffer_items": self.max_buffer_items,
            "max_merge_fanin": self.max_merge_fanin,
            "elapsed_seconds": self.elapsed_seconds,
            "throughput_items_per_sec": self.throughput_items_per_sec,
            "peak_memory_bytes": self.peak_memory_bytes,
        }


@dataclass(frozen=True)
class _ResolvedSpecimenPurity:
    aliquot_key: tuple[str, str, str, str, str, str]
    status: str
    selected: PurityEstimate | None
    selected_purity: float | None
    selected_interval: tuple[float, float] | None
    purity_modality: str | None
    allow_rna_proxy: bool
    resolution_policy: str | None
    resolution_reason: str | None
    all_estimates: tuple[PurityEstimate, ...]
    discordant: tuple[DiscordantEstimate, ...]
    warnings: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        pid, spec_id, alq_id, frac, tp_id, reg_id = self.aliquot_key
        return {
            "patient_id": pid,
            "specimen_id": spec_id,
            "aliquot_id": alq_id,
            "sorted_fraction": frac,
            "timepoint_id": tp_id,
            "region_id": reg_id,
            "status": self.status,
            "selected_estimate_id": self.selected.estimate_id if self.selected is not None else None,
            "selected_purity": self.selected_purity,
            "selected_interval": list(self.selected_interval) if self.selected_interval is not None else None,
            "purity_modality": self.purity_modality,
            "allow_rna_proxy": self.allow_rna_proxy,
            "resolution_policy": self.resolution_policy,
            "resolution_reason": self.resolution_reason,
            "estimates": [e.to_dict() for e in self.all_estimates],
            "discordant_estimates": [d.to_dict() for d in self.discordant],
            "warnings": list(self.warnings),
        }


@dataclass(frozen=True)
class LongitudinalExportResult:
    """Complete output manifest and provenance for exported Vaxrank longitudinal artifacts."""

    patient_id: str
    reference_build: str
    ordered_timepoints: tuple[tuple[str, int], ...]
    longitudinal_observations_json_path: str
    longitudinal_observations_tsv_path: str | None
    clonality_input_paths: tuple[str, ...]
    purity_evidence_paths: tuple[str, ...]
    recommended_vaxrank_flags: tuple[str, ...]
    observations: tuple[dict[str, Any], ...]
    visit_summaries: tuple[dict[str, Any], ...]
    purity_by_specimen: tuple[dict[str, Any], ...]
    discordant_estimates: tuple[DiscordantEstimate, ...]
    qc_summary: dict[str, Any]
    warnings: tuple[str, ...]
    metrics: IngestionMetrics

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": LONGITUDINAL_OBSERVATIONS_SCHEMA,
            "schema_version": LONGITUDINAL_SCHEMA_VERSION,
            "vaxrank_compatible_min_version": VAXRANK_COMPATIBLE_MIN_VERSION,
            "patient_id": self.patient_id,
            "reference_build": self.reference_build,
            "ordered_timepoints": [
                {"timepoint_id": tp, "timepoint_index": idx}
                for tp, idx in self.ordered_timepoints
            ],
            "longitudinal_observations_json_path": self.longitudinal_observations_json_path,
            "longitudinal_observations_tsv_path": self.longitudinal_observations_tsv_path,
            "clonality_input_paths": list(self.clonality_input_paths),
            "purity_evidence_paths": list(self.purity_evidence_paths),
            "recommended_vaxrank_flags": list(self.recommended_vaxrank_flags),
            "observations": list(self.observations),
            "visit_summaries": list(self.visit_summaries),
            "purity_by_specimen": list(self.purity_by_specimen),
            "discordant_estimates": [d.to_dict() for d in self.discordant_estimates],
            "qc": dict(self.qc_summary),
            "warnings": list(self.warnings),
            "ingestion_metrics": self.metrics.to_dict(),
        }


def _collect_purity_estimates(
    purity_inputs: Sequence[PurityEvidenceRecord | PurityEstimate | str | Path] | None,
    *,
    expected_patient_id: str | None = None,
) -> tuple[list[PurityEstimate], str | None]:
    """Flatten and strictly identity-validate all supplied purity estimates."""
    estimates: list[PurityEstimate] = []
    seen_ids: set[tuple[str, str]] = set()
    inferred_patient: str | None = expected_patient_id

    for raw in purity_inputs or ():
        if isinstance(raw, (str, Path)):
            rec = load_purity_evidence_record(raw)
            batch = list(rec.estimates)
        elif isinstance(raw, PurityEvidenceRecord):
            batch = list(raw.estimates)
        elif isinstance(raw, PurityEstimate):
            batch = [raw]
        else:
            raise TypeError(f"Unsupported purity input type: {type(raw).__name__}")

        for est in batch:
            pid = _require_identity(est.specimen.patient_id, field_name=f"purity[{est.estimate_id}].patient_id")
            if inferred_patient is None:
                inferred_patient = pid
            elif pid != inferred_patient:
                raise CrossPatientError(
                    f"Purity estimate {est.estimate_id!r} belongs to patient {pid!r}, "
                    f"expected {inferred_patient!r}"
                )
            _require_identity(est.specimen.specimen_id, field_name=f"purity[{est.estimate_id}].specimen_id")
            _require_identity(est.specimen.aliquot_id, field_name=f"purity[{est.estimate_id}].aliquot_id")
            _require_identity(
                est.specimen.collection_timepoint,
                field_name=f"purity[{est.estimate_id}].collection_timepoint",
            )
            _require_identity(
                est.specimen.anatomic_region,
                field_name=f"purity[{est.estimate_id}].anatomic_region",
            )
            norm_frac = normalize_sorted_fraction(est.specimen.fraction or "unsorted")
            norm_spec = replace(est.specimen, patient_id=pid, fraction=norm_frac)
            norm_est = replace(est, specimen=norm_spec)
            dedup_key = (est.specimen.specimen_id, est.estimate_id)
            if dedup_key not in seen_ids:
                seen_ids.add(dedup_key)
                estimates.append(norm_est)

    return estimates, inferred_patient


def _lookup_purity_resolution(
    aliquot_key: tuple[str, str, str, str, str, str],
    resolutions: Mapping[str, PurityResolution] | PurityResolution | None,
    *,
    allow_rna_proxy: bool,
    rna_proxy_reason: str | None,
    discordance_threshold: float,
) -> PurityResolution:
    if isinstance(resolutions, PurityResolution):
        base = resolutions
    elif isinstance(resolutions, Mapping):
        _pid, spec_id, alq_id, frac, tp_id, reg_id = aliquot_key
        candidates = (
            f"{spec_id}:{alq_id}:{frac}:{tp_id}:{reg_id}",
            f"{spec_id}:{alq_id}:{frac}",
            f"{spec_id}:{alq_id}",
            alq_id,
            spec_id,
            "*",
        )
        base = next((resolutions[k] for k in candidates if k in resolutions), PurityResolution(
            allow_rna_proxy=allow_rna_proxy,
            reason=rna_proxy_reason or "",
            discordance_threshold=discordance_threshold,
        ))
    else:
        base = PurityResolution(
            allow_rna_proxy=allow_rna_proxy,
            reason=rna_proxy_reason or "",
            discordance_threshold=discordance_threshold,
        )
    if allow_rna_proxy and not base.allow_rna_proxy:
        base = replace(base, allow_rna_proxy=True, reason=base.reason or (rna_proxy_reason or "explicit_allow_rna_proxy"))
    return base


def resolve_specimen_aliquot_purity(
    aliquot_key: tuple[str, str, str, str, str, str],
    all_estimates: Sequence[PurityEstimate],
    *,
    resolution: PurityResolution | None = None,
    strict_unresolved: bool = False,
) -> _ResolvedSpecimenPurity:
    """Resolve purity for one strictly scoped ``(patient, specimen, aliquot, fraction, visit, region)``.

    Never averages across visits, regions, sorted fractions, or discordant DNA callers.
    Retains all discordant same-aliquot estimates and requires explicit resolution.
    Keeps RNA proxy selection strictly opt-in.
    """
    pid, spec_id, alq_id, frac, tp_id, reg_id = aliquot_key
    res = resolution or PurityResolution()

    exact_matches = [
        e
        for e in all_estimates
        if e.specimen.patient_id == pid
        and e.specimen.specimen_id == spec_id
        and e.specimen.aliquot_id == alq_id
        and normalize_sorted_fraction(e.specimen.fraction or "unsorted") == frac
        and e.specimen.collection_timepoint == tp_id
        and e.specimen.anatomic_region == reg_id
    ]
    # RNA proxy may live on a distinct RNA aliquot of the exact same specimen/visit/region/fraction.
    same_svf_rna = [
        e
        for e in all_estimates
        if e.modality == "rna"
        and e.specimen.patient_id == pid
        and e.specimen.specimen_id == spec_id
        and normalize_sorted_fraction(e.specimen.fraction or "unsorted") == frac
        and e.specimen.collection_timepoint == tp_id
        and e.specimen.anatomic_region == reg_id
    ]

    candidate_pool: list[PurityEstimate] = list(exact_matches)
    seen_eids = {e.estimate_id for e in candidate_pool}
    for e in same_svf_rna:
        if e.estimate_id not in seen_eids:
            candidate_pool.append(e)
            seen_eids.add(e.estimate_id)

    if not candidate_pool:
        return _ResolvedSpecimenPurity(
            aliquot_key=aliquot_key,
            status="missing",
            selected=None,
            selected_purity=None,
            selected_interval=None,
            purity_modality=None,
            allow_rna_proxy=False,
            resolution_policy=None,
            resolution_reason=None,
            all_estimates=(),
            discordant=(),
            warnings=(),
        )

    dna_usable = [e for e in exact_matches if e.modality == "dna" and e.is_usable_for_ccf]
    discordant_records: list[DiscordantEstimate] = []
    warnings_list: list[str] = []

    if len(dna_usable) >= 2:
        pts = [float(e.point_estimate) for e in dna_usable if e.point_estimate is not None]
        spread = round(max(pts) - min(pts), 4)
        if spread >= res.discordance_threshold:
            competing_vals = tuple(
                {
                    "estimate_id": e.estimate_id,
                    "method": e.method.name,
                    "version": e.method.version,
                    "assay": e.assay,
                    "point_estimate": e.point_estimate,
                    "uncertainty": e.uncertainty.to_dict(),
                    "qc_status": e.qc.status,
                }
                for e in dna_usable
            )
            if res.policy == "fail_unresolved":
                disc = DiscordantEstimate(
                    kind="same_aliquot_purity_discordance",
                    patient_id=pid,
                    specimen_id=spec_id,
                    aliquot_id=alq_id,
                    sorted_fraction=frac,
                    timepoint_id=tp_id,
                    region_id=reg_id,
                    competing_ids=tuple(e.estimate_id for e in dna_usable),
                    competing_values=competing_vals,
                    max_difference=spread,
                    resolved=False,
                    resolution_policy="fail_unresolved",
                    summary=(
                        f"Discordant DNA purity estimates on specimen={spec_id!r} aliquot={alq_id!r} "
                        f"(spread={spread:.2f} >= {res.discordance_threshold:.2f}); explicit PurityResolution required."
                    ),
                )
                discordant_records.append(disc)
                warnings_list.append(disc.summary)
                if strict_unresolved:
                    raise UnresolvedDiscordanceError(disc.summary)
                return _ResolvedSpecimenPurity(
                    aliquot_key=aliquot_key,
                    status="unresolved_discordant",
                    selected=None,
                    selected_purity=None,
                    selected_interval=None,
                    purity_modality=None,
                    allow_rna_proxy=False,
                    resolution_policy="fail_unresolved",
                    resolution_reason=None,
                    all_estimates=tuple(candidate_pool),
                    discordant=tuple(discordant_records),
                    warnings=tuple(warnings_list),
                )

            if res.policy == "explicit_estimate_id":
                chosen = next((e for e in dna_usable if e.estimate_id == res.selected_estimate_id), None)
                if chosen is None:
                    raise ValueError(
                        f"Explicit selected_estimate_id={res.selected_estimate_id!r} not found among "
                        f"competing estimates {[e.estimate_id for e in dna_usable]} for aliquot={alq_id!r}"
                    )
            else:
                rec_tmp = PurityEvidenceRecord(
                    specimen_id=spec_id,
                    estimates=tuple(dna_usable),
                    conflicts=detect_purity_conflicts(dna_usable, discordance_threshold=res.discordance_threshold),
                )
                sel_tmp = select_purity_for_dna_ccf(
                    rec_tmp,
                    target_aliquot_id=alq_id,
                    target_fraction=frac,
                    target_timepoint=tp_id,
                    target_region=reg_id,
                    conflict_policy="precedence",
                    discordance_threshold=res.discordance_threshold,
                    preferred_dna_methods=res.preferred_dna_methods,
                )
                assert sel_tmp.selected is not None
                chosen = sel_tmp.selected

            assert chosen.point_estimate is not None
            disc = DiscordantEstimate(
                kind="same_aliquot_purity_discordance",
                patient_id=pid,
                specimen_id=spec_id,
                aliquot_id=alq_id,
                sorted_fraction=frac,
                timepoint_id=tp_id,
                region_id=reg_id,
                competing_ids=tuple(e.estimate_id for e in dna_usable),
                competing_values=competing_vals,
                max_difference=spread,
                resolved=True,
                resolution_policy=res.policy,
                selected_id=chosen.estimate_id,
                resolution_reason=res.reason,
                resolved_by=res.resolved_by,
                summary=(
                    f"Resolved discordant same-aliquot DNA purity on specimen={spec_id!r} aliquot={alq_id!r} "
                    f"(spread={spread:.2f}) via policy={res.policy!r} -> {chosen.estimate_id!r} ({res.reason})."
                ),
            )
            discordant_records.append(disc)
            iv = (
                (chosen.uncertainty.lower, chosen.uncertainty.upper)
                if chosen.uncertainty.status == "interval"
                and chosen.uncertainty.lower is not None
                and chosen.uncertainty.upper is not None
                else None
            )
            return _ResolvedSpecimenPurity(
                aliquot_key=aliquot_key,
                status="matched_dna_aliquot_resolved",
                selected=chosen,
                selected_purity=chosen.point_estimate,
                selected_interval=iv,
                purity_modality="dna",
                allow_rna_proxy=False,
                resolution_policy=res.policy,
                resolution_reason=res.reason,
                all_estimates=tuple(candidate_pool),
                discordant=tuple(discordant_records),
                warnings=tuple(warnings_list),
            )

    # Delegate standard concordant DNA / opt-in RNA proxy selection to magnetar.purity
    rec = PurityEvidenceRecord(
        specimen_id=spec_id,
        estimates=tuple(candidate_pool),
        conflicts=detect_purity_conflicts(candidate_pool, discordance_threshold=res.discordance_threshold),
    )
    sel: PuritySelectionResult = select_purity_for_dna_ccf(
        rec,
        target_aliquot_id=alq_id,
        target_fraction=frac,
        target_timepoint=tp_id,
        target_region=reg_id,
        allow_rna_proxy=res.allow_rna_proxy,
        rna_proxy_requested_reason=res.reason or None,
        conflict_policy="fail_ambiguous",
        discordance_threshold=res.discordance_threshold,
        preferred_dna_methods=res.preferred_dna_methods,
    )
    for conf in sel.conflicts:
        if conf.kind in ("cross_assay_discordance", "within_aliquot_dna_discordance"):
            discordant_records.append(
                DiscordantEstimate(
                    kind=conf.kind,
                    patient_id=pid,
                    specimen_id=spec_id,
                    aliquot_id=alq_id,
                    sorted_fraction=frac,
                    timepoint_id=tp_id,
                    region_id=reg_id,
                    competing_ids=conf.estimate_ids,
                    competing_values=tuple(
                        {
                            "estimate_id": e.estimate_id,
                            "assay": e.assay,
                            "modality": e.modality,
                            "point_estimate": e.point_estimate,
                            "units": e.units,
                        }
                        for e in candidate_pool
                        if e.estimate_id in conf.estimate_ids
                    ),
                    max_difference=conf.max_difference,
                    resolved=sel.selected is not None,
                    resolution_policy="matched_dna_over_cross_assay" if sel.selected is not None else "fail_unresolved",
                    selected_id=sel.selected.estimate_id if sel.selected is not None else None,
                    resolution_reason=res.reason or None,
                    summary=conf.summary,
                )
            )
    warnings_list.extend(sel.warnings)
    return _ResolvedSpecimenPurity(
        aliquot_key=aliquot_key,
        status=sel.status,
        selected=sel.selected,
        selected_purity=sel.selected_purity,
        selected_interval=sel.selected_interval,
        purity_modality=sel.vaxrank_purity_modality,
        allow_rna_proxy=sel.vaxrank_allow_rna_purity_proxy,
        resolution_policy=res.policy if sel.selected is not None else None,
        resolution_reason=sel.rna_proxy_requested_reason or (res.reason or None),
        all_estimates=tuple(candidate_pool),
        discordant=tuple(discordant_records),
        warnings=tuple(warnings_list),
    )


def _derive_item_state(
    item: LongitudinalEvidenceItem,
    *,
    min_dna_depth: float = DEFAULT_MIN_DNA_DEPTH,
    min_scrna_power: float = DEFAULT_MIN_SCRNA_POWER,
    min_detection_power: float | None = None,
) -> tuple[str, float | None, float | None, bool, float | None, tuple[str, ...], tuple[str, ...]]:
    """Resolve observation state, power, coverage, QC flags, and uncertainty notes.

    Enforces that an absent VCF entry or inadequate coverage/power can NEVER
    produce ``assessed_below_threshold`` (always ``unassessed``).
    """
    flags = list(item.qc_flags)
    notes = list(item.uncertainty_notes)
    is_dna = item.assay in DNA_ASSAYS

    det_power = item.detection_power
    if det_power is None and is_dna and item.depth is not None:
        det_power = compute_binomial_detection_power(item.depth)

    if is_dna:
        cov_or_power = item.coverage_or_power if item.coverage_or_power is not None else (
            float(item.depth) if item.depth is not None else None
        )
        min_pow = item.minimum_power if item.minimum_power is not None else float(min_dna_depth)
    else:
        cov_or_power = item.coverage_or_power if item.coverage_or_power is not None else det_power
        min_pow = item.minimum_power if item.minimum_power is not None else float(min_scrna_power)

    if item.vcf_only_absent:
        flags.append("absent_vcf_entry_unassessed")
        notes.append("Absent VCF entry cannot demonstrate biological absence without callable coverage.")
        return (
            OBS_STATE_UNASSESSED,
            cov_or_power,
            min_pow,
            False,
            det_power,
            _str_tuple(flags),
            _str_tuple(notes),
        )

    if item.qc_status == "fail" and item.explicit_state != OBS_STATE_DISCORDANT:
        flags.append("qc_failed_unassessed")
        notes.append("Measurement failed QC and is treated as unassessed.")
        return (
            OBS_STATE_UNASSESSED,
            cov_or_power,
            min_pow,
            False,
            det_power,
            _str_tuple(flags),
            _str_tuple(notes),
        )

    powered = item.adequately_powered is not False and (
        (cov_or_power >= min_pow)
        if (cov_or_power is not None and min_pow is not None)
        else (item.adequately_powered is True)
    )
    if min_detection_power is not None and det_power is not None and det_power < min_detection_power:
        powered = False

    if item.explicit_state == OBS_STATE_DISCORDANT:
        return (
            OBS_STATE_DISCORDANT,
            cov_or_power,
            min_pow,
            powered,
            det_power,
            _str_tuple(flags),
            _str_tuple(notes),
        )
    if item.explicit_state == OBS_STATE_UNASSESSED:
        if not powered:
            flags.append("inadequate_coverage_or_power")
        return (
            OBS_STATE_UNASSESSED,
            cov_or_power,
            min_pow,
            False,
            det_power,
            _str_tuple(flags),
            _str_tuple(notes),
        )
    if item.explicit_state == OBS_STATE_BELOW_THRESHOLD:
        if powered:
            return (
                OBS_STATE_BELOW_THRESHOLD,
                cov_or_power,
                min_pow,
                True,
                det_power,
                _str_tuple(flags),
                _str_tuple(notes),
            )
        flags.append("inadequate_coverage_or_power")
        notes.append("Inadequate coverage or detection power prevents calling assessed_below_threshold.")
        return (
            OBS_STATE_UNASSESSED,
            cov_or_power,
            min_pow,
            False,
            det_power,
            _str_tuple(flags),
            _str_tuple(notes),
        )
    if item.explicit_state == OBS_STATE_DETECTED:
        return (
            OBS_STATE_DETECTED,
            cov_or_power,
            min_pow,
            powered,
            det_power,
            _str_tuple(flags),
            _str_tuple(notes),
        )

    # Derive state from measured values or read/molecule counts.
    if item.value is not None:
        detected = (
            item.value >= item.threshold
            if (item.threshold is not None and item.threshold > 0)
            else item.value > 0
        )
        if detected:
            return (
                OBS_STATE_DETECTED,
                cov_or_power,
                min_pow,
                powered,
                det_power,
                _str_tuple(flags),
                _str_tuple(notes),
            )
    elif (item.alt_count is not None and item.alt_count > 0) or (
        item.numerator is not None and item.numerator > 0
    ):
        return (
            OBS_STATE_DETECTED,
            cov_or_power,
            min_pow,
            powered,
            det_power,
            _str_tuple(flags),
            _str_tuple(notes),
        )

    has_zero_evidence = (
        item.value is not None
        or (item.alt_count is not None and item.alt_count == 0)
        or (item.numerator is not None and item.numerator == 0)
    )
    if has_zero_evidence and powered:
        return (
            OBS_STATE_BELOW_THRESHOLD,
            cov_or_power,
            min_pow,
            True,
            det_power,
            _str_tuple(flags),
            _str_tuple(notes),
        )

    if cov_or_power is not None and min_pow is not None and cov_or_power < min_pow:
        flags.append("inadequate_coverage_or_power")
        notes.append(f"Coverage/power ({cov_or_power:g}) is below required minimum ({min_pow:g}).")
    elif cov_or_power is None:
        flags.append("missing_coverage_or_power")
    return (
        OBS_STATE_UNASSESSED,
        cov_or_power,
        min_pow,
        False,
        det_power,
        _str_tuple(flags),
        _str_tuple(notes),
    )


def _collapse_rerun_group(
    group: Sequence[LongitudinalEvidenceItem],
    *,
    resolved_purity: _ResolvedSpecimenPurity,
    compute_direct_ccf: bool,
    min_dna_depth: float,
    min_scrna_power: float,
    min_detection_power: float | None,
    rerun_value_tolerance: float,
) -> tuple[dict[str, Any], dict[str, Any] | None, list[DiscordantEstimate], int]:
    """Collapse technical reruns of the same molecules without double-counting."""
    assert len(group) >= 1
    collapsed_count = len(group) - 1
    derived = [
        (
            item,
            _derive_item_state(
                item,
                min_dna_depth=min_dna_depth,
                min_scrna_power=min_scrna_power,
                min_detection_power=min_detection_power,
            ),
        )
        for item in group
    ]

    # Pick canonical representative deterministically without ever summing counts!
    def _rep_rank(pair: tuple[LongitudinalEvidenceItem, tuple[Any, ...]]) -> tuple[Any, ...]:
        it, (st, cov, _mp, pow_ok, _dp, _fl, _nt) = pair
        assessed_rank = 0 if st in (OBS_STATE_DETECTED, OBS_STATE_BELOW_THRESHOLD) else 1
        qc_rank = 0 if it.qc_status == "pass" else (1 if it.qc_status == "warn" else 2)
        val_rank = 0 if it.value is not None else 1
        return (assessed_rank, qc_rank, val_rank, -(cov or 0.0), not pow_ok, it.run_receipt.sort_key())

    rep_item, (rep_state, rep_cov, rep_min_pow, rep_powered, rep_det_power, rep_flags, rep_notes) = min(
        derived, key=_rep_rank
    )

    assessed_states = {st for _, (st, *_) in derived if st != OBS_STATE_UNASSESSED}
    numeric_vals = [it.value for it, (st, *_) in derived if it.value is not None and st != OBS_STATE_UNASSESSED]
    alt_counts = [it.alt_count for it, (st, *_) in derived if it.alt_count is not None and st != OBS_STATE_UNASSESSED]
    depths = [it.depth for it, (st, *_) in derived if it.depth is not None and st != OBS_STATE_UNASSESSED]

    rerun_discordant = False
    max_diff: float | None = None
    if OBS_STATE_DISCORDANT in assessed_states or len(assessed_states) > 1:
        rerun_discordant = True
    elif len(numeric_vals) >= 2:
        diff = round(max(numeric_vals) - min(numeric_vals), 6)
        if diff > rerun_value_tolerance:
            rerun_discordant = True
            max_diff = diff
    elif len(alt_counts) >= 2 and len(depths) >= 2:
        vafs = [a / d for a, d in zip(alt_counts, depths, strict=True) if d > 0]
        if len(vafs) >= 2 and (max(vafs) - min(vafs)) > rerun_value_tolerance:
            rerun_discordant = True
            max_diff = round(max(vafs) - min(vafs), 6)

    flags_list = list(rep_flags)
    notes_list = list(rep_notes)
    discordant_out: list[DiscordantEstimate] = []
    if collapsed_count > 0:
        flags_list.append("technical_reruns_collapsed")
        notes_list.append(
            f"Collapsed {len(group)} technical rerun(s) of molecule_source={rep_item.scope.molecule_source_id!r} without double-counting."
        )

    final_state = rep_state
    final_value = rep_item.value
    final_ci_lo = rep_item.ci_lower
    final_ci_hi = rep_item.ci_upper
    final_cl_prob = rep_item.clonal_probability
    final_source_tool = rep_item.source_tool
    final_interval_type = rep_item.interval_type
    final_calibrated_ci = rep_item.is_calibrated_ci
    presence_only_ccf_unknown = False

    if rerun_discordant:
        final_state = OBS_STATE_DISCORDANT
        final_value = None
        final_ci_lo = None
        final_ci_hi = None
        flags_list.append("same_molecule_rerun_discordance")
        disc = DiscordantEstimate(
            kind="same_molecule_rerun_discordance",
            patient_id=rep_item.scope.patient_id,
            specimen_id=rep_item.scope.specimen_id,
            aliquot_id=rep_item.scope.aliquot_id,
            sorted_fraction=rep_item.scope.sorted_fraction,
            timepoint_id=rep_item.scope.timepoint_id,
            region_id=rep_item.scope.region_id,
            target_id=rep_item.target_id,
            competing_ids=tuple(it.run_receipt.receipt_string() for it, _ in derived),
            competing_values=tuple(
                {
                    "receipt": it.run_receipt.receipt_string(),
                    "state": st,
                    "value": it.value,
                    "alt_count": it.alt_count,
                    "depth": it.depth,
                }
                for it, (st, *_) in derived
            ),
            max_difference=max_diff,
            resolved=False,
            resolution_policy="fail_unresolved",
            summary=(
                f"Technical reruns of {rep_item.target_id!r} on specimen={rep_item.scope.specimen_id!r} "
                f"library={rep_item.scope.library_id!r} disagreed; marked discordant without pooling."
            ),
        )
        discordant_out.append(disc)
        notes_list.append(disc.summary)

    # Purity join & optional direct CCF computation (never on MT, never using unresolved purity!)
    is_dna_ccf = rep_item.assay in DNA_ASSAYS and rep_item.measurement_type == "dna_ccf"
    if is_dna_ccf and final_state == OBS_STATE_DETECTED:
        if resolved_purity.status == "unresolved_discordant":
            flags_list.append("unresolved_same_aliquot_purity_discordance")
            notes_list.append(
                "Same-aliquot DNA purity estimates are discordant without explicit resolution; "
                "DNA CCF withheld (presence-only detection preserved)."
            )
            if final_value is None:
                presence_only_ccf_unknown = True
        elif resolved_purity.status == "rna_proxy_requires_opt_in":
            flags_list.append("rna_purity_proxy_not_opted_in")
            notes_list.append(
                "Only RNA-derived tumor content is available; set allow_rna_proxy=True to opt in for DNA CCF."
            )
            if final_value is None:
                presence_only_ccf_unknown = True
        elif (
            final_value is None
            and compute_direct_ccf
            and rep_item.compartment != "mitochondrial"
            and resolved_purity.selected_purity is not None
            and rep_item.alt_count is not None
            and rep_item.depth is not None
            and rep_item.depth > 0
        ):
            cn_tot = rep_item.local_cn_total if rep_item.local_cn_total is not None else 2.0
            mult = rep_item.multiplicity if rep_item.multiplicity is not None else 1.0
            ccf_val, c_lo, c_hi, c_prob = _estimate_direct_nuclear_ccf(
                alt_reads=rep_item.alt_count,
                total_depth=rep_item.depth,
                purity=resolved_purity.selected_purity,
                purity_interval=resolved_purity.selected_interval,
                cn_total=cn_tot,
                multiplicity=mult,
            )
            final_value = ccf_val
            final_ci_lo = c_lo
            final_ci_hi = c_hi
            final_cl_prob = c_prob
            final_source_tool = "direct_cn" if rep_item.local_cn_total is not None else "direct_diploid"
            if resolved_purity.selected is not None:
                final_interval_type = resolved_purity.selected.uncertainty.interval_type
                final_calibrated_ci = bool(
                    resolved_purity.selected.uncertainty.is_calibrated_ci and not resolved_purity.allow_rna_proxy
                )
            if resolved_purity.allow_rna_proxy:
                flags_list.append("rna_purity_proxy_used")
                notes_list.append(
                    "Direct DNA CCF used opt-in RNA purity proxy with uncertainty interval propagation."
                )
        elif final_value is None:
            presence_only_ccf_unknown = True
            flags_list.append("presence_only_ccf_unknown")

    if rep_item.compartment == "mitochondrial" and is_dna_ccf:
        flags_list.append("mitochondrial_non_diploid_ccf_not_applicable")
        notes_list.append("Mitochondrial variant: diploid nuclear CCF is not applicable.")

    all_receipts = [it.run_receipt.to_dict() for it in group]
    obs_metadata: dict[str, Any] = {
        **dict(rep_item.metadata),
        "reference_build": rep_item.scope.reference_build,
        "antigen_kind": rep_item.antigen_kind,
        "ref_count": rep_item.ref_count,
        "alt_count": rep_item.alt_count,
        "depth": rep_item.depth,
        "detection_power": rep_det_power,
        "matched_normal_id": rep_item.scope.matched_normal_id,
        "biological_sample_id": rep_item.scope.biological_sample_id,
        "molecule_source_id": rep_item.scope.molecule_source_id,
        "compartment": rep_item.compartment,
        "qc_status": rep_item.qc_status,
        "qc_flags": list(_str_tuple(flags_list)),
        "interval_type": final_interval_type,
        "is_calibrated_ci": final_calibrated_ci,
        "collapsed_rerun_count": len(group),
        "run_receipts": all_receipts,
        "purity_status": resolved_purity.status,
        "purity_estimate_id": resolved_purity.selected.estimate_id if resolved_purity.selected is not None else None,
        "purity_value": resolved_purity.selected_purity,
        "purity_modality": resolved_purity.purity_modality,
        "purity_interval": list(resolved_purity.selected_interval) if resolved_purity.selected_interval is not None else None,
        "purity_allow_rna_proxy": resolved_purity.allow_rna_proxy,
        "purity_resolution_policy": resolved_purity.resolution_policy,
        "vcf_only_absent": rep_item.vcf_only_absent,
        "clonal_inference_available": bool(final_value is not None and rep_item.measurement_type in ("dna_ccf", "scrna_clonality")),
    }

    # Exact Vaxrank AssayObservation schema!
    vaxrank_obs: dict[str, Any] = {
        "target_id": rep_item.target_id,
        "assay": rep_item.assay,
        "target_resolution": rep_item.target_resolution,
        "measurement_type": rep_item.measurement_type,
        "patient_id": rep_item.scope.patient_id,
        "timepoint": rep_item.scope.timepoint_id,
        "timepoint_order": rep_item.scope.timepoint_index,
        "region_id": rep_item.scope.region_id,
        "specimen_id": rep_item.scope.specimen_id,
        "aliquot_id": rep_item.scope.aliquot_id,
        "sorted_fraction": rep_item.scope.sorted_fraction,
        "library_id": rep_item.scope.library_id,
        "pipeline_group": rep_item.scope.pipeline_group,
        "source_receipt": rep_item.run_receipt.receipt_string(),
        "value": final_value,
        "numerator": rep_item.numerator,
        "denominator": rep_item.denominator,
        "unit": rep_item.unit,
        "coverage_or_power": rep_cov,
        "adequately_powered": rep_powered,
        "threshold": rep_item.threshold,
        "ci_lower": final_ci_lo,
        "ci_upper": final_ci_hi,
        "explicit_state": final_state,
        "presence_only_ccf_unknown": presence_only_ccf_unknown,
        "uncertainty_notes": list(_str_tuple(notes_list)),
        "minimum_power": rep_min_pow,
        "metadata": obs_metadata,
    }

    # Specimen-scoped canonical Vaxrank --clonality-input row (for DNA/scRNA clonality targets)
    clonality_row: dict[str, Any] | None = None
    if rep_item.assay in DNA_ASSAYS or rep_item.scrna_clonality is not None or rep_item.measurement_type == "scrna_clonality":
        present_flag: bool | None
        if final_state == OBS_STATE_DETECTED:
            present_flag = True
        elif final_state == OBS_STATE_BELOW_THRESHOLD:
            present_flag = False
        else:
            present_flag = None

        clonality_row = {
            "antigen_id": rep_item.target_id,
            "antigen_kind": rep_item.antigen_kind,
            "sample_id": rep_item.scope.specimen_id,
            "specimen_id": rep_item.scope.specimen_id,
            "patient_id": rep_item.scope.patient_id,
            "reference_build": rep_item.scope.reference_build,
            "aliquot_id": rep_item.scope.aliquot_id,
            "sorted_fraction": rep_item.scope.sorted_fraction,
            "library_id": rep_item.scope.library_id,
            "pipeline_group": rep_item.scope.pipeline_group,
            "source_receipt": rep_item.run_receipt.receipt_string(),
            "target_resolution": rep_item.target_resolution,
            "timepoint_index": rep_item.scope.timepoint_index,
            "timepoint_label": rep_item.scope.timepoint_id,
            "region_label": rep_item.scope.region_id,
            "source_tool": final_source_tool,
            "dna_ccf": final_value if (is_dna_ccf and final_state != OBS_STATE_DISCORDANT and rep_item.compartment != "mitochondrial") else None,
            "ci_lower": final_ci_lo,
            "ci_upper": final_ci_hi,
            "clonal_probability": final_cl_prob,
            "multiplicity": rep_item.multiplicity,
            "local_cn_total": rep_item.local_cn_total,
            "local_cn_minor": rep_item.local_cn_minor,
            "cluster_id": rep_item.cluster_id,
            "tumor_purity": resolved_purity.selected_purity,
            "depth": rep_item.depth if final_state != OBS_STATE_DISCORDANT else None,
            "alt_reads": rep_item.alt_count if final_state != OBS_STATE_DISCORDANT else None,
            "contig": rep_item.contig or "",
            "compartment": rep_item.compartment or "nuclear",
            "mt_heteroplasmy_tumor": rep_item.mt_heteroplasmy_tumor if rep_item.compartment == "mitochondrial" else None,
            "mt_heteroplasmy_normal": rep_item.mt_heteroplasmy_normal if rep_item.compartment == "mitochondrial" else None,
            "present": present_flag,
            "scrna_clonality": rep_item.scrna_clonality if rep_item.scrna_clonality is not None else (
                final_value if rep_item.measurement_type == "scrna_clonality" else None
            ),
            "scrna_power": rep_item.scrna_power if rep_item.scrna_power is not None else (
                rep_det_power if rep_item.measurement_type == "scrna_clonality" else None
            ),
            "scrna_platform": rep_item.scrna_platform or (rep_item.assay if rep_item.measurement_type == "scrna_clonality" else ""),
            "scrna_level": rep_item.scrna_level or (rep_item.target_resolution if rep_item.measurement_type == "scrna_clonality" else ""),
            "uncertainty_notes": list(_str_tuple(notes_list)),
        }

    return vaxrank_obs, clonality_row, discordant_out, collapsed_count


def _observation_sort_key(obs: Mapping[str, Any]) -> tuple[Any, ...]:
    return (
        str(obs.get("target_id") or ""),
        str(obs.get("target_resolution") or ""),
        str(obs.get("assay") or ""),
        str(obs.get("measurement_type") or ""),
        str(obs.get("unit") or ""),
        int(obs["timepoint_order"]) if obs.get("timepoint_order") is not None else 10**9,
        str(obs.get("timepoint") or ""),
        str(obs.get("region_id") or ""),
        str(obs.get("specimen_id") or ""),
        str(obs.get("aliquot_id") or ""),
        str(obs.get("sorted_fraction") or ""),
        str(obs.get("library_id") or ""),
        str((obs.get("metadata") or {}).get("matched_normal_id") or ""),
        str(obs.get("pipeline_group") or ""),
        str(obs.get("source_receipt") or ""),
    )


def _iter_jsonl_items(path: Path) -> Iterator[LongitudinalEvidenceItem]:
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                yield LongitudinalEvidenceItem.from_dict(json.loads(line))


def _iter_jsonl_dicts(path: Path) -> Iterator[dict[str, Any]]:
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                yield json.loads(line)


def _bounded_kway_merge_items(
    run_paths: list[Path],
    in_memory_tail: list[LongitudinalEvidenceItem],
    *,
    max_fanin: int,
    tmp_dir: Path,
    prefix: str,
) -> tuple[Iterator[LongitudinalEvidenceItem], int, int]:
    """Perform a bounded k-way external sorted merge over sorted JSONL runs + tail."""
    spill_created = 0
    merge_passes = 0
    current_runs = list(run_paths)
    if in_memory_tail:
        tail_sorted = sorted(in_memory_tail, key=lambda it: it.merge_sort_key())
        if not current_runs:
            return iter(tail_sorted), 0, 1
        tail_path = tmp_dir / f"{prefix}_tail.jsonl"
        with open(tail_path, "w", encoding="utf-8") as fh:
            fh.writelines(json.dumps(it.to_dict(), sort_keys=True) + "\n" for it in tail_sorted)
        current_runs.append(tail_path)
        spill_created += 1

    if not current_runs:
        return iter(()), 0, 0

    pass_idx = 0
    while len(current_runs) > max_fanin:
        next_runs: list[Path] = []
        for batch_idx in range(0, len(current_runs), max_fanin):
            batch = current_runs[batch_idx : batch_idx + max_fanin]
            if len(batch) == 1:
                next_runs.append(batch[0])
                continue
            merged_path = tmp_dir / f"{prefix}_p{pass_idx}_b{batch_idx}.jsonl"
            with open(merged_path, "w", encoding="utf-8") as oh:
                oh.writelines(
                    json.dumps(it.to_dict(), sort_keys=True) + "\n"
                    for it in heapq.merge(*(_iter_jsonl_items(p) for p in batch), key=lambda x: x.merge_sort_key())
                )
            next_runs.append(merged_path)
            spill_created += 1
            merge_passes += 1
        current_runs = next_runs
        pass_idx += 1

    merge_passes += 1
    merged_iter = heapq.merge(*(_iter_jsonl_items(p) for p in current_runs), key=lambda x: x.merge_sort_key())
    return merged_iter, spill_created, merge_passes


def _bounded_kway_merge_observations(
    run_paths: list[Path],
    *,
    max_fanin: int,
    tmp_dir: Path,
) -> tuple[list[dict[str, Any]], int, int]:
    """Merge per-specimen sorted observation files via bounded k-way merge."""
    if not run_paths:
        return [], 0, 0
    current = list(run_paths)
    spill_created = 0
    merge_passes = 0
    pass_idx = 0
    while len(current) > max_fanin:
        next_runs: list[Path] = []
        for batch_idx in range(0, len(current), max_fanin):
            batch = current[batch_idx : batch_idx + max_fanin]
            if len(batch) == 1:
                next_runs.append(batch[0])
                continue
            merged_path = tmp_dir / f"obs_merge_p{pass_idx}_b{batch_idx}.jsonl"
            with open(merged_path, "w", encoding="utf-8") as oh:
                oh.writelines(
                    json.dumps(obs, sort_keys=True) + "\n"
                    for obs in heapq.merge(*(_iter_jsonl_dicts(p) for p in batch), key=_observation_sort_key)
                )
            next_runs.append(merged_path)
            spill_created += 1
            merge_passes += 1
        current = next_runs
        pass_idx += 1

    merge_passes += 1
    out = list(heapq.merge(*(_iter_jsonl_dicts(p) for p in current), key=_observation_sort_key))
    return out, spill_created, merge_passes


def _consensus_state(states: Iterable[str]) -> str:
    non_unassessed = {s for s in states if s != OBS_STATE_UNASSESSED}
    if OBS_STATE_DISCORDANT in non_unassessed or len(non_unassessed) > 1:
        return OBS_STATE_DISCORDANT
    return next(iter(non_unassessed), OBS_STATE_UNASSESSED)


def _build_symmetric_visit_summaries(
    observations: Sequence[Mapping[str, Any]],
    ordered_timepoints: Sequence[tuple[str, int]],
) -> tuple[tuple[dict[str, Any], ...], dict[str, Any], list[DiscordantEstimate]]:
    """Aggregate regions symmetrically within each explicitly ordered visit."""
    by_series: dict[tuple[str, str, str, str, str], list[Mapping[str, Any]]] = defaultdict(list)
    sampled_regions_by_tp: dict[str, set[str]] = defaultdict(set)

    for obs in observations:
        tp = str(obs.get("timepoint") or "")
        reg = str(obs.get("region_id") or "")
        if tp and reg:
            sampled_regions_by_tp[tp].add(reg)
        key = (
            str(obs.get("target_id") or ""),
            str(obs.get("target_resolution") or ""),
            str(obs.get("assay") or ""),
            str(obs.get("measurement_type") or ""),
            str(obs.get("unit") or ""),
        )
        by_series[key].append(obs)

    visit_summaries: list[dict[str, Any]] = []
    target_qc_rows: list[dict[str, Any]] = []
    pipeline_discordances: list[DiscordantEstimate] = []
    inadequate_cov_count = sum(
        1
        for obs in observations
        if obs.get("explicit_state") == OBS_STATE_UNASSESSED
        and any(
            fl in ("inadequate_coverage_or_power", "absent_vcf_entry_unassessed")
            for fl in ((obs.get("metadata") or {}).get("qc_flags") or ())
        )
    )

    for (target_id, res, assay, mtype, unit), series_obs in sorted(by_series.items()):
        by_tp_reg: dict[tuple[str, str], list[Mapping[str, Any]]] = defaultdict(list)
        for obs in series_obs:
            by_tp_reg[(str(obs.get("timepoint") or ""), str(obs.get("region_id") or ""))].append(obs)

        visits_out: list[dict[str, Any]] = []
        detected_visits: list[str] = []
        detected_regions: set[str] = set()
        clonal_inferred_any = False
        presence_only_any = False

        for tp_id, tp_idx in ordered_timepoints:
            region_ids = sorted(sampled_regions_by_tp.get(tp_id, set()) | {r for t, r in by_tp_reg if t == tp_id})
            region_entries: list[dict[str, Any]] = []
            for reg_id in region_ids:
                reg_obs = by_tp_reg.get((tp_id, reg_id), [])
                if not reg_obs:
                    region_entries.append({
                        "region_id": reg_id,
                        "state": OBS_STATE_UNASSESSED,
                        "value": None,
                        "n_libraries": 0,
                        "resolution_rule": "region_not_measured_for_target",
                    })
                    continue

                # Reconcile per (specimen, aliquot, sorted_fraction, library) first
                by_lib: dict[tuple[str, str, str, str], list[Mapping[str, Any]]] = defaultdict(list)
                for o in reg_obs:
                    by_lib[(
                        str(o.get("specimen_id") or ""),
                        str(o.get("aliquot_id") or ""),
                        str(o.get("sorted_fraction") or ""),
                        str(o.get("library_id") or ""),
                    )].append(o)

                lib_states: list[tuple[str, str, float | None]] = []
                for (sp, al, frac, lib), lib_rows in sorted(by_lib.items()):
                    row_states = [str(o.get("explicit_state") or OBS_STATE_UNASSESSED) for o in lib_rows]
                    lst = _consensus_state(row_states)
                    distinct_pipelines = {str(o.get("pipeline_group") or "") for o in lib_rows}
                    if lst == OBS_STATE_DISCORDANT and len(distinct_pipelines) >= 2:
                        pipeline_discordances.append(
                            DiscordantEstimate(
                                kind="same_aliquot_pipeline_discordance",
                                patient_id=str(lib_rows[0].get("patient_id") or ""),
                                specimen_id=sp,
                                aliquot_id=al,
                                sorted_fraction=frac,
                                timepoint_id=tp_id,
                                region_id=reg_id,
                                target_id=target_id,
                                competing_ids=tuple(sorted(distinct_pipelines)),
                                competing_values=tuple(
                                    {
                                        "pipeline_group": str(o.get("pipeline_group") or ""),
                                        "state": str(o.get("explicit_state") or ""),
                                        "value": o.get("value"),
                                        "source_receipt": str(o.get("source_receipt") or ""),
                                    }
                                    for o in lib_rows
                                ),
                                resolved=False,
                                resolution_policy="fail_unresolved",
                                summary=(
                                    f"Discordant pipeline_groups {sorted(distinct_pipelines)} on library={lib!r} "
                                    f"aliquot={al!r} target={target_id!r}; retained as discordant."
                                ),
                            )
                        )
                    vals = [
                        float(o["value"])
                        for o in lib_rows
                        if o.get("value") is not None and o.get("explicit_state") == lst and lst != OBS_STATE_DISCORDANT
                    ]
                    lval = vals[0] if vals and len(set(vals)) == 1 else None
                    lib_states.append((frac, lst, lval))
                    if any(bool((o.get("metadata") or {}).get("clonal_inference_available")) for o in lib_rows):
                        clonal_inferred_any = True
                    if any(bool(o.get("presence_only_ccf_unknown")) for o in lib_rows):
                        presence_only_any = True

                r_state = _consensus_state(st for _, st, _ in lib_states)
                r_rule = "consensus_across_aliquots"
                if r_state == OBS_STATE_DISCORDANT and not any(st == OBS_STATE_DISCORDANT for _, st, _ in lib_states):
                    positives = [(frac, val) for frac, st, val in lib_states if st == OBS_STATE_DETECTED]
                    if positives and all(is_enriched_fraction(frac) for frac, _ in positives):
                        r_state = OBS_STATE_DETECTED
                        r_rule = "detected_in_enriched_fraction_only"

                r_vals = [val for _, st, val in lib_states if st == r_state and val is not None]
                r_val = r_vals[0] if r_vals and len(set(r_vals)) == 1 and r_state != OBS_STATE_DISCORDANT else None
                region_entries.append({
                    "region_id": reg_id,
                    "state": r_state,
                    "value": r_val,
                    "n_libraries": len(lib_states),
                    "resolution_rule": r_rule,
                })

            reg_states = {r["state"] for r in region_entries}
            if OBS_STATE_DISCORDANT in reg_states:
                visit_state = OBS_STATE_DISCORDANT
            elif OBS_STATE_DETECTED in reg_states:
                visit_state = OBS_STATE_DETECTED
            elif OBS_STATE_BELOW_THRESHOLD in reg_states:
                visit_state = OBS_STATE_BELOW_THRESHOLD
            else:
                visit_state = OBS_STATE_UNASSESSED

            assessed_regs = [
                r for r in region_entries if r["state"] in (OBS_STATE_DETECTED, OBS_STATE_BELOW_THRESHOLD)
            ]
            det_regs = [r for r in region_entries if r["state"] == OBS_STATE_DETECTED]
            sym_vals = sorted(
                float(r["value"])
                for r in assessed_regs
                if r["value"] is not None
            )
            if visit_state == OBS_STATE_DETECTED:
                detected_visits.append(tp_id)
                detected_regions.update(r["region_id"] for r in det_regs)

            visits_out.append({
                "timepoint_id": tp_id,
                "timepoint_index": tp_idx,
                "visit_state": visit_state,
                "regions": region_entries,
                "regions_sampled": len(region_entries),
                "regions_detected": len(det_regs),
                "regions_below_threshold": sum(1 for r in region_entries if r["state"] == OBS_STATE_BELOW_THRESHOLD),
                "regions_unassessed": sum(1 for r in region_entries if r["state"] == OBS_STATE_UNASSESSED),
                "regions_discordant": sum(1 for r in region_entries if r["state"] == OBS_STATE_DISCORDANT),
                "region_fraction_detected": (
                    round(len(det_regs) / len(assessed_regs), 4) if assessed_regs else None
                ),
                "symmetric_value_min": round(min(sym_vals), 4) if sym_vals else None,
                "symmetric_value_max": round(max(sym_vals), 4) if sym_vals else None,
                "symmetric_value_mean": round(sum(sym_vals) / len(sym_vals), 4) if sym_vals else None,
                "missing_visit": all(r["n_libraries"] == 0 for r in region_entries),
            })

        visit_summaries.append({
            "target_id": target_id,
            "target_resolution": res,
            "assay": assay,
            "measurement_type": mtype,
            "unit": unit,
            "visits": visits_out,
        })
        target_qc_rows.append({
            "target_id": target_id,
            "assay": assay,
            "measurement_type": mtype,
            "detected_visits": detected_visits,
            "detected_regions": sorted(detected_regions),
            "shared_detection_across_visits": len(detected_visits) >= 2,
            "shared_detection_across_regions": len(detected_regions) >= 2,
            "clonal_inference_available": clonal_inferred_any,
            "presence_only_ccf_unknown": presence_only_any,
            "classification_scope": (
                "specimen_scoped_clonal_inference"
                if clonal_inferred_any
                else "shared_detection_only_clonality_unassessed"
            ),
        })

    qc_summary: dict[str, Any] = {
        "clonal_inference_vs_shared_detection": {
            "note": (
                "Shared detection across visits, regions, or assays cannot alone establish "
                "clonal (truncal) membership; clonal inference requires specimen-scoped "
                "purity, copy number, and coverage-powered CCF modeling."
            ),
            "targets": target_qc_rows,
            "n_targets_with_clonal_inference": sum(1 for r in target_qc_rows if r["clonal_inference_available"]),
            "n_targets_shared_detection_only": sum(
                1 for r in target_qc_rows if not r["clonal_inference_available"] and (
                    r["shared_detection_across_visits"] or r["shared_detection_across_regions"]
                )
            ),
        },
        "inadequate_coverage_or_absent_vcf_unassessed_count": inadequate_cov_count,
        "purity_averaged_across_visits": False,
    }
    return tuple(visit_summaries), qc_summary, pipeline_discordances


def _safe_slug(text: str) -> str:
    return _SAFE_FILENAME_RE.sub("_", str(text or "item").strip()).strip("_") or "item"


_OBSERVATION_TSV_COLUMNS: tuple[str, ...] = (
    "target_id",
    "assay",
    "target_resolution",
    "measurement_type",
    "patient_id",
    "timepoint",
    "timepoint_order",
    "region_id",
    "specimen_id",
    "aliquot_id",
    "sorted_fraction",
    "library_id",
    "pipeline_group",
    "source_receipt",
    "value",
    "numerator",
    "denominator",
    "unit",
    "coverage_or_power",
    "adequately_powered",
    "threshold",
    "ci_lower",
    "ci_upper",
    "explicit_state",
    "presence_only_ccf_unknown",
    "uncertainty_notes",
    "minimum_power",
    "reference_build",
    "ref_count",
    "alt_count",
    "depth",
    "detection_power",
    "matched_normal_id",
    "biological_sample_id",
    "qc_status",
    "qc_flags",
    "purity_estimate_id",
    "purity_value",
    "purity_modality",
)


def _write_observations_tsv(observations: Sequence[Mapping[str, Any]], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(_OBSERVATION_TSV_COLUMNS), delimiter="\t")
        writer.writeheader()
        for obs in observations:
            meta = obs.get("metadata") or {}
            row: dict[str, Any] = {}
            for col in _OBSERVATION_TSV_COLUMNS:
                if col in obs:
                    val = obs[col]
                else:
                    val = meta.get(col)
                if isinstance(val, (list, tuple)):
                    row[col] = ";".join(str(x) for x in val)
                elif val is None:
                    row[col] = ""
                else:
                    row[col] = val
            writer.writerow(row)
    return path


def export_longitudinal_to_vaxrank(
    items: Iterable[LongitudinalEvidenceItem],
    output_dir: str | Path,
    *,
    purity_inputs: Sequence[PurityEvidenceRecord | PurityEstimate | str | Path] | None = None,
    patient_id: str | None = None,
    reference_build: str | None = None,
    expected_visits: Sequence[tuple[str, int]] | None = None,
    purity_resolutions: Mapping[str, PurityResolution] | PurityResolution | None = None,
    allow_rna_proxy: bool = False,
    rna_proxy_reason: str | None = None,
    strict_unresolved_discordance: bool = False,
    on_uncommitted: str = "error",
    compute_direct_ccf: bool = True,
    min_dna_depth: float = DEFAULT_MIN_DNA_DEPTH,
    min_scrna_power: float = DEFAULT_MIN_SCRNA_POWER,
    min_detection_power: float | None = None,
    discordance_threshold: float = 0.15,
    rerun_value_tolerance: float = 0.05,
    partitioned: bool = True,
    max_buffer_items: int = 2048,
    max_merge_fanin: int = 16,
    write_tsv: bool = True,
) -> LongitudinalExportResult:
    """Export committed specimen-scoped purity, clonality, and longitudinal observations.

    Writes:
    - ``longitudinal_observations.json`` (and optional ``.tsv``) compatible with
      Vaxrank ``--longitudinal-observations``.
    - Repeatable specimen/aliquot-scoped ``clonality/<specimen>__<aliquot>__<fraction>.clonality.json``
      files compatible with Vaxrank ``--clonality-input``.
    - Per-specimen ``purity/<specimen>.purity_evidence.json`` files (``openvax2.purity_evidence.v1``).
    """
    if on_uncommitted not in ("error", "skip"):
        raise ValueError(f"on_uncommitted must be 'error' or 'skip'; got {on_uncommitted!r}")
    if max_buffer_items < 1:
        raise ValueError("max_buffer_items must be >= 1")
    if max_merge_fanin < 2:
        raise ValueError("max_merge_fanin must be >= 2")

    out_root = Path(output_dir).expanduser().resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    clonality_dir = out_root / "clonality"
    purity_dir = out_root / "purity"

    expected_pid = _require_identity(patient_id, field_name="patient_id") if patient_id is not None else None
    expected_ref = normalize_reference_build(reference_build) if reference_build is not None else None

    all_purity_estimates, inferred_pid = _collect_purity_estimates(
        purity_inputs,
        expected_patient_id=expected_pid,
    )

    tp_id_to_idx: dict[str, int] = {}
    tp_idx_to_id: dict[int, str] = {}

    def _register_visit(tp_id: str, tp_idx: int) -> None:
        clean_id = _require_identity(tp_id, field_name="timepoint_id")
        if clean_id in tp_id_to_idx and tp_id_to_idx[clean_id] != tp_idx:
            raise LongitudinalIdentityError(
                f"Conflicting timepoint_index for visit {clean_id!r}: "
                f"{tp_id_to_idx[clean_id]} vs {tp_idx}"
            )
        if tp_idx in tp_idx_to_id and tp_idx_to_id[tp_idx] != clean_id:
            raise LongitudinalIdentityError(
                f"Conflicting timepoint_id for timepoint_index={tp_idx}: "
                f"{tp_idx_to_id[tp_idx]!r} vs {clean_id!r}"
            )
        tp_id_to_idx[clean_id] = tp_idx
        tp_idx_to_id[tp_idx] = clean_id

    for exp_tp, exp_idx in expected_visits or ():
        _register_visit(exp_tp, int(exp_idx))

    started = time.perf_counter()
    was_tracing = tracemalloc.is_tracing()
    if not was_tracing:
        tracemalloc.start()
    else:
        tracemalloc.reset_peak()

    items_ingested = 0
    uncommitted_rejected = 0
    reruns_collapsed = 0
    spill_files_created = 0
    merge_passes = 0
    warnings_list: list[str] = []
    all_discordant: list[DiscordantEstimate] = []
    resolved_purity_cache: dict[tuple[str, str, str, str, str, str], _ResolvedSpecimenPurity] = {}
    clonality_paths: list[str] = []
    purity_paths: list[str] = []

    def _get_resolved_purity(aliquot_key: tuple[str, str, str, str, str, str]) -> _ResolvedSpecimenPurity:
        cached = resolved_purity_cache.get(aliquot_key)
        if cached is not None:
            return cached
        res_cfg = _lookup_purity_resolution(
            aliquot_key,
            purity_resolutions,
            allow_rna_proxy=allow_rna_proxy,
            rna_proxy_reason=rna_proxy_reason,
            discordance_threshold=discordance_threshold,
        )
        resolved = resolve_specimen_aliquot_purity(
            aliquot_key,
            all_purity_estimates,
            resolution=res_cfg,
            strict_unresolved=strict_unresolved_discordance,
        )
        resolved_purity_cache[aliquot_key] = resolved
        all_discordant.extend(resolved.discordant)
        warnings_list.extend(resolved.warnings)
        return resolved

    def _validate_item(raw_item: LongitudinalEvidenceItem) -> LongitudinalEvidenceItem | None:
        nonlocal inferred_pid, expected_ref, uncommitted_rejected
        if not isinstance(raw_item, LongitudinalEvidenceItem):
            raise TypeError(f"Expected LongitudinalEvidenceItem, got {type(raw_item).__name__}")
        if not raw_item.run_receipt.is_committed:
            uncommitted_rejected += 1
            if on_uncommitted == "error":
                raise UncommittedEvidenceError(
                    f"Refusing uncommitted evidence for target={raw_item.target_id!r} "
                    f"(run_id={raw_item.run_receipt.run_id!r}, status={raw_item.run_receipt.status!r})."
                )
            return None
        pid = raw_item.scope.patient_id
        if inferred_pid is None:
            inferred_pid = pid
        elif pid != inferred_pid:
            raise CrossPatientError(
                f"Cross-patient evidence rejected: got patient_id={pid!r}, expected {inferred_pid!r}"
            )
        ref = raw_item.scope.reference_build
        if expected_ref is None:
            expected_ref = ref
        elif ref != expected_ref:
            raise ReferenceBuildMismatchError(
                f"Reference build mismatch rejected: got {ref!r}, expected {expected_ref!r}"
            )
        _register_visit(raw_item.scope.timepoint_id, raw_item.scope.timepoint_index)
        return raw_item

    def _emit_specimen_clonality_files(
        rows_by_aliquot: Mapping[tuple[str, str, str, str, str, str], list[dict[str, Any]]],
    ) -> None:
        if not rows_by_aliquot:
            return
        clonality_dir.mkdir(parents=True, exist_ok=True)
        for alq_key in sorted(rows_by_aliquot):
            pid, spec_id, alq_id, frac, tp_id, reg_id = alq_key
            rows = sorted(
                rows_by_aliquot[alq_key],
                key=lambda r: (
                    str(r.get("antigen_id") or ""),
                    int(r.get("timepoint_index") or 0),
                    str(r.get("region_label") or ""),
                    str(r.get("library_id") or ""),
                    str(r.get("pipeline_group") or ""),
                    str(r.get("source_receipt") or ""),
                ),
            )
            if not rows:
                continue
            rp = _get_resolved_purity(alq_key)
            slug = "__".join(
                _safe_slug(tok) for tok in (spec_id, tp_id, reg_id, alq_id, frac)
            )
            cpath = clonality_dir / f"{slug}.clonality.json"
            payload = {
                "schema": SCOPED_CLONALITY_INPUT_SCHEMA,
                "schema_version": LONGITUDINAL_SCHEMA_VERSION,
                "patient_id": pid,
                "reference_build": expected_ref or "GRCh38",
                "specimen_id": spec_id,
                "aliquot_id": alq_id,
                "sorted_fraction": frac,
                "timepoint_id": tp_id,
                "timepoint_index": tp_id_to_idx[tp_id],
                "region_id": reg_id,
                "purity": rp.to_dict(),
                "discordant_estimates": [d.to_dict() for d in rp.discordant],
                "records": rows,
            }
            cpath.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
            clonality_paths.append(str(cpath))

    try:
        observations_list: list[dict[str, Any]] = []
        specimen_partition_count = 0

        if partitioned:
            with tempfile.TemporaryDirectory(prefix="magnetar_longitudinal_") as tmp_name:
                tmp_dir = Path(tmp_name)
                part_buffers: dict[tuple[str, str, str], list[LongitudinalEvidenceItem]] = defaultdict(list)
                part_runs: dict[tuple[str, str, str], list[Path]] = defaultdict(list)
                part_slugs: dict[tuple[str, str, str], str] = {}

                for raw_item in items:
                    validated = _validate_item(raw_item)
                    if validated is None:
                        continue
                    items_ingested += 1
                    pkey = validated.scope.specimen_partition_key()
                    if pkey not in part_slugs:
                        part_slugs[pkey] = f"spec_{len(part_slugs)}_{_safe_slug(pkey[2])}"
                    buf = part_buffers[pkey]
                    buf.append(validated)
                    if len(buf) >= max_buffer_items:
                        buf.sort(key=lambda it: it.merge_sort_key())
                        run_idx = len(part_runs[pkey])
                        run_path = tmp_dir / f"{part_slugs[pkey]}_r{run_idx}.jsonl"
                        with open(run_path, "w", encoding="utf-8") as fh:
                            fh.writelines(json.dumps(it.to_dict(), sort_keys=True) + "\n" for it in buf)
                        part_runs[pkey].append(run_path)
                        buf.clear()
                        spill_files_created += 1

                specimen_keys = sorted(set(part_buffers) | set(part_runs))
                specimen_partition_count = len(specimen_keys)
                specimen_obs_runs: list[Path] = []

                for pkey in specimen_keys:
                    merged_iter, sp_add, mp_add = _bounded_kway_merge_items(
                        part_runs.get(pkey, []),
                        part_buffers.pop(pkey, []),
                        max_fanin=max_merge_fanin,
                        tmp_dir=tmp_dir,
                        prefix=part_slugs[pkey],
                    )
                    spill_files_created += sp_add
                    merge_passes += mp_add

                    spec_obs_path = tmp_dir / f"{part_slugs[pkey]}_obs.jsonl"
                    spec_clon_by_aliquot: dict[tuple[str, str, str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
                    with open(spec_obs_path, "w", encoding="utf-8") as obs_fh:
                        for _, grp_iter in itertools.groupby(merged_iter, key=lambda it: it.rerun_collapse_key()):
                            grp = list(grp_iter)
                            rp = _get_resolved_purity(grp[0].scope.aliquot_join_key())
                            obs_dict, clon_row, disc_list, n_collapsed = _collapse_rerun_group(
                                grp,
                                resolved_purity=rp,
                                compute_direct_ccf=compute_direct_ccf,
                                min_dna_depth=min_dna_depth,
                                min_scrna_power=min_scrna_power,
                                min_detection_power=min_detection_power,
                                rerun_value_tolerance=rerun_value_tolerance,
                            )
                            reruns_collapsed += n_collapsed
                            all_discordant.extend(disc_list)
                            obs_fh.write(json.dumps(obs_dict, sort_keys=True) + "\n")
                            if clon_row is not None:
                                spec_clon_by_aliquot[grp[0].scope.aliquot_join_key()].append(clon_row)

                    specimen_obs_runs.append(spec_obs_path)
                    _emit_specimen_clonality_files(spec_clon_by_aliquot)

                observations_list, obs_sp, obs_mp = _bounded_kway_merge_observations(
                    specimen_obs_runs,
                    max_fanin=max_merge_fanin,
                    tmp_dir=tmp_dir,
                )
                spill_files_created += obs_sp
                merge_passes += obs_mp
        else:
            serial_items: list[LongitudinalEvidenceItem] = []
            for raw_item in items:
                validated = _validate_item(raw_item)
                if validated is None:
                    continue
                items_ingested += 1
                serial_items.append(validated)

            specimen_partition_count = len({it.scope.specimen_partition_key() for it in serial_items})
            serial_items.sort(key=lambda it: it.merge_sort_key())
            merge_passes = 1 if serial_items else 0
            clon_by_aliquot: dict[tuple[str, str, str, str, str, str], list[dict[str, Any]]] = defaultdict(list)

            for _, grp_iter in itertools.groupby(serial_items, key=lambda it: it.rerun_collapse_key()):
                grp = list(grp_iter)
                rp = _get_resolved_purity(grp[0].scope.aliquot_join_key())
                obs_dict, clon_row, disc_list, n_collapsed = _collapse_rerun_group(
                    grp,
                    resolved_purity=rp,
                    compute_direct_ccf=compute_direct_ccf,
                    min_dna_depth=min_dna_depth,
                    min_scrna_power=min_scrna_power,
                    min_detection_power=min_detection_power,
                    rerun_value_tolerance=rerun_value_tolerance,
                )
                reruns_collapsed += n_collapsed
                all_discordant.extend(disc_list)
                observations_list.append(obs_dict)
                if clon_row is not None:
                    clon_by_aliquot[grp[0].scope.aliquot_join_key()].append(clon_row)

            observations_list.sort(key=_observation_sort_key)
            _emit_specimen_clonality_files(clon_by_aliquot)

        # Also save per-specimen purity_evidence.json files (never pooling across specimens/visits!)
        estimates_by_specimen: dict[str, list[PurityEstimate]] = defaultdict(list)
        for est in all_purity_estimates:
            estimates_by_specimen[est.specimen.specimen_id].append(est)
        if estimates_by_specimen:
            purity_dir.mkdir(parents=True, exist_ok=True)
            for spec_id in sorted(estimates_by_specimen):
                ests = tuple(sorted(estimates_by_specimen[spec_id], key=lambda e: e.estimate_id))
                rec = PurityEvidenceRecord(
                    specimen_id=spec_id,
                    estimates=ests,
                    conflicts=detect_purity_conflicts(ests, discordance_threshold=discordance_threshold),
                )
                ppath = save_purity_evidence_record(rec, purity_dir / f"{_safe_slug(spec_id)}.purity_evidence.json")
                purity_paths.append(str(ppath))

        if inferred_pid is None:
            raise LongitudinalIdentityError("Cannot export longitudinal observations without at least one patient_id")
        resolved_ref = expected_ref or "GRCh38"
        ordered_tps = tuple(sorted(tp_id_to_idx.items(), key=lambda kv: (kv[1], kv[0])))

        visit_summaries, qc_summary, pipeline_discordances = _build_symmetric_visit_summaries(
            observations_list, ordered_tps
        )
        all_discordant.extend(pipeline_discordances)

        purity_summary_list = tuple(
            resolved_purity_cache[k].to_dict()
            for k in sorted(resolved_purity_cache)
        )
        all_discordant.sort(
            key=lambda d: (
                d.kind,
                d.patient_id,
                d.specimen_id,
                d.timepoint_id,
                d.region_id,
                d.aliquot_id,
                d.sorted_fraction,
                d.target_id or "",
                d.competing_ids,
            )
        )
        dedup_warnings = tuple(sorted(set(warnings_list)))
        clonality_paths.sort()
        purity_paths.sort()

        elapsed = max(1e-9, time.perf_counter() - started)
        _, peak_mem = tracemalloc.get_traced_memory()
        metrics = IngestionMetrics(
            mode="partitioned_bounded" if partitioned else "serial",
            items_ingested=items_ingested,
            items_emitted=len(observations_list),
            reruns_collapsed=reruns_collapsed,
            uncommitted_rejected=uncommitted_rejected,
            specimen_partitions=specimen_partition_count,
            spill_files_created=spill_files_created,
            merge_passes=merge_passes,
            max_buffer_items=max_buffer_items,
            max_merge_fanin=max_merge_fanin,
            elapsed_seconds=round(elapsed, 6),
            throughput_items_per_sec=round(items_ingested / elapsed, 2),
            peak_memory_bytes=int(peak_mem),
        )

        obs_json_path = out_root / "longitudinal_observations.json"
        obs_tsv_path = (out_root / "longitudinal_observations.tsv") if write_tsv else None

        flags: list[str] = ["--longitudinal-observations", str(obs_json_path)]
        for cp in clonality_paths:
            flags.extend(["--clonality-input", cp])

        result = LongitudinalExportResult(
            patient_id=inferred_pid,
            reference_build=resolved_ref,
            ordered_timepoints=ordered_tps,
            longitudinal_observations_json_path=str(obs_json_path),
            longitudinal_observations_tsv_path=str(obs_tsv_path) if obs_tsv_path is not None else None,
            clonality_input_paths=tuple(clonality_paths),
            purity_evidence_paths=tuple(purity_paths),
            recommended_vaxrank_flags=tuple(flags),
            observations=tuple(observations_list),
            visit_summaries=visit_summaries,
            purity_by_specimen=purity_summary_list,
            discordant_estimates=tuple(all_discordant),
            qc_summary=qc_summary,
            warnings=dedup_warnings,
            metrics=metrics,
        )

        obs_json_path.write_text(json.dumps(result.to_dict(), indent=2) + "\n", encoding="utf-8")
        if obs_tsv_path is not None:
            _write_observations_tsv(observations_list, obs_tsv_path)
        return result
    finally:
        if not was_tracing:
            tracemalloc.stop()


def benchmark_partitioned_vs_serial_export(
    items: Sequence[LongitudinalEvidenceItem],
    output_dir: str | Path,
    *,
    purity_inputs: Sequence[PurityEvidenceRecord | PurityEstimate | str | Path] | None = None,
    max_buffer_items: int = 32,
    max_merge_fanin: int = 4,
    **export_kwargs: Any,
) -> dict[str, Any]:
    """Run both partitioned bounded merge and serial reference export and verify equivalence."""
    root = Path(output_dir).expanduser().resolve()
    part_res = export_longitudinal_to_vaxrank(
        items,
        root / "partitioned",
        purity_inputs=purity_inputs,
        partitioned=True,
        max_buffer_items=max_buffer_items,
        max_merge_fanin=max_merge_fanin,
        **export_kwargs,
    )
    serial_res = export_longitudinal_to_vaxrank(
        items,
        root / "serial",
        purity_inputs=purity_inputs,
        partitioned=False,
        max_buffer_items=max_buffer_items,
        max_merge_fanin=max_merge_fanin,
        **export_kwargs,
    )

    part_clon = {
        Path(p).name: json.loads(Path(p).read_text(encoding="utf-8"))
        for p in part_res.clonality_input_paths
    }
    serial_clon = {
        Path(p).name: json.loads(Path(p).read_text(encoding="utf-8"))
        for p in serial_res.clonality_input_paths
    }

    equivalent = (
        part_res.observations == serial_res.observations
        and part_res.visit_summaries == serial_res.visit_summaries
        and part_res.purity_by_specimen == serial_res.purity_by_specimen
        and [d.to_dict() for d in part_res.discordant_estimates]
        == [d.to_dict() for d in serial_res.discordant_estimates]
        and part_res.qc_summary == serial_res.qc_summary
        and part_clon == serial_clon
    )
    return {
        "equivalent": equivalent,
        "partitioned": part_res.metrics.to_dict(),
        "serial": serial_res.metrics.to_dict(),
        "partitioned_result": part_res,
        "serial_result": serial_res,
    }
