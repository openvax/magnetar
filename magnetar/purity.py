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

"""Shared specimen/aliquot-level tumor purity evidence contract (``openvax2.purity_evidence.v1``).

Provides a stdlib-only, versioned interchange record so expression producers
(e.g. Trufflepig, ``pirl-unc/trufflepig#209``), DNA callers (e.g. PURPLE,
FACETS, PureCN, Sequenza), pathology reviews, and downstream consumers
(e.g. Vaxrank direct DNA CCF estimation, ``openvax/vaxrank#991``) can exchange
tumor purity estimates without:

- conflating RNA-derived tumor content with DNA tumor cell fraction,
- silently averaging across assays or differently enriched aliquots,
- silently turning missing estimates into ``0.0``, or
- mistaking a model fit range or heuristic band for a calibrated confidence interval.
"""

from __future__ import annotations

import csv
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

PURITY_EVIDENCE_SCHEMA = "openvax2.purity_evidence.v1"
PURITY_EVIDENCE_SCHEMA_VERSION = 1

VALID_ASSAYS: tuple[str, ...] = (
    "dna_wgs",
    "dna_wes",
    "dna_targeted_panel",
    "dna_long_read",
    "rna_bulk",
    "rna_scrna",
    "pathology",
    "other",
)
VALID_MODALITIES: tuple[str, ...] = ("dna", "rna", "pathology", "other")
ASSAY_TO_MODALITY: dict[str, str] = {
    "dna_wgs": "dna",
    "dna_wes": "dna",
    "dna_targeted_panel": "dna",
    "dna_long_read": "dna",
    "rna_bulk": "rna",
    "rna_scrna": "rna",
    "pathology": "pathology",
    "other": "other",
}
VALID_QUANTITIES: tuple[str, ...] = (
    "dna_tumor_cell_fraction",
    "rna_tumor_content_estimate",
    "rna_malignant_cell_fraction",
    "pathology_tumor_cellularity",
    "other",
)
QUANTITY_TO_MODALITY: dict[str, str] = {
    "dna_tumor_cell_fraction": "dna",
    "rna_tumor_content_estimate": "rna",
    "rna_malignant_cell_fraction": "rna",
    "pathology_tumor_cellularity": "pathology",
}
VALID_UNITS: tuple[str, ...] = (
    "fraction_of_cells",
    "fraction_of_nuclei",
    "fraction_of_rna_reference_calibrated",
    "fraction_of_transcriptome",
    "fraction_of_barcoded_cells",
    "other",
)
VALID_UNCERTAINTY_STATUSES: tuple[str, ...] = (
    "interval",
    "point_only_unquantified",
    "unavailable",
    "not_applicable",
)
VALID_INTERVAL_TYPES: tuple[str, ...] = (
    "calibrated_confidence_interval",
    "credible_interval",
    "bootstrap_interval",
    "random_effects_interval",
    "model_range",
    "method_spread",
    "expert_range",
    "uncalibrated_heuristic",
)
NON_CALIBRATED_INTERVAL_TYPES: frozenset[str] = frozenset({
    "model_range",
    "method_spread",
    "expert_range",
    "uncalibrated_heuristic",
})
VALID_QC_STATUSES: tuple[str, ...] = ("pass", "warn", "fail", "unavailable", "unknown")
VALID_CONFLICT_POLICIES: tuple[str, ...] = ("fail_ambiguous", "precedence")
DEFAULT_DNA_METHOD_PRECEDENCE: tuple[str, ...] = ("purple", "facets", "purecn", "sequenza")
DEFAULT_RNA_PROXY_HALF_WIDTH = 0.15


def _opt_str(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text if text else None


def _opt_float(value: Any, *, field_name: str) -> float | None:
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        raise TypeError(f"{field_name} must be a number, not bool")
    try:
        num = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} must be a finite float, got {value!r}") from exc
    if not math.isfinite(num):
        raise ValueError(f"{field_name} must be finite, got {value!r}")
    return num


def _require_bool(value: Any, *, field_name: str) -> bool:
    if type(value) is not bool:
        raise ValueError(
            f"{field_name} must be a boolean (true/false), not {type(value).__name__}: {value!r}"
        )
    return value


def _str_tuple(values: Sequence[Any] | None) -> tuple[str, ...]:
    if not values:
        return ()
    return tuple(str(v).strip() for v in values if str(v).strip())


def _json_loads_unique_keys(text: str, *, label: str = "JSON") -> Any:
    def _unique_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, v in pairs:
            if k in out:
                raise ValueError(f"Duplicate key {k!r} in {label}")
            out[k] = v
        return out

    return json.loads(text, object_pairs_hook=_unique_pairs)


@dataclass(frozen=True)
class SpecimenIdentity:
    """Specimen and aliquot/fraction scoping for a purity measurement."""

    specimen_id: str
    aliquot_id: str | None = None
    fraction: str | None = None
    collection_timepoint: str | None = None
    anatomic_region: str | None = None
    patient_id: str | None = None
    preservation: str | None = None

    def __post_init__(self) -> None:
        spec = _opt_str(self.specimen_id)
        if not spec:
            raise ValueError("specimen_id must be non-empty")
        object.__setattr__(self, "specimen_id", spec)
        for attr in ("aliquot_id", "fraction", "collection_timepoint", "anatomic_region", "patient_id", "preservation"):
            object.__setattr__(self, attr, _opt_str(getattr(self, attr)))

    def aliquot_key(self) -> tuple[str, str | None, str | None, str | None, str | None]:
        return (
            self.specimen_id,
            self.aliquot_id,
            self.fraction,
            self.collection_timepoint,
            self.anatomic_region,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "specimen_id": self.specimen_id,
            "aliquot_id": self.aliquot_id,
            "fraction": self.fraction,
            "collection_timepoint": self.collection_timepoint,
            "anatomic_region": self.anatomic_region,
            "patient_id": self.patient_id,
            "preservation": self.preservation,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SpecimenIdentity:
        if not isinstance(data, Mapping):
            raise TypeError("specimen must be a mapping")
        return cls(
            specimen_id=str(data.get("specimen_id") or ""),
            aliquot_id=_opt_str(data.get("aliquot_id")),
            fraction=_opt_str(data.get("fraction")),
            collection_timepoint=_opt_str(data.get("collection_timepoint")),
            anatomic_region=_opt_str(data.get("anatomic_region")),
            patient_id=_opt_str(data.get("patient_id")),
            preservation=_opt_str(data.get("preservation")),
        )


@dataclass(frozen=True)
class PurityUncertainty:
    """Explicit uncertainty representation distinguishing calibrated CIs from model ranges."""

    status: str
    lower: float | None = None
    upper: float | None = None
    interval_type: str | None = None
    confidence_level: float | None = None
    is_calibrated_ci: bool = False
    notes: str = ""

    def __post_init__(self) -> None:
        status_norm = str(self.status or "").strip().lower()
        if status_norm not in VALID_UNCERTAINTY_STATUSES:
            raise ValueError(
                f"uncertainty.status must be one of {VALID_UNCERTAINTY_STATUSES}; got {self.status!r}"
            )
        object.__setattr__(self, "status", status_norm)

        lo = _opt_float(self.lower, field_name="uncertainty.lower")
        hi = _opt_float(self.upper, field_name="uncertainty.upper")
        conf = _opt_float(self.confidence_level, field_name="uncertainty.confidence_level")
        itype = _opt_str(self.interval_type)
        if itype is not None:
            itype = itype.lower()
            if itype not in VALID_INTERVAL_TYPES:
                raise ValueError(
                    f"uncertainty.interval_type must be one of {VALID_INTERVAL_TYPES}; got {self.interval_type!r}"
                )
        is_cal = _require_bool(self.is_calibrated_ci, field_name="uncertainty.is_calibrated_ci")
        object.__setattr__(self, "lower", lo)
        object.__setattr__(self, "upper", hi)
        object.__setattr__(self, "interval_type", itype)
        object.__setattr__(self, "confidence_level", conf)
        object.__setattr__(self, "is_calibrated_ci", is_cal)
        object.__setattr__(self, "notes", str(self.notes or "").strip())

        if status_norm == "interval":
            if lo is None or hi is None:
                raise ValueError("uncertainty.status='interval' requires both lower and upper bounds")
            if not (0.0 <= lo <= hi <= 1.0):
                raise ValueError(f"uncertainty bounds must satisfy 0.0 <= lower <= upper <= 1.0; got [{lo}, {hi}]")
            if itype is None:
                raise ValueError("uncertainty.status='interval' requires an explicit interval_type")
            if itype in NON_CALIBRATED_INTERVAL_TYPES and self.is_calibrated_ci:
                raise ValueError(
                    f"interval_type={itype!r} is not a calibrated confidence interval and cannot set is_calibrated_ci=True"
                )
            if conf is not None and not (0.0 < conf < 1.0):
                raise ValueError(f"confidence_level must be in (0.0, 1.0); got {conf!r}")
        else:
            if lo is not None or hi is not None:
                raise ValueError(f"uncertainty.status={status_norm!r} must not carry lower/upper bounds")
            if self.is_calibrated_ci:
                raise ValueError(f"uncertainty.status={status_norm!r} cannot set is_calibrated_ci=True")

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "lower": self.lower,
            "upper": self.upper,
            "interval_type": self.interval_type,
            "confidence_level": self.confidence_level,
            "is_calibrated_ci": self.is_calibrated_ci,
            "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PurityUncertainty:
        if not isinstance(data, Mapping):
            raise TypeError("uncertainty must be a mapping")
        raw_cal = data.get("is_calibrated_ci", False)
        return cls(
            status=str(data.get("status") or ""),
            lower=_opt_float(data.get("lower"), field_name="uncertainty.lower"),
            upper=_opt_float(data.get("upper"), field_name="uncertainty.upper"),
            interval_type=_opt_str(data.get("interval_type")),
            confidence_level=_opt_float(data.get("confidence_level"), field_name="uncertainty.confidence_level"),
            is_calibrated_ci=_require_bool(raw_cal, field_name="uncertainty.is_calibrated_ci"),
            notes=str(data.get("notes") or ""),
        )


@dataclass(frozen=True)
class PurityMethod:
    """Producer method identity, version, calibration/reference, and component summary."""

    name: str
    version: str | None = None
    calibration_reference: str | None = None
    fallback_path: str | None = None
    components: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        mname = _opt_str(self.name)
        if not mname:
            raise ValueError("method.name must be non-empty")
        object.__setattr__(self, "name", mname)
        object.__setattr__(self, "version", _opt_str(self.version))
        object.__setattr__(self, "calibration_reference", _opt_str(self.calibration_reference))
        object.__setattr__(self, "fallback_path", _opt_str(self.fallback_path))
        comp = dict(self.components) if self.components else {}
        # Ensure JSON serializability up front.
        json.dumps(comp)
        object.__setattr__(self, "components", comp)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "version": self.version,
            "calibration_reference": self.calibration_reference,
            "fallback_path": self.fallback_path,
            "components": dict(self.components),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PurityMethod:
        if not isinstance(data, Mapping):
            raise TypeError("method must be a mapping")
        raw_comp = data.get("components")
        if raw_comp is not None and not isinstance(raw_comp, Mapping):
            raise TypeError("method.components must be a mapping")
        return cls(
            name=str(data.get("name") or ""),
            version=_opt_str(data.get("version")),
            calibration_reference=_opt_str(data.get("calibration_reference")),
            fallback_path=_opt_str(data.get("fallback_path")),
            components=dict(raw_comp) if raw_comp else {},
        )


@dataclass(frozen=True)
class PurityQC:
    """Quality-control status, structured flags, and lineage/sample caveats."""

    status: str = "unknown"
    flags: tuple[str, ...] = field(default_factory=tuple)
    caveats: tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        st = str(self.status or "unknown").strip().lower()
        if st not in VALID_QC_STATUSES:
            raise ValueError(f"qc.status must be one of {VALID_QC_STATUSES}; got {self.status!r}")
        object.__setattr__(self, "status", st)
        object.__setattr__(self, "flags", _str_tuple(self.flags))
        object.__setattr__(self, "caveats", _str_tuple(self.caveats))

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "flags": list(self.flags),
            "caveats": list(self.caveats),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> PurityQC:
        if data is None:
            return cls()
        if not isinstance(data, Mapping):
            raise TypeError("qc must be a mapping")
        return cls(
            status=str(data.get("status") or "unknown"),
            flags=_str_tuple(data.get("flags")),
            caveats=_str_tuple(data.get("caveats")),
        )


@dataclass(frozen=True)
class SourceReceipt:
    """Provenance receipt linking an estimate back to its upstream artifact."""

    uri: str
    format: str = ""
    sha256: str | None = None
    generated_at: str | None = None
    producer: str | None = None

    def __post_init__(self) -> None:
        uri_clean = _opt_str(self.uri)
        if not uri_clean:
            raise ValueError("source.uri must be non-empty")
        object.__setattr__(self, "uri", uri_clean)
        object.__setattr__(self, "format", str(self.format or "").strip())
        object.__setattr__(self, "sha256", _opt_str(self.sha256))
        object.__setattr__(self, "generated_at", _opt_str(self.generated_at))
        object.__setattr__(self, "producer", _opt_str(self.producer))

    def to_dict(self) -> dict[str, Any]:
        return {
            "uri": self.uri,
            "format": self.format,
            "sha256": self.sha256,
            "generated_at": self.generated_at,
            "producer": self.producer,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> SourceReceipt | None:
        if data is None:
            return None
        if not isinstance(data, Mapping):
            raise TypeError("source must be a mapping")
        return cls(
            uri=str(data.get("uri") or ""),
            format=str(data.get("format") or ""),
            sha256=_opt_str(data.get("sha256")),
            generated_at=_opt_str(data.get("generated_at")),
            producer=_opt_str(data.get("producer")),
        )


@dataclass(frozen=True)
class PurityEstimate:
    """One specimen/aliquot-scoped tumor purity or cellularity measurement."""

    estimate_id: str
    specimen: SpecimenIdentity
    assay: str
    quantity: str
    units: str
    point_estimate: float | None
    uncertainty: PurityUncertainty
    method: PurityMethod
    modality: str | None = None
    qc: PurityQC = field(default_factory=PurityQC)
    source: SourceReceipt | None = None
    notes: tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        eid = _opt_str(self.estimate_id)
        if not eid:
            raise ValueError("estimate_id must be non-empty")
        object.__setattr__(self, "estimate_id", eid)

        assay_norm = str(self.assay or "").strip().lower()
        if assay_norm not in VALID_ASSAYS:
            raise ValueError(f"assay must be one of {VALID_ASSAYS}; got {self.assay!r}")
        object.__setattr__(self, "assay", assay_norm)

        expected_mod = ASSAY_TO_MODALITY[assay_norm]
        mod_norm = str(self.modality or expected_mod).strip().lower()
        if mod_norm not in VALID_MODALITIES:
            raise ValueError(f"modality must be one of {VALID_MODALITIES}; got {self.modality!r}")
        if assay_norm != "other" and mod_norm != expected_mod:
            raise ValueError(
                f"modality={mod_norm!r} conflicts with assay={assay_norm!r} (expected {expected_mod!r})"
            )
        object.__setattr__(self, "modality", mod_norm)

        qty_norm = str(self.quantity or "").strip().lower()
        if qty_norm not in VALID_QUANTITIES:
            raise ValueError(f"quantity must be one of {VALID_QUANTITIES}; got {self.quantity!r}")
        expected_qty_mod = QUANTITY_TO_MODALITY.get(qty_norm)
        if expected_qty_mod is not None and mod_norm != expected_qty_mod:
            raise ValueError(
                f"quantity={qty_norm!r} requires modality={expected_qty_mod!r}; got modality={mod_norm!r}"
            )
        object.__setattr__(self, "quantity", qty_norm)

        units_norm = str(self.units or "").strip().lower()
        if units_norm not in VALID_UNITS:
            raise ValueError(f"units must be one of {VALID_UNITS}; got {self.units!r}")
        object.__setattr__(self, "units", units_norm)

        pt = _opt_float(self.point_estimate, field_name="point_estimate")
        if pt is not None:
            if not (0.0 <= pt <= 1.0):
                raise ValueError(f"point_estimate must be in [0.0, 1.0]; got {pt!r}")
            if self.uncertainty.status == "interval":
                assert self.uncertainty.lower is not None and self.uncertainty.upper is not None
                if pt < self.uncertainty.lower - 1e-9 or pt > self.uncertainty.upper + 1e-9:
                    raise ValueError(
                        f"point_estimate ({pt}) must lie within uncertainty interval "
                        f"[{self.uncertainty.lower}, {self.uncertainty.upper}]"
                    )
        else:
            if self.uncertainty.status not in ("unavailable", "not_applicable"):
                raise ValueError(
                    "Missing point_estimate (None) requires uncertainty.status='unavailable' or 'not_applicable'"
                )
        object.__setattr__(self, "point_estimate", pt)
        object.__setattr__(self, "notes", _str_tuple(self.notes))

    @property
    def is_usable_for_ccf(self) -> bool:
        """True when a positive finite point estimate passed (or was not failed by) QC."""
        return (
            self.point_estimate is not None
            and 0.0 < self.point_estimate <= 1.0
            and self.qc.status != "fail"
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "estimate_id": self.estimate_id,
            "specimen": self.specimen.to_dict(),
            "assay": self.assay,
            "modality": self.modality,
            "quantity": self.quantity,
            "units": self.units,
            "point_estimate": self.point_estimate,
            "uncertainty": self.uncertainty.to_dict(),
            "method": self.method.to_dict(),
            "qc": self.qc.to_dict(),
            "source": self.source.to_dict() if self.source is not None else None,
            "notes": list(self.notes),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PurityEstimate:
        if not isinstance(data, Mapping):
            raise TypeError("estimate must be a mapping")
        return cls(
            estimate_id=str(data.get("estimate_id") or ""),
            specimen=SpecimenIdentity.from_dict(data.get("specimen") or {}),
            assay=str(data.get("assay") or ""),
            modality=_opt_str(data.get("modality")),
            quantity=str(data.get("quantity") or ""),
            units=str(data.get("units") or ""),
            point_estimate=_opt_float(data.get("point_estimate"), field_name="point_estimate"),
            uncertainty=PurityUncertainty.from_dict(data.get("uncertainty") or {}),
            method=PurityMethod.from_dict(data.get("method") or {}),
            qc=PurityQC.from_dict(data.get("qc")),
            source=SourceReceipt.from_dict(data.get("source")),
            notes=_str_tuple(data.get("notes")),
        )


@dataclass(frozen=True)
class PurityConflict:
    """Explicitly surfaced disagreement or ambiguity across estimates/aliquots."""

    kind: str
    estimate_ids: tuple[str, ...]
    max_difference: float | None
    summary: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "estimate_ids": list(self.estimate_ids),
            "max_difference": self.max_difference,
            "summary": self.summary,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PurityConflict:
        if not isinstance(data, Mapping):
            raise TypeError("conflict must be a mapping")
        return cls(
            kind=str(data.get("kind") or "").strip(),
            estimate_ids=_str_tuple(data.get("estimate_ids")),
            max_difference=_opt_float(data.get("max_difference"), field_name="conflict.max_difference"),
            summary=str(data.get("summary") or "").strip(),
        )


def detect_purity_conflicts(
    estimates: Sequence[PurityEstimate],
    *,
    discordance_threshold: float = 0.15,
) -> tuple[PurityConflict, ...]:
    """Identify within-aliquot DNA discordance, cross-aliquot enrichment splits,
    and cross-assay disagreements without ever averaging across estimates."""
    usable = [e for e in estimates if e.is_usable_for_ccf and e.point_estimate is not None]
    conflicts: list[PurityConflict] = []

    # 1. Within-aliquot DNA or RNA caller discordance
    by_mod_aliquot: dict[tuple[str, tuple[str, str | None, str | None, str | None, str | None]], list[PurityEstimate]] = {}
    for est in usable:
        if est.modality in ("dna", "rna"):
            by_mod_aliquot.setdefault((est.modality, est.specimen.aliquot_key()), []).append(est)
    for (mod, key), group in by_mod_aliquot.items():
        if len(group) >= 2:
            pts = [float(e.point_estimate) for e in group if e.point_estimate is not None]
            diff = round(max(pts) - min(pts), 4)
            if diff >= discordance_threshold:
                conflicts.append(
                    PurityConflict(
                        kind=f"within_aliquot_{mod}_discordance",
                        estimate_ids=tuple(e.estimate_id for e in group),
                        max_difference=diff,
                        summary=(
                            f"Matched {mod.upper()} estimates on specimen={key[0]!r} aliquot={key[1]!r} "
                            f"disagree by {diff:.2f} ({min(pts):.2f} vs {max(pts):.2f}); "
                            f"do not silently average."
                        ),
                    )
                )

    # 2. Differently enriched / distinct aliquots within the same specimen
    #    Trigger when distinct enrichment fractions exist across estimates, or
    #    multiple distinct (aliquot_id, fraction) pairs exist within the same modality.
    distinct_fractions = {e.specimen.fraction for e in usable if e.specimen.fraction is not None}
    same_mod_multi_aliquot = False
    by_mod_aliquots: dict[str, set[tuple[str | None, str | None]]] = {}
    for est in usable:
        mod_key = est.modality or "other"
        by_mod_aliquots.setdefault(mod_key, set()).add((est.specimen.aliquot_id, est.specimen.fraction))
    if any(len(pairs) >= 2 for pairs in by_mod_aliquots.values()):
        same_mod_multi_aliquot = True

    if len(distinct_fractions) >= 2 or same_mod_multi_aliquot:
        distinct_aliquots = list(dict.fromkeys((e.specimen.aliquot_id, e.specimen.fraction) for e in usable))
        all_pts = [float(e.point_estimate) for e in usable if e.point_estimate is not None]
        diff = round(max(all_pts) - min(all_pts), 4) if all_pts else None
        labels = [
            f"{aliquot or 'unspecified_aliquot'} ({frac or 'unspecified_fraction'})"
            for aliquot, frac in distinct_aliquots
        ]
        conflicts.append(
            PurityConflict(
                kind="cross_aliquot_enrichment_difference",
                estimate_ids=tuple(e.estimate_id for e in usable),
                max_difference=diff,
                summary=(
                    f"Multiple aliquots/fractions present ({', '.join(labels)}); "
                    f"select by explicit target_aliquot_id/target_fraction rather than pooling."
                ),
            )
        )

    # 3. Cross-assay / cross-modality discordance
    modalities = sorted({e.modality for e in usable if e.modality is not None})
    if len(modalities) >= 2:
        pts = [float(e.point_estimate) for e in usable if e.point_estimate is not None]
        diff = round(max(pts) - min(pts), 4)
        if diff >= discordance_threshold:
            detail = ", ".join(
                f"{e.estimate_id} ({e.assay}/{e.quantity}={e.point_estimate:.2f})"
                for e in usable
                if e.point_estimate is not None
            )
            conflicts.append(
                PurityConflict(
                    kind="cross_assay_discordance",
                    estimate_ids=tuple(e.estimate_id for e in usable),
                    max_difference=diff,
                    summary=(
                        f"Cross-assay estimates disagree by {diff:.2f} across {', '.join(modalities)} "
                        f"({detail}); preserve separate quantities and units without averaging."
                    ),
                )
            )

    return tuple(conflicts)


@dataclass(frozen=True)
class PurityEvidenceRecord:
    """Versioned container holding all tumor purity estimates for one specimen."""

    specimen_id: str
    estimates: tuple[PurityEstimate, ...] = field(default_factory=tuple)
    conflicts: tuple[PurityConflict, ...] = field(default_factory=tuple)
    notes: tuple[str, ...] = field(default_factory=tuple)
    schema: str = PURITY_EVIDENCE_SCHEMA
    schema_version: int = PURITY_EVIDENCE_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema != PURITY_EVIDENCE_SCHEMA or self.schema_version != PURITY_EVIDENCE_SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported purity evidence schema ({self.schema!r}, v{self.schema_version}); "
                f"expected ({PURITY_EVIDENCE_SCHEMA!r}, v{PURITY_EVIDENCE_SCHEMA_VERSION})"
            )
        spec = _opt_str(self.specimen_id)
        if not spec:
            raise ValueError("specimen_id must be non-empty")
        object.__setattr__(self, "specimen_id", spec)

        seen_ids: set[str] = set()
        est_tuple = tuple(self.estimates)
        for est in est_tuple:
            if est.estimate_id in seen_ids:
                raise ValueError(f"Duplicate estimate_id {est.estimate_id!r} in purity evidence record")
            seen_ids.add(est.estimate_id)
            if est.specimen.specimen_id != spec:
                raise ValueError(
                    f"Estimate {est.estimate_id!r} specimen_id={est.specimen.specimen_id!r} "
                    f"does not match record specimen_id={spec!r}"
                )
        object.__setattr__(self, "estimates", est_tuple)
        object.__setattr__(self, "conflicts", tuple(self.conflicts))
        object.__setattr__(self, "notes", _str_tuple(self.notes))

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "schema_version": self.schema_version,
            "specimen_id": self.specimen_id,
            "estimates": [e.to_dict() for e in self.estimates],
            "conflicts": [c.to_dict() for c in self.conflicts],
            "notes": list(self.notes),
        }

    def to_json(self, *, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent) + "\n"

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PurityEvidenceRecord:
        if not isinstance(data, Mapping):
            raise TypeError("PurityEvidenceRecord payload must be a JSON object")
        raw_estimates = data.get("estimates")
        if not isinstance(raw_estimates, list):
            raise TypeError("PurityEvidenceRecord 'estimates' must be a list")
        raw_conflicts = data.get("conflicts") or []
        if not isinstance(raw_conflicts, list):
            raise TypeError("PurityEvidenceRecord 'conflicts' must be a list")
        return cls(
            schema=str(data.get("schema") or ""),
            schema_version=int(data.get("schema_version") or 0),
            specimen_id=str(data.get("specimen_id") or ""),
            estimates=tuple(PurityEstimate.from_dict(item) for item in raw_estimates),
            conflicts=tuple(PurityConflict.from_dict(item) for item in raw_conflicts),
            notes=_str_tuple(data.get("notes")),
        )

    @classmethod
    def from_json(cls, text: str, *, label: str = "purity_evidence.json") -> PurityEvidenceRecord:
        payload = _json_loads_unique_keys(text, label=label)
        return cls.from_dict(payload)


@dataclass(frozen=True)
class CCFSensitivityPoint:
    """Single-variant nuclear CCF sensitivity across a purity interval."""

    vaf: float
    cn_total: float
    cn_normal: float
    multiplicity: float
    ccf_at_point: float
    ccf_at_lower_purity: float
    ccf_at_upper_purity: float
    ccf_min: float
    ccf_max: float
    ccf_span: float
    clonal_at_point: bool
    clonal_at_lower_purity: bool
    clonal_at_upper_purity: bool
    clonality_label_changes: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "vaf": self.vaf,
            "cn_total": self.cn_total,
            "cn_normal": self.cn_normal,
            "multiplicity": self.multiplicity,
            "ccf_at_point": self.ccf_at_point,
            "ccf_at_lower_purity": self.ccf_at_lower_purity,
            "ccf_at_upper_purity": self.ccf_at_upper_purity,
            "ccf_min": self.ccf_min,
            "ccf_max": self.ccf_max,
            "ccf_span": self.ccf_span,
            "clonal_at_point": self.clonal_at_point,
            "clonal_at_lower_purity": self.clonal_at_lower_purity,
            "clonal_at_upper_purity": self.clonal_at_upper_purity,
            "clonality_label_changes": self.clonality_label_changes,
        }


@dataclass(frozen=True)
class PurityCCFSensitivity:
    """CCF sensitivity summary across a purity interval (especially for RNA-proxy fallback)."""

    point_purity: float
    lower_purity: float
    upper_purity: float
    interval_source: str
    interval_type: str | None
    is_calibrated_ci: bool
    clonal_threshold: float
    profiles: tuple[CCFSensitivityPoint, ...]
    notes: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "point_purity": self.point_purity,
            "lower_purity": self.lower_purity,
            "upper_purity": self.upper_purity,
            "interval_source": self.interval_source,
            "interval_type": self.interval_type,
            "is_calibrated_ci": self.is_calibrated_ci,
            "clonal_threshold": self.clonal_threshold,
            "profiles": [p.to_dict() for p in self.profiles],
            "notes": list(self.notes),
        }


def _vaf_to_ccf(
    vaf: float,
    purity: float,
    *,
    cn_total: float = 2.0,
    cn_normal: float = 2.0,
    multiplicity: float = 1.0,
) -> float:
    denom = purity * multiplicity
    if denom <= 0.0:
        return 1.0
    ccf = vaf * (purity * cn_total + (1.0 - purity) * cn_normal) / denom
    return round(max(0.0, min(1.0, ccf)), 4)


def compute_ccf_purity_sensitivity(
    point_purity: float,
    *,
    lower_purity: float | None = None,
    upper_purity: float | None = None,
    interval_source: str = "estimate_uncertainty_interval",
    interval_type: str | None = None,
    is_calibrated_ci: bool = False,
    vafs: Sequence[float] = (0.10, 0.25, 0.40),
    alt_reads: int | None = None,
    total_depth: int | None = None,
    cn_total: float = 2.0,
    cn_normal: float = 2.0,
    multiplicity: float = 1.0,
    clonal_threshold: float = 0.85,
) -> PurityCCFSensitivity:
    """Evaluate nuclear CCF sensitivity across ``[lower_purity, upper_purity]``."""
    p_pt = float(point_purity)
    if not (0.0 < p_pt <= 1.0):
        raise ValueError(f"point_purity must be in (0.0, 1.0]; got {point_purity!r}")
    if lower_purity is None or upper_purity is None:
        p_lo = max(0.05, round(p_pt - DEFAULT_RNA_PROXY_HALF_WIDTH, 4))
        p_hi = min(1.0, round(p_pt + DEFAULT_RNA_PROXY_HALF_WIDTH, 4))
        effective_source = "default_rna_proxy_fallback_band"
    else:
        p_lo = max(0.01, min(1.0, float(lower_purity)))
        p_hi = max(p_lo, min(1.0, float(upper_purity)))
        effective_source = interval_source

    eval_vafs: list[float] = []
    if alt_reads is not None and total_depth is not None:
        if total_depth <= 0 or alt_reads < 0 or alt_reads > total_depth:
            raise ValueError(f"Invalid read counts alt_reads={alt_reads}, total_depth={total_depth}")
        eval_vafs.append(round(alt_reads / total_depth, 4))
    else:
        for v in vafs:
            fv = float(v)
            if not (0.0 <= fv <= 1.0):
                raise ValueError(f"VAF must be in [0.0, 1.0]; got {v!r}")
            eval_vafs.append(round(fv, 4))

    profiles: list[CCFSensitivityPoint] = []
    for vaf in eval_vafs:
        c_pt = _vaf_to_ccf(vaf, p_pt, cn_total=cn_total, cn_normal=cn_normal, multiplicity=multiplicity)
        c_lo = _vaf_to_ccf(vaf, p_lo, cn_total=cn_total, cn_normal=cn_normal, multiplicity=multiplicity)
        c_hi = _vaf_to_ccf(vaf, p_hi, cn_total=cn_total, cn_normal=cn_normal, multiplicity=multiplicity)
        c_min = min(c_pt, c_lo, c_hi)
        c_max = max(c_pt, c_lo, c_hi)
        cl_pt = c_pt >= clonal_threshold
        cl_lo = c_lo >= clonal_threshold
        cl_hi = c_hi >= clonal_threshold
        profiles.append(
            CCFSensitivityPoint(
                vaf=vaf,
                cn_total=float(cn_total),
                cn_normal=float(cn_normal),
                multiplicity=float(multiplicity),
                ccf_at_point=c_pt,
                ccf_at_lower_purity=c_lo,
                ccf_at_upper_purity=c_hi,
                ccf_min=c_min,
                ccf_max=c_max,
                ccf_span=round(c_max - c_min, 4),
                clonal_at_point=cl_pt,
                clonal_at_lower_purity=cl_lo,
                clonal_at_upper_purity=cl_hi,
                clonality_label_changes=len({cl_pt, cl_lo, cl_hi}) > 1,
            )
        )

    is_cal = _require_bool(is_calibrated_ci, field_name="is_calibrated_ci")
    notes: list[str] = []
    if not is_cal:
        notes.append(
            f"Purity interval ({interval_type or effective_source}) is not a calibrated confidence interval; "
            f"CCF bounds reflect sensitivity across the supplied purity range."
        )
    if any(p.clonality_label_changes for p in profiles):
        notes.append("Clonal vs. subclonal classification flips across the purity interval for at least one VAF.")

    return PurityCCFSensitivity(
        point_purity=round(p_pt, 4),
        lower_purity=round(p_lo, 4),
        upper_purity=round(p_hi, 4),
        interval_source=effective_source,
        interval_type=interval_type,
        is_calibrated_ci=is_cal,
        clonal_threshold=float(clonal_threshold),
        profiles=tuple(profiles),
        notes=tuple(notes),
    )


@dataclass(frozen=True)
class PuritySelectionResult:
    """Resolved consumer decision for selecting purity for DNA CCF estimation."""

    status: str
    specimen_id: str
    target_aliquot_id: str | None
    selected: PurityEstimate | None
    selected_purity: float | None
    selected_interval: tuple[float, float] | None
    vaxrank_purity_modality: str | None
    vaxrank_allow_rna_purity_proxy: bool
    rna_proxy_requested_reason: str | None = None
    candidate_estimate_ids: tuple[str, ...] = field(default_factory=tuple)
    conflicts: tuple[PurityConflict, ...] = field(default_factory=tuple)
    ccf_sensitivity: PurityCCFSensitivity | None = None
    warnings: tuple[str, ...] = field(default_factory=tuple)

    def to_vaxrank_direct_ccf_kwargs(self) -> dict[str, Any]:
        """Return keyword arguments matching ``vaxrank.clonality.estimate_direct_dna_ccf()``."""
        if self.selected is None or self.selected_purity is None or self.vaxrank_purity_modality is None:
            raise ValueError(
                f"Cannot build Vaxrank direct-CCF arguments from unresolved selection status={self.status!r}"
            )
        source_label = self.selected.method.name
        if self.selected.method.version:
            source_label = f"{source_label}@{self.selected.method.version}"
        return {
            "tumor_purity": self.selected_purity,
            "purity_ci": self.selected_interval,
            "purity_modality": self.vaxrank_purity_modality,
            "purity_source": f"{source_label}:{self.selected.estimate_id}",
            "allow_rna_purity_proxy": self.vaxrank_allow_rna_purity_proxy,
            "specimen_id": self.selected.specimen.specimen_id,
            "aliquot_id": self.selected.specimen.aliquot_id or "",
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "magnetar.purity_selection.v1",
            "status": self.status,
            "specimen_id": self.specimen_id,
            "target_aliquot_id": self.target_aliquot_id,
            "selected_estimate_id": self.selected.estimate_id if self.selected is not None else None,
            "selected": self.selected.to_dict() if self.selected is not None else None,
            "selected_purity": self.selected_purity,
            "selected_interval": list(self.selected_interval) if self.selected_interval is not None else None,
            "vaxrank_purity_modality": self.vaxrank_purity_modality,
            "vaxrank_allow_rna_purity_proxy": self.vaxrank_allow_rna_purity_proxy,
            "rna_proxy_requested_reason": self.rna_proxy_requested_reason,
            "candidate_estimate_ids": list(self.candidate_estimate_ids),
            "conflicts": [c.to_dict() for c in self.conflicts],
            "ccf_sensitivity": self.ccf_sensitivity.to_dict() if self.ccf_sensitivity is not None else None,
            "warnings": list(self.warnings),
        }


def _matches_target(
    est: PurityEstimate,
    *,
    target_aliquot_id: str | None,
    target_fraction: str | None,
    target_timepoint: str | None,
    target_region: str | None,
) -> bool:
    return (
        (target_aliquot_id is None or est.specimen.aliquot_id == target_aliquot_id)
        and (target_fraction is None or est.specimen.fraction == target_fraction)
        and (target_timepoint is None or est.specimen.collection_timepoint == target_timepoint)
        and (target_region is None or est.specimen.anatomic_region == target_region)
    )


def _method_rank(est: PurityEstimate, precedence: Sequence[str]) -> tuple[int, int, str]:
    m = est.method.name.lower()
    idx = precedence.index(m) if m in precedence else len(precedence)
    qc_rank = 0 if est.qc.status == "pass" else (1 if est.qc.status in ("unknown", "warn") else 2)
    return (idx, qc_rank, est.estimate_id)


def select_purity_for_dna_ccf(
    record: PurityEvidenceRecord,
    *,
    target_aliquot_id: str | None = None,
    target_fraction: str | None = None,
    target_timepoint: str | None = None,
    target_region: str | None = None,
    allow_rna_proxy: bool = False,
    rna_proxy_requested_reason: str | None = None,
    allow_unmatched_dna_aliquot: bool = False,
    conflict_policy: str = "fail_ambiguous",
    discordance_threshold: float = 0.15,
    preferred_dna_methods: Sequence[str] = DEFAULT_DNA_METHOD_PRECEDENCE,
    include_ccf_sensitivity: bool = False,
    vafs: Sequence[float] = (0.10, 0.25, 0.40),
    alt_reads: int | None = None,
    total_depth: int | None = None,
    cn_total: float = 2.0,
    cn_normal: float = 2.0,
    multiplicity: float = 1.0,
    clonal_threshold: float = 0.85,
) -> PuritySelectionResult:
    """Select an appropriate purity input for DNA CCF estimation from a ``PurityEvidenceRecord``.

    Selection policy:
    1. Prefer a matched DNA aliquot estimate (``modality == "dna"`` matching target aliquot/fraction/timepoint/region).
    2. Never silently pool or average across assays, callers, or differently enriched aliquots.
    3. Surface ambiguous aliquot mappings or discordant same-aliquot DNA estimates.
    4. Fall back to an RNA-derived purity proxy ONLY when ``allow_rna_proxy=True``, preserving its
       quantity/units/caveats and computing CCF sensitivity across its uncertainty interval.
    """
    policy_norm = str(conflict_policy or "fail_ambiguous").strip().lower()
    if policy_norm not in VALID_CONFLICT_POLICIES:
        raise ValueError(f"conflict_policy must be one of {VALID_CONFLICT_POLICIES}; got {conflict_policy!r}")

    t_aliquot = _opt_str(target_aliquot_id)
    t_fraction = _opt_str(target_fraction)
    t_timepoint = _opt_str(target_timepoint)
    t_region = _opt_str(target_region)
    proxy_reason = _opt_str(rna_proxy_requested_reason)

    detected_conflicts = list(detect_purity_conflicts(record.estimates, discordance_threshold=discordance_threshold))
    existing_keys = {(c.kind, c.estimate_ids) for c in detected_conflicts}
    for c in record.conflicts:
        if (c.kind, c.estimate_ids) not in existing_keys:
            detected_conflicts.append(c)

    usable = [e for e in record.estimates if e.is_usable_for_ccf]
    warnings_list: list[str] = []

    if not usable:
        warnings_list.append("No usable purity estimate with positive point_estimate and non-failed QC is available.")
        return PuritySelectionResult(
            status="missing",
            specimen_id=record.specimen_id,
            target_aliquot_id=t_aliquot,
            selected=None,
            selected_purity=None,
            selected_interval=None,
            vaxrank_purity_modality=None,
            vaxrank_allow_rna_purity_proxy=False,
            candidate_estimate_ids=(),
            conflicts=tuple(detected_conflicts),
            warnings=tuple(warnings_list),
        )

    dna_usable = [e for e in usable if e.modality == "dna"]
    dna_matched = [
        e
        for e in dna_usable
        if _matches_target(
            e,
            target_aliquot_id=t_aliquot,
            target_fraction=t_fraction,
            target_timepoint=t_timepoint,
            target_region=t_region,
        )
    ]

    # Check whether matched DNA estimates span distinct aliquots, enrichment fractions, timepoints, or regions
    if dna_matched:
        distinct_dna_aliquots = {
            (
                e.specimen.aliquot_id,
                e.specimen.fraction,
                e.specimen.collection_timepoint,
                e.specimen.anatomic_region,
            )
            for e in dna_matched
        }
        if len(distinct_dna_aliquots) > 1:
            amb = PurityConflict(
                kind="ambiguous_aliquot_mapping",
                estimate_ids=tuple(e.estimate_id for e in dna_matched),
                max_difference=round(
                    max(float(e.point_estimate) for e in dna_matched if e.point_estimate is not None)
                    - min(float(e.point_estimate) for e in dna_matched if e.point_estimate is not None),
                    4,
                ),
                summary=(
                    "Multiple DNA aliquots/fractions match the query; pass explicit target_aliquot_id "
                    "or target_fraction so differently enriched aliquots are never conflated."
                ),
            )
            detected_conflicts.append(amb)
            warnings_list.append(amb.summary)
            return PuritySelectionResult(
                status="ambiguous",
                specimen_id=record.specimen_id,
                target_aliquot_id=t_aliquot,
                selected=None,
                selected_purity=None,
                selected_interval=None,
                vaxrank_purity_modality=None,
                vaxrank_allow_rna_purity_proxy=False,
                candidate_estimate_ids=tuple(e.estimate_id for e in dna_matched),
                conflicts=tuple(detected_conflicts),
                warnings=tuple(warnings_list),
            )

        pts = [float(e.point_estimate) for e in dna_matched if e.point_estimate is not None]
        if len(dna_matched) > 1 and (max(pts) - min(pts)) >= discordance_threshold and policy_norm == "fail_ambiguous":
            warnings_list.append(
                f"Matched DNA estimates disagree by {max(pts) - min(pts):.2f}; "
                "refusing silent averaging (set conflict_policy='precedence' to pick by caller order)."
            )
            return PuritySelectionResult(
                status="ambiguous",
                specimen_id=record.specimen_id,
                target_aliquot_id=t_aliquot,
                selected=None,
                selected_purity=None,
                selected_interval=None,
                vaxrank_purity_modality=None,
                vaxrank_allow_rna_purity_proxy=False,
                candidate_estimate_ids=tuple(e.estimate_id for e in dna_matched),
                conflicts=tuple(detected_conflicts),
                warnings=tuple(warnings_list),
            )

        chosen = min(dna_matched, key=lambda e: _method_rank(e, preferred_dna_methods))
        assert chosen.point_estimate is not None
        interval = (
            (chosen.uncertainty.lower, chosen.uncertainty.upper)
            if chosen.uncertainty.status == "interval"
            and chosen.uncertainty.lower is not None
            and chosen.uncertainty.upper is not None
            else None
        )
        if any(c.kind == "cross_assay_discordance" for c in detected_conflicts):
            warnings_list.append(
                "Cross-assay purity discordance detected; selected matched DNA aliquot without averaging across assays."
            )
        sens = (
            compute_ccf_purity_sensitivity(
                chosen.point_estimate,
                lower_purity=interval[0] if interval else None,
                upper_purity=interval[1] if interval else None,
                interval_type=chosen.uncertainty.interval_type,
                is_calibrated_ci=chosen.uncertainty.is_calibrated_ci,
                vafs=vafs,
                alt_reads=alt_reads,
                total_depth=total_depth,
                cn_total=cn_total,
                cn_normal=cn_normal,
                multiplicity=multiplicity,
                clonal_threshold=clonal_threshold,
            )
            if (include_ccf_sensitivity or (alt_reads is not None and total_depth is not None))
            else None
        )
        return PuritySelectionResult(
            status="matched_dna_aliquot",
            specimen_id=record.specimen_id,
            target_aliquot_id=t_aliquot or chosen.specimen.aliquot_id,
            selected=chosen,
            selected_purity=chosen.point_estimate,
            selected_interval=interval,
            vaxrank_purity_modality="dna",
            vaxrank_allow_rna_purity_proxy=False,
            candidate_estimate_ids=tuple(e.estimate_id for e in dna_matched),
            conflicts=tuple(detected_conflicts),
            ccf_sensitivity=sens,
            warnings=tuple(warnings_list),
        )

    # DNA estimates exist on other aliquots/fractions, but none matched target_aliquot_id/target_fraction
    if dna_usable and not allow_unmatched_dna_aliquot:
        amb = PurityConflict(
            kind="ambiguous_aliquot_mapping",
            estimate_ids=tuple(e.estimate_id for e in dna_usable),
            max_difference=None,
            summary=(
                f"No DNA estimate matched target aliquot={t_aliquot!r}/fraction={t_fraction!r}; "
                "refusing to silently borrow DNA purity from a differently scoped aliquot."
            ),
        )
        detected_conflicts.append(amb)
        warnings_list.append(amb.summary)
        return PuritySelectionResult(
            status="ambiguous",
            specimen_id=record.specimen_id,
            target_aliquot_id=t_aliquot,
            selected=None,
            selected_purity=None,
            selected_interval=None,
            vaxrank_purity_modality=None,
            vaxrank_allow_rna_purity_proxy=False,
            candidate_estimate_ids=tuple(e.estimate_id for e in dna_usable),
            conflicts=tuple(detected_conflicts),
            warnings=tuple(warnings_list),
        )

    if dna_usable and allow_unmatched_dna_aliquot:
        dna_scope_matched = [
            e
            for e in dna_usable
            if _matches_target(
                e,
                target_aliquot_id=None,
                target_fraction=t_fraction,
                target_timepoint=t_timepoint,
                target_region=t_region,
            )
        ]
        if not dna_scope_matched:
            warnings_list.append(
                f"No DNA estimate matched requested scope (fraction={t_fraction!r}, "
                f"timepoint={t_timepoint!r}, region={t_region!r}); refusing out-of-scope DNA fallback."
            )
            return PuritySelectionResult(
                status="missing",
                specimen_id=record.specimen_id,
                target_aliquot_id=t_aliquot,
                selected=None,
                selected_purity=None,
                selected_interval=None,
                vaxrank_purity_modality=None,
                vaxrank_allow_rna_purity_proxy=False,
                candidate_estimate_ids=(),
                conflicts=tuple(detected_conflicts),
                warnings=tuple(warnings_list),
            )
        if len(
            {
                (
                    e.specimen.aliquot_id,
                    e.specimen.fraction,
                    e.specimen.collection_timepoint,
                    e.specimen.anatomic_region,
                )
                for e in dna_scope_matched
            }
        ) > 1:
            warnings_list.append("Multiple unmatched DNA aliquots exist; refusing ambiguous unmatched fallback.")
            return PuritySelectionResult(
                status="ambiguous",
                specimen_id=record.specimen_id,
                target_aliquot_id=t_aliquot,
                selected=None,
                selected_purity=None,
                selected_interval=None,
                vaxrank_purity_modality=None,
                vaxrank_allow_rna_purity_proxy=False,
                candidate_estimate_ids=tuple(e.estimate_id for e in dna_scope_matched),
                conflicts=tuple(detected_conflicts),
                warnings=tuple(warnings_list),
            )
        dna_pts = [float(e.point_estimate) for e in dna_scope_matched if e.point_estimate is not None]
        if (
            len(dna_scope_matched) > 1
            and (max(dna_pts) - min(dna_pts)) >= discordance_threshold
            and policy_norm == "fail_ambiguous"
        ):
            warnings_list.append(
                f"Unmatched DNA fallback estimates disagree by {max(dna_pts) - min(dna_pts):.2f}; "
                "refusing silent averaging (set conflict_policy='precedence' to pick by caller order)."
            )
            return PuritySelectionResult(
                status="ambiguous",
                specimen_id=record.specimen_id,
                target_aliquot_id=t_aliquot,
                selected=None,
                selected_purity=None,
                selected_interval=None,
                vaxrank_purity_modality=None,
                vaxrank_allow_rna_purity_proxy=False,
                candidate_estimate_ids=tuple(e.estimate_id for e in dna_scope_matched),
                conflicts=tuple(detected_conflicts),
                warnings=tuple(warnings_list),
            )
        chosen = min(dna_scope_matched, key=lambda e: _method_rank(e, preferred_dna_methods))
        assert chosen.point_estimate is not None
        interval = (
            (chosen.uncertainty.lower, chosen.uncertainty.upper)
            if chosen.uncertainty.status == "interval"
            and chosen.uncertainty.lower is not None
            and chosen.uncertainty.upper is not None
            else None
        )
        warnings_list.append(
            f"Using unmatched DNA aliquot {chosen.specimen.aliquot_id!r} because allow_unmatched_dna_aliquot=True."
        )
        return PuritySelectionResult(
            status="unmatched_dna_aliquot_fallback",
            specimen_id=record.specimen_id,
            target_aliquot_id=t_aliquot,
            selected=chosen,
            selected_purity=chosen.point_estimate,
            selected_interval=interval,
            vaxrank_purity_modality="dna",
            vaxrank_allow_rna_purity_proxy=False,
            candidate_estimate_ids=(chosen.estimate_id,),
            conflicts=tuple(detected_conflicts),
            warnings=tuple(warnings_list),
        )

    # No DNA estimate available: check RNA-derived proxy candidates strictly within requested scope (#181)
    rna_usable = [e for e in usable if e.modality == "rna"]
    rna_scope_matched = [
        e
        for e in rna_usable
        if _matches_target(
            e,
            target_aliquot_id=None,
            target_fraction=t_fraction,
            target_timepoint=t_timepoint,
            target_region=t_region,
        )
    ]

    if rna_usable and not rna_scope_matched:
        warnings_list.append(
            f"No RNA purity proxy estimate matched requested scope (fraction={t_fraction!r}, "
            f"timepoint={t_timepoint!r}, region={t_region!r}); refusing to borrow an out-of-scope RNA estimate."
        )
        return PuritySelectionResult(
            status="missing",
            specimen_id=record.specimen_id,
            target_aliquot_id=t_aliquot,
            selected=None,
            selected_purity=None,
            selected_interval=None,
            vaxrank_purity_modality=None,
            vaxrank_allow_rna_purity_proxy=False,
            candidate_estimate_ids=(),
            conflicts=tuple(detected_conflicts),
            warnings=tuple(warnings_list),
        )

    if rna_scope_matched and not allow_rna_proxy:
        warnings_list.append(
            "No usable DNA purity estimate found; RNA-derived tumor content estimate is present "
            "but differs from DNA cellularity and requires explicit allow_rna_proxy=True."
        )
        return PuritySelectionResult(
            status="rna_proxy_requires_opt_in",
            specimen_id=record.specimen_id,
            target_aliquot_id=t_aliquot,
            selected=None,
            selected_purity=None,
            selected_interval=None,
            vaxrank_purity_modality=None,
            vaxrank_allow_rna_purity_proxy=False,
            candidate_estimate_ids=tuple(e.estimate_id for e in rna_scope_matched),
            conflicts=tuple(detected_conflicts),
            warnings=tuple(warnings_list),
        )

    if rna_scope_matched and allow_rna_proxy:
        rna_matched = [
            e
            for e in rna_scope_matched
            if t_aliquot is None or e.specimen.aliquot_id == t_aliquot
        ]
        if rna_matched:
            rna_pool = rna_matched
        else:
            # Target DNA aliquot didn't match an RNA aliquot ID directly (normal when DNA & RNA are separate aliquots
            # from the same specimen/fraction/timepoint/region). Allow cross-aliquot RNA proxy ONLY within the
            # matching scope and ONLY when unambiguous!
            distinct_rna_scopes = {
                (
                    e.specimen.aliquot_id,
                    e.specimen.fraction,
                    e.specimen.collection_timepoint,
                    e.specimen.anatomic_region,
                )
                for e in rna_scope_matched
            }
            if len(distinct_rna_scopes) == 1:
                rna_pool = rna_scope_matched
                warnings_list.append(
                    f"RNA proxy estimate {rna_scope_matched[0].estimate_id!r} comes from aliquot "
                    f"{rna_scope_matched[0].specimen.aliquot_id!r} (distinct from DNA aliquot {t_aliquot!r}) "
                    "within matching specimen scope."
                )
            else:
                amb = PurityConflict(
                    kind="ambiguous_aliquot_mapping",
                    estimate_ids=tuple(e.estimate_id for e in rna_scope_matched),
                    max_difference=None,
                    summary=(
                        "Multiple RNA aliquots/scopes match the query; specify target_aliquot_id, "
                        "target_fraction, target_timepoint, or target_region for RNA proxy fallback."
                    ),
                )
                detected_conflicts.append(amb)
                warnings_list.append(amb.summary)
                return PuritySelectionResult(
                    status="ambiguous",
                    specimen_id=record.specimen_id,
                    target_aliquot_id=t_aliquot,
                    selected=None,
                    selected_purity=None,
                    selected_interval=None,
                    vaxrank_purity_modality=None,
                    vaxrank_allow_rna_purity_proxy=False,
                    candidate_estimate_ids=tuple(e.estimate_id for e in rna_scope_matched),
                    conflicts=tuple(detected_conflicts),
                    warnings=tuple(warnings_list),
                )

        if len(
            {
                (
                    e.specimen.aliquot_id,
                    e.specimen.fraction,
                    e.specimen.collection_timepoint,
                    e.specimen.anatomic_region,
                )
                for e in rna_pool
            }
        ) > 1:
            amb = PurityConflict(
                kind="ambiguous_aliquot_mapping",
                estimate_ids=tuple(e.estimate_id for e in rna_pool),
                max_difference=None,
                summary=(
                    "Multiple RNA aliquots/fractions/timepoints/regions match; specify explicit scope "
                    "parameters so distinct RNA subsets are never conflated."
                ),
            )
            detected_conflicts.append(amb)
            warnings_list.append(amb.summary)
            return PuritySelectionResult(
                status="ambiguous",
                specimen_id=record.specimen_id,
                target_aliquot_id=t_aliquot,
                selected=None,
                selected_purity=None,
                selected_interval=None,
                vaxrank_purity_modality=None,
                vaxrank_allow_rna_purity_proxy=False,
                candidate_estimate_ids=tuple(e.estimate_id for e in rna_pool),
                conflicts=tuple(detected_conflicts),
                warnings=tuple(warnings_list),
            )

        rna_pts = [float(e.point_estimate) for e in rna_pool if e.point_estimate is not None]
        if (
            len(rna_pool) > 1
            and (max(rna_pts) - min(rna_pts)) >= discordance_threshold
            and policy_norm == "fail_ambiguous"
        ):
            diff = round(max(rna_pts) - min(rna_pts), 4)
            rna_ids = tuple(e.estimate_id for e in rna_pool)
            if not any(c.estimate_ids == rna_ids for c in detected_conflicts):
                detected_conflicts.append(
                    PurityConflict(
                        kind="within_aliquot_rna_discordance",
                        estimate_ids=rna_ids,
                        max_difference=diff,
                        summary=(
                            f"Matched RNA purity proxy estimates disagree by {diff:.2f} "
                            f"({min(rna_pts):.2f} vs {max(rna_pts):.2f}); refusing silent averaging."
                        ),
                    )
                )
            warnings_list.append(
                f"Matched RNA purity proxy estimates disagree by {max(rna_pts) - min(rna_pts):.2f}; "
                "refusing silent averaging (set conflict_policy='precedence' to pick by caller order)."
            )
            return PuritySelectionResult(
                status="ambiguous",
                specimen_id=record.specimen_id,
                target_aliquot_id=t_aliquot,
                selected=None,
                selected_purity=None,
                selected_interval=None,
                vaxrank_purity_modality=None,
                vaxrank_allow_rna_purity_proxy=False,
                candidate_estimate_ids=rna_ids,
                conflicts=tuple(detected_conflicts),
                warnings=tuple(warnings_list),
            )

        chosen = min(rna_pool, key=lambda e: _method_rank(e, ("trufflepig",)))
        assert chosen.point_estimate is not None
        interval = (
            (chosen.uncertainty.lower, chosen.uncertainty.upper)
            if chosen.uncertainty.status == "interval"
            and chosen.uncertainty.lower is not None
            and chosen.uncertainty.upper is not None
            else None
        )
        sens = compute_ccf_purity_sensitivity(
            chosen.point_estimate,
            lower_purity=interval[0] if interval else None,
            upper_purity=interval[1] if interval else None,
            interval_type=chosen.uncertainty.interval_type,
            is_calibrated_ci=chosen.uncertainty.is_calibrated_ci,
            vafs=vafs,
            alt_reads=alt_reads,
            total_depth=total_depth,
            cn_total=cn_total,
            cn_normal=cn_normal,
            multiplicity=multiplicity,
            clonal_threshold=clonal_threshold,
        )
        effective_interval = (sens.lower_purity, sens.upper_purity)
        warnings_list.append(
            f"Explicit RNA-derived purity proxy fallback used ({chosen.quantity}, units={chosen.units}); "
            "RNA tumor content can differ from DNA cellularity—inspect ccf_sensitivity."
        )
        return PuritySelectionResult(
            status="rna_proxy_fallback",
            specimen_id=record.specimen_id,
            target_aliquot_id=t_aliquot or chosen.specimen.aliquot_id,
            selected=chosen,
            selected_purity=chosen.point_estimate,
            selected_interval=effective_interval,
            vaxrank_purity_modality="rna_proxy",
            vaxrank_allow_rna_purity_proxy=True,
            rna_proxy_requested_reason=proxy_reason or "explicit_allow_rna_proxy",
            candidate_estimate_ids=tuple(e.estimate_id for e in rna_pool),
            conflicts=tuple(detected_conflicts),
            ccf_sensitivity=sens,
            warnings=tuple(warnings_list),
        )

    warnings_list.append(
        "Only non-DNA/non-RNA estimates (e.g. pathology cellularity) are available; "
        "DNA CCF estimation requires a matched DNA purity estimate or explicit RNA proxy."
    )
    return PuritySelectionResult(
        status="missing",
        specimen_id=record.specimen_id,
        target_aliquot_id=t_aliquot,
        selected=None,
        selected_purity=None,
        selected_interval=None,
        vaxrank_purity_modality=None,
        vaxrank_allow_rna_purity_proxy=False,
        candidate_estimate_ids=tuple(e.estimate_id for e in usable),
        conflicts=tuple(detected_conflicts),
        warnings=tuple(warnings_list),
    )


def purity_estimate_from_purple_tsv(
    path: str | Path,
    *,
    specimen: SpecimenIdentity,
    estimate_id: str | None = None,
    assay: str = "dna_wgs",
    method_version: str | None = None,
    calibration_reference: str | None = None,
) -> PurityEstimate:
    """Wrap an already-computed Hartwig PURPLE ``*.purple.purity.tsv`` into a ``PurityEstimate``.

    PURPLE's ``minPurity`` / ``maxPurity`` bounds are recorded as ``interval_type="model_range"``
    with ``is_calibrated_ci=False`` rather than a calibrated confidence interval.
    """
    p = Path(path).expanduser().resolve()
    with open(p, encoding="utf-8") as fh:
        row = next(csv.DictReader(fh, delimiter="\t"), None)
    if not row:
        raise ValueError(f"Empty PURPLE purity TSV: {p}")

    pt = _opt_float(row.get("purity"), field_name="purity")
    lo = _opt_float(row.get("minPurity"), field_name="minPurity")
    hi = _opt_float(row.get("maxPurity"), field_name="maxPurity")
    ploidy = _opt_float(row.get("ploidy"), field_name="ploidy")
    qc_raw = str(row.get("qcStatus") or "").strip()
    fit_method = str(row.get("fitMethod") or row.get("status") or "").strip() or None

    qc_flags: list[str] = []
    if qc_raw and qc_raw.upper() != "PASS":
        qc_flags.extend(tok.strip().lower() for tok in qc_raw.split(",") if tok.strip())
    if pt is None:
        qc_status = "unavailable"
    elif any("fail" in f for f in qc_flags):
        qc_status = "fail"
    elif qc_flags:
        qc_status = "warn"
    elif qc_raw.upper() == "PASS":
        qc_status = "pass"
    else:
        qc_status = "unknown"

    if pt is None:
        uncertainty = PurityUncertainty(status="unavailable", notes="PURPLE purity missing")
    elif lo is not None and hi is not None and lo <= pt <= hi:
        uncertainty = PurityUncertainty(
            status="interval",
            lower=lo,
            upper=hi,
            interval_type="model_range",
            is_calibrated_ci=False,
            notes="PURPLE minPurity-maxPurity likelihood/fit range (not a calibrated confidence interval).",
        )
    else:
        uncertainty = PurityUncertainty(status="point_only_unquantified")

    components: dict[str, Any] = {}
    if ploidy is not None:
        components["ploidy"] = ploidy
    wgd_raw = str(row.get("wholeGenomeDuplication") or "").strip().lower()
    if wgd_raw in ("true", "false"):
        components["whole_genome_duplication"] = wgd_raw == "true"
    if fit_method:
        components["fit_method"] = fit_method

    return PurityEstimate(
        estimate_id=estimate_id or f"purple_{specimen.aliquot_id or specimen.specimen_id}",
        specimen=specimen,
        assay=assay,
        modality="dna",
        quantity="dna_tumor_cell_fraction",
        units="fraction_of_cells",
        point_estimate=pt,
        uncertainty=uncertainty,
        method=PurityMethod(
            name="purple",
            version=method_version,
            calibration_reference=calibration_reference,
            fallback_path=fit_method if fit_method and "fallback" in fit_method.lower() else None,
            components=components,
        ),
        qc=PurityQC(status=qc_status, flags=tuple(qc_flags)),
        source=SourceReceipt(uri=str(p), format="purple.purity.tsv", producer="purple"),
    )


def purity_estimate_from_trufflepig_result(
    result: Mapping[str, Any],
    *,
    specimen: SpecimenIdentity,
    estimate_id: str | None = None,
    method_version: str | None = None,
    source: SourceReceipt | None = None,
) -> PurityEstimate:
    """Wrap a ``trufflepig.estimate_tumor_purity(...)`` output dict into a ``PurityEstimate``.

    Preserves the RNA-derived quantity, reference/calibration path, component summary,
    integration/fallback path, and lineage/consistency caveats without reimplementing
    Trufflepig's estimator (``pirl-unc/trufflepig#209``).
    """
    pt = _opt_float(result.get("overall_estimate"), field_name="overall_estimate")
    lo = _opt_float(result.get("overall_lower"), field_name="overall_lower")
    hi = _opt_float(result.get("overall_upper"), field_name="overall_upper")
    raw_components = result.get("components")
    components_in: Mapping[str, Any] = raw_components if isinstance(raw_components, Mapping) else {}
    raw_integration = components_in.get("integration")
    integration: Mapping[str, Any] = raw_integration if isinstance(raw_integration, Mapping) else {}
    integration_source = _opt_str(integration.get("source"))

    flags: list[str] = []
    caveats: list[str] = []
    if components_in.get("estimate_gated_for_lineage"):
        flags.append("estimate_gated_for_lineage")
        caveats.append("ESTIMATE stromal/immune purity gated out for non-epithelial/heme/sarcoma lineage.")
    if components_in.get("estimate_gated_for_reference"):
        flags.append("estimate_gated_for_reference")
        caveats.append("ESTIMATE purity gated out because reference expression lacks non-tumor odds baseline.")
    if integration.get("signature_deprioritized"):
        flags.append("signature_deprioritized")
    consistency = result.get("purity_consistency")
    if isinstance(consistency, Mapping) and consistency.get("flag"):
        flags.append(str(consistency.get("flag")))
        if consistency.get("message"):
            caveats.append(str(consistency.get("message")))

    if pt is None:
        uncertainty = PurityUncertainty(
            status="unavailable",
            notes="Trufflepig overall_estimate was unavailable/missing.",
        )
        qc_status = "unavailable"
    elif lo is not None and hi is not None and 0.0 <= lo <= hi <= 1.0:
        lo_c = min(lo, pt)
        hi_c = max(hi, pt)
        itype = "random_effects_interval" if integration_source and "random" in integration_source.lower() else "method_spread"
        uncertainty = PurityUncertainty(
            status="interval",
            lower=lo_c,
            upper=hi_c,
            interval_type=itype,
            is_calibrated_ci=False,
            notes="Trufflepig RNA component interval (not a calibrated DNA cellularity confidence interval).",
        )
        qc_status = "warn" if flags else "pass"
    else:
        uncertainty = PurityUncertainty(status="point_only_unquantified")
        qc_status = "warn" if flags else "pass"

    ref_code = _opt_str(result.get("reference_cancer_type")) or _opt_str(result.get("cancer_type"))
    ref_src = _opt_str(result.get("reference_expression_source"))
    calib_ref = ":".join(tok for tok in (ref_src, ref_code) if tok) or None

    summary_components: dict[str, Any] = {}
    for key in ("signature", "lineage"):
        sub = components_in.get(key)
        if isinstance(sub, Mapping) and sub.get("purity") is not None:
            summary_components[key] = {
                "purity": _opt_float(sub.get("purity"), field_name=f"{key}.purity"),
                "lower": _opt_float(sub.get("lower"), field_name=f"{key}.lower"),
                "upper": _opt_float(sub.get("upper"), field_name=f"{key}.upper"),
                "stability": _opt_float(sub.get("stability"), field_name=f"{key}.stability"),
            }
    if components_in.get("estimate_purity") is not None:
        summary_components["estimate_purity"] = _opt_float(
            components_in.get("estimate_purity"), field_name="estimate_purity"
        )
    if integration_source:
        summary_components["integration_source"] = integration_source

    return PurityEstimate(
        estimate_id=estimate_id or f"trufflepig_{specimen.aliquot_id or specimen.specimen_id}",
        specimen=specimen,
        assay="rna_bulk",
        modality="rna",
        quantity="rna_tumor_content_estimate",
        units="fraction_of_rna_reference_calibrated" if calib_ref else "fraction_of_transcriptome",
        point_estimate=pt,
        uncertainty=uncertainty,
        method=PurityMethod(
            name="trufflepig",
            version=method_version,
            calibration_reference=calib_ref,
            fallback_path=integration_source,
            components=summary_components,
        ),
        qc=PurityQC(status=qc_status, flags=tuple(flags), caveats=tuple(caveats)),
        source=source,
    )


def load_purity_evidence_record(path: str | Path) -> PurityEvidenceRecord:
    """Load and validate a ``PurityEvidenceRecord`` JSON file."""
    p = Path(path).expanduser().resolve()
    return PurityEvidenceRecord.from_json(p.read_text(encoding="utf-8"), label=p.name)


def save_purity_evidence_record(record: PurityEvidenceRecord, path: str | Path) -> Path:
    """Write a validated ``PurityEvidenceRecord`` to a JSON file."""
    p = Path(path).expanduser().resolve()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(record.to_json(indent=2), encoding="utf-8")
    return p
