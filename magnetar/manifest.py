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

"""Multi-modality patient assay manifest for ``magnetar``.

Supports up to all 7 concurrent sequencing modalities for a single patient:
- Illumina WES (tumor + normal)
- Illumina WGS (tumor + normal)
- ONT WGS (tumor + normal)
- PacBio HiFi WGS (tumor + normal)
- Illumina bulk RNA (tumor)
- Illumina 10x single-cell RNA (tumor)
- PacBio Kinnex / MAS-Iso-Seq single-cell RNA (tumor)

while preserving a clean bridge to single-assay :class:`PipelineInputs`.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

from .intake import IntakeReport, classify_clinical_uris
from .io import DataURI, expand_sra_accession
from .planner import PipelineInputs
from .yaml_io import dumps_yaml, loads_yaml

PATIENT_MANIFEST_SCHEMA = "magnetar.patient_manifest.v1"
PATIENT_MANIFEST_SCHEMA_VERSION = 1

VALID_PLATFORMS = ("illumina", "ont", "pacbio_hifi")
VALID_ASSAY_TYPES = ("wes", "wgs", "bulk_rna", "scrna", "scrna_vdj")
VALID_ROLES = ("tumor", "normal", "til", "tcell", "pbmc")
VALID_SPECIMEN_TYPES = (
    "tissue",
    "fresh_frozen",
    "ffpe",
    "cell_line",
    "lcl",
    "whole_blood",
    "pbmc",
    "saliva",
    "organoid",
    "pdx",
    "liquid_biopsy",
    "sorted_til",
    "mpe",
    "bone_marrow",
)
VALID_MINIMAP2_PRESETS = ("map-ont", "map-hifi", "lr:hq", "sr", "splice", "splice:hq")

_SPECIMEN_TYPE_ALIASES: dict[str, str] = {
    "tissue": "tissue",
    "biopsy": "tissue",
    "resection": "tissue",
    "fresh_frozen": "fresh_frozen",
    "frozen": "fresh_frozen",
    "ff": "fresh_frozen",
    "ffpe": "ffpe",
    "formalin_fixed": "ffpe",
    "cell_line": "cell_line",
    "cellline": "cell_line",
    "lcl": "lcl",
    "lymphoblastoid": "lcl",
    "ebv_lcl": "lcl",
    "ebv_b_cell": "lcl",
    "whole_blood": "whole_blood",
    "blood": "whole_blood",
    "peripheral_blood": "whole_blood",
    "buffy_coat": "whole_blood",
    "pbmc": "pbmc",
    "pbmcs": "pbmc",
    "saliva": "saliva",
    "buccal": "saliva",
    "organoid": "organoid",
    "pdx": "pdx",
    "xenograft": "pdx",
    "liquid_biopsy": "liquid_biopsy",
    "ctdna": "liquid_biopsy",
    "plasma": "liquid_biopsy",
    "cfdna": "liquid_biopsy",
    "sorted_til": "sorted_til",
    "til": "sorted_til",
    "sorted_tcell": "sorted_til",
    "mpe": "mpe",
    "pleural_effusion": "mpe",
    "bone_marrow": "bone_marrow",
    "marrow": "bone_marrow",
}

_PLATFORM_ALIASES: dict[str, str] = {
    "ilmn": "illumina",
    "illumina": "illumina",
    "short_read": "illumina",
    "short-read": "illumina",
    "ont": "ont",
    "nanopore": "ont",
    "promethion": "ont",
    "pacbio": "pacbio_hifi",
    "hifi": "pacbio_hifi",
    "pacbio_hifi": "pacbio_hifi",
    "pacbio-hifi": "pacbio_hifi",
    "revio": "pacbio_hifi",
}

_ASSAY_ALIASES: dict[str, str] = {
    "wes": "wes",
    "exome": "wes",
    "wgs": "wgs",
    "genome": "wgs",
    "dna": "wgs",
    "rna": "bulk_rna",
    "bulk_rna": "bulk_rna",
    "bulk-rna": "bulk_rna",
    "rnaseq": "bulk_rna",
    "scrna": "scrna",
    "sc_rna": "scrna",
    "sc-rna": "scrna",
    "single_cell_rna": "scrna",
    "single-cell-rna": "scrna",
    "10x": "scrna",
    "10x_gex": "scrna",
    "gex": "scrna",
    "kinnex": "scrna",
    "scrna_vdj": "scrna_vdj",
    "scrna-vdj": "scrna_vdj",
    "vdj": "scrna_vdj",
    "vdj_t": "scrna_vdj",
    "tcr": "scrna_vdj",
    "tcr_vdj": "scrna_vdj",
    "10x_vdj": "scrna_vdj",
}

_PACBIO_TOKENS = ("pacbio", "hifi", "pbmm2", "revio", "kinnex", "mas-seq", "masseq", "isoseq", "ccs")
_ONT_TOKENS = ("ont", "nanopore", "promethion", "minion", "gridion", "dorado", "guppy")
_SCRNA_TOKENS = ("scrna", "sc_rna", "sc-rna", "10x", "chromium", "kinnex", "mas-seq", "masseq", "single_cell", "singlecell", "cellranger")
_VDJ_TOKENS = ("vdj", "tcr_vdj", "vdj_t", "tcrseq", "tcr-seq", "repertoire")
_WES_TOKENS = ("wes", "exome", "wxs", "capture", "twist", "agilent", "idt_xgen")


def normalize_platform(raw: str) -> str:
    key = str(raw or "").strip().lower()
    if key in _PLATFORM_ALIASES:
        return _PLATFORM_ALIASES[key]
    raise ValueError(f"Unknown platform {raw!r}; choose from: {', '.join(VALID_PLATFORMS)}")


def normalize_assay_type(raw: str) -> str:
    key = str(raw or "").strip().lower()
    if key in _ASSAY_ALIASES:
        return _ASSAY_ALIASES[key]
    raise ValueError(f"Unknown assay_type {raw!r}; choose from: {', '.join(VALID_ASSAY_TYPES)}")


def infer_minimap2_preset(platform: str, assay_type: str = "wgs") -> str:
    """Return the appropriate ``minimap2 -x`` preset for a platform + assay combination."""
    plat = normalize_platform(platform)
    atype = normalize_assay_type(assay_type)
    if atype in ("bulk_rna", "scrna"):
        return "splice:hq" if plat == "pacbio_hifi" else "splice"
    if plat == "pacbio_hifi":
        return "map-hifi"
    if plat == "ont":
        return "map-ont"
    return "sr"


def infer_minimap2_preset_from_uri(uri: str | None, *, is_rna: bool = False) -> str:
    """Infer ``minimap2 -x`` preset from a filename/URI when no manifest platform is set."""
    low = str(uri or "").lower()
    if any(tok in low for tok in _PACBIO_TOKENS):
        return "splice:hq" if is_rna else "map-hifi"
    return "splice" if is_rna else "map-ont"


def normalize_specimen_type(raw: str) -> str:
    key = str(raw or "").strip().lower().replace("-", "_").replace(" ", "_")
    norm = _SPECIMEN_TYPE_ALIASES.get(key, key)
    if norm not in VALID_SPECIMEN_TYPES:
        raise ValueError(f"Unknown specimen_type {raw!r}; choose from: {', '.join(VALID_SPECIMEN_TYPES)}")
    return norm


def _normalize_role(raw: str | None) -> str:
    role_norm = str(raw or "tumor").strip().lower().replace("-", "_")
    if role_norm in ("tumour", "somatic"):
        role_norm = "tumor"
    elif role_norm in ("control", "germline", "blood"):
        role_norm = "normal"
    elif role_norm in ("til", "tils", "tumor_infiltrating_lymphocytes"):
        role_norm = "til"
    elif role_norm in ("tcell", "t_cell", "tcells", "t_cells", "tc", "cd8", "cd4"):
        role_norm = "tcell"
    elif role_norm in ("pbmc", "pbmcs", "peripheral_blood"):
        role_norm = "pbmc"
    if role_norm not in VALID_ROLES:
        raise ValueError(f"Unknown role {raw!r}; choose from: {', '.join(VALID_ROLES)}")
    return role_norm


def _clean_slug(raw: str, fallback: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", str(raw or "").strip())
    if not cleaned:
        raise ValueError(f"{fallback} must be non-empty")
    return cleaned


def _split_uri_field(raw: Any) -> tuple[str | None, tuple[str, ...]]:
    """Normalize a single URI string or a multi-lane/SMRT-cell URI list into ``(primary, extras)``."""
    if raw is None:
        return None, ()
    if isinstance(raw, (list, tuple)):
        items = [str(x).strip() for x in raw if x is not None and str(x).strip()]
        if not items:
            return None, ()
        return items[0], tuple(items[1:])
    val = str(raw).strip()
    return (val or None), ()


def _rewrite_uri_with_prefixes(uri: str | None, prefix_map: Mapping[str, str]) -> str | None:
    if not uri:
        return uri
    # Apply longest matching prefix first for deterministic mirror rewrites
    for src_pref in sorted(prefix_map, key=len, reverse=True):
        if src_pref and uri.startswith(src_pref):
            return prefix_map[src_pref] + uri[len(src_pref) :]
    return uri


@dataclass(frozen=True)
class AssayInput:
    """One sequencing assay/library belonging to a patient (e.g. PacBio HiFi tumor WGS or 10x TIL VDJ).

    Supports multi-lane / multi-SMRT-cell / multi-flowcell file lists (via ``additional_fastq_1``,
    ``additional_fastq_2``, ``additional_bams``, or JSON lists in ``from_dict``), multiple biopsy
    ``site``s and ``timepoint``s, and per-assay storage ``mirrors``.
    """

    assay_id: str
    platform: str
    assay_type: str
    role: str = "tumor"
    specimen_id: str | None = None
    aliquot_id: str | None = None
    specimen_type: str | None = None
    site: str | None = None
    timepoint: str | None = None
    collection_order: int | None = None
    fraction: str | None = None
    library_id: str | None = None
    source_run_id: str | None = None
    matched_normal_id: str | None = None
    cancer_type: str | None = None
    tumor_purity: float | None = None
    suspected_purity: float | None = None
    suspected_cancer_type: str | None = None
    fastq_1: str | None = None
    fastq_2: str | None = None
    bam: str | None = None
    ubam: str | None = None
    additional_fastq_1: tuple[str, ...] = field(default_factory=tuple)
    additional_fastq_2: tuple[str, ...] = field(default_factory=tuple)
    additional_bams: tuple[str, ...] = field(default_factory=tuple)
    additional_ubams: tuple[str, ...] = field(default_factory=tuple)
    realign: bool = False
    reference_build: str | None = None
    sra_url: str | None = None
    vdj_dir: str | None = None
    gex_dir: str | None = None
    tcr_context: str | None = None
    chemistry: str | None = None
    target_bed: str | None = None
    barcode_whitelist: str | None = None
    kinnex_adapters: str | None = None
    isoseq_primers: str | None = None
    mirrors: dict[str, str] = field(default_factory=dict)
    notes: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "assay_id", _clean_slug(self.assay_id, "assay_id"))
        object.__setattr__(self, "platform", normalize_platform(self.platform))
        object.__setattr__(self, "assay_type", normalize_assay_type(self.assay_type))
        if self.specimen_type is not None:
            object.__setattr__(self, "specimen_type", normalize_specimen_type(self.specimen_type))
        if self.collection_order is not None and (
            isinstance(self.collection_order, bool)
            or not isinstance(self.collection_order, int)
            or self.collection_order < 0
        ):
            raise ValueError(
                f"Assay {self.assay_id!r} collection_order must be a non-negative integer; got {self.collection_order!r}"
            )
        for opt_field in (
            "specimen_id",
            "aliquot_id",
            "site",
            "timepoint",
            "fraction",
            "library_id",
            "source_run_id",
            "matched_normal_id",
            "suspected_cancer_type",
            "kinnex_adapters",
            "isoseq_primers",
        ):
            raw_opt = getattr(self, opt_field)
            if raw_opt is not None:
                cleaned_opt = str(raw_opt).strip()
                object.__setattr__(self, opt_field, cleaned_opt or None)
        if self.tumor_purity is not None and not (0.0 <= float(self.tumor_purity) <= 1.0):
            raise ValueError(f"Assay {self.assay_id!r} tumor_purity must be in [0.0, 1.0]; got {self.tumor_purity!r}")
        if self.suspected_purity is not None and not (0.0 <= float(self.suspected_purity) <= 1.0):
            raise ValueError(
                f"Assay {self.assay_id!r} suspected_purity must be in [0.0, 1.0]; got {self.suspected_purity!r}"
            )
        if self.reference_build:
            b_map = {"grch37": "GRCh37", "hg19": "GRCh37", "b37": "GRCh37", "grch38": "GRCh38", "hg38": "GRCh38"}
            raw_b = str(self.reference_build).strip()
            object.__setattr__(self, "reference_build", b_map.get(raw_b.lower(), raw_b))

        # Allow callers to pass a list/tuple of multi-lane / multi-SMRT-cell URIs directly
        f1_prim, f1_extra = _split_uri_field(self.fastq_1)
        f2_prim, f2_extra = _split_uri_field(self.fastq_2)
        bm_prim, bm_extra = _split_uri_field(self.bam)
        ub_prim, ub_extra = _split_uri_field(self.ubam)
        object.__setattr__(self, "fastq_1", f1_prim)
        object.__setattr__(self, "fastq_2", f2_prim)
        object.__setattr__(self, "bam", bm_prim)
        object.__setattr__(self, "ubam", ub_prim)
        object.__setattr__(
            self,
            "additional_fastq_1",
            tuple(dict.fromkeys([*f1_extra, *(str(x).strip() for x in self.additional_fastq_1 if str(x).strip())])),
        )
        object.__setattr__(
            self,
            "additional_fastq_2",
            tuple(dict.fromkeys([*f2_extra, *(str(x).strip() for x in self.additional_fastq_2 if str(x).strip())])),
        )
        object.__setattr__(
            self,
            "additional_bams",
            tuple(dict.fromkeys([*bm_extra, *(str(x).strip() for x in self.additional_bams if str(x).strip())])),
        )
        object.__setattr__(
            self,
            "additional_ubams",
            tuple(dict.fromkeys([*ub_extra, *(str(x).strip() for x in self.additional_ubams if str(x).strip())])),
        )
        object.__setattr__(self, "realign", bool(self.realign))
        object.__setattr__(self, "mirrors", {str(k).strip(): str(v).strip() for k, v in (self.mirrors or {}).items() if str(k).strip() and str(v).strip()})

        object.__setattr__(self, "role", _normalize_role(self.role))

        if self.sra_url:
            object.__setattr__(self, "sra_url", expand_sra_accession(self.sra_url))

        if not any((self.fastq_1, self.bam, self.ubam, self.sra_url, self.vdj_dir, self.gex_dir)):
            raise ValueError(
                f"Assay {self.assay_id!r} must provide at least one of fastq_1, bam, ubam, sra_url, vdj_dir, or gex_dir."
            )

    def compatible_with(self, other: AssayInput) -> bool:
        """Reject contradictory specimen, anatomic site or visit identifiers."""
        return all(not a or not b or a == b for a, b in (
            (self.specimen_id, other.specimen_id), (self.site, other.site), (self.timepoint, other.timepoint)
        ))

    @property
    def all_fastq_1(self) -> tuple[str, ...]:
        return ((self.fastq_1,) if self.fastq_1 else ()) + self.additional_fastq_1

    @property
    def all_fastq_2(self) -> tuple[str, ...]:
        return ((self.fastq_2,) if self.fastq_2 else ()) + self.additional_fastq_2

    @property
    def all_bams(self) -> tuple[str, ...]:
        return ((self.bam,) if self.bam else ()) + self.additional_bams

    @property
    def all_ubams(self) -> tuple[str, ...]:
        return ((self.ubam,) if self.ubam else ()) + self.additional_ubams

    @property
    def has_ubam(self) -> bool:
        return bool(self.ubam)

    @property
    def has_cram(self) -> bool:
        return any(DataURI.parse(u).is_cram for u in self.all_bams)

    @property
    def is_multi_file(self) -> bool:
        return (
            len(self.all_fastq_1) > 1
            or len(self.all_fastq_2) > 1
            or len(self.all_bams) > 1
            or len(self.all_ubams) > 1
        )

    @property
    def is_long_read(self) -> bool:
        return self.platform in ("ont", "pacbio_hifi")

    @property
    def is_dna(self) -> bool:
        return self.assay_type in ("wes", "wgs")

    @property
    def is_rna(self) -> bool:
        return self.assay_type in ("bulk_rna", "scrna")

    @property
    def is_single_cell(self) -> bool:
        return self.assay_type in ("scrna", "scrna_vdj")

    @property
    def is_vdj(self) -> bool:
        return self.assay_type == "scrna_vdj"

    @property
    def modality_key(self) -> str:
        return f"{self.platform}_{self.assay_type}"

    @property
    def minimap2_preset(self) -> str:
        return infer_minimap2_preset(self.platform, self.assay_type)

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        if self.additional_fastq_1:
            out["fastq_1"] = list(self.all_fastq_1)
        if self.additional_fastq_2:
            out["fastq_2"] = list(self.all_fastq_2)
        if self.additional_bams:
            out["bam"] = list(self.all_bams)
        if self.additional_ubams:
            out["ubam"] = list(self.all_ubams)
        out.pop("additional_fastq_1", None)
        out.pop("additional_fastq_2", None)
        out.pop("additional_bams", None)
        out.pop("additional_ubams", None)
        return out

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> AssayInput:
        f1, f1_extra = _split_uri_field(payload.get("fastq_1"))
        f2, f2_extra = _split_uri_field(payload.get("fastq_2"))
        bm, bm_extra = _split_uri_field(payload.get("bam") if payload.get("bam") is not None else payload.get("cram"))
        ub, ub_extra = _split_uri_field(payload.get("ubam"))
        return cls(
            assay_id=str(payload["assay_id"]),
            platform=str(payload["platform"]),
            assay_type=str(payload["assay_type"]),
            role=str(payload.get("role", "tumor")),
            specimen_id=payload.get("specimen_id"),
            aliquot_id=payload.get("aliquot_id"),
            specimen_type=payload.get("specimen_type"),
            site=payload.get("site"),
            timepoint=payload.get("timepoint"),
            collection_order=payload.get("collection_order"),
            fraction=payload.get("fraction"),
            library_id=payload.get("library_id"),
            source_run_id=payload.get("source_run_id"),
            matched_normal_id=payload.get("matched_normal_id"),
            cancer_type=payload.get("cancer_type"),
            tumor_purity=payload.get("tumor_purity"),
            suspected_purity=payload.get("suspected_purity"),
            suspected_cancer_type=payload.get("suspected_cancer_type"),
            fastq_1=f1,
            fastq_2=f2,
            bam=bm,
            ubam=ub,
            additional_fastq_1=(*f1_extra, *(payload.get("additional_fastq_1") or ())),
            additional_fastq_2=(*f2_extra, *(payload.get("additional_fastq_2") or ())),
            additional_bams=(*bm_extra, *(payload.get("additional_bams") or ())),
            additional_ubams=(*ub_extra, *(payload.get("additional_ubams") or ())),
            realign=bool(payload.get("realign", False)),
            reference_build=payload.get("reference_build"),
            sra_url=payload.get("sra_url"),
            vdj_dir=payload.get("vdj_dir"),
            gex_dir=payload.get("gex_dir"),
            tcr_context=payload.get("tcr_context"),
            chemistry=payload.get("chemistry"),
            target_bed=payload.get("target_bed"),
            barcode_whitelist=payload.get("barcode_whitelist"),
            kinnex_adapters=payload.get("kinnex_adapters"),
            isoseq_primers=payload.get("isoseq_primers"),
            mirrors=dict(payload.get("mirrors") or {}),
            notes=str(payload.get("notes") or ""),
        )


@dataclass(frozen=True)
class PatientManifest:
    """Multi-modality sequencing & clinical manifest for a single patient."""

    patient_id: str = "patient"
    species: str = "human"
    genome_build: str = "GRCh38"
    cancer_type: str | None = None
    sex: str | None = None
    specimen_type: str = "tissue"
    assays: tuple[AssayInput, ...] = field(default_factory=tuple)
    storage_mirrors: dict[str, dict[str, str]] = field(default_factory=dict)
    reference_fasta: str | None = None
    transcriptome_fasta: str | None = None
    annotation_gtf: str | None = None
    star_index: str | None = None
    snp_panel_vcf: str | None = None
    fingerprint_panel_vcf: str | None = None
    simpleaf_index: str | None = None
    vdj_reference: str | None = None
    kinnex_adapters: str | None = None
    isoseq_primers: str | None = None
    truth_somatic_vcf: str | None = None
    truth_sv_vcf: str | None = None
    truth_regions_bed: str | None = None
    existing_vcf: str | None = None
    existing_sv_vcf: str | None = None
    existing_germline_vcf: str | None = None
    existing_fusions: str | None = None
    existing_mhc_alleles: tuple[str, ...] = field(default_factory=tuple)
    existing_mhc_status: str | None = None
    existing_gene_expression: str | None = None
    existing_clonality_input: str | None = None
    existing_cn_segments: str | None = None
    existing_purity_evidence: str | None = None
    tumor_purity: float | None = None
    suspected_purity: float | None = None
    suspected_cancer_type: str | None = None
    allow_rna_purity_proxy: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "patient_id", _clean_slug(self.patient_id, "patient_id"))
        sp = str(self.species or "human").strip().lower()
        if not sp:
            raise ValueError("species must be non-empty")
        object.__setattr__(self, "species", sp)

        build_raw = str(self.genome_build or "GRCh38").strip()
        build_map = {"grch37": "GRCh37", "hg19": "GRCh37", "b37": "GRCh37", "grch38": "GRCh38", "hg38": "GRCh38"}
        object.__setattr__(self, "genome_build", build_map.get(build_raw.lower(), build_raw))

        object.__setattr__(self, "specimen_type", normalize_specimen_type(self.specimen_type or "tissue"))

        cleaned_mirrors: dict[str, dict[str, str]] = {}
        for m_name, pmap in (self.storage_mirrors or {}).items():
            if isinstance(pmap, Mapping):
                cleaned_mirrors[str(m_name).strip()] = {
                    str(k).strip(): str(v).strip()
                    for k, v in pmap.items()
                    if str(k).strip() and str(v).strip()
                }
        object.__setattr__(self, "storage_mirrors", cleaned_mirrors)

        assays_tuple = tuple(self.assays)
        seen_ids: set[str] = set()
        for assay in assays_tuple:
            if assay.assay_id in seen_ids:
                raise ValueError(f"Duplicate assay_id {assay.assay_id!r} in PatientManifest.")
            seen_ids.add(assay.assay_id)
        object.__setattr__(self, "assays", assays_tuple)
        object.__setattr__(self, "existing_mhc_alleles", tuple(self.existing_mhc_alleles))

        if self.tumor_purity is not None and not (0.0 <= float(self.tumor_purity) <= 1.0):
            raise ValueError(f"tumor_purity must be in [0.0, 1.0]; got {self.tumor_purity!r}")

        if self.suspected_purity is not None and not 0 <= float(self.suspected_purity) <= 1:
            raise ValueError("suspected_purity must be between zero and one")

    def modalities(self) -> tuple[str, ...]:
        """Return deduplicated modality keys present (e.g. ``('illumina_wgs', 'pacbio_hifi_scrna')``)."""
        return tuple(dict.fromkeys(a.modality_key for a in self.assays))

    def assays_by(
        self,
        *,
        platform: str | None = None,
        assay_type: str | None = None,
        role: str | None = None,
    ) -> tuple[AssayInput, ...]:
        plat_norm = normalize_platform(platform) if platform is not None else None
        atype_norm = normalize_assay_type(assay_type) if assay_type is not None else None
        role_norm = role.strip().lower() if role is not None else None
        return tuple(
            a
            for a in self.assays
            if (plat_norm is None or a.platform == plat_norm)
            and (atype_norm is None or a.assay_type == atype_norm)
            and (role_norm is None or a.role == role_norm)
        )

    def dna_pairs(self) -> tuple[tuple[str, AssayInput, AssayInput | None], ...]:
        """Group tumor DNA assays with their platform/assay-matched normal when available."""
        by_id: dict[str, AssayInput] = {a.assay_id: a for a in self.assays}
        by_mod: dict[str, dict[str, list[AssayInput]]] = defaultdict(lambda: {"tumor": [], "normal": []})
        for assay in self.assays:
            if assay.is_dna:
                by_mod[assay.modality_key][assay.role].append(assay)

        pairs: list[tuple[str, AssayInput, AssayInput | None]] = []
        for mod_key, bucket in by_mod.items():
            normals = bucket["normal"]
            for tum in bucket["tumor"]:
                if tum.matched_normal_id:
                    matched_norm = by_id.get(tum.matched_normal_id)
                    if matched_norm is None:
                        raise ValueError(
                            f"Tumor assay {tum.assay_id!r} references unknown matched_normal_id={tum.matched_normal_id!r}."
                        )
                    if matched_norm.role != "normal" or matched_norm.modality_key != mod_key:
                        raise ValueError(f"{tum.assay_id} requires a normal {mod_key} assay, got {matched_norm.assay_id}")
                elif len(normals) > 1:
                    raise ValueError(f"Multiple {mod_key} normals for {tum.assay_id}. Specify matched_normal_id.")
                else:
                    matched_norm = normals[0] if normals else None
                if matched_norm:
                    shared = set(tum.all_bams + tum.all_ubams + tum.all_fastq_1 + tum.all_fastq_2).intersection(
                        matched_norm.all_bams + matched_norm.all_ubams + matched_norm.all_fastq_1 + matched_norm.all_fastq_2
                    )
                    if shared:
                        raise ValueError(f"Tumor {tum.assay_id} and normal {matched_norm.assay_id} share input reads")
                    tum_eff_build = self.genome_build if tum.realign else tum.reference_build
                    norm_eff_build = self.genome_build if matched_norm.realign else matched_norm.reference_build
                    if tum_eff_build and norm_eff_build and tum_eff_build != norm_eff_build:
                        raise ValueError(
                            f"Incompatible reference_build between tumor {tum.assay_id!r} ({tum.reference_build}) "
                            f"and matched normal {matched_norm.assay_id!r} ({matched_norm.reference_build})."
                        )
                pairs.append((mod_key, tum, matched_norm))
        return tuple(pairs)

    def specimens(self) -> tuple[PatientManifest, ...]:
        """Group assays by biopsy, site and collection time.

        Returns
        -------
        tuple of PatientManifest
            Each manifest contains one tumor collection and the applicable
            matched normals. An assay with incomplete identifiers must match
            a unique collection. Repeated modalities need specimen identifiers.
        """
        pairs = self.dna_pairs()
        anchors = [t for _, t, _ in pairs] or [a for a in self.assays if a.role == "tumor"]
        if not anchors:
            return (self,)
        collections: dict[tuple, list[AssayInput]] = {}
        for assay in anchors:
            key = (assay.specimen_id, assay.site, assay.timepoint)
            group = collections.setdefault(key, [])
            if not assay.specimen_id and any(a.modality_key == assay.modality_key for a in group):
                raise ValueError(f"Specify specimen_id to distinguish repeated {assay.modality_key} biopsies")
            group.append(assay)
        for assay in self.assays:
            if assay in anchors or assay.role == "normal":
                continue
            matches = [group for group in collections.values() if assay.compatible_with(group[0])]
            if len(matches) != 1:
                raise ValueError(f"Cannot assign {assay.assay_id} to one biopsy. Specify specimen_id, site and timepoint.")
            matches[0].append(assay)
        results = []
        for group in collections.values():
            normals = {n.assay_id for _, t, n in pairs if n and t in group}
            assays = tuple(a for a in self.assays if a in group or a.assay_id in normals)
            results.append(replace(self, assays=assays, specimen_type=group[0].specimen_type or self.specimen_type))
        return tuple(results)

    def select_specimen(
        self, *, specimen_id: str | None = None, site: str | None = None, timepoint: str | None = None,
    ) -> PatientManifest:
        """Select a unique collection before projecting or finalizing samples.

        Parameters
        ----------
        specimen_id, site, timepoint
            Optional exact matches on tumor collection metadata.

        Returns
        -------
        PatientManifest
            The selected biopsy, compatible RNA and matched normal DNA.
        """
        matches = []
        for collection in self.specimens():
            tumor = next((a for a in collection.assays if a.role == "tumor" and a.is_dna), None)
            if tumor is None:
                tumor = next((a for a in collection.assays if a.role == "tumor"), None)
            if all(value is None or (tumor and getattr(tumor, key) == value) for key, value in (
                ("specimen_id", specimen_id), ("site", site), ("timepoint", timepoint)
            )):
                matches.append(collection)
        if len(matches) != 1:
            raise ValueError(f"Matched {len(matches)} collections. Select one with --specimen-id, --site or --timepoint.")
        return matches[0]

    def rna_assays(self) -> tuple[AssayInput, ...]:
        return tuple(a for a in self.assays if a.is_rna)

    def scrna_vdj_assays(self) -> tuple[AssayInput, ...]:
        """Return all 10x single-cell V(D)J TCR repertoire assays."""
        return tuple(a for a in self.assays if a.is_vdj)

    def has_til_vdj_data(self) -> bool:
        """Return True if any 10x V(D)J TCR repertoire assay or pre-built ``vdj_dir`` is present."""
        return any(a.is_vdj or bool(a.vdj_dir) for a in self.assays)

    def til_vdj_gex_pairs(self) -> tuple[tuple[AssayInput, AssayInput | None], ...]:
        """Pair each 10x V(D)J assay with its matched 10x GEX ``scrna`` assay when present.

        Matching priority:
        1. Same ``aliquot_id`` (when set on VDJ assay)
        2. Same biological ``role`` (e.g. ``til`` / ``tcell`` / ``pbmc`` / ``tumor``)
        Do not infer a shared library from a shared visit alone.
        Unmatched entries are retained for V(D)J assembly. Prioritization requires paired GEX.
        """
        vdj_assays = [a for a in self.assays if a.is_vdj or bool(a.vdj_dir)]
        if not vdj_assays:
            return ()
        gex_assays = [a for a in self.assays if a.assay_type == "scrna" and not a.is_long_read]
        pairs: list[tuple[AssayInput, AssayInput | None]] = []
        for vdj in vdj_assays:
            if vdj.assay_type == "scrna":
                # Combined GEX + pre-built vdj_dir on one AssayInput
                pairs.append((vdj, vdj))
                continue
            gex_pool = [a for a in gex_assays if vdj.compatible_with(a)]
            matches = []
            if not vdj.gex_dir:
                if vdj.aliquot_id:
                    matches = [g for g in gex_pool if g.aliquot_id == vdj.aliquot_id]
                if not matches:
                    matches = [
                        g for g in gex_pool if g.role == vdj.role
                        and not (g.aliquot_id and vdj.aliquot_id and g.aliquot_id != vdj.aliquot_id)
                    ]
            if len(matches) > 1:
                raise ValueError(f"Ambiguous GEX match for {vdj.assay_id}. Specify a unique matching aliquot_id.")
            pairs.append((vdj, matches[0] if matches else None))
        return tuple(pairs)

    def has_long_read_dna(self) -> bool:
        return any(a.is_dna and a.is_long_read for a in self.assays)

    def has_short_read_dna(self) -> bool:
        return any(a.is_dna and not a.is_long_read for a in self.assays)

    def has_single_cell_rna(self) -> bool:
        return any(a.is_single_cell for a in self.assays)

    def with_mirror(self, mirror_name: str) -> PatientManifest:
        """Return a copy of this manifest with URIs rewritten for named mirror (e.g. ``'r2'`` or ``'gcp'``).

        Applies manifest-level ``storage_mirrors[mirror_name]`` prefix rewrites across all assay
        URIs, reference files, and truth-set VCFs, plus any per-assay ``mirrors[mirror_name]`` override.
        """
        m_key = str(mirror_name or "").strip()
        if not m_key:
            return self
        prefix_map = self.storage_mirrors.get(m_key)
        has_assay_mirror = any(m_key in a.mirrors for a in self.assays)
        if not prefix_map and not has_assay_mirror:
            avail = sorted(set(self.storage_mirrors) | {k for a in self.assays for k in a.mirrors})
            raise ValueError(
                f"Unknown mirror {mirror_name!r} for patient {self.patient_id!r}; "
                f"available mirrors: {avail or 'none'}."
            )
        pm = prefix_map or {}

        def _rw(u: str | None) -> str | None:
            return _rewrite_uri_with_prefixes(u, pm)

        rewritten_assays: list[AssayInput] = []
        for a in self.assays:
            ov = a.mirrors.get(m_key)
            f1 = _rw(a.fastq_1)
            f1_extra = tuple(_rw(u) or u for u in a.additional_fastq_1)
            f2 = _rw(a.fastq_2)
            f2_extra = tuple(_rw(u) or u for u in a.additional_fastq_2)
            bm = _rw(a.bam)
            bm_extra = tuple(_rw(u) or u for u in a.additional_bams)
            ub = _rw(a.ubam)
            ub_extra = tuple(_rw(u) or u for u in a.additional_ubams)
            if ov:
                if a.ubam and not a.fastq_1 and not a.bam:
                    ub = ov
                elif a.bam and not a.fastq_1:
                    bm = ov
                else:
                    f1 = ov
            rewritten_assays.append(
                replace(
                    a,
                    fastq_1=f1,
                    fastq_2=f2,
                    bam=bm,
                    ubam=ub,
                    additional_fastq_1=f1_extra,
                    additional_fastq_2=f2_extra,
                    additional_bams=bm_extra,
                    additional_ubams=ub_extra,
                    vdj_dir=_rw(a.vdj_dir),
                    gex_dir=_rw(a.gex_dir),
                    target_bed=_rw(a.target_bed),
                    barcode_whitelist=_rw(a.barcode_whitelist),
                    kinnex_adapters=_rw(a.kinnex_adapters),
                    isoseq_primers=_rw(a.isoseq_primers),
                    mirrors=dict(a.mirrors),
                )
            )
        return replace(
            self,
            assays=tuple(rewritten_assays),
            storage_mirrors=dict(self.storage_mirrors),
            reference_fasta=_rw(self.reference_fasta),
            transcriptome_fasta=_rw(self.transcriptome_fasta),
            annotation_gtf=_rw(self.annotation_gtf),
            star_index=_rw(self.star_index),
            snp_panel_vcf=_rw(self.snp_panel_vcf),
            fingerprint_panel_vcf=_rw(self.fingerprint_panel_vcf),
            simpleaf_index=_rw(self.simpleaf_index),
            vdj_reference=_rw(self.vdj_reference),
            kinnex_adapters=_rw(self.kinnex_adapters),
            isoseq_primers=_rw(self.isoseq_primers),
            truth_somatic_vcf=_rw(self.truth_somatic_vcf),
            truth_sv_vcf=_rw(self.truth_sv_vcf),
            truth_regions_bed=_rw(self.truth_regions_bed),
            existing_vcf=_rw(self.existing_vcf),
            existing_sv_vcf=_rw(self.existing_sv_vcf),
            existing_germline_vcf=_rw(self.existing_germline_vcf),
            existing_fusions=_rw(self.existing_fusions),
            existing_mhc_status=_rw(self.existing_mhc_status),
            existing_gene_expression=_rw(self.existing_gene_expression),
            existing_clonality_input=_rw(self.existing_clonality_input),
            existing_cn_segments=_rw(self.existing_cn_segments),
            existing_purity_evidence=_rw(self.existing_purity_evidence),
        )

    def to_pipeline_inputs(
        self,
        *,
        dna_modality: str | None = None,
        rna_modality: str | None = None,
        resolve_patterns: bool = True,
        specimen_id: str | None = None,
        site: str | None = None,
        timepoint: str | None = None,
    ) -> PipelineInputs:
        """Project one DNA modality + one RNA modality into single-assay :class:`PipelineInputs`.

        Expands brace/lane patterns before projection (#150), propagates uBAM inputs and
        selected tumor purity (#123), keeps V(D)J/RNA matched to the selected tumor specimen/site,
        fails on ambiguous multi-specimen same-modality DNA ties or ambiguous normal-only DNA
        selection (#207), and records consumed vs excluded assays in ``projection_notes``.
        """
        if resolve_patterns:
            from .preflight import resolve_manifest_patterns

            src = resolve_manifest_patterns(self).manifest
        else:
            src = self
        dna_priority = ("illumina_wgs", "illumina_wes", "pacbio_hifi_wgs", "ont_wgs", "pacbio_hifi_wes", "ont_wes")
        rna_priority = ("illumina_bulk_rna", "pacbio_hifi_bulk_rna", "ont_bulk_rna", "illumina_scrna", "pacbio_hifi_scrna", "ont_scrna")
        notes: list[str] = []

        chosen_tum_dna: AssayInput | None = None
        chosen_norm_dna: AssayInput | None = None
        all_pairs = list(src.dna_pairs())
        pairs = list(all_pairs)
        if specimen_id is not None:
            pairs = [p for p in pairs if p[1].specimen_id == specimen_id or p[1].assay_id == specimen_id]
            if not pairs and all_pairs:
                raise ValueError(f"Specimen {specimen_id!r} not found in manifest for {src.patient_id!r}")
        if site is not None:
            pairs = [p for p in pairs if p[1].site == site]
            if not pairs and all_pairs:
                raise ValueError(f"Site {site!r} not found in manifest for {src.patient_id!r}")
        if timepoint is not None:
            pairs = [p for p in pairs if p[1].timepoint == timepoint]
            if not pairs and all_pairs:
                raise ValueError(f"Timepoint {timepoint!r} not found in manifest for {src.patient_id!r}")

        if dna_modality is not None:
            matching_pairs = [p for p in pairs if p[0] == dna_modality]
            if matching_pairs:
                if len(matching_pairs) > 1:
                    ids = ", ".join(sorted(p[1].assay_id for p in matching_pairs))
                    raise ValueError(
                        f"Ambiguous multi-specimen DNA selection for modality {dna_modality!r} ({ids}). "
                        "Select one specimen with --specimen-id, --site, or --timepoint."
                    )
                _, chosen_tum_dna, chosen_norm_dna = matching_pairs[0]
            else:
                norm_only = [a for a in src.assays_by(role="normal") if a.is_dna and a.modality_key == dna_modality]
                if not all_pairs and len(norm_only) == 1:
                    chosen_norm_dna = norm_only[0]
                elif not all_pairs and len(norm_only) > 1:
                    ids = ", ".join(sorted(a.assay_id for a in norm_only))
                    raise ValueError(
                        f"Ambiguous normal-only DNA selection for modality {dna_modality!r} ({ids}). "
                        "Select one with --specimen-id, --site, or --timepoint."
                    )
                else:
                    raise ValueError(f"DNA modality {dna_modality!r} not found in manifest for {src.patient_id!r}")
        elif pairs:
            ranked = sorted(
                pairs,
                key=lambda item: (
                    dna_priority.index(item[0]) if item[0] in dna_priority else len(dna_priority),
                    item[1].specimen_id or "",
                    item[1].site or "",
                    item[1].timepoint or "",
                    item[1].assay_id,
                ),
            )
            top_mod = ranked[0][0]
            top_tied = [p for p in ranked if p[0] == top_mod]
            if len(top_tied) > 1:
                ids = ", ".join(p[1].assay_id for p in top_tied)
                raise ValueError(
                    f"Ambiguous multi-specimen DNA tie for modality {top_mod!r} ({ids}). "
                    "Select one specimen with --specimen-id, --site, or --timepoint "
                    "(or use `magnetar workflow build` for multi-specimen runs)."
                )
            _, chosen_tum_dna, chosen_norm_dna = ranked[0]
        else:
            norm_only = src.assays_by(role="normal")
            dna_norms = [a for a in norm_only if a.is_dna]
            if specimen_id is not None:
                dna_norms = [a for a in dna_norms if a.specimen_id == specimen_id or a.assay_id == specimen_id]
            if site is not None:
                dna_norms = [a for a in dna_norms if a.site == site]
            if timepoint is not None:
                dna_norms = [a for a in dna_norms if a.timepoint == timepoint]
            if len(dna_norms) > 1:
                ids = ", ".join(sorted(a.assay_id for a in dna_norms))
                raise ValueError(
                    f"Ambiguous normal-only DNA selection ({ids}). "
                    "Specify --dna-modality, --specimen-id, --site, or --timepoint."
                )
            if dna_norms:
                chosen_norm_dna = dna_norms[0]

        if chosen_tum_dna is not None:
            excluded_dna = [p[1].assay_id for p in all_pairs if p[1].assay_id != chosen_tum_dna.assay_id]
            if excluded_dna:
                notes.append(
                    f"Single-assay projection selected DNA pair {chosen_tum_dna.assay_id}"
                    + (f"+{chosen_norm_dna.assay_id}" if chosen_norm_dna else "")
                    + f"; excluded additional DNA assay(s): {', '.join(excluded_dna)} (use `magnetar workflow build` for multi-modality/multisite runs)."
                )
        elif chosen_norm_dna is not None:
            all_dna_norms = [a.assay_id for a in src.assays_by(role="normal") if a.is_dna and a.assay_id != chosen_norm_dna.assay_id]
            if all_dna_norms:
                notes.append(
                    f"Single-assay projection selected normal DNA {chosen_norm_dna.assay_id}; "
                    f"excluded additional normal DNA assay(s): {', '.join(all_dna_norms)}."
                )

        chosen_site = chosen_tum_dna.site if chosen_tum_dna else site
        chosen_timepoint = chosen_tum_dna.timepoint if chosen_tum_dna else timepoint
        chosen_spec = chosen_tum_dna.specimen_id if chosen_tum_dna else specimen_id

        rnas = [a for a in src.rna_assays() if (
            (not chosen_tum_dna or (a.role == "tumor" and a.compatible_with(chosen_tum_dna)))
            and (rna_modality is None or a.modality_key == rna_modality)
        )]
        if rna_modality and not rnas:
            raise ValueError(f"No compatible RNA modality {rna_modality!r} for specimen {chosen_spec!r}")
        rnas.sort(key=lambda a: (
            bool(chosen_spec and not a.specimen_id),
            bool(chosen_timepoint and not a.timepoint),
            bool(chosen_site and not a.site),
            rna_priority.index(a.modality_key) if a.modality_key in rna_priority else len(rna_priority),
            a.assay_id,
        ))
        chosen_rna = rnas[0] if rnas else None
        excluded = [a.assay_id for a in src.rna_assays() if a != chosen_rna]
        if excluded:
            notes.append(f"Single-assay projection excluded RNA assays {', '.join(excluded)}.")

        dna_platform = (
            chosen_tum_dna.platform
            if chosen_tum_dna
            else (chosen_norm_dna.platform if chosen_norm_dna else None)
        )
        rna_platform = chosen_rna.platform if chosen_rna else None
        long_reads = bool(
            (chosen_tum_dna and chosen_tum_dna.is_long_read)
            or (chosen_norm_dna and chosen_norm_dna.is_long_read)
            or (chosen_tum_dna is None and chosen_norm_dna is None and chosen_rna and chosen_rna.is_long_read)
        )
        mm_preset: str | None = None
        if chosen_tum_dna and chosen_tum_dna.is_long_read:
            mm_preset = chosen_tum_dna.minimap2_preset
        elif chosen_norm_dna and chosen_norm_dna.is_long_read:
            mm_preset = chosen_norm_dna.minimap2_preset
        elif chosen_rna and chosen_rna.is_long_read:
            mm_preset = chosen_rna.minimap2_preset

        # Only attach TIL V(D)J/GEX pairs matching the selected tumor site/specimen (never silently join a distant metastasis; #150).
        til_pairs = src.til_vdj_gex_pairs()
        compatible_til = [
            pair for pair in til_pairs
            if not chosen_tum_dna or all(a is None or a.compatible_with(chosen_tum_dna) for a in pair)
        ]
        if til_pairs and not compatible_til:
            notes.append(
                f"Excluded V(D)J assay(s) from different site(s) ({', '.join(p[0].assay_id for p in til_pairs)}) "
                f"to avoid cross-lesion sample join with site={chosen_site!r}."
            )
        if len(compatible_til) > 1:
            raise ValueError("Multiple V(D)J libraries match the selected specimen. Use workflow build for all libraries.")
        chosen_vdj: AssayInput | None = compatible_til[0][0] if compatible_til else None
        chosen_til_gex: AssayInput | None = compatible_til[0][1] if compatible_til else None

        eff_purity = chosen_tum_dna.tumor_purity if chosen_tum_dna else None
        if eff_purity is None:
            eff_purity = src.tumor_purity
        eff_suspected_purity = (
            chosen_tum_dna.suspected_purity
            if (chosen_tum_dna and chosen_tum_dna.suspected_purity is not None)
            else (
                chosen_rna.suspected_purity
                if (chosen_rna and chosen_rna.suspected_purity is not None)
                else src.suspected_purity
            )
        )
        eff_suspected_cancer = (
            (chosen_tum_dna.suspected_cancer_type if chosen_tum_dna else None)
            or (chosen_rna.suspected_cancer_type if chosen_rna else None)
            or src.suspected_cancer_type
        )
        dna = chosen_tum_dna or chosen_norm_dna

        return PipelineInputs(
            sample=src.patient_id,
            species=src.species,
            genome_build=src.genome_build,
            tumor_dna_fastq_1=chosen_tum_dna.all_fastq_1[0] if (chosen_tum_dna and chosen_tum_dna.all_fastq_1) else None,
            tumor_dna_fastq_2=chosen_tum_dna.all_fastq_2[0] if (chosen_tum_dna and chosen_tum_dna.all_fastq_2) else None,
            normal_dna_fastq_1=chosen_norm_dna.all_fastq_1[0] if (chosen_norm_dna and chosen_norm_dna.all_fastq_1) else None,
            normal_dna_fastq_2=chosen_norm_dna.all_fastq_2[0] if (chosen_norm_dna and chosen_norm_dna.all_fastq_2) else None,
            tumor_dna_fastq_1_lanes=chosen_tum_dna.all_fastq_1 if chosen_tum_dna else (),
            tumor_dna_fastq_2_lanes=chosen_tum_dna.all_fastq_2 if chosen_tum_dna else (),
            normal_dna_fastq_1_lanes=chosen_norm_dna.all_fastq_1 if chosen_norm_dna else (),
            normal_dna_fastq_2_lanes=chosen_norm_dna.all_fastq_2 if chosen_norm_dna else (),
            tumor_dna_bams=chosen_tum_dna.all_bams if chosen_tum_dna else (),
            tumor_dna_ubams=chosen_tum_dna.all_ubams if chosen_tum_dna else (),
            tumor_dna_bam=chosen_tum_dna.bam if chosen_tum_dna else None,
            normal_dna_bams=chosen_norm_dna.all_bams if chosen_norm_dna else (),
            normal_dna_ubams=chosen_norm_dna.all_ubams if chosen_norm_dna else (),
            normal_dna_bam=chosen_norm_dna.bam if chosen_norm_dna else None,
            tumor_dna_ubam=chosen_tum_dna.all_ubams[0] if (chosen_tum_dna and chosen_tum_dna.all_ubams) else (chosen_tum_dna.ubam if chosen_tum_dna else None),
            normal_dna_ubam=chosen_norm_dna.all_ubams[0] if (chosen_norm_dna and chosen_norm_dna.all_ubams) else (chosen_norm_dna.ubam if chosen_norm_dna else None),
            rna_fastq_1=chosen_rna.all_fastq_1[0] if (chosen_rna and chosen_rna.all_fastq_1) else None,
            rna_fastq_2=chosen_rna.all_fastq_2[0] if (chosen_rna and chosen_rna.all_fastq_2) else None,
            rna_fastq_1_lanes=chosen_rna.all_fastq_1 if chosen_rna else (),
            rna_fastq_2_lanes=chosen_rna.all_fastq_2 if chosen_rna else (),
            rna_sra_url=chosen_rna.sra_url if chosen_rna else None,
            rna_bams=chosen_rna.all_bams if chosen_rna else (),
            rna_ubams=chosen_rna.all_ubams if chosen_rna else (),
            rna_bam=chosen_rna.bam if chosen_rna else None,
            rna_ubam=chosen_rna.all_ubams[0] if (chosen_rna and chosen_rna.all_ubams) else (chosen_rna.ubam if chosen_rna else None),
            dna_platform=dna_platform,
            dna_assay_type=dna.assay_type if dna else None,
            dna_assay_id=chosen_tum_dna.assay_id if chosen_tum_dna else None,
            normal_assay_id=chosen_norm_dna.assay_id if chosen_norm_dna else None,
            rna_assay_id=chosen_rna.assay_id if chosen_rna else None,
            specimen_type=(chosen_tum_dna.specimen_type if chosen_tum_dna else None) or src.specimen_type,
            rna_assay_type=chosen_rna.assay_type if chosen_rna else None,
            rna_platform=rna_platform,
            realign_tumor_dna=bool(chosen_tum_dna.realign) if chosen_tum_dna else False,
            realign_normal_dna=bool(chosen_norm_dna.realign) if chosen_norm_dna else False,
            realign_rna=bool(chosen_rna.realign) if chosen_rna else False,
            specimen_id=chosen_spec,
            site=chosen_site,
            timepoint=chosen_timepoint,
            projection_notes=tuple(notes),
            reference_fasta=src.reference_fasta,
            transcriptome_fasta=src.transcriptome_fasta,
            annotation_gtf=src.annotation_gtf,
            star_index=src.star_index,
            snp_panel_vcf=src.snp_panel_vcf,
            fingerprint_panel_vcf=src.fingerprint_panel_vcf,
            simpleaf_index=src.simpleaf_index,
            vdj_reference=src.vdj_reference,
            long_reads=long_reads,
            minimap2_preset=mm_preset,
            existing_vcf=src.existing_vcf,
            existing_sv_vcf=src.existing_sv_vcf,
            existing_germline_vcf=src.existing_germline_vcf,
            existing_fusions=src.existing_fusions,
            existing_mhc_alleles=src.existing_mhc_alleles,
            existing_mhc_status=src.existing_mhc_status,
            existing_gene_expression=src.existing_gene_expression,
            existing_clonality_input=src.existing_clonality_input,
            existing_cn_segments=src.existing_cn_segments,
            existing_purity_evidence=src.existing_purity_evidence,
            tumor_purity=eff_purity,
            suspected_purity=eff_suspected_purity,
            suspected_cancer_type=eff_suspected_cancer,
            purity_aliquot_id=chosen_tum_dna.aliquot_id if chosen_tum_dna else None,
            allow_rna_purity_proxy=src.allow_rna_purity_proxy,
            cancer_type=(chosen_tum_dna.cancer_type if chosen_tum_dna else None) or src.cancer_type,
            scrna_chemistry=chosen_rna.chemistry if chosen_rna else None,
            barcode_whitelist=chosen_rna.barcode_whitelist if chosen_rna else None,
            kinnex_adapters=(chosen_rna.kinnex_adapters if chosen_rna else None) or src.kinnex_adapters,
            isoseq_primers=(chosen_rna.isoseq_primers if chosen_rna else None) or src.isoseq_primers,
            vdj_assay_id=chosen_vdj.assay_id if chosen_vdj else None,
            vdj_gex_assay_id=chosen_til_gex.assay_id if chosen_til_gex else None,
            vdj_fastq_1_lanes=chosen_vdj.all_fastq_1 if chosen_vdj and chosen_vdj.is_vdj else (),
            vdj_fastq_2_lanes=chosen_vdj.all_fastq_2 if chosen_vdj and chosen_vdj.is_vdj else (),
            vdj_fastq_1=chosen_vdj.fastq_1 if (chosen_vdj and chosen_vdj.is_vdj) else None,
            vdj_fastq_2=chosen_vdj.fastq_2 if (chosen_vdj and chosen_vdj.is_vdj) else None,
            vdj_dir=chosen_vdj.vdj_dir if chosen_vdj else None,
            gex_dir=(
                chosen_vdj.gex_dir
                if (chosen_vdj and chosen_vdj.gex_dir)
                else (chosen_til_gex.gex_dir if chosen_til_gex else (chosen_rna.gex_dir if chosen_rna and not chosen_vdj else None))
            ),
            tcrsift_context=(
                chosen_vdj.tcr_context
                if (chosen_vdj and chosen_vdj.tcr_context)
                else ("blood" if (chosen_vdj and chosen_vdj.role == "pbmc") else "solid-tumor")
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": PATIENT_MANIFEST_SCHEMA,
            "schema_version": PATIENT_MANIFEST_SCHEMA_VERSION,
            "patient_id": self.patient_id,
            "species": self.species,
            "genome_build": self.genome_build,
            "cancer_type": self.cancer_type,
            "sex": self.sex,
            "specimen_type": self.specimen_type,
            "modalities": list(self.modalities()),
            "storage_mirrors": dict(self.storage_mirrors),
            "assays": [a.to_dict() for a in self.assays],
            "reference_fasta": self.reference_fasta,
            "transcriptome_fasta": self.transcriptome_fasta,
            "annotation_gtf": self.annotation_gtf,
            "star_index": self.star_index,
            "snp_panel_vcf": self.snp_panel_vcf,
            "fingerprint_panel_vcf": self.fingerprint_panel_vcf,
            "simpleaf_index": self.simpleaf_index,
            "vdj_reference": self.vdj_reference,
            "kinnex_adapters": self.kinnex_adapters,
            "isoseq_primers": self.isoseq_primers,
            "truth_somatic_vcf": self.truth_somatic_vcf,
            "truth_sv_vcf": self.truth_sv_vcf,
            "truth_regions_bed": self.truth_regions_bed,
            "existing_vcf": self.existing_vcf,
            "existing_sv_vcf": self.existing_sv_vcf,
            "existing_germline_vcf": self.existing_germline_vcf,
            "existing_fusions": self.existing_fusions,
            "existing_mhc_alleles": list(self.existing_mhc_alleles),
            "existing_mhc_status": self.existing_mhc_status,
            "existing_gene_expression": self.existing_gene_expression,
            "existing_clonality_input": self.existing_clonality_input,
            "existing_cn_segments": self.existing_cn_segments,
            "existing_purity_evidence": self.existing_purity_evidence,
            "tumor_purity": self.tumor_purity,
            "suspected_purity": self.suspected_purity,
            "suspected_cancer_type": self.suspected_cancer_type,
            "allow_rna_purity_proxy": self.allow_rna_purity_proxy,
        }

    @property
    def effective_tumor_specimen_type(self) -> str:
        """Return the specimen_type of tumor assays if declared per-sample, else patient fallback."""
        for a in self.assays:
            if a.role == "tumor" and a.specimen_type:
                return a.specimen_type
        return self.specimen_type

    @property
    def normal_specimen_types(self) -> tuple[str, ...]:
        """Return deduplicated per-sample specimen types declared on normal assays (e.g. ``('lcl',)``)."""
        return tuple(dict.fromkeys(a.specimen_type for a in self.assays if a.role == "normal" and a.specimen_type))

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> PatientManifest:
        """Load a :class:`PatientManifest` from ``patient:`` + ``samples:`` YAML, classic
        OpenVax ``input:`` YAML, or flat ``assays:`` JSON/YAML."""
        has_patient_samples = (
            ("patient" in payload and isinstance(payload["patient"], Mapping))
            or ("samples" in payload and isinstance(payload["samples"], Mapping))
        )
        if has_patient_samples and "assays" not in payload:
            return cls._from_openvax_config(payload)
        if "input" in payload and isinstance(payload["input"], Mapping) and "assays" not in payload:
            return cls._from_openvax_config(payload)
        raw_assays = payload.get("assays") or ()
        if not isinstance(raw_assays, Sequence) or isinstance(raw_assays, (str, bytes)):
            raise TypeError("PatientManifest 'assays' must be a list of assay mappings.")
        assays = tuple(AssayInput.from_dict(entry) for entry in raw_assays)
        return cls(
            patient_id=str(payload.get("patient_id") or payload.get("sample") or "patient"),
            species=str(payload.get("species") or "human"),
            genome_build=str(payload.get("genome_build") or "GRCh38"),
            cancer_type=payload.get("cancer_type"),
            sex=payload.get("sex"),
            specimen_type=str(payload.get("specimen_type") or "tissue"),
            assays=assays,
            storage_mirrors=dict(payload.get("storage_mirrors") or payload.get("mirrors") or {}),
            reference_fasta=payload.get("reference_fasta"),
            transcriptome_fasta=payload.get("transcriptome_fasta"),
            annotation_gtf=payload.get("annotation_gtf"),
            star_index=payload.get("star_index"),
            snp_panel_vcf=payload.get("snp_panel_vcf"),
            fingerprint_panel_vcf=payload.get("fingerprint_panel_vcf"),
            simpleaf_index=payload.get("simpleaf_index"),
            vdj_reference=payload.get("vdj_reference"),
            kinnex_adapters=payload.get("kinnex_adapters"),
            isoseq_primers=payload.get("isoseq_primers"),
            truth_somatic_vcf=payload.get("truth_somatic_vcf"),
            truth_sv_vcf=payload.get("truth_sv_vcf"),
            truth_regions_bed=payload.get("truth_regions_bed"),
            existing_vcf=payload.get("existing_vcf"),
            existing_sv_vcf=payload.get("existing_sv_vcf"),
            existing_germline_vcf=payload.get("existing_germline_vcf"),
            existing_fusions=payload.get("existing_fusions"),
            existing_mhc_alleles=tuple(payload.get("existing_mhc_alleles") or ()),
            existing_mhc_status=payload.get("existing_mhc_status"),
            existing_gene_expression=payload.get("existing_gene_expression"),
            existing_clonality_input=payload.get("existing_clonality_input"),
            existing_cn_segments=payload.get("existing_cn_segments"),
            existing_purity_evidence=payload.get("existing_purity_evidence"),
            tumor_purity=payload.get("tumor_purity"),
            allow_rna_purity_proxy=bool(payload.get("allow_rna_purity_proxy", False)),
            suspected_purity=payload.get("suspected_purity"),
            suspected_cancer_type=payload.get("suspected_cancer_type"),
        )

    @classmethod
    def _from_openvax_config(cls, payload: Mapping[str, Any]) -> PatientManifest:
        """Parse either the split ``patient:`` + ``samples:`` YAML schema OR classic
        OpenVax ``input:`` YAML (including unmodified ``idh1_config.yaml``).

        - ``patient:`` holds patient-wide facts (``id``, ``species``, ``cancer_type``, ``sex``, ``mhc_alleles``).
        - ``samples:`` (or ``input:``) holds per-sample sections (``normal``, ``tumor``, ``rna``, ``til``),
          each carrying its own ``specimen_type`` (e.g. ``lcl``, ``cell_line``, ``ffpe``, ``fresh_frozen``,
          ``whole_blood``, ``pbmc``, ``sorted_til``), ``site``, ``timepoint``, ``tumor_purity``, ``ubam``,
          ``bam``/``cram``, ``realign``, and ``r1``/``r2``/``r``.
        """
        pat_raw = payload.get("patient")
        inp_raw = payload.get("input")
        smp_raw = payload.get("samples")
        pat: Mapping[str, Any] = pat_raw if isinstance(pat_raw, Mapping) else (inp_raw if isinstance(inp_raw, Mapping) else {})
        smp_list: list[Mapping[str, Any]] = (
            [item for item in smp_raw if isinstance(item, Mapping)]
            if isinstance(smp_raw, list)
            else []
        )
        smp: Mapping[str, Any] = smp_raw if isinstance(smp_raw, Mapping) else (inp_raw if isinstance(inp_raw, Mapping) else {})
        if not pat and not smp and not smp_list:
            raise TypeError("OpenVax config requires a mapping under 'patient:'/'samples:' or 'input:'.")

        ref_raw = payload.get("reference")
        ref: Mapping[str, Any] = ref_raw if isinstance(ref_raw, Mapping) else {}
        truth_raw = payload.get("truth") or payload.get("benchmark")
        truth: Mapping[str, Any] = truth_raw if isinstance(truth_raw, Mapping) else {}
        existing_raw = payload.get("existing")
        existing: Mapping[str, Any] = existing_raw if isinstance(existing_raw, Mapping) else {}

        patient_id = str(pat.get("id") or pat.get("patient_id") or pat.get("sample") or "patient")
        species = str(pat.get("species") or payload.get("species") or "human")
        genome_build = str(ref.get("build") or ref.get("genome_build") or payload.get("genome_build") or "GRCh38")
        cancer_type = pat.get("cancer_type") or payload.get("cancer_type")
        sex = str(pat["sex"]).strip() if pat.get("sex") else None
        patient_specimen_fallback = pat.get("specimen_type") or payload.get("specimen_type")

        # Group fragments/lanes by logical library key so multi-lane L001+L002 merge automatically
        grouped: dict[tuple[Any, ...], dict[str, Any]] = {}
        section_batches: list[tuple[str, str, str, list[Any]]] = []
        if smp_list:
            section_batches.append(("sample", "tumor", "wgs", list(smp_list)))
        section_defaults = (
            ("normal", "normal", "wes"),
            ("tumor", "tumor", "wes"),
            ("rna", "tumor", "bulk_rna"),
            ("til", "til", "scrna"),
            ("tcell", "tcell", "scrna"),
            ("pbmc", "pbmc", "scrna"),
        )
        for section, default_role, default_assay in section_defaults:
            entries = smp.get(section)
            if not entries:
                continue
            if isinstance(entries, Mapping):
                entries = [entries]
            if isinstance(entries, list):
                section_batches.append((section, default_role, default_assay, entries))
        for section, default_role, default_assay, entries in section_batches:
            for idx, item in enumerate(entries, start=1):
                if not isinstance(item, Mapping):
                    continue
                plat_raw = item.get("platform") or "illumina"
                assay_raw = item.get("assay") or item.get("assay_type") or default_assay
                role_raw = item.get("role") or default_role
                plat = normalize_platform(str(plat_raw))
                atype = normalize_assay_type(str(assay_raw))
                role_norm = _normalize_role(str(role_raw))
                spec_type = normalize_specimen_type(str(item["specimen_type"])) if item.get("specimen_type") else None
                specimen_id = str(item["specimen_id"]).strip() if item.get("specimen_id") else None
                site = str(item["site"]).strip() if item.get("site") else None
                timepoint = str(item["timepoint"]).strip() if item.get("timepoint") else None
                collection_order = item.get("collection_order")
                fraction = str(item["fraction"]).strip() if item.get("fraction") else None
                library_id = str(item["library_id"]).strip() if item.get("library_id") else None
                source_run_id = str(item["source_run_id"]).strip() if item.get("source_run_id") else None
                matched_normal_id = str(item["matched_normal_id"]).strip() if item.get("matched_normal_id") else None
                aliquot = str(item["aliquot_id"]).strip() if item.get("aliquot_id") else None
                frag_id = str(
                    item.get("assay_id")
                    or item.get("id")
                    or item.get("fragment_id")
                    or f"{section}_{plat}_{atype}_{idx}"
                )

                f1_raw = item.get("r1") if item.get("r1") is not None else (
                    item.get("r") if item.get("r") is not None else item.get("fastq_1")
                )
                f2_raw = item.get("r2") if item.get("r2") is not None else item.get("fastq_2")
                bam_raw = item.get("bam") if item.get("bam") is not None else item.get("cram")
                ubam_raw = item.get("ubam")
                f1_p, f1_ex = _split_uri_field(f1_raw)
                f2_p, f2_ex = _split_uri_field(f2_raw)
                bm_p, bm_ex = _split_uri_field(bam_raw)
                ub_p, ub_ex = _split_uri_field(ubam_raw)

                # Merge multi-lane fragments sharing the same library identity (unless distinct vdj_dir/gex_dir)
                merge_key = (
                    plat,
                    atype,
                    role_norm,
                    specimen_id,
                    site,
                    timepoint,
                    collection_order,
                    fraction,
                    library_id,
                    source_run_id,
                    matched_normal_id,
                    aliquot,
                    spec_type,
                )
                can_merge = not item.get("vdj_dir") and not item.get("gex_dir") and not item.get("sra_url")
                if can_merge and merge_key in grouped and not grouped[merge_key].get("no_merge"):
                    bucket = grouped[merge_key]
                    if f1_p:
                        bucket["f1"].append(f1_p)
                    bucket["f1"].extend(f1_ex)
                    if f2_p:
                        bucket["f2"].append(f2_p)
                    bucket["f2"].extend(f2_ex)
                    if bm_p:
                        bucket["bam"].append(bm_p)
                    bucket["bam"].extend(bm_ex)
                    if ub_p:
                        bucket["ubam"].append(ub_p)
                    bucket["ubam"].extend(ub_ex)
                else:
                    uniq_key = merge_key if can_merge else (*merge_key, f"{spec_type or ''}:{frag_id}:{idx}")
                    grouped[uniq_key] = {
                        "assay_id": frag_id,
                        "platform": plat,
                        "assay_type": atype,
                        "role": role_norm,
                        "specimen_id": specimen_id,
                        "specimen_type": spec_type,
                        "site": site,
                        "timepoint": timepoint,
                        "collection_order": collection_order,
                        "fraction": fraction,
                        "library_id": library_id,
                        "source_run_id": source_run_id,
                        "matched_normal_id": matched_normal_id,
                        "aliquot_id": aliquot,
                        "cancer_type": str(item["cancer_type"]).strip() if item.get("cancer_type") else (
                            str(item["histology"]).strip() if item.get("histology") else None
                        ),
                        "tumor_purity": item.get("tumor_purity"),
                        "suspected_purity": item.get("suspected_purity"),
                        "suspected_cancer_type": str(item["suspected_cancer_type"]).strip()
                        if item.get("suspected_cancer_type")
                        else None,
                        "f1": ([f1_p] if f1_p else []) + list(f1_ex),
                        "f2": ([f2_p] if f2_p else []) + list(f2_ex),
                        "bam": ([bm_p] if bm_p else []) + list(bm_ex),
                        "ubam": ([ub_p] if ub_p else []) + list(ub_ex),
                        "realign": bool(item.get("realign", False)),
                        "reference_build": item.get("reference_build") or item.get("build"),
                        "sra_url": item.get("sra_url"),
                        "vdj_dir": item.get("vdj_dir"),
                        "gex_dir": item.get("gex_dir"),
                        "tcr_context": item.get("tcr_context") or item.get("context"),
                        "chemistry": item.get("chemistry"),
                        "target_bed": item.get("target_bed") or ref.get("capture_kit_coverage_file"),
                        "barcode_whitelist": item.get("barcode_whitelist"),
                        "kinnex_adapters": item.get("kinnex_adapters"),
                        "isoseq_primers": item.get("isoseq_primers"),
                        "mirrors": dict(item.get("mirrors") or {}),
                        "notes": str(item.get("notes") or ""),
                        "no_merge": not can_merge,
                    }

        assays_out: list[AssayInput] = []
        used_ids: set[str] = set()
        for bucket in grouped.values():
            aid = bucket["assay_id"]
            if aid in used_ids:
                aid = f"{aid}_{len(used_ids) + 1}"
            used_ids.add(aid)
            f1_list = bucket["f1"]
            f2_list = bucket["f2"]
            bm_list = bucket["bam"]
            ub_list = bucket["ubam"]
            assays_out.append(
                AssayInput(
                    assay_id=aid,
                    platform=bucket["platform"],
                    assay_type=bucket["assay_type"],
                    role=bucket["role"],
                    specimen_id=bucket["specimen_id"],
                    aliquot_id=bucket["aliquot_id"],
                    specimen_type=bucket["specimen_type"],
                    site=bucket["site"],
                    timepoint=bucket["timepoint"],
                    collection_order=bucket["collection_order"],
                    fraction=bucket["fraction"],
                    library_id=bucket["library_id"],
                    source_run_id=bucket["source_run_id"],
                    matched_normal_id=bucket["matched_normal_id"],
                    cancer_type=bucket["cancer_type"],
                    tumor_purity=bucket["tumor_purity"],
                    suspected_purity=bucket["suspected_purity"],
                    suspected_cancer_type=bucket["suspected_cancer_type"],
                    fastq_1=f1_list[0] if f1_list else None,
                    fastq_2=f2_list[0] if f2_list else None,
                    bam=bm_list[0] if bm_list else None,
                    ubam=ub_list[0] if ub_list else None,
                    additional_fastq_1=tuple(f1_list[1:]),
                    additional_fastq_2=tuple(f2_list[1:]),
                    additional_bams=tuple(bm_list[1:]),
                    additional_ubams=tuple(ub_list[1:]),
                    realign=bucket["realign"],
                    reference_build=bucket["reference_build"],
                    sra_url=bucket["sra_url"],
                    vdj_dir=bucket["vdj_dir"],
                    gex_dir=bucket["gex_dir"],
                    tcr_context=bucket["tcr_context"],
                    chemistry=bucket["chemistry"],
                    target_bed=bucket["target_bed"],
                    barcode_whitelist=bucket["barcode_whitelist"],
                    kinnex_adapters=bucket["kinnex_adapters"],
                    isoseq_primers=bucket["isoseq_primers"],
                    mirrors=bucket["mirrors"],
                    notes=bucket["notes"],
                )
            )

        inferred_tumor_spec = next(
            (a.specimen_type for a in assays_out if a.role == "tumor" and a.specimen_type),
            None,
        )
        effective_spec = str(patient_specimen_fallback or inferred_tumor_spec or "tissue")

        return cls(
            patient_id=patient_id,
            species=species,
            genome_build=genome_build,
            cancer_type=str(cancer_type) if cancer_type else None,
            suspected_cancer_type=pat.get("suspected_cancer_type"),
            suspected_purity=pat.get("suspected_purity"),
            sex=sex,
            specimen_type=effective_spec,
            assays=tuple(assays_out),
            storage_mirrors=dict(payload.get("mirrors") or payload.get("storage_mirrors") or {}),
            reference_fasta=ref.get("genome") or ref.get("fasta") or ref.get("reference_fasta"),
            transcriptome_fasta=ref.get("transcriptome") or ref.get("cdna") or ref.get("transcriptome_fasta"),
            annotation_gtf=ref.get("transcripts") or ref.get("gtf") or ref.get("annotation_gtf"),
            star_index=ref.get("star_index"),
            snp_panel_vcf=ref.get("snp_panel_vcf") or ref.get("dbsnp"),
            fingerprint_panel_vcf=ref.get("fingerprint_panel_vcf"),
            simpleaf_index=ref.get("simpleaf_index"),
            vdj_reference=ref.get("vdj_reference"),
            kinnex_adapters=ref.get("kinnex_adapters"),
            isoseq_primers=ref.get("isoseq_primers"),
            truth_somatic_vcf=truth.get("somatic_vcf") or truth.get("somatic"),
            truth_sv_vcf=truth.get("sv_vcf") or truth.get("sv"),
            truth_regions_bed=truth.get("regions_bed") or truth.get("highconf_bed"),
            existing_vcf=existing.get("vcf") or pat.get("existing_vcf"),
            existing_sv_vcf=existing.get("sv_vcf") or pat.get("existing_sv_vcf"),
            existing_germline_vcf=existing.get("germline_vcf") or pat.get("existing_germline_vcf"),
            existing_fusions=existing.get("fusions") or pat.get("existing_fusions"),
            existing_mhc_alleles=tuple(
                pat.get("mhc_alleles")
                or pat.get("hla")
                or existing.get("mhc_alleles")
                or existing.get("hla")
                or ()
            ),
            existing_mhc_status=existing.get("mhc_status") or pat.get("mhc_allele_status"),
            existing_gene_expression=existing.get("gene_expression") or pat.get("gene_expression"),
            existing_clonality_input=existing.get("clonality_input"),
            existing_cn_segments=existing.get("cn_segments"),
            existing_purity_evidence=existing.get("purity_evidence"),
            tumor_purity=pat.get("tumor_purity") if pat.get("tumor_purity") is not None else payload.get("tumor_purity"),
            allow_rna_purity_proxy=bool(pat.get("allow_rna_purity_proxy", payload.get("allow_rna_purity_proxy", False))),
        )

    def to_openvax_yaml_dict(self) -> dict[str, Any]:
        """Export this manifest in clean split ``patient:`` + ``samples:`` YAML structure
        (with ``reference:``, ``mirrors:``, ``truth:``, ``existing:``)."""
        pat_sec: dict[str, Any] = {"id": self.patient_id}
        if self.species != "human":
            pat_sec["species"] = self.species
        if self.cancer_type:
            pat_sec["cancer_type"] = self.cancer_type
        if self.suspected_cancer_type:
            pat_sec["suspected_cancer_type"] = self.suspected_cancer_type
        if self.suspected_purity is not None:
            pat_sec["suspected_purity"] = self.suspected_purity
        if self.sex:
            pat_sec["sex"] = self.sex
        if self.tumor_purity is not None:
            pat_sec["tumor_purity"] = self.tumor_purity
        if self.existing_mhc_alleles:
            pat_sec["mhc_alleles"] = list(self.existing_mhc_alleles)
        # Only emit patient-level specimen_type fallback when no tumor assay specifies its own
        has_per_sample_spec = any(a.specimen_type for a in self.assays)
        if not has_per_sample_spec and self.specimen_type != "tissue":
            pat_sec["specimen_type"] = self.specimen_type

        sections: dict[str, list[dict[str, Any]]] = {
            "normal": [],
            "tumor": [],
            "rna": [],
            "til": [],
        }
        for a in self.assays:
            row: dict[str, Any] = {"id": a.assay_id}
            if a.specimen_id:
                row["specimen_id"] = a.specimen_id
            if a.aliquot_id:
                row["aliquot_id"] = a.aliquot_id
            if a.specimen_type:
                row["specimen_type"] = a.specimen_type
            if a.site:
                row["site"] = a.site
            if a.timepoint:
                row["timepoint"] = a.timepoint
            if a.collection_order is not None:
                row["collection_order"] = a.collection_order
            if a.fraction:
                row["fraction"] = a.fraction
            if a.library_id:
                row["library_id"] = a.library_id
            if a.source_run_id:
                row["source_run_id"] = a.source_run_id
            if a.matched_normal_id:
                row["matched_normal_id"] = a.matched_normal_id
            if a.cancer_type:
                row["cancer_type"] = a.cancer_type
            if a.tumor_purity is not None:
                row["tumor_purity"] = a.tumor_purity
            if a.suspected_purity is not None:
                row["suspected_purity"] = a.suspected_purity
            if a.suspected_cancer_type:
                row["suspected_cancer_type"] = a.suspected_cancer_type
            row["platform"] = a.platform
            row["assay"] = a.assay_type
            if a.all_fastq_1:
                if a.all_fastq_2:
                    row["r1"] = list(a.all_fastq_1) if len(a.all_fastq_1) > 1 else a.all_fastq_1[0]
                    row["r2"] = list(a.all_fastq_2) if len(a.all_fastq_2) > 1 else a.all_fastq_2[0]
                else:
                    row["r"] = list(a.all_fastq_1) if len(a.all_fastq_1) > 1 else a.all_fastq_1[0]
            if a.all_bams:
                key_name = "cram" if all(DataURI.parse(u).is_cram for u in a.all_bams) else "bam"
                row[key_name] = list(a.all_bams) if len(a.all_bams) > 1 else a.all_bams[0]
            if a.all_ubams:
                row["ubam"] = list(a.all_ubams) if len(a.all_ubams) > 1 else a.all_ubams[0]
            if a.realign:
                row["realign"] = True
            if a.reference_build:
                row["reference_build"] = a.reference_build
            if a.sra_url:
                row["sra_url"] = a.sra_url
            if a.vdj_dir:
                row["vdj_dir"] = a.vdj_dir
            if a.gex_dir:
                row["gex_dir"] = a.gex_dir
            if a.tcr_context:
                row["tcr_context"] = a.tcr_context
            if a.chemistry:
                row["chemistry"] = a.chemistry
            if a.target_bed:
                row["target_bed"] = a.target_bed
            if a.barcode_whitelist:
                row["barcode_whitelist"] = a.barcode_whitelist
            if a.kinnex_adapters:
                row["kinnex_adapters"] = a.kinnex_adapters
            if a.isoseq_primers:
                row["isoseq_primers"] = a.isoseq_primers
            if a.mirrors:
                row["mirrors"] = dict(a.mirrors)
            if a.notes:
                row["notes"] = a.notes

            if a.role in ("til", "tcell", "pbmc") or a.is_vdj:
                if a.role != "til":
                    row["role"] = a.role
                sections["til"].append(row)
            elif a.is_rna:
                if a.role != "tumor":
                    row["role"] = a.role
                sections["rna"].append(row)
            elif a.role == "normal":
                sections["normal"].append(row)
            else:
                sections["tumor"].append(row)

        samples_sec: dict[str, Any] = {k: v for k, v in sections.items() if v}
        out: dict[str, Any] = {"patient": pat_sec, "samples": samples_sec}
        ref_sec: dict[str, Any] = {"build": self.genome_build}
        if self.reference_fasta:
            ref_sec["genome"] = self.reference_fasta
        if self.annotation_gtf:
            ref_sec["transcripts"] = self.annotation_gtf
        if self.transcriptome_fasta:
            ref_sec["transcriptome"] = self.transcriptome_fasta
        if self.star_index:
            ref_sec["star_index"] = self.star_index
        if self.simpleaf_index:
            ref_sec["simpleaf_index"] = self.simpleaf_index
        if self.vdj_reference:
            ref_sec["vdj_reference"] = self.vdj_reference
        if self.kinnex_adapters:
            ref_sec["kinnex_adapters"] = self.kinnex_adapters
        if self.isoseq_primers:
            ref_sec["isoseq_primers"] = self.isoseq_primers
        if self.fingerprint_panel_vcf:
            ref_sec["fingerprint_panel_vcf"] = self.fingerprint_panel_vcf
        if self.snp_panel_vcf:
            ref_sec["dbsnp"] = self.snp_panel_vcf
        out["reference"] = ref_sec

        if self.storage_mirrors:
            out["mirrors"] = dict(self.storage_mirrors)
        truth_sec: dict[str, Any] = {}
        if self.truth_somatic_vcf:
            truth_sec["somatic_vcf"] = self.truth_somatic_vcf
        if self.truth_sv_vcf:
            truth_sec["sv_vcf"] = self.truth_sv_vcf
        if self.truth_regions_bed:
            truth_sec["regions_bed"] = self.truth_regions_bed
        if truth_sec:
            out["truth"] = truth_sec
        existing_sec: dict[str, Any] = {}
        for yaml_key, attr_val in (
            ("vcf", self.existing_vcf),
            ("sv_vcf", self.existing_sv_vcf),
            ("germline_vcf", self.existing_germline_vcf),
            ("fusions", self.existing_fusions),
            ("mhc_status", self.existing_mhc_status),
            ("gene_expression", self.existing_gene_expression),
            ("clonality_input", self.existing_clonality_input),
            ("cn_segments", self.existing_cn_segments),
            ("purity_evidence", self.existing_purity_evidence),
        ):
            if attr_val:
                existing_sec[yaml_key] = attr_val
        if existing_sec:
            out["existing"] = existing_sec
        return out

    def to_yaml(self) -> str:
        """Render this manifest as clean OpenVax-style YAML."""
        return dumps_yaml(self.to_openvax_yaml_dict())


def _infer_platform_and_assay(uri: str, role_slot: str) -> tuple[str, str, str]:
    """Infer ``(platform, assay_type, biological_role)`` from a URI and intake role."""
    low = uri.lower()
    if any(tok in low for tok in _PACBIO_TOKENS):
        platform = "pacbio_hifi"
    elif any(tok in low for tok in _ONT_TOKENS):
        platform = "ont"
    else:
        platform = "illumina"

    if role_slot.startswith("rna_"):
        if any(tok in low for tok in _VDJ_TOKENS):
            assay_type = "scrna_vdj"
        elif any(tok in low for tok in _SCRNA_TOKENS):
            assay_type = "scrna"
        else:
            assay_type = "bulk_rna"
        if any(tok in low for tok in ("til", "tils")):
            bio_role = "til"
        elif any(tok in low for tok in ("tcell", "t_cell", "t-cell")):
            bio_role = "tcell"
        elif "pbmc" in low:
            bio_role = "pbmc"
        elif "normal" in low and "tumor" not in low:
            bio_role = "normal"
        else:
            bio_role = "tumor"
    else:
        assay_type = "wes" if any(tok in low for tok in _WES_TOKENS) else "wgs"
        bio_role = "normal" if role_slot.startswith("normal_") else "tumor"
    return platform, assay_type, bio_role


def manifest_from_intake(
    source: IntakeReport | Sequence[str],
    *,
    patient_id: str | None = None,
    genome_build: str = "GRCh38",
    species: str = "human",
    cancer_type: str | None = None,
) -> PatientManifest:
    """Build a multi-modality :class:`PatientManifest` from an :class:`IntakeReport` or URI list."""
    report = source if isinstance(source, IntakeReport) else classify_clinical_uris(source, sample=patient_id)
    grouped: dict[tuple[str, str, str], dict[str, str | None]] = {}
    extras: dict[str, str] = {}

    for item in report.items:
        role = item.role
        if role in (
            "tumor_dna_fastq_1", "tumor_dna_fastq_2",
            "normal_dna_fastq_1", "normal_dna_fastq_2",
            "tumor_dna_bam", "normal_dna_bam",
            "rna_fastq_1", "rna_fastq_2", "rna_bam", "rna_sra_url",
        ):
            plat, atype, bio_role = _infer_platform_and_assay(item.uri, role)
            key = (plat, atype, bio_role)
            bucket = grouped.setdefault(key, {"fastq_1": None, "fastq_2": None, "bam": None, "sra_url": None})
            if role.endswith("_fastq_1"):
                bucket["fastq_1"] = bucket["fastq_1"] or item.uri
            elif role.endswith("_fastq_2"):
                bucket["fastq_2"] = bucket["fastq_2"] or item.uri
            elif role.endswith("_bam"):
                bucket["bam"] = bucket["bam"] or item.uri
            elif role == "rna_sra_url":
                bucket["sra_url"] = bucket["sra_url"] or item.uri
        elif role not in extras:
            extras[role] = item.uri

    assays: list[AssayInput] = []
    for (plat, atype, bio_role), files in grouped.items():
        if not any(files.values()):
            continue
        assays.append(
            AssayInput(
                assay_id=f"{plat}_{atype}_{bio_role}",
                platform=plat,
                assay_type=atype,
                role=bio_role,
                fastq_1=files["fastq_1"],
                fastq_2=files["fastq_2"],
                bam=files["bam"],
                sra_url=files["sra_url"],
            )
        )

    return PatientManifest(
        patient_id=patient_id or report.sample,
        species=species,
        genome_build=genome_build,
        cancer_type=cancer_type,
        assays=tuple(assays),
        reference_fasta=extras.get("reference_fasta"),
        annotation_gtf=extras.get("annotation_gtf"),
        existing_vcf=extras.get("existing_vcf"),
        existing_sv_vcf=extras.get("existing_sv_vcf"),
        existing_germline_vcf=extras.get("existing_germline_vcf"),
        existing_fusions=extras.get("existing_fusions"),
        existing_gene_expression=extras.get("existing_gene_expression"),
        existing_mhc_status=extras.get("existing_mhc_status"),
        existing_clonality_input=extras.get("existing_clonality_input"),
        existing_cn_segments=extras.get("existing_cn_segments"),
        existing_purity_evidence=extras.get("existing_purity_evidence"),
    )


def load_patient_manifest(path: str | Path) -> PatientManifest:
    """Load a :class:`PatientManifest` from OpenVax-style YAML (``.yaml``/``.yml``) or JSON (zero-dependency)."""
    p = Path(path).expanduser().resolve()
    text = p.read_text(encoding="utf-8")
    payload = loads_yaml(text) if p.suffix.lower() in (".yaml", ".yml") else json.loads(text)
    if not isinstance(payload, Mapping):
        raise TypeError(f"Expected YAML/JSON object in patient manifest {p}")
    return PatientManifest.from_dict(payload)


def save_patient_manifest(manifest: PatientManifest, path: str | Path, *, fmt: str | None = None) -> Path:
    """Write a :class:`PatientManifest` as OpenVax-style YAML (default for ``.yaml``/``.yml``) or JSON."""
    out = Path(path).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    use_yaml = (fmt or "").lower() in ("yaml", "yml") or (fmt is None and out.suffix.lower() in (".yaml", ".yml"))
    if use_yaml:
        out.write_text(manifest.to_yaml(), encoding="utf-8")
    else:
        out.write_text(json.dumps(manifest.to_dict(), indent=2) + "\n", encoding="utf-8")
    return out


def validate_manifest_uris(manifest: PatientManifest) -> tuple[str, ...]:
    """Validate URI syntax for every file referenced in ``manifest``, returning warnings."""
    warnings: list[str] = []
    has_cram = False
    for assay in manifest.assays:
        uris_to_check: list[str] = [
            *assay.all_fastq_1,
            *assay.all_fastq_2,
            *assay.all_bams,
            *assay.all_ubams,
        ]
        for field_name in (
            "sra_url",
            "vdj_dir",
            "gex_dir",
            "target_bed",
            "barcode_whitelist",
            "kinnex_adapters",
            "isoseq_primers",
        ):
            val = getattr(assay, field_name)
            if val:
                uris_to_check.append(val)
        for val in uris_to_check:
            parsed = DataURI.parse(val)
            if parsed.is_cram:
                has_cram = True
    for ref_val in (manifest.truth_somatic_vcf, manifest.truth_sv_vcf, manifest.truth_regions_bed):
        if ref_val:
            DataURI.parse(ref_val)
    if has_cram and not manifest.reference_fasta:
        warnings.append("Manifest contains CRAM input(s) without reference_fasta; specify reference_fasta or human genome_build.")
    return tuple(warnings)
