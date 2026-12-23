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

"""Shared versioned Hartwig Medical Foundation (AMBER, COBALT, PURPLE, LILAC) workflow module.

Addresses specimen-scoped tumor/normal purity, ploidy, copy-number, and HLA LOH wiring across
both the multi-container ``workflow.py`` compiler and the ``runner.py`` script renderer:

- Versioned tool & resource bundle manifest (:class:`HmfToolVersions`, :class:`HmfResourceBundle`,
  :class:`HmfBundleManifest`) pinned to HMF BioContainers images (never base OS images) with
  pre-provisioning setup validation (:func:`validate_hmf_setup`).
- Per-specimen matched tumor-normal resolution (:class:`HmfSpecimenPair`,
  :func:`resolve_hmf_specimen_pairs`) preserving ``site``, ``timepoint``, ``collection_order``,
  ``fraction``, ``library_id``, ``assay``, ``platform``, and ``source_run_id``, verifying
  patient/sample/reference identities, rejecting ambiguous pairs, and keeping technical replicates
  and all PURPLE output levels distinct.
- Caller-aware somatic VCF depth & allele-count validation (:func:`validate_somatic_vcf_depths`,
  :func:`resolve_purple_somatic_vcf_input`) covering Mutect2, PacBio DeepSomatic, Parabricks
  DeepSomatic, ClairS, Strelka2, and SAGE without ever fabricating missing normal depths, with
  explicit validated-count-source and documented ``no_small_variant`` modes.
- HiFi-specific segmentation profile & independent benchmarking (:class:`HmfSegmentationConfig`,
  :func:`benchmark_hifi_segmentation`).
- Shared versioned command builders (:func:`build_amber_command`, :func:`build_cobalt_command`,
  :func:`build_purple_command`, :func:`build_lilac_command`) and concurrent AMBER+COBALT budget
  planning (:func:`plan_hmf_compute_budget`, :func:`build_hmf_workflow_stages`) feeding LILAC
  copy numbers (:class:`HmfLilacHandoff`) and specimen-scoped ``openvax2.purity_evidence.v1``
  records (:func:`purple_outputs_to_purity_estimate`, :func:`build_scoped_purity_evidence_records`).
- Opt-in matched mixture concordance validation (:func:`validate_hmf_mixture_concordance`) with
  structured run receipts, peak resources, and wall-time accounting (:class:`HmfRunReceipt`).
"""

from __future__ import annotations

import csv
import gzip
import json
import math
import re
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .manifest import AssayInput, PatientManifest
from .preflight import AlignmentHeaderSummary
from .purity import (
    PurityEstimate,
    PurityEvidenceRecord,
    PurityMethod,
    PurityQC,
    PurityUncertainty,
    SourceReceipt,
    SpecimenIdentity,
    detect_purity_conflicts,
)
from .registry import TOOL_RESOURCE_URLS, TOOL_TARGETS

if TYPE_CHECKING:
    from .workflow import StageSpec

HMF_BUNDLE_SCHEMA = "magnetar.hmf_bundle.v1"
HMF_BUNDLE_SCHEMA_VERSION = 1
HMF_OUTPUT_MANIFEST_SCHEMA = "magnetar.hmf_output_manifest.v1"
HMF_RUN_RECEIPT_SCHEMA = "magnetar.hmf_run_receipt.v1"
HMF_MIXTURE_VALIDATION_SCHEMA = "magnetar.hmf_mixture_validation.v1"

SUPPORTED_HMF_GENOME_BUILDS: tuple[str, ...] = ("GRCh37", "GRCh38")
HMF_REF_GENOME_VERSION_MAP: dict[str, str] = {"GRCh37": "37", "GRCh38": "38"}
HMF_LILAC_REF_VERSION_MAP: dict[str, str] = {"GRCh37": "V37", "GRCh38": "V38"}

VALID_HMF_SOMATIC_MODES: tuple[str, ...] = (
    "with_somatic_vcf",
    "validated_count_source",
    "no_small_variant",
)

_BASE_OS_IMAGE_PREFIXES: tuple[str, ...] = (
    "ubuntu:",
    "debian:",
    "alpine:",
    "centos:",
    "rockylinux:",
    "almalinux:",
    "fedora:",
    "python:",
    "openjdk:",
    "eclipse-temurin:",
)

_BUILD_CHR1_LENGTHS: dict[str, int] = {
    "GRCh38": 248956422,
    "GRCh37": 249250621,
}

_GRCH37_TOKENS = re.compile(r"(?:^|[._/\-])(?:37|grch37|hg19|b37|hs37d5|v37)(?:$|[._/\-])", re.IGNORECASE)
_GRCH38_TOKENS = re.compile(r"(?:^|[._/\-])(?:38|grch38|hg38|v38)(?:$|[._/\-])", re.IGNORECASE)


def _slug(raw: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_]+", "_", str(raw or "").strip()).strip("_").lower()
    if not cleaned:
        raise ValueError(f"Invalid empty identifier from {raw!r}")
    if cleaned[0].isdigit():
        cleaned = f"s_{cleaned}"
    return cleaned


def _is_remote_uri(uri: str) -> bool:
    return "://" in str(uri or "")


def _is_base_os_image(image: str) -> bool:
    low = str(image or "").strip().lower()
    if not low:
        return True
    # Strip optional docker.io/library/ prefix
    for prefix in ("docker.io/library/", "library/"):
        low = low.removeprefix(prefix)
    return low.startswith(_BASE_OS_IMAGE_PREFIXES) or ":" not in low


def _parse_version_tuple(version: str) -> tuple[int, ...]:
    nums = [int(tok) for tok in re.findall(r"\d+", str(version or ""))]
    if not nums:
        raise ValueError(f"Could not parse numeric version from {version!r}")
    return tuple(nums)


def _derive_reference_dict(reference_fasta: str) -> str:
    text = str(reference_fasta)
    for ext in (".fasta.gz", ".fa.gz", ".fna.gz", ".fasta", ".fa", ".fna"):
        if text.lower().endswith(ext):
            return text[: -len(ext)] + ".dict"
    return text + ".dict"


def _infer_build_from_path_tokens(path_str: str) -> str | None:
    has_37 = bool(_GRCH37_TOKENS.search(path_str))
    has_38 = bool(_GRCH38_TOKENS.search(path_str))
    if has_37 and not has_38:
        return "GRCh37"
    if has_38 and not has_37:
        return "GRCh38"
    return None


def _opt_float(val: Any) -> float | None:
    if val is None:
        return None
    text = str(val).strip()
    if not text or text in (".", "NA", "NaN", "nan", "None"):
        return None
    try:
        num = float(text)
    except ValueError:
        return None
    return num if math.isfinite(num) else None


def _parse_fai_contigs(fai_path: Path) -> dict[str, int]:
    contigs: dict[str, int] = {}
    with open(fai_path, encoding="utf-8") as fh:
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 2:
                try:
                    contigs[parts[0]] = int(parts[1])
                except ValueError:
                    continue
    return contigs


def _infer_build_from_contigs(contigs: Mapping[str, int]) -> str | None:
    for chrom in ("chr1", "1"):
        length = contigs.get(chrom)
        if length is None:
            continue
        for build, expected in _BUILD_CHR1_LENGTHS.items():
            if length == expected:
                return build
    return None


# ---------------------------------------------------------------------------
# 1. Versioned HMF Tool & Resource Bundle Manifest + Pre-Provisioning Gate
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class HmfToolVersions:
    """Pinned, mutually compatible Hartwig HMFtools versions, images, and JAR URLs."""

    amber: str = "4.0.1"
    cobalt: str = "1.16"
    purple: str = "4.0.2"
    lilac: str = "2.0.1"
    resource_bundle_version: str = "3.1.0-4"
    amber_image: str = field(default_factory=lambda: TOOL_TARGETS["amber"].container_image)
    cobalt_image: str = field(default_factory=lambda: TOOL_TARGETS["cobalt"].container_image)
    purple_image: str = field(default_factory=lambda: TOOL_TARGETS["purple"].container_image)
    lilac_image: str = field(default_factory=lambda: TOOL_TARGETS["lilac"].container_image)
    amber_jar_url: str = field(default_factory=lambda: TOOL_RESOURCE_URLS["amber_jar"])
    cobalt_jar_url: str = field(default_factory=lambda: TOOL_RESOURCE_URLS["cobalt_jar"])
    purple_jar_url: str = field(default_factory=lambda: TOOL_RESOURCE_URLS["purple_jar"])
    lilac_jar_url: str = field(default_factory=lambda: TOOL_RESOURCE_URLS["lilac_jar"])
    resources_tar_url: str = field(default_factory=lambda: TOOL_RESOURCE_URLS["hmf_resources_tar"])

    def __post_init__(self) -> None:
        for tool_name, img in (
            ("amber", self.amber_image),
            ("cobalt", self.cobalt_image),
            ("purple", self.purple_image),
            ("lilac", self.lilac_image),
        ):
            if _is_base_os_image(img):
                raise ValueError(
                    f"HMF {tool_name} container image {img!r} is a base OS or untagged image; "
                    "pin a versioned HMF container image."
                )
        amber_v = _parse_version_tuple(self.amber)
        cobalt_v = _parse_version_tuple(self.cobalt)
        purple_v = _parse_version_tuple(self.purple)
        lilac_v = _parse_version_tuple(self.lilac)
        res_v = _parse_version_tuple(self.resource_bundle_version)

        # Compatibility contract: PURPLE 4.x requires AMBER >= 4.0, COBALT >= 1.15,
        # LILAC >= 1.6/2.0, and oncoanalyser/HMF resource bundle >= 3.0.
        if purple_v[0] >= 4:
            if amber_v[0] < 4:
                raise ValueError(
                    f"Incompatible HMF tool versions: PURPLE {self.purple} requires AMBER >= 4.0 (got {self.amber})."
                )
            if cobalt_v < (1, 15):
                raise ValueError(
                    f"Incompatible HMF tool versions: PURPLE {self.purple} requires COBALT >= 1.15 (got {self.cobalt})."
                )
            if res_v < (3, 0):
                raise ValueError(
                    f"Incompatible HMF resource bundle {self.resource_bundle_version!r} for PURPLE {self.purple}; "
                    "expected HMFtools resources >= 3.0."
                )
        if lilac_v < (1, 6):
            raise ValueError(f"Unsupported LILAC version {self.lilac!r}; expected >= 1.6.")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> HmfToolVersions:
        return cls(**dict(payload))


@dataclass(frozen=True)
class HmfResourceBundle:
    """Versioned reference and HMF resource paths bound into AMBER, COBALT, PURPLE, and LILAC."""

    genome_build: str
    reference_fasta: str
    amber_loci: str
    gc_profile: str
    ensembl_data_dir: str
    reference_fai: str | None = None
    reference_dict: str | None = None
    driver_gene_panel: str | None = None
    somatic_hotspots: str | None = None
    lilac_resource_dir: str | None = None
    cobalt_diploid_regions: str | None = None
    target_regions_bed: str | None = None
    target_regions_ratios: str | None = None
    target_regions_msi_indels: str | None = None
    resource_bundle_version: str = "3.1.0-4"

    def __post_init__(self) -> None:
        raw_build = str(self.genome_build or "").strip()
        build_map = {"grch37": "GRCh37", "hg19": "GRCh37", "b37": "GRCh37", "grch38": "GRCh38", "hg38": "GRCh38"}
        norm_build = build_map.get(raw_build.lower(), raw_build)
        if norm_build not in SUPPORTED_HMF_GENOME_BUILDS:
            raise ValueError(
                f"Unsupported HMF genome_build {self.genome_build!r}; expected one of {SUPPORTED_HMF_GENOME_BUILDS}."
            )
        object.__setattr__(self, "genome_build", norm_build)

        if self.reference_fasta and not self.reference_fai:
            object.__setattr__(self, "reference_fai", f"{self.reference_fasta}.fai")
        if self.reference_fasta and not self.reference_dict:
            object.__setattr__(self, "reference_dict", _derive_reference_dict(self.reference_fasta))

    @property
    def ref_genome_version(self) -> str:
        return HMF_REF_GENOME_VERSION_MAP[self.genome_build]

    @property
    def lilac_ref_genome_version(self) -> str:
        return HMF_LILAC_REF_VERSION_MAP[self.genome_build]

    @classmethod
    def default_for_build(
        cls,
        genome_build: str,
        *,
        reference_fasta: str | None = None,
        resources_root: str = "hmf_resources",
        resource_bundle_version: str = "3.1.0-4",
    ) -> HmfResourceBundle:
        raw_build = str(genome_build or "GRCh38").strip()
        build_map = {"grch37": "GRCh37", "hg19": "GRCh37", "b37": "GRCh37", "grch38": "GRCh38", "hg38": "GRCh38"}
        norm_build = build_map.get(raw_build.lower(), raw_build)
        if norm_build not in SUPPORTED_HMF_GENOME_BUILDS:
            raise ValueError(
                f"Unsupported HMF genome_build {genome_build!r}; expected one of {SUPPORTED_HMF_GENOME_BUILDS}."
            )
        ver = HMF_REF_GENOME_VERSION_MAP[norm_build]
        root = str(resources_root).rstrip("/")
        ref = reference_fasta or f"reference/{norm_build}.fa"
        return cls(
            genome_build=norm_build,
            reference_fasta=ref,
            amber_loci=f"{root}/{ver}/amber/GermlineHetPon.{ver}.vcf.gz",
            gc_profile=f"{root}/{ver}/cobalt/GC_profile.1000bp.{ver}.cnp",
            ensembl_data_dir=f"{root}/{ver}/ensembl",
            driver_gene_panel=f"{root}/{ver}/purple/DriverGenePanel.{ver}.tsv",
            somatic_hotspots=f"{root}/{ver}/purple/KnownHotspots.somatic.{ver}.vcf.gz",
            lilac_resource_dir=f"{root}/{ver}/lilac",
            resource_bundle_version=resource_bundle_version,
        )

    @classmethod
    def discover_from_dir(
        cls,
        hmf_dir: str | Path,
        *,
        genome_build: str,
        reference_fasta: str | Path,
        resource_bundle_version: str = "3.1.0-4",
    ) -> HmfResourceBundle:
        """Discover actual extracted HMF resource files under ``hmf_dir`` for ``genome_build``."""
        root = Path(hmf_dir).expanduser().resolve()
        raw_build = str(genome_build or "").strip()
        build_map = {"grch37": "GRCh37", "hg19": "GRCh37", "b37": "GRCh37", "grch38": "GRCh38", "hg38": "GRCh38"}
        norm_build = build_map.get(raw_build.lower(), raw_build)
        if norm_build not in SUPPORTED_HMF_GENOME_BUILDS:
            raise ValueError(
                f"Unsupported HMF genome_build {genome_build!r}; expected one of {SUPPORTED_HMF_GENOME_BUILDS}."
            )
        want_ver = HMF_REF_GENOME_VERSION_MAP[norm_build]
        other_ver = "38" if want_ver == "37" else "37"

        def _pick(pattern: str) -> Path | None:
            cands = [p for p in sorted(root.rglob(pattern)) if p.is_file()]
            matching = [p for p in cands if other_ver not in p.parts or want_ver in p.parts]
            preferred = [p for p in matching if want_ver in p.parts or f".{want_ver}." in p.name]
            return preferred[0] if preferred else (matching[0] if matching else None)

        amber_loci = _pick("*GermlineHetPon*.vcf.gz")
        gc_profile = _pick("*GC_profile*.cnp*")
        ensembl_file = _pick("ensembl_gene_data.csv")
        driver_panel = _pick("*DriverGenePanel*.tsv")
        somatic_hotspots = _pick("*KnownHotspots.somatic*.vcf*")
        lilac_csv = _pick("hla_ref_nucleotide_sequences.csv") or _pick("*lilac*.csv")
        return cls(
            genome_build=norm_build,
            reference_fasta=str(Path(reference_fasta).expanduser().resolve()),
            amber_loci=str(amber_loci) if amber_loci else "",
            gc_profile=str(gc_profile) if gc_profile else "",
            ensembl_data_dir=str(ensembl_file.parent) if ensembl_file else "",
            driver_gene_panel=str(driver_panel) if driver_panel else None,
            somatic_hotspots=str(somatic_hotspots) if somatic_hotspots else None,
            lilac_resource_dir=str(lilac_csv.parent) if lilac_csv else None,
            resource_bundle_version=resource_bundle_version,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> HmfResourceBundle:
        return cls(**dict(payload))


@dataclass(frozen=True)
class HmfBundleManifest:
    """Versioned manifest pairing compatible HMF tools, container images, and reference resources."""

    tools: HmfToolVersions
    resources: HmfResourceBundle
    schema: str = HMF_BUNDLE_SCHEMA
    schema_version: int = HMF_BUNDLE_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema != HMF_BUNDLE_SCHEMA or self.schema_version != HMF_BUNDLE_SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported HMF bundle schema ({self.schema!r}, v{self.schema_version}); "
                f"expected ({HMF_BUNDLE_SCHEMA!r}, v{HMF_BUNDLE_SCHEMA_VERSION})."
            )
        if self.tools.resource_bundle_version != self.resources.resource_bundle_version:
            raise ValueError(
                f"HMF tool manifest expects resource_bundle_version={self.tools.resource_bundle_version!r}, "
                f"but resource bundle declares {self.resources.resource_bundle_version!r}."
            )

    @classmethod
    def default_for_build(
        cls,
        genome_build: str,
        *,
        reference_fasta: str | None = None,
        resources_root: str = "hmf_resources",
        tools: HmfToolVersions | None = None,
    ) -> HmfBundleManifest:
        tv = tools or HmfToolVersions()
        res = HmfResourceBundle.default_for_build(
            genome_build,
            reference_fasta=reference_fasta,
            resources_root=resources_root,
            resource_bundle_version=tv.resource_bundle_version,
        )
        return cls(tools=tv, resources=res)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "schema_version": self.schema_version,
            "tools": self.tools.to_dict(),
            "resources": self.resources.to_dict(),
        }

    def to_json(self, *, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent) + "\n"

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> HmfBundleManifest:
        return cls(
            schema=str(payload.get("schema") or ""),
            schema_version=int(payload.get("schema_version") or 0),
            tools=HmfToolVersions.from_dict(payload.get("tools") or {}),
            resources=HmfResourceBundle.from_dict(payload.get("resources") or {}),
        )

    @classmethod
    def from_json(cls, text: str) -> HmfBundleManifest:
        return cls.from_dict(json.loads(text))


@dataclass(frozen=True)
class HmfSetupValidationResult:
    """Pre-provisioning validation report for an HMF AMBER/COBALT/PURPLE/LILAC setup."""

    ok: bool
    errors: tuple[str, ...] = field(default_factory=tuple)
    warnings: tuple[str, ...] = field(default_factory=tuple)
    checked_paths: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "errors": list(self.errors),
            "warnings": list(self.warnings),
            "checked_paths": dict(self.checked_paths),
        }


def validate_hmf_setup(
    bundle_or_manifest: HmfBundleManifest | HmfResourceBundle,
    *,
    check_files_exist: bool = True,
    require_lilac_resources: bool = False,
    require_driver_panel: bool = False,
    expected_genome_build: str | None = None,
    reference_contigs: Mapping[str, int] | None = None,
    raise_on_error: bool = True,
) -> HmfSetupValidationResult:
    """Validate all required HMF reference, index, resource, and version bindings before provisioning.

    Refuses missing reference FASTA / ``.fai`` / ``.dict``, missing AMBER loci, missing COBALT
    GC profile, missing Ensembl data dir, missing LILAC resources (when required), or reference
    build mismatches (e.g. GRCh37 resource paired with GRCh38 FASTA) before any compute starts.
    """
    if isinstance(bundle_or_manifest, HmfBundleManifest):
        res = bundle_or_manifest.resources
        tools: HmfToolVersions | None = bundle_or_manifest.tools
    else:
        res = bundle_or_manifest
        tools = None

    errors: list[str] = []
    warnings: list[str] = []
    checked: dict[str, str] = {}

    if expected_genome_build:
        build_map = {"grch37": "GRCh37", "hg19": "GRCh37", "b37": "GRCh37", "grch38": "GRCh38", "hg38": "GRCh38"}
        exp_norm = build_map.get(expected_genome_build.strip().lower(), expected_genome_build.strip())
        if res.genome_build != exp_norm:
            errors.append(
                f"HMF resource bundle genome_build={res.genome_build!r} does not match expected build {exp_norm!r}."
            )

    if tools is not None and tools.resource_bundle_version != res.resource_bundle_version:
        errors.append(
            f"HMF tool version bundle expects resource_bundle_version={tools.resource_bundle_version!r}, "
            f"got {res.resource_bundle_version!r}."
        )

    required_fields: list[tuple[str, str | None, str]] = [
        ("reference_fasta", res.reference_fasta, "file"),
        ("reference_fai", res.reference_fai, "file"),
        ("reference_dict", res.reference_dict, "file"),
        ("amber_loci", res.amber_loci, "file"),
        ("gc_profile", res.gc_profile, "file"),
        ("ensembl_data_dir", res.ensembl_data_dir, "dir"),
    ]
    if require_lilac_resources:
        required_fields.append(("lilac_resource_dir", res.lilac_resource_dir, "dir"))
    if require_driver_panel:
        required_fields.append(("driver_gene_panel", res.driver_gene_panel, "file"))

    optional_fields: list[tuple[str, str | None, str]] = [
        ("driver_gene_panel", res.driver_gene_panel, "file"),
        ("somatic_hotspots", res.somatic_hotspots, "file"),
        ("lilac_resource_dir", res.lilac_resource_dir, "dir"),
    ]
    seen_field_names = {name for name, _, _ in required_fields}

    for name, val, kind in required_fields:
        if not val or not str(val).strip():
            errors.append(f"Missing required HMF resource {name!r} before provisioning.")
            continue
        path_str = str(val).strip()
        checked[name] = path_str
        inferred = _infer_build_from_path_tokens(path_str)
        if inferred is not None and inferred != res.genome_build:
            errors.append(
                f"HMF resource {name!r} ({path_str!r}) appears to target {inferred}, "
                f"incompatible with genome_build={res.genome_build!r}."
            )
        if check_files_exist and not _is_remote_uri(path_str):
            p = Path(path_str)
            if kind == "file":
                if not p.is_file():
                    errors.append(f"Required HMF file {name!r} does not exist: {p}")
                elif p.stat().st_size == 0:
                    errors.append(f"Required HMF file {name!r} is empty (0 bytes): {p}")
            else:
                if not p.is_dir():
                    errors.append(f"Required HMF directory {name!r} does not exist: {p}")
                elif name == "ensembl_data_dir" and not (p / "ensembl_gene_data.csv").is_file():
                    errors.append(
                        f"HMF ensembl_data_dir {p} is incomplete: missing 'ensembl_gene_data.csv'."
                    )
                elif name == "lilac_resource_dir" and not any(p.glob("*.csv")):
                    errors.append(
                        f"HMF lilac_resource_dir {p} is incomplete: no HLA resource CSV files found."
                    )

    for name, val, kind in optional_fields:
        if name in seen_field_names or not val or not str(val).strip():
            continue
        path_str = str(val).strip()
        checked[name] = path_str
        inferred = _infer_build_from_path_tokens(path_str)
        if inferred is not None and inferred != res.genome_build:
            errors.append(
                f"HMF optional resource {name!r} ({path_str!r}) appears to target {inferred}, "
                f"incompatible with genome_build={res.genome_build!r}."
            )
        if check_files_exist and not _is_remote_uri(path_str):
            p = Path(path_str)
            if kind == "file" and not p.is_file():
                warnings.append(f"Optional HMF file {name!r} not found locally: {p}")
            elif kind == "dir" and not p.is_dir():
                warnings.append(f"Optional HMF directory {name!r} not found locally: {p}")

    # Verify reference FASTA .fai contig lengths match genome_build when readable locally
    if check_files_exist and res.reference_fai and not _is_remote_uri(res.reference_fai):
        fai_p = Path(res.reference_fai)
        if fai_p.is_file() and fai_p.stat().st_size > 0:
            fai_contigs = _parse_fai_contigs(fai_p)
            fai_build = _infer_build_from_contigs(fai_contigs)
            if fai_build is not None and fai_build != res.genome_build:
                errors.append(
                    f"Reference FASTA index {fai_p} matches {fai_build} contig lengths, "
                    f"incompatible with HMF genome_build={res.genome_build!r}."
                )

    if reference_contigs:
        contig_build = _infer_build_from_contigs(reference_contigs)
        if contig_build is not None and contig_build != res.genome_build:
            errors.append(
                f"Supplied reference contigs match {contig_build}, incompatible with HMF genome_build={res.genome_build!r}."
            )

    result = HmfSetupValidationResult(
        ok=len(errors) == 0,
        errors=tuple(errors),
        warnings=tuple(warnings),
        checked_paths=checked,
    )
    if raise_on_error and not result.ok:
        raise ValueError("Incomplete or incompatible HMF setup: " + "; ".join(result.errors))
    return result


# ---------------------------------------------------------------------------
# 2. Specimen-Scoped Tumor-Normal Pair Resolution & Identity Verification
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class HmfSpecimenPair:
    """One verified, unambiguous tumor-normal DNA specimen pair for AMBER/COBALT/PURPLE."""

    pair_id: str
    stage_slug: str
    patient_id: str
    specimen_id: str
    aliquot_id: str | None
    site: str | None
    timepoint: str | None
    collection_order: int | None
    fraction: str | None
    library_id: str | None
    assay: str
    platform: str
    modality_key: str
    source_run_id: str | None
    genome_build: str
    tumor_assay_id: str
    normal_assay_id: str
    tumor_sample_name: str
    normal_sample_name: str
    tumor_alignment: str
    normal_alignment: str
    tumor_specimen_type: str | None = None
    normal_specimen_type: str | None = None
    is_long_read: bool = False
    somatic_vcf: str | None = None
    sv_vcf: str | None = None
    somatic_caller: str | None = None
    hifi_segmentation_profile: str | None = None

    @property
    def region(self) -> str | None:
        return self.site

    def purity_assay_label(self) -> str:
        if self.is_long_read:
            return "dna_long_read"
        if self.assay == "wes":
            return "dna_wes"
        return "dna_wgs"

    def to_specimen_identity(self) -> SpecimenIdentity:
        return SpecimenIdentity(
            specimen_id=self.specimen_id,
            aliquot_id=self.aliquot_id,
            fraction=self.fraction,
            collection_timepoint=self.timepoint,
            anatomic_region=self.site,
            patient_id=self.patient_id,
            preservation=self.tumor_specimen_type,
        )

    def metadata_params(self) -> dict[str, str]:
        """Flat string metadata dict suitable for ``StageSpec.params``."""
        out: dict[str, str] = {
            "pair_id": self.pair_id,
            "patient_id": self.patient_id,
            "specimen_id": self.specimen_id,
            "assay": self.assay,
            "platform": self.platform,
            "tumor_sample": self.tumor_sample_name,
            "normal_sample": self.normal_sample_name,
            "tumor_assay_id": self.tumor_assay_id,
            "normal_assay_id": self.normal_assay_id,
        }
        if self.aliquot_id:
            out["aliquot_id"] = self.aliquot_id
        if self.site:
            out["site"] = self.site
        if self.timepoint:
            out["timepoint"] = self.timepoint
        if self.collection_order is not None:
            out["collection_order"] = str(self.collection_order)
        if self.fraction:
            out["fraction"] = self.fraction
        if self.library_id:
            out["library_id"] = self.library_id
        if self.source_run_id:
            out["source_run_id"] = self.source_run_id
        return out

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> HmfSpecimenPair:
        return cls(**dict(payload))


def _header_sample_name(header: AlignmentHeaderSummary | None) -> str | None:
    if header is None:
        return None
    sms: list[str] = []
    for rg in header.read_groups:
        for tok in rg.split("\t"):
            if tok.startswith("SM:"):
                val = tok[3:].strip()
                if val and val not in sms:
                    sms.append(val)
    if len(sms) > 1:
        raise ValueError(f"Ambiguous BAM/CRAM @RG SM sample names in single alignment header: {sms}")
    return sms[0] if sms else None


def _resolve_alignment_ref(assay: AssayInput, mod_slug: str, role: str) -> str:
    if assay.bam and not assay.realign:
        return assay.bam
    if not assay.is_long_read:
        return f"{mod_slug}/{role}.markdup.bam"
    return f"{mod_slug}/{role}.longread.bam"


def resolve_hmf_specimen_pairs(
    manifest: PatientManifest,
    *,
    eligible_assay_types: Sequence[str] = ("wgs",),
    alignment_headers: Mapping[str, AlignmentHeaderSummary] | None = None,
    sample_identities: Mapping[str, Mapping[str, str]] | None = None,
    allow_realign: bool = False,
    require_human: bool = True,
) -> tuple[HmfSpecimenPair, ...]:
    """Resolve every eligible matched tumor-normal DNA specimen pair from a :class:`PatientManifest`.

    Guarantees:
    - One distinct :class:`HmfSpecimenPair` per eligible tumor DNA specimen / timepoint / fraction /
      technical replicate paired with its unambiguous matched normal.
    - Preserves ``site``, ``timepoint``, ``collection_order``, ``fraction``, ``library_id``,
      ``assay``, ``platform``, and ``source_run_id``.
    - Verifies patient, sample, and reference identities (rejecting tumor==normal swaps,
      cross-patient mismatches, GRCh37/GRCh38 mismatches, and contig naming mismatches).
    - Rejects ambiguous multi-normal pairings (unless ``matched_normal_id`` disambiguates them)
      and duplicate indistinguishable tumor entries.
    """
    if require_human and manifest.species not in ("human", "homo_sapiens", "homo sapiens", "hsapiens", "9606"):
        return ()

    eligible_set = {str(t).strip().lower() for t in eligible_assay_types}
    headers = alignment_headers or {}
    identities = sample_identities or {}

    dna_assays = [a for a in manifest.assays if a.is_dna and a.assay_type in eligible_set]
    by_id: dict[str, AssayInput] = {a.assay_id: a for a in manifest.assays}
    by_mod: dict[str, dict[str, list[AssayInput]]] = defaultdict(lambda: {"tumor": [], "normal": []})
    for a in dna_assays:
        if a.role in ("tumor", "normal"):
            by_mod[a.modality_key][a.role].append(a)

    # Check genome build before building pairs if any eligible tumor+normal exist
    has_candidate = any(b["tumor"] and b["normal"] for b in by_mod.values()) or any(
        a.role == "tumor" and a.matched_normal_id for a in dna_assays
    )
    if has_candidate and manifest.genome_build not in SUPPORTED_HMF_GENOME_BUILDS:
        raise ValueError(
            f"HMF AMBER/COBALT/PURPLE requires genome_build in {SUPPORTED_HMF_GENOME_BUILDS}; "
            f"got {manifest.genome_build!r}."
        )

    # Order modalities deterministically: Illumina WGS -> PacBio HiFi WGS -> ONT WGS -> WES
    def _mod_order(mod_key: str) -> tuple[int, str]:
        priority = {
            "illumina_wgs": 0,
            "pacbio_hifi_wgs": 1,
            "ont_wgs": 2,
            "illumina_wes": 3,
            "pacbio_hifi_wes": 4,
            "ont_wes": 5,
        }
        return (priority.get(mod_key, 99), mod_key)

    resolved_raw: list[tuple[str, AssayInput, AssayInput]] = []
    for mod_key in sorted(by_mod, key=_mod_order):
        tumors = by_mod[mod_key]["tumor"]
        normals = by_mod[mod_key]["normal"]
        if not tumors:
            continue
        for tum in tumors:
            matched_norm: AssayInput | None = None
            if tum.matched_normal_id:
                cand = by_id.get(tum.matched_normal_id)
                if cand is None:
                    raise ValueError(
                        f"Tumor assay {tum.assay_id!r} references unknown matched_normal_id={tum.matched_normal_id!r}."
                    )
                if cand.role != "normal" or not cand.is_dna:
                    raise ValueError(
                        f"Tumor assay {tum.assay_id!r} matched_normal_id={tum.matched_normal_id!r} "
                        f"must refer to a normal DNA assay (got role={cand.role!r}, assay_type={cand.assay_type!r})."
                    )
                if cand.platform != tum.platform or cand.assay_type != tum.assay_type:
                    raise ValueError(
                        f"Tumor assay {tum.assay_id!r} ({tum.modality_key}) cannot pair with "
                        f"normal {cand.assay_id!r} ({cand.modality_key}) across mismatched platform/assay."
                    )
                matched_norm = cand
            elif len(normals) == 1:
                matched_norm = normals[0]
            elif len(normals) > 1:
                norm_ids = [n.assay_id for n in normals]
                raise ValueError(
                    f"Ambiguous matched normal for tumor assay {tum.assay_id!r} in modality {mod_key!r}: "
                    f"multiple normal assays {norm_ids} exist; set `matched_normal_id` explicitly."
                )
            else:
                # Tumor-only DNA without a matched normal is skipped for matched tumor-normal PURPLE
                continue
            resolved_raw.append((mod_key, tum, matched_norm))

    if not resolved_raw:
        return ()

    mod_counts: dict[str, int] = defaultdict(int)
    for mod_key, _, _ in resolved_raw:
        mod_counts[mod_key] += 1

    # Also count across ALL dna_pairs in manifest so stage_slug matches workflow.py disambiguation
    all_dna_mod_counts: dict[str, int] = defaultdict(int)
    for mod_key, _, _ in manifest.dna_pairs():
        all_dna_mod_counts[mod_key] += 1

    seen_pair_ids: set[str] = set()
    seen_indistinguishable_keys: dict[tuple[Any, ...], str] = {}
    pairs: list[HmfSpecimenPair] = []

    for mod_key, tum, norm in resolved_raw:
        # 1. Validate reference builds on both tumor & normal
        for role_lbl, assay in (("tumor", tum), ("normal", norm)):
            if assay.reference_build and assay.reference_build != manifest.genome_build and not (
                assay.realign and allow_realign
            ):
                raise ValueError(
                    f"{role_lbl.capitalize()} assay {assay.assay_id!r} reference_build={assay.reference_build!r} "
                    f"mismatches manifest genome_build={manifest.genome_build!r}."
                )
        if (
            tum.reference_build
            and norm.reference_build
            and tum.reference_build != norm.reference_build
            and not (tum.realign and norm.realign and allow_realign)
        ):
            raise ValueError(
                f"Mismatched reference_build between tumor {tum.assay_id!r} ({tum.reference_build}) "
                f"and normal {norm.assay_id!r} ({norm.reference_build})."
            )

        # 2. Verify optional external sample_identities (patient match + tumor != normal)
        tum_ident = identities.get(tum.assay_id) or {}
        norm_ident = identities.get(norm.assay_id) or {}
        for role_lbl, assay, ident in (("tumor", tum, tum_ident), ("normal", norm, norm_ident)):
            ident_pid = ident.get("patient_id")
            if ident_pid and ident_pid != manifest.patient_id:
                raise ValueError(
                    f"Patient identity mismatch for {role_lbl} assay {assay.assay_id!r}: "
                    f"expected {manifest.patient_id!r}, observed {ident_pid!r}."
                )
            ident_build = ident.get("reference_build")
            if ident_build and ident_build != manifest.genome_build:
                raise ValueError(
                    f"Reference build mismatch in identity metadata for {role_lbl} assay {assay.assay_id!r}: "
                    f"expected {manifest.genome_build!r}, observed {ident_build!r}."
                )

        # 3. Verify BAM/CRAM headers when provided (build, contig prefix, @RG SM swap check)
        tum_hdr = headers.get(tum.assay_id) or (headers.get(tum.bam) if tum.bam else None)
        norm_hdr = headers.get(norm.assay_id) or (headers.get(norm.bam) if norm.bam else None)
        for role_lbl, assay, hdr in (("tumor", tum, tum_hdr), ("normal", norm, norm_hdr)):
            if hdr is None:
                continue
            if hdr.is_unaligned and not assay.realign and not assay.ubam:
                raise ValueError(
                    f"{role_lbl.capitalize()} assay {assay.assay_id!r} alignment header has 0 @SQ contigs (unaligned)."
                )
            hdr_build = hdr.inferred_genome_build
            if hdr_build is not None and hdr_build != manifest.genome_build and not (assay.realign and allow_realign):
                raise ValueError(
                    f"{role_lbl.capitalize()} assay {assay.assay_id!r} alignment header matches {hdr_build}, "
                    f"incompatible with manifest genome_build={manifest.genome_build!r}."
                )
        if tum_hdr is not None and norm_hdr is not None and not tum_hdr.is_unaligned and not norm_hdr.is_unaligned:
            if tum_hdr.has_chr_prefix != norm_hdr.has_chr_prefix:
                raise ValueError(
                    f"Contig naming mismatch between tumor {tum.assay_id!r} (chr_prefix={tum_hdr.has_chr_prefix}) "
                    f"and normal {norm.assay_id!r} (chr_prefix={norm_hdr.has_chr_prefix})."
                )
            # Verify shared primary contig lengths agree
            for chrom in ("chr1", "1", "chr2", "2", "chr17", "17"):
                if (
                    chrom in tum_hdr.contigs
                    and chrom in norm_hdr.contigs
                    and tum_hdr.contigs[chrom] != norm_hdr.contigs[chrom]
                ):
                    raise ValueError(
                        f"Reference contig {chrom!r} length mismatch between tumor {tum.assay_id!r} "
                        f"({tum_hdr.contigs[chrom]}) and normal {norm.assay_id!r} ({norm_hdr.contigs[chrom]})."
                    )

        tum_hdr_sm = _header_sample_name(tum_hdr)
        norm_hdr_sm = _header_sample_name(norm_hdr)
        tum_sample_name = (
            tum_ident.get("sample_name")
            or tum_hdr_sm
            or tum.aliquot_id
            or tum.assay_id
        )
        norm_sample_name = (
            norm_ident.get("sample_name")
            or norm_hdr_sm
            or norm.aliquot_id
            or norm.assay_id
        )
        if tum_hdr_sm and tum_ident.get("sample_name") and tum_hdr_sm != tum_ident["sample_name"]:
            raise ValueError(
                f"Tumor assay {tum.assay_id!r} BAM @RG SM={tum_hdr_sm!r} disagrees with "
                f"declared sample_name={tum_ident['sample_name']!r}."
            )
        if norm_hdr_sm and norm_ident.get("sample_name") and norm_hdr_sm != norm_ident["sample_name"]:
            raise ValueError(
                f"Normal assay {norm.assay_id!r} BAM @RG SM={norm_hdr_sm!r} disagrees with "
                f"declared sample_name={norm_ident['sample_name']!r}."
            )
        if tum_sample_name == norm_sample_name:
            raise ValueError(
                f"Tumor assay {tum.assay_id!r} and normal assay {norm.assay_id!r} resolve to the same "
                f"sample identity {tum_sample_name!r}; refusing potential tumor/normal swap or self-pairing."
            )

        # 4. Determine collision-free stage_slug and pair_id
        need_disambig = max(mod_counts[mod_key], all_dna_mod_counts[mod_key]) > 1
        stage_slug = _slug(f"{mod_key}_{tum.assay_id}") if need_disambig else _slug(mod_key)
        pair_id = _slug(f"{manifest.patient_id}_{stage_slug}")
        if pair_id in seen_pair_ids:
            raise ValueError(f"Duplicate HMF pair_id {pair_id!r} resolved from manifest {manifest.patient_id!r}.")
        seen_pair_ids.add(pair_id)

        tum_aln = _resolve_alignment_ref(tum, stage_slug, "tumor")
        norm_aln = _resolve_alignment_ref(norm, stage_slug, "normal")
        if tum.bam and norm.bam and tum.bam == norm.bam:
            raise ValueError(
                f"Tumor assay {tum.assay_id!r} and normal assay {norm.assay_id!r} reference the exact same "
                f"alignment {tum.bam!r}; refusing self-paired input."
            )

        specimen_id = tum.specimen_id or tum.aliquot_id or tum.assay_id
        # Reject duplicate indistinguishable tumor entries pointing to the same alignment without replicate keys
        indist_key = (
            mod_key,
            specimen_id,
            tum.aliquot_id,
            tum.site,
            tum.timepoint,
            tum.collection_order,
            tum.fraction,
            tum.library_id,
            tum.source_run_id,
            tum_aln,
            norm_aln,
        )
        if indist_key in seen_indistinguishable_keys:
            prev_id = seen_indistinguishable_keys[indist_key]
            raise ValueError(
                f"Ambiguous duplicate tumor pair for {tum.assay_id!r} and {prev_id!r}: identical specimen, "
                "aliquot, library, source_run_id, and alignment paths."
            )
        seen_indistinguishable_keys[indist_key] = tum.assay_id

        hifi_profile = "pacbio_hifi_wgs" if tum.platform == "pacbio_hifi" else None
        pairs.append(
            HmfSpecimenPair(
                pair_id=pair_id,
                stage_slug=stage_slug,
                patient_id=manifest.patient_id,
                specimen_id=specimen_id,
                aliquot_id=tum.aliquot_id,
                site=tum.site,
                timepoint=tum.timepoint,
                collection_order=tum.collection_order,
                fraction=tum.fraction,
                library_id=tum.library_id,
                assay=tum.assay_type,
                platform=tum.platform,
                modality_key=mod_key,
                source_run_id=tum.source_run_id,
                genome_build=manifest.genome_build,
                tumor_assay_id=tum.assay_id,
                normal_assay_id=norm.assay_id,
                tumor_sample_name=tum_sample_name,
                normal_sample_name=norm_sample_name,
                tumor_alignment=tum_aln,
                normal_alignment=norm_aln,
                tumor_specimen_type=tum.specimen_type or manifest.specimen_type,
                normal_specimen_type=norm.specimen_type,
                is_long_read=tum.is_long_read,
                hifi_segmentation_profile=hifi_profile,
            )
        )

    pairs.sort(
        key=lambda p: (
            p.collection_order if p.collection_order is not None else 10**9,
            _mod_order(p.modality_key),
            p.site or "",
            p.timepoint or "",
            p.specimen_id,
            p.library_id or "",
            p.source_run_id or "",
            p.tumor_assay_id,
        )
    )
    return tuple(pairs)


# ---------------------------------------------------------------------------
# 3. Caller-Aware Somatic VCF Depth & Allele Field Validation
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class SomaticVcfDepthReport:
    """Validation report over actual somatic VCF FORMAT/AD and FORMAT/DP fields."""

    vcf_path: str
    caller_profile: str
    sample_columns: tuple[str, ...]
    tumor_sample: str | None
    normal_sample: str | None
    records_inspected: int
    pass_records_inspected: int
    tumor_ad_present_count: int
    tumor_dp_present_count: int
    normal_column_present: bool
    normal_ad_present_count: int
    normal_dp_present_count: int
    missing_tumor_depth_records: int
    missing_normal_depth_records: int
    malformed_ad_dp_records: int
    usable_for_purple_somatic: bool
    recommended_purple_mode: str
    errors: tuple[str, ...] = field(default_factory=tuple)
    warnings: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _detect_vcf_caller_profile(meta_lines: Sequence[str], hint: str | None = None) -> str:
    if hint and hint.strip():
        return hint.strip().lower()
    joined = "\n".join(meta_lines).lower()
    if ("parabricks" in joined or "pbrun" in joined) and "deepsomatic" in joined:
        return "deepsomatic_parabricks"
    if "deepsomatic" in joined:
        if any(tok in joined for tok in ("pacbio", "hifi", "revio")):
            return "deepsomatic_pacbio"
        if any(tok in joined for tok in ("ont", "nanopore")):
            return "deepsomatic_ont"
        return "deepsomatic_illumina"
    if "mutect2" in joined or "gatkcommandline" in joined:
        return "mutect2"
    if "clairs" in joined:
        return "clairs"
    if "strelka" in joined:
        return "strelka2"
    if "sageversion" in joined or "##source=sage" in joined:
        return "sage"
    return "generic"


def _parse_int_field(raw: str | None) -> int | None:
    if raw is None:
        return None
    s = raw.strip()
    if not s or s == ".":
        return None
    try:
        v = int(s)
    except ValueError:
        return None
    return v if v >= 0 else None


def _parse_ad_field(raw: str | None) -> tuple[int, ...] | None:
    if raw is None:
        return None
    s = raw.strip()
    if not s or s == ".":
        return None
    parts = s.split(",")
    if len(parts) < 2:
        return None
    vals: list[int] = []
    for tok in parts:
        tok_s = tok.strip()
        if not tok_s or tok_s == ".":
            return None
        try:
            v = int(tok_s)
        except ValueError:
            return None
        if v < 0:
            return None
        vals.append(v)
    return tuple(vals)


def validate_somatic_vcf_depths(
    vcf_path: str | Path,
    *,
    tumor_sample: str | None = None,
    normal_sample: str | None = None,
    caller_profile: str | None = None,
    require_normal_depth: bool = True,
    allow_no_small_variant_mode: bool = False,
    max_records: int = 5000,
) -> SomaticVcfDepthReport:
    """Inspect a somatic VCF's actual sample columns and ``FORMAT/AD`` + ``FORMAT/DP`` fields.

    Explicitly distinguishes PacBio DeepSomatic (which documents missing normal depth/column)
    from NVIDIA Parabricks DeepSomatic, Mutect2, ClairS, Strelka2, and SAGE. Never invents or
    imputes missing depths.
    """
    p = Path(vcf_path).expanduser().resolve()
    if not p.is_file():
        return SomaticVcfDepthReport(
            vcf_path=str(p),
            caller_profile=(caller_profile or "unknown"),
            sample_columns=(),
            tumor_sample=tumor_sample,
            normal_sample=normal_sample,
            records_inspected=0,
            pass_records_inspected=0,
            tumor_ad_present_count=0,
            tumor_dp_present_count=0,
            normal_column_present=False,
            normal_ad_present_count=0,
            normal_dp_present_count=0,
            missing_tumor_depth_records=0,
            missing_normal_depth_records=0,
            malformed_ad_dp_records=0,
            usable_for_purple_somatic=False,
            recommended_purple_mode="no_small_variant" if allow_no_small_variant_mode else "reject",
            errors=(f"Somatic VCF not found: {p}",),
        )

    opener = gzip.open if p.name.lower().endswith(".gz") else open
    meta_lines: list[str] = []
    sample_columns: tuple[str, ...] = ()
    errors: list[str] = []
    warnings: list[str] = []

    records_inspected = 0
    pass_records_inspected = 0
    tumor_ad_ok = 0
    tumor_dp_ok = 0
    normal_ad_ok = 0
    normal_dp_ok = 0
    missing_tumor_depth = 0
    missing_normal_depth = 0
    malformed_ad_dp = 0

    tumor_idx: int | None = None
    normal_idx: int | None = None
    resolved_tumor: str | None = None
    resolved_normal: str | None = None

    with opener(p, "rt", encoding="utf-8") as fh:
        for raw_line in fh:
            line = raw_line.rstrip("\r\n")
            if not line:
                continue
            if line.startswith("##"):
                meta_lines.append(line)
                continue
            if line.startswith("#CHROM"):
                cols = line.split("\t")
                sample_columns = tuple(cols[9:]) if len(cols) > 9 else ()
                if not sample_columns:
                    errors.append("Somatic VCF header declares 0 sample columns; cannot read FORMAT/AD or FORMAT/DP.")
                    break
                if tumor_sample:
                    if tumor_sample in sample_columns:
                        tumor_idx = sample_columns.index(tumor_sample)
                        resolved_tumor = tumor_sample
                    else:
                        errors.append(
                            f"Expected tumor sample {tumor_sample!r} not found in VCF sample columns {list(sample_columns)}."
                        )
                else:
                    # Default to first column (single-sample DeepSomatic/ClairS or tumor-first) unless normal matches col 0
                    if normal_sample and len(sample_columns) >= 2 and sample_columns[0] == normal_sample:
                        tumor_idx = 1
                    else:
                        tumor_idx = 0
                    resolved_tumor = sample_columns[tumor_idx]

                if normal_sample:
                    if normal_sample in sample_columns:
                        normal_idx = sample_columns.index(normal_sample)
                        resolved_normal = normal_sample
                    else:
                        normal_idx = None
                        resolved_normal = None
                elif len(sample_columns) >= 2 and tumor_idx is not None:
                    # Pick the other sample column as normal when 2 columns exist
                    other_idxs = [i for i in range(len(sample_columns)) if i != tumor_idx]
                    if len(other_idxs) == 1:
                        normal_idx = other_idxs[0]
                        resolved_normal = sample_columns[normal_idx]
                continue

            if not sample_columns or tumor_idx is None:
                continue
            if records_inspected >= max_records:
                break
            fields = line.split("\t")
            if len(fields) < 10:
                malformed_ad_dp += 1
                continue
            flt = fields[6].strip()
            records_inspected += 1
            if flt not in ("PASS", "."):
                continue
            pass_records_inspected += 1

            fmt_keys = fields[8].split(":")
            fmt_pos = {k: idx for idx, k in enumerate(fmt_keys)}
            ad_pos = fmt_pos.get("AD")
            dp_pos = fmt_pos.get("DP")

            def _extract(
                sample_col_idx: int,
                row_fields: list[str] = fields,
                ad_idx: int | None = ad_pos,
                dp_idx: int | None = dp_pos,
            ) -> tuple[tuple[int, ...] | None, int | None]:
                if 9 + sample_col_idx >= len(row_fields):
                    return None, None
                vals = row_fields[9 + sample_col_idx].split(":")
                ad_val = _parse_ad_field(vals[ad_idx]) if (ad_idx is not None and ad_idx < len(vals)) else None
                dp_val = _parse_int_field(vals[dp_idx]) if (dp_idx is not None and dp_idx < len(vals)) else None
                return ad_val, dp_val

            t_ad, t_dp = _extract(tumor_idx)
            if t_ad is not None:
                tumor_ad_ok += 1
            if t_dp is not None and t_dp > 0:
                tumor_dp_ok += 1
            if t_ad is None or t_dp is None or t_dp <= 0:
                missing_tumor_depth += 1
            elif sum(t_ad) > t_dp + 2:
                # Allow tiny rounding/overlap slack of <=2 reads, flag gross DP < sum(AD) corruption
                malformed_ad_dp += 1

            if normal_idx is not None:
                n_ad, n_dp = _extract(normal_idx)
                if n_ad is not None:
                    normal_ad_ok += 1
                if n_dp is not None and n_dp > 0:
                    normal_dp_ok += 1
                if n_ad is None or n_dp is None or n_dp <= 0:
                    missing_normal_depth += 1
                elif sum(n_ad) > n_dp + 2:
                    malformed_ad_dp += 1

    detected_caller = _detect_vcf_caller_profile(meta_lines, caller_profile)
    normal_present = normal_idx is not None

    if not sample_columns and not errors:
        errors.append("Somatic VCF is missing a #CHROM header line.")
    if pass_records_inspected == 0 and not errors:
        errors.append("Somatic VCF contains 0 PASS/. variant records to validate depth/AD fields.")
    if missing_tumor_depth > 0:
        errors.append(
            f"Caller {detected_caller!r} VCF is missing valid tumor FORMAT/AD or positive FORMAT/DP on "
            f"{missing_tumor_depth}/{pass_records_inspected} PASS record(s); refusing to invent tumor depths."
        )
    if malformed_ad_dp > 0:
        errors.append(
            f"Caller {detected_caller!r} VCF has {malformed_ad_dp} malformed/inconsistent AD vs DP record(s)."
        )

    normal_depth_missing = False
    if require_normal_depth:
        if not normal_present:
            normal_depth_missing = True
            msg = (
                f"Caller {detected_caller!r} VCF omits a matched normal sample column "
                f"(sample_columns={list(sample_columns)}); normal DP/AD cannot be verified and will never be invented."
            )
            if allow_no_small_variant_mode:
                warnings.append(msg)
            else:
                errors.append(msg)
        elif missing_normal_depth > 0:
            normal_depth_missing = True
            msg = (
                f"Caller {detected_caller!r} VCF is missing valid normal FORMAT/AD or positive FORMAT/DP on "
                f"{missing_normal_depth}/{pass_records_inspected} PASS record(s); refusing to invent normal depths."
            )
            if allow_no_small_variant_mode:
                warnings.append(msg)
            else:
                errors.append(msg)

    if detected_caller == "deepsomatic_parabricks":
        warnings.append(
            "Parabricks DeepSomatic VCF validated separately from Google/PacBio DeepSomatic."
        )
    elif detected_caller == "deepsomatic_pacbio" and normal_depth_missing:
        warnings.append(
            "PacBio HiFi DeepSomatic output omits matched normal depth/AD; supply a validated count source "
            "(e.g. BAM pileup/SAGE) or explicitly run PURPLE in documented no_small_variant mode."
        )

    if not errors and not normal_depth_missing:
        usable = True
        rec_mode = "with_somatic_vcf"
    elif allow_no_small_variant_mode and (not errors):
        usable = False
        rec_mode = "no_small_variant"
        warnings.append(
            "Falling back to explicitly authorized PURPLE no_small_variant mode (-somatic_vcf omitted; "
            "purity/ploidy fitted from AMBER BAF + COBALT depth ratios only)."
        )
    else:
        usable = False
        rec_mode = "no_small_variant" if (allow_no_small_variant_mode and missing_tumor_depth == 0 and malformed_ad_dp == 0) else "reject"

    return SomaticVcfDepthReport(
        vcf_path=str(p),
        caller_profile=detected_caller,
        sample_columns=sample_columns,
        tumor_sample=resolved_tumor,
        normal_sample=resolved_normal,
        records_inspected=records_inspected,
        pass_records_inspected=pass_records_inspected,
        tumor_ad_present_count=tumor_ad_ok,
        tumor_dp_present_count=tumor_dp_ok,
        normal_column_present=normal_present,
        normal_ad_present_count=normal_ad_ok,
        normal_dp_present_count=normal_dp_ok,
        missing_tumor_depth_records=missing_tumor_depth,
        missing_normal_depth_records=missing_normal_depth,
        malformed_ad_dp_records=malformed_ad_dp,
        usable_for_purple_somatic=usable,
        recommended_purple_mode=rec_mode,
        errors=tuple(errors),
        warnings=tuple(warnings),
    )


def resolve_purple_somatic_vcf_input(
    somatic_vcf: str | Path | None,
    *,
    validated_count_source: str | Path | None = None,
    tumor_sample: str | None = None,
    normal_sample: str | None = None,
    caller_profile: str | None = None,
    allow_no_small_variant_mode: bool = False,
) -> tuple[str | None, str, SomaticVcfDepthReport | None]:
    """Select PURPLE's somatic VCF input safely without ever fabricating missing depths.

    Returns ``(selected_vcf_or_none, somatic_mode, depth_report)`` where ``somatic_mode`` is one of
    ``'with_somatic_vcf'``, ``'validated_count_source'``, or ``'no_small_variant'``.
    Raises :class:`ValueError` when depths are missing/invalid and ``allow_no_small_variant_mode`` is False.
    """
    if validated_count_source is not None:
        report = validate_somatic_vcf_depths(
            validated_count_source,
            tumor_sample=tumor_sample,
            normal_sample=normal_sample,
            caller_profile=caller_profile,
            require_normal_depth=True,
            allow_no_small_variant_mode=False,
        )
        if not report.usable_for_purple_somatic:
            raise ValueError(
                f"Validated count source {validated_count_source} failed depth/AD validation: "
                + "; ".join(report.errors)
            )
        return report.vcf_path, "validated_count_source", report

    if somatic_vcf is None:
        if allow_no_small_variant_mode:
            return None, "no_small_variant", None
        raise ValueError(
            "No somatic VCF supplied to PURPLE; pass a depth-validated somatic VCF or set "
            "allow_no_small_variant_mode=True to run PURPLE in documented no_small_variant mode."
        )

    report = validate_somatic_vcf_depths(
        somatic_vcf,
        tumor_sample=tumor_sample,
        normal_sample=normal_sample,
        caller_profile=caller_profile,
        require_normal_depth=True,
        allow_no_small_variant_mode=allow_no_small_variant_mode,
    )
    if report.usable_for_purple_somatic:
        return report.vcf_path, "with_somatic_vcf", report
    if allow_no_small_variant_mode and report.recommended_purple_mode == "no_small_variant":
        return None, "no_small_variant", report
    raise ValueError(
        f"Somatic VCF {somatic_vcf} rejected for PURPLE (never inventing missing depths): "
        + "; ".join(report.errors or ("depth/AD validation failed",))
    )


# ---------------------------------------------------------------------------
# 4. HiFi-Specific Segmentation Configuration & Benchmarking
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class HmfSegmentationConfig:
    """Platform-aware AMBER/COBALT segmentation parameters (separates HiFi from short-read WGS)."""

    profile: str = "illumina_wgs_default"
    cobalt_pcf_gamma: int | None = None
    cobalt_min_mapping_quality: int | None = None
    amber_min_mapping_quality: int | None = None
    amber_min_base_quality: int | None = None
    notes: str = ""

    @classmethod
    def default_for_platform(cls, platform: str) -> HmfSegmentationConfig:
        plat = str(platform or "illumina").strip().lower()
        if plat in ("pacbio_hifi", "pacbio", "hifi"):
            return cls(
                profile="pacbio_hifi_wgs",
                cobalt_pcf_gamma=100,
                amber_min_mapping_quality=1,
                amber_min_base_quality=13,
                notes="PacBio HiFi-specific AMBER/COBALT segmentation profile; benchmark separately from short-read WGS.",
            )
        if plat == "ont":
            return cls(
                profile="ont_wgs",
                cobalt_pcf_gamma=100,
                amber_min_mapping_quality=1,
                amber_min_base_quality=10,
                notes="ONT long-read AMBER/COBALT segmentation profile; benchmark separately from short-read WGS.",
            )
        return cls(
            profile="illumina_wgs_default",
            notes="Standard Hartwig Illumina WGS AMBER/COBALT segmentation defaults.",
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class HmfSegmentationBenchmarkSummary:
    """Comparison of HiFi-specific PURPLE copy-number segmentation against an independent reference."""

    specimen_id: str
    profile: str
    cobalt_pcf_gamma: int | None
    hifi_segment_count: int
    reference_segment_count: int
    fragmentation_ratio: float
    compared_bp: int
    total_cn_mae: float
    minor_cn_mae: float | None
    cn_state_concordance: float
    loh_concordance: float | None
    notes: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _read_purple_cnv_segments(path: Path) -> list[tuple[str, int, int, float, float | None]]:
    segs: list[tuple[str, int, int, float, float | None]] = []
    with open(path, encoding="utf-8") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            chrom = (row.get("chromosome") or "").strip()
            start_s = row.get("start")
            end_s = row.get("end")
            cn = _opt_float(row.get("copyNumber"))
            minor = _opt_float(row.get("minorAlleleCopyNumber"))
            if not chrom or not start_s or not end_s or cn is None:
                continue
            start_i, end_i = int(start_s), int(end_s)
            if end_i > start_i:
                segs.append((chrom, start_i, end_i, cn, minor))
    return segs


def _cn_state(cn: float) -> str:
    if cn < 1.5:
        return "loss"
    if cn > 2.5:
        return "gain"
    return "neutral"


def benchmark_hifi_segmentation(
    hifi_segments_tsv: str | Path,
    reference_segments_tsv: str | Path,
    *,
    specimen_id: str,
    profile: str = "pacbio_hifi_wgs",
    cobalt_pcf_gamma: int | None = None,
) -> HmfSegmentationBenchmarkSummary:
    """Benchmark HiFi-specific PURPLE segmentation (``*.purple.cnv.somatic.tsv``) independently."""
    hifi_segs = _read_purple_cnv_segments(Path(hifi_segments_tsv))
    ref_segs = _read_purple_cnv_segments(Path(reference_segments_tsv))
    if not hifi_segs:
        raise ValueError(f"HiFi segment table is empty: {hifi_segments_tsv}")
    if not ref_segs:
        raise ValueError(f"Reference segment table is empty: {reference_segments_tsv}")

    ref_by_chr: dict[str, list[tuple[int, int, float, float | None]]] = defaultdict(list)
    for chrom, s, e, cn, minor in ref_segs:
        ref_by_chr[chrom].append((s, e, cn, minor))

    compared_bp = 0
    weighted_cn_err = 0.0
    minor_bp = 0
    weighted_minor_err = 0.0
    state_match_bp = 0
    loh_match_bp = 0

    for chrom, hs, he, hcn, hminor in hifi_segs:
        for rs, re_, rcn, rminor in ref_by_chr.get(chrom, ()):
            ov_s = max(hs, rs)
            ov_e = min(he, re_)
            if ov_e <= ov_s:
                continue
            bp = ov_e - ov_s
            compared_bp += bp
            weighted_cn_err += bp * abs(hcn - rcn)
            if _cn_state(hcn) == _cn_state(rcn):
                state_match_bp += bp
            if hminor is not None and rminor is not None:
                minor_bp += bp
                weighted_minor_err += bp * abs(hminor - rminor)
                if (hminor < 0.5) == (rminor < 0.5):
                    loh_match_bp += bp

    if compared_bp == 0:
        raise ValueError("No overlapping genomic intervals found between HiFi and reference segment tables.")

    frag_ratio = round(len(hifi_segs) / max(1, len(ref_segs)), 4)
    notes: list[str] = []
    if frag_ratio > 2.0:
        notes.append(
            f"HiFi segmentation is {frag_ratio:.2f}x more fragmented than reference; consider tuning cobalt_pcf_gamma."
        )
    return HmfSegmentationBenchmarkSummary(
        specimen_id=specimen_id,
        profile=profile,
        cobalt_pcf_gamma=cobalt_pcf_gamma,
        hifi_segment_count=len(hifi_segs),
        reference_segment_count=len(ref_segs),
        fragmentation_ratio=frag_ratio,
        compared_bp=compared_bp,
        total_cn_mae=round(weighted_cn_err / compared_bp, 4),
        minor_cn_mae=round(weighted_minor_err / minor_bp, 4) if minor_bp > 0 else None,
        cn_state_concordance=round(state_match_bp / compared_bp, 4),
        loh_concordance=round(loh_match_bp / minor_bp, 4) if minor_bp > 0 else None,
        notes=tuple(notes),
    )


# ---------------------------------------------------------------------------
# 5. Compute Budget & Shared Versioned Command Builders
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class HmfComputeBudget:
    """Unified CPU/RAM/I/O budget running AMBER + COBALT concurrently, then PURPLE & LILAC."""

    total_cpus: int
    total_memory_gb: int
    amber_cpus: int
    amber_memory_gb: int
    amber_java_xmx_gb: int
    cobalt_cpus: int
    cobalt_memory_gb: int
    cobalt_java_xmx_gb: int
    purple_cpus: int
    purple_memory_gb: int
    purple_java_xmx_gb: int
    lilac_cpus: int
    lilac_memory_gb: int
    lilac_java_xmx_gb: int
    io_threads: int

    def __post_init__(self) -> None:
        if self.amber_cpus + self.cobalt_cpus > self.total_cpus:
            raise ValueError(
                f"Concurrent AMBER ({self.amber_cpus}c) + COBALT ({self.cobalt_cpus}c) exceed total_cpus={self.total_cpus}."
            )
        if self.amber_memory_gb + self.cobalt_memory_gb > self.total_memory_gb:
            raise ValueError(
                f"Concurrent AMBER ({self.amber_memory_gb}G) + COBALT ({self.cobalt_memory_gb}G) "
                f"exceed total_memory_gb={self.total_memory_gb}."
            )
        if self.amber_java_xmx_gb > self.amber_memory_gb or self.cobalt_java_xmx_gb > self.cobalt_memory_gb:
            raise ValueError("JVM -Xmx cannot exceed stage memory limit.")
        if self.purple_java_xmx_gb > self.purple_memory_gb or self.lilac_java_xmx_gb > self.lilac_memory_gb:
            raise ValueError("JVM -Xmx cannot exceed stage memory limit.")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _safe_java_xmx_gb(stage_ram_gb: int) -> int:
    if stage_ram_gb <= 4:
        return max(1, stage_ram_gb - 1)
    return max(2, int(stage_ram_gb * 0.75))


def plan_hmf_compute_budget(*, total_cpus: int = 16, total_memory_gb: int = 32) -> HmfComputeBudget:
    """Partition one CPU/RAM/I/O budget so AMBER and COBALT run concurrently without oversubscription."""
    if total_cpus < 2:
        raise ValueError(f"total_cpus must be >= 2 for concurrent AMBER+COBALT; got {total_cpus}")
    if total_memory_gb < 8:
        raise ValueError(f"total_memory_gb must be >= 8 for concurrent AMBER+COBALT; got {total_memory_gb}")
    half_cpu = max(1, total_cpus // 2)
    half_ram = max(4, total_memory_gb // 2)
    purple_cpus = min(total_cpus, 16)
    purple_ram = total_memory_gb
    lilac_cpus = min(total_cpus, 8)
    lilac_ram = min(total_memory_gb, 12)
    return HmfComputeBudget(
        total_cpus=total_cpus,
        total_memory_gb=total_memory_gb,
        amber_cpus=half_cpu,
        amber_memory_gb=half_ram,
        amber_java_xmx_gb=_safe_java_xmx_gb(half_ram),
        cobalt_cpus=total_cpus - half_cpu,
        cobalt_memory_gb=total_memory_gb - half_ram,
        cobalt_java_xmx_gb=_safe_java_xmx_gb(total_memory_gb - half_ram),
        purple_cpus=purple_cpus,
        purple_memory_gb=purple_ram,
        purple_java_xmx_gb=_safe_java_xmx_gb(purple_ram),
        lilac_cpus=lilac_cpus,
        lilac_memory_gb=lilac_ram,
        lilac_java_xmx_gb=_safe_java_xmx_gb(lilac_ram),
        io_threads=max(1, min(4, half_cpu // 2)),
    )


def _require_nonempty(name: str, value: str | None) -> str:
    text = str(value or "").strip()
    if not text:
        raise ValueError(f"HMF command parameter {name!r} must be non-empty.")
    return text


def _normalize_hmf_ref_version(version: str) -> str:
    v = str(version or "").strip()
    if v in ("37", "GRCh37", "V37"):
        return "37"
    if v in ("38", "GRCh38", "V38"):
        return "38"
    raise ValueError(f"Invalid HMF ref_genome_version {version!r}; expected '37' or '38'.")


def _normalize_lilac_ref_version(version: str) -> str:
    v = str(version or "").strip()
    if v in ("37", "GRCh37", "V37"):
        return "V37"
    if v in ("38", "GRCh38", "V38"):
        return "V38"
    raise ValueError(f"Invalid LILAC ref_genome_version {version!r}; expected 'V37' or 'V38'.")


def build_amber_command(
    *,
    tumor_name: str,
    normal_name: str,
    tumor_bam: str,
    normal_bam: str,
    ref_genome: str,
    ref_genome_version: str,
    loci: str,
    output_dir: str,
    threads: int | str,
    java_xmx_gb: int = 12,
    jar_path: str | None = None,
    min_mapping_quality: int | None = None,
    min_base_quality: int | None = None,
    target_regions_bed: str | None = None,
) -> tuple[str, ...]:
    """Build the versioned Hartwig AMBER 4.0.1 command argv (container wrapper or JAR mode)."""
    if java_xmx_gb < 1:
        raise ValueError(f"java_xmx_gb must be >= 1; got {java_xmx_gb}")
    ref_ver = _normalize_hmf_ref_version(ref_genome_version)
    prefix: list[str] = (
        ["java", f"-Xmx{java_xmx_gb}G", "-jar", _require_nonempty("jar_path", jar_path)]
        if jar_path is not None
        else ["AMBER", f"-Xmx{java_xmx_gb}G"]
    )
    cmd = [
        *prefix,
        "-reference", _require_nonempty("normal_name", normal_name),
        "-reference_bam", _require_nonempty("normal_bam", normal_bam),
        "-tumor", _require_nonempty("tumor_name", tumor_name),
        "-tumor_bam", _require_nonempty("tumor_bam", tumor_bam),
        "-ref_genome", _require_nonempty("ref_genome", ref_genome),
        "-ref_genome_version", ref_ver,
        "-loci", _require_nonempty("loci", loci),
        "-output_dir", _require_nonempty("output_dir", output_dir),
        "-threads", _require_nonempty("threads", str(threads)),
    ]
    if min_mapping_quality is not None:
        cmd.extend(["-min_mapping_quality", str(int(min_mapping_quality))])
    if min_base_quality is not None:
        cmd.extend(["-min_base_quality", str(int(min_base_quality))])
    if target_regions_bed:
        cmd.extend(["-target_regions_bed", str(target_regions_bed)])
    return tuple(cmd)


def build_cobalt_command(
    *,
    tumor_name: str,
    normal_name: str,
    tumor_bam: str,
    normal_bam: str,
    ref_genome: str,
    ref_genome_version: str,
    gc_profile: str,
    output_dir: str,
    threads: int | str,
    java_xmx_gb: int = 12,
    jar_path: str | None = None,
    pcf_gamma: int | None = None,
    min_mapping_quality: int | None = None,
    target_regions_normalisation: str | None = None,
) -> tuple[str, ...]:
    """Build the versioned Hartwig COBALT 1.16 command argv (container wrapper or JAR mode)."""
    if java_xmx_gb < 1:
        raise ValueError(f"java_xmx_gb must be >= 1; got {java_xmx_gb}")
    ref_ver = _normalize_hmf_ref_version(ref_genome_version)
    prefix: list[str] = (
        ["java", f"-Xmx{java_xmx_gb}G", "-jar", _require_nonempty("jar_path", jar_path)]
        if jar_path is not None
        else ["COBALT", f"-Xmx{java_xmx_gb}G"]
    )
    cmd = [
        *prefix,
        "-reference", _require_nonempty("normal_name", normal_name),
        "-reference_bam", _require_nonempty("normal_bam", normal_bam),
        "-tumor", _require_nonempty("tumor_name", tumor_name),
        "-tumor_bam", _require_nonempty("tumor_bam", tumor_bam),
        "-ref_genome", _require_nonempty("ref_genome", ref_genome),
        "-ref_genome_version", ref_ver,
        "-gc_profile", _require_nonempty("gc_profile", gc_profile),
        "-output_dir", _require_nonempty("output_dir", output_dir),
        "-threads", _require_nonempty("threads", str(threads)),
    ]
    if pcf_gamma is not None:
        if pcf_gamma <= 0:
            raise ValueError(f"pcf_gamma must be > 0; got {pcf_gamma}")
        cmd.extend(["-pcf_gamma", str(int(pcf_gamma))])
    if min_mapping_quality is not None:
        cmd.extend(["-min_mapping_quality", str(int(min_mapping_quality))])
    if target_regions_normalisation:
        cmd.extend(["-target_regions_normalisation", str(target_regions_normalisation)])
    return tuple(cmd)


def build_purple_command(
    *,
    tumor_name: str,
    normal_name: str,
    amber_dir: str,
    cobalt_dir: str,
    gc_profile: str,
    ref_genome: str,
    ref_genome_version: str,
    ensembl_data_dir: str,
    output_dir: str,
    threads: int | str,
    java_xmx_gb: int = 24,
    jar_path: str | None = None,
    driver_gene_panel: str | None = None,
    somatic_hotspots: str | None = None,
    somatic_vcf: str | None = None,
    somatic_sv_vcf: str | None = None,
    germline_vcf: str | None = None,
    no_charts: bool = True,
    somatic_mode: str = "with_somatic_vcf",
) -> tuple[str, ...]:
    """Build the versioned Hartwig PURPLE 4.0.2 command argv (container wrapper or JAR mode)."""
    if java_xmx_gb < 1:
        raise ValueError(f"java_xmx_gb must be >= 1; got {java_xmx_gb}")
    mode_norm = str(somatic_mode or "with_somatic_vcf").strip().lower()
    if mode_norm not in VALID_HMF_SOMATIC_MODES:
        raise ValueError(f"Invalid somatic_mode {somatic_mode!r}; expected one of {VALID_HMF_SOMATIC_MODES}.")
    if mode_norm == "no_small_variant" and somatic_vcf is not None:
        raise ValueError("Cannot bind somatic_vcf when somatic_mode='no_small_variant'.")
    ref_ver = _normalize_hmf_ref_version(ref_genome_version)
    prefix: list[str] = (
        ["java", f"-Xmx{java_xmx_gb}G", "-jar", _require_nonempty("jar_path", jar_path)]
        if jar_path is not None
        else ["PURPLE", f"-Xmx{java_xmx_gb}G"]
    )
    cmd = [
        *prefix,
        "-reference", _require_nonempty("normal_name", normal_name),
        "-tumor", _require_nonempty("tumor_name", tumor_name),
        "-amber", _require_nonempty("amber_dir", amber_dir),
        "-cobalt", _require_nonempty("cobalt_dir", cobalt_dir),
        "-gc_profile", _require_nonempty("gc_profile", gc_profile),
        "-ref_genome", _require_nonempty("ref_genome", ref_genome),
        "-ref_genome_version", ref_ver,
        "-ensembl_data_dir", _require_nonempty("ensembl_data_dir", ensembl_data_dir),
    ]
    if driver_gene_panel:
        cmd.extend(["-driver_gene_panel", str(driver_gene_panel)])
    if somatic_hotspots:
        cmd.extend(["-somatic_hotspots", str(somatic_hotspots)])
    if somatic_vcf and mode_norm != "no_small_variant":
        cmd.extend(["-somatic_vcf", str(somatic_vcf)])
    if somatic_sv_vcf:
        cmd.extend(["-somatic_sv_vcf", str(somatic_sv_vcf)])
    if germline_vcf:
        cmd.extend(["-germline_vcf", str(germline_vcf)])
    if no_charts:
        cmd.append("-no_charts")
    cmd.extend([
        "-output_dir", _require_nonempty("output_dir", output_dir),
        "-threads", _require_nonempty("threads", str(threads)),
    ])
    return tuple(cmd)


def build_lilac_command(
    *,
    sample_name: str,
    ref_genome: str,
    ref_genome_version: str,
    resource_dir: str,
    output_dir: str,
    threads: int | str,
    reference_bam: str | None = None,
    tumor_bam: str | None = None,
    gene_copy_number: str | None = None,
    somatic_vcf: str | None = None,
    write_types: str = "SUMMARY",
    java_xmx_gb: int = 8,
    jar_path: str | None = None,
) -> tuple[str, ...]:
    """Build the versioned Hartwig LILAC 2.0.1 command argv (container wrapper or JAR mode)."""
    if java_xmx_gb < 1:
        raise ValueError(f"java_xmx_gb must be >= 1; got {java_xmx_gb}")
    if not reference_bam and not tumor_bam:
        raise ValueError("LILAC requires at least one of reference_bam or tumor_bam.")
    ref_ver = _normalize_lilac_ref_version(ref_genome_version)
    prefix: list[str] = (
        ["java", f"-Xmx{java_xmx_gb}G", "-jar", _require_nonempty("jar_path", jar_path)]
        if jar_path is not None
        else ["LILAC", f"-Xmx{java_xmx_gb}G"]
    )
    cmd = [
        *prefix,
        "-sample", _require_nonempty("sample_name", sample_name),
        "-ref_genome", _require_nonempty("ref_genome", ref_genome),
        "-ref_genome_version", ref_ver,
        "-resource_dir", _require_nonempty("resource_dir", resource_dir),
    ]
    if reference_bam:
        cmd.extend(["-reference_bam", str(reference_bam)])
    if tumor_bam:
        cmd.extend(["-tumor_bam", str(tumor_bam)])
    if not reference_bam and tumor_bam:
        cmd.extend(["-reference_bam", str(tumor_bam)])
    if gene_copy_number:
        cmd.extend(["-gene_copy_number", str(gene_copy_number)])
    if somatic_vcf:
        cmd.extend(["-somatic_vcf", str(somatic_vcf)])
    if write_types:
        cmd.extend(["-write_types", str(write_types)])
    cmd.extend([
        "-output_dir", _require_nonempty("output_dir", output_dir),
        "-threads", _require_nonempty("threads", str(threads)),
    ])
    return tuple(cmd)


# ---------------------------------------------------------------------------
# 6. Distinct Output Schema, Parser, LILAC Copy-Number Handoff & Purity Bridge
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class HmfLilacHandoff:
    """Verified specimen-scoped copy-number handoff from PURPLE into LILAC."""

    pair_id: str
    specimen_id: str
    aliquot_id: str | None
    tumor_sample: str
    normal_sample: str
    gene_copy_number_tsv: str
    purity_tsv: str
    qc_file: str

    def verify_matches_pair(self, pair: HmfSpecimenPair) -> None:
        if self.pair_id != pair.pair_id or self.specimen_id != pair.specimen_id:
            raise ValueError(
                f"LILAC copy-number handoff pair_id={self.pair_id!r}/specimen={self.specimen_id!r} "
                f"does not match target specimen pair_id={pair.pair_id!r}/specimen={pair.specimen_id!r}."
            )
        if self.tumor_sample != pair.tumor_sample_name or self.normal_sample != pair.normal_sample_name:
            raise ValueError(
                f"LILAC copy-number handoff sample ({self.tumor_sample}/{self.normal_sample}) "
                f"does not match target pair ({pair.tumor_sample_name}/{pair.normal_sample_name})."
            )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class HmfOutputManifest:
    """Distinct file-level schema for one specimen's AMBER + COBALT + PURPLE outputs.

    Keeps purity/ploidy summary, purity/ploidy alternatives (range), QC, segment-level CN,
    gene-level CN, and variant-level files strictly distinct and non-overlapping.
    """

    pair_id: str
    specimen: SpecimenIdentity
    tumor_sample: str
    normal_sample: str
    output_dir: str
    somatic_mode: str
    purity_tsv: str
    purity_range_tsv: str
    qc_file: str
    cnv_somatic_tsv: str
    cnv_gene_tsv: str
    somatic_vcf_gz: str | None = None
    sv_vcf_gz: str | None = None
    driver_catalog_tsv: str | None = None
    amber_baf_tsv: str | None = None
    cobalt_ratio_tsv: str | None = None
    assay: str = "dna_wgs"
    platform: str = "illumina"
    collection_order: int | None = None
    library_id: str | None = None
    source_run_id: str | None = None
    genome_build: str = "GRCh38"
    tool_versions: HmfToolVersions = field(default_factory=HmfToolVersions)
    schema: str = HMF_OUTPUT_MANIFEST_SCHEMA

    def __post_init__(self) -> None:
        if self.somatic_mode not in VALID_HMF_SOMATIC_MODES:
            raise ValueError(f"Invalid somatic_mode {self.somatic_mode!r}; expected one of {VALID_HMF_SOMATIC_MODES}.")
        if self.somatic_mode == "no_small_variant" and self.somatic_vcf_gz is not None:
            raise ValueError("somatic_vcf_gz must be None when somatic_mode='no_small_variant'.")
        distinct_files = [
            self.purity_tsv,
            self.purity_range_tsv,
            self.qc_file,
            self.cnv_somatic_tsv,
            self.cnv_gene_tsv,
            *(x for x in (self.somatic_vcf_gz, self.sv_vcf_gz, self.driver_catalog_tsv) if x),
        ]
        if len(set(distinct_files)) != len(distinct_files):
            raise ValueError(f"PURPLE output files must be distinct; got collision in {distinct_files}")

    @classmethod
    def for_pair(
        cls,
        pair: HmfSpecimenPair,
        *,
        purple_dir: str | Path,
        amber_dir: str | Path | None = None,
        cobalt_dir: str | Path | None = None,
        somatic_mode: str = "with_somatic_vcf",
        has_sv_vcf: bool = True,
        tool_versions: HmfToolVersions | None = None,
    ) -> HmfOutputManifest:
        pdir = str(purple_dir).rstrip("/")
        t = pair.tumor_sample_name
        adir = str(amber_dir).rstrip("/") if amber_dir else None
        cdir = str(cobalt_dir).rstrip("/") if cobalt_dir else None
        return cls(
            pair_id=pair.pair_id,
            specimen=pair.to_specimen_identity(),
            tumor_sample=t,
            normal_sample=pair.normal_sample_name,
            output_dir=pdir,
            somatic_mode=somatic_mode,
            purity_tsv=f"{pdir}/{t}.purple.purity.tsv",
            purity_range_tsv=f"{pdir}/{t}.purple.purity.range.tsv",
            qc_file=f"{pdir}/{t}.purple.qc",
            cnv_somatic_tsv=f"{pdir}/{t}.purple.cnv.somatic.tsv",
            cnv_gene_tsv=f"{pdir}/{t}.purple.cnv.gene.tsv",
            somatic_vcf_gz=f"{pdir}/{t}.purple.somatic.vcf.gz" if somatic_mode != "no_small_variant" else None,
            sv_vcf_gz=f"{pdir}/{t}.purple.sv.vcf.gz" if has_sv_vcf else None,
            driver_catalog_tsv=f"{pdir}/{t}.driver.catalog.somatic.tsv",
            amber_baf_tsv=f"{adir}/{t}.amber.baf.tsv.gz" if adir else None,
            cobalt_ratio_tsv=f"{cdir}/{t}.cobalt.ratio.tsv.gz" if cdir else None,
            assay=pair.purity_assay_label(),
            platform=pair.platform,
            collection_order=pair.collection_order,
            library_id=pair.library_id,
            source_run_id=pair.source_run_id,
            genome_build=pair.genome_build,
            tool_versions=tool_versions or HmfToolVersions(),
        )

    def expected_required_files(self) -> dict[str, str]:
        req: dict[str, str] = {
            "purity_tsv": self.purity_tsv,
            "purity_range_tsv": self.purity_range_tsv,
            "qc": self.qc_file,
            "cnv_somatic": self.cnv_somatic_tsv,
            "gene_cn": self.cnv_gene_tsv,
        }
        if self.somatic_vcf_gz:
            req["somatic_vcf"] = self.somatic_vcf_gz
        if self.sv_vcf_gz:
            req["sv_vcf"] = self.sv_vcf_gz
        return req

    def verify_outputs_exist(self, *, base_dir: str | Path | None = None) -> tuple[str, ...]:
        """Return names of any missing or zero-byte expected output files."""
        missing: list[str] = []
        root = Path(base_dir) if base_dir is not None else None
        for key, rel_or_abs in self.expected_required_files().items():
            p = Path(rel_or_abs)
            if not p.is_absolute() and root is not None:
                p = root / p
            if not p.is_file() or p.stat().st_size == 0:
                missing.append(f"{key}:{p}")
        return tuple(missing)

    def lilac_handoff(self) -> HmfLilacHandoff:
        return HmfLilacHandoff(
            pair_id=self.pair_id,
            specimen_id=self.specimen.specimen_id,
            aliquot_id=self.specimen.aliquot_id,
            tumor_sample=self.tumor_sample,
            normal_sample=self.normal_sample,
            gene_copy_number_tsv=self.cnv_gene_tsv,
            purity_tsv=self.purity_tsv,
            qc_file=self.qc_file,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "pair_id": self.pair_id,
            "specimen": self.specimen.to_dict(),
            "tumor_sample": self.tumor_sample,
            "normal_sample": self.normal_sample,
            "output_dir": self.output_dir,
            "somatic_mode": self.somatic_mode,
            "files": {
                "purity_tsv": self.purity_tsv,
                "purity_range_tsv": self.purity_range_tsv,
                "qc_file": self.qc_file,
                "cnv_somatic_tsv": self.cnv_somatic_tsv,
                "cnv_gene_tsv": self.cnv_gene_tsv,
                "somatic_vcf_gz": self.somatic_vcf_gz,
                "sv_vcf_gz": self.sv_vcf_gz,
                "driver_catalog_tsv": self.driver_catalog_tsv,
                "amber_baf_tsv": self.amber_baf_tsv,
                "cobalt_ratio_tsv": self.cobalt_ratio_tsv,
            },
            "assay": self.assay,
            "platform": self.platform,
            "collection_order": self.collection_order,
            "library_id": self.library_id,
            "source_run_id": self.source_run_id,
            "genome_build": self.genome_build,
            "tool_versions": self.tool_versions.to_dict(),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> HmfOutputManifest:
        files = payload.get("files") or {}
        if not isinstance(files, Mapping):
            raise TypeError("HmfOutputManifest 'files' must be a mapping")
        return cls(
            schema=str(payload.get("schema") or HMF_OUTPUT_MANIFEST_SCHEMA),
            pair_id=str(payload["pair_id"]),
            specimen=SpecimenIdentity.from_dict(payload["specimen"]),
            tumor_sample=str(payload["tumor_sample"]),
            normal_sample=str(payload["normal_sample"]),
            output_dir=str(payload["output_dir"]),
            somatic_mode=str(payload["somatic_mode"]),
            purity_tsv=str(files["purity_tsv"]),
            purity_range_tsv=str(files["purity_range_tsv"]),
            qc_file=str(files["qc_file"]),
            cnv_somatic_tsv=str(files["cnv_somatic_tsv"]),
            cnv_gene_tsv=str(files["cnv_gene_tsv"]),
            somatic_vcf_gz=files.get("somatic_vcf_gz"),
            sv_vcf_gz=files.get("sv_vcf_gz"),
            driver_catalog_tsv=files.get("driver_catalog_tsv"),
            amber_baf_tsv=files.get("amber_baf_tsv"),
            cobalt_ratio_tsv=files.get("cobalt_ratio_tsv"),
            assay=str(payload.get("assay") or "dna_wgs"),
            platform=str(payload.get("platform") or "illumina"),
            collection_order=payload.get("collection_order"),
            library_id=payload.get("library_id"),
            source_run_id=payload.get("source_run_id"),
            genome_build=str(payload.get("genome_build") or "GRCh38"),
            tool_versions=HmfToolVersions.from_dict(payload.get("tool_versions") or {}),
        )


@dataclass(frozen=True)
class HmfPurpleAlternative:
    """One candidate purity/ploidy solution from ``*.purple.purity.range.tsv``."""

    purity: float
    ploidy: float
    score: float | None = None
    event_penalty: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class HmfPurpleParsedSummary:
    """Structured summary parsed cleanly across all distinct PURPLE output files."""

    pair_id: str
    specimen_id: str
    purity: float | None
    min_purity: float | None
    max_purity: float | None
    ploidy: float | None
    min_ploidy: float | None
    max_ploidy: float | None
    whole_genome_duplication: bool | None
    fit_method: str | None
    qc_status_raw: str
    qc_flags: tuple[str, ...]
    qc_metrics: dict[str, str]
    purity_alternatives: tuple[HmfPurpleAlternative, ...]
    segment_count: int
    gene_count: int
    hla_gene_copy_numbers: dict[str, float]
    somatic_variant_count: int | None
    somatic_mode: str

    def to_dict(self) -> dict[str, Any]:
        return {
            **asdict(self),
            "purity_alternatives": [a.to_dict() for a in self.purity_alternatives],
        }


def _resolve_manifest_path(raw: str, base_dir: Path | None) -> Path:
    p = Path(raw)
    if not p.is_absolute() and base_dir is not None:
        return base_dir / p
    return p


def parse_purple_outputs(
    manifest: HmfOutputManifest,
    *,
    base_dir: str | Path | None = None,
) -> HmfPurpleParsedSummary:
    """Parse PURPLE purity, purity-range alternatives, QC, segment CN, gene CN, and somatic VCF."""
    root = Path(base_dir) if base_dir is not None else None

    # 1. *.purple.purity.tsv
    purity_p = _resolve_manifest_path(manifest.purity_tsv, root)
    with open(purity_p, encoding="utf-8") as fh:
        row = next(csv.DictReader(fh, delimiter="\t"), None)
    if not row:
        raise ValueError(f"Empty PURPLE purity table: {purity_p}")

    purity = _opt_float(row.get("purity"))
    min_purity = _opt_float(row.get("minPurity"))
    max_purity = _opt_float(row.get("maxPurity"))
    ploidy = _opt_float(row.get("ploidy"))
    min_ploidy = _opt_float(row.get("minPloidy"))
    max_ploidy = _opt_float(row.get("maxPloidy"))
    wgd_raw = str(row.get("wholeGenomeDuplication") or "").strip().lower()
    wgd = True if wgd_raw == "true" else (False if wgd_raw == "false" else None)
    fit_method = str(row.get("fitMethod") or row.get("status") or "").strip() or None
    tsv_qc = str(row.get("qcStatus") or "").strip()

    # 2. *.purple.purity.range.tsv (purity/ploidy alternatives kept distinct!)
    alternatives: list[HmfPurpleAlternative] = []
    range_p = _resolve_manifest_path(manifest.purity_range_tsv, root)
    if range_p.is_file():
        with open(range_p, encoding="utf-8") as fh:
            for r in csv.DictReader(fh, delimiter="\t"):
                ap = _opt_float(r.get("purity"))
                apl = _opt_float(r.get("ploidy"))
                if ap is not None and apl is not None:
                    alternatives.append(
                        HmfPurpleAlternative(
                            purity=ap,
                            ploidy=apl,
                            score=_opt_float(r.get("score")),
                            event_penalty=_opt_float(r.get("eventPenalty")),
                        )
                    )

    # 3. *.purple.qc (key\tvalue pairs)
    qc_metrics: dict[str, str] = {}
    qc_p = _resolve_manifest_path(manifest.qc_file, root)
    if qc_p.is_file():
        with open(qc_p, encoding="utf-8") as fh:
            for line in fh:
                parts = line.rstrip("\r\n").split("\t", 1)
                if len(parts) == 2 and parts[0].strip():
                    qc_metrics[parts[0].strip()] = parts[1].strip()
    qc_raw = qc_metrics.get("QCStatus") or tsv_qc or "UNKNOWN"
    qc_flags = tuple(
        tok.strip().lower()
        for tok in qc_raw.split(",")
        if tok.strip() and tok.strip().upper() != "PASS"
    )

    # 4. *.purple.cnv.somatic.tsv (segment-level)
    seg_p = _resolve_manifest_path(manifest.cnv_somatic_tsv, root)
    seg_count = 0
    if seg_p.is_file():
        with open(seg_p, encoding="utf-8") as fh:
            for _ in csv.DictReader(fh, delimiter="\t"):
                seg_count += 1

    # 5. *.purple.cnv.gene.tsv (gene-level, capturing HLA/B2M for LILAC audit)
    gene_p = _resolve_manifest_path(manifest.cnv_gene_tsv, root)
    gene_count = 0
    hla_cn: dict[str, float] = {}
    if gene_p.is_file():
        with open(gene_p, encoding="utf-8") as fh:
            for r in csv.DictReader(fh, delimiter="\t"):
                gene_count += 1
                gname = (r.get("gene") or "").strip().upper()
                if gname in ("HLA-A", "HLA-B", "HLA-C", "B2M"):
                    min_cn = _opt_float(r.get("minCopyNumber"))
                    max_cn = _opt_float(r.get("maxCopyNumber"))
                    val = min_cn if min_cn is not None else max_cn
                    if val is not None:
                        hla_cn[gname] = val

    # 6. *.purple.somatic.vcf.gz (variant-level, absent in no_small_variant mode)
    somatic_count: int | None = None
    if manifest.somatic_vcf_gz is not None:
        svcf_p = _resolve_manifest_path(manifest.somatic_vcf_gz, root)
        if svcf_p.is_file():
            opener = gzip.open if svcf_p.name.lower().endswith(".gz") else open
            cnt = 0
            with opener(svcf_p, "rt", encoding="utf-8") as fh:
                for line in fh:
                    if line and not line.startswith("#"):
                        cnt += 1
            somatic_count = cnt

    return HmfPurpleParsedSummary(
        pair_id=manifest.pair_id,
        specimen_id=manifest.specimen.specimen_id,
        purity=purity,
        min_purity=min_purity,
        max_purity=max_purity,
        ploidy=ploidy,
        min_ploidy=min_ploidy,
        max_ploidy=max_ploidy,
        whole_genome_duplication=wgd,
        fit_method=fit_method,
        qc_status_raw=qc_raw,
        qc_flags=qc_flags,
        qc_metrics=qc_metrics,
        purity_alternatives=tuple(alternatives),
        segment_count=seg_count,
        gene_count=gene_count,
        hla_gene_copy_numbers=hla_cn,
        somatic_variant_count=somatic_count,
        somatic_mode=manifest.somatic_mode,
    )


def purple_outputs_to_purity_estimate(
    manifest: HmfOutputManifest,
    *,
    base_dir: str | Path | None = None,
    estimate_id: str | None = None,
) -> PurityEstimate:
    """Convert one specimen's PURPLE output manifest into a scoped ``PurityEstimate``."""
    summary = parse_purple_outputs(manifest, base_dir=base_dir)
    pt = summary.purity
    if pt is None:
        qc_status = "unavailable"
        uncertainty = PurityUncertainty(status="unavailable", notes="PURPLE purity value missing.")
    else:
        if any("fail" in f for f in summary.qc_flags):
            qc_status = "fail"
        elif summary.qc_flags:
            qc_status = "warn"
        elif summary.qc_status_raw.upper() == "PASS":
            qc_status = "pass"
        else:
            qc_status = "unknown"

        if (
            summary.min_purity is not None
            and summary.max_purity is not None
            and summary.min_purity <= pt <= summary.max_purity
        ):
            uncertainty = PurityUncertainty(
                status="interval",
                lower=summary.min_purity,
                upper=summary.max_purity,
                interval_type="model_range",
                is_calibrated_ci=False,
                notes="PURPLE minPurity-maxPurity model fit range (not a calibrated confidence interval).",
            )
        else:
            uncertainty = PurityUncertainty(status="point_only_unquantified")

    components: dict[str, Any] = {
        "somatic_mode": manifest.somatic_mode,
        "platform": manifest.platform,
        "segment_count": summary.segment_count,
        "gene_count": summary.gene_count,
        "n_purity_alternatives": len(summary.purity_alternatives),
    }
    if summary.ploidy is not None:
        components["ploidy"] = summary.ploidy
    if summary.min_ploidy is not None and summary.max_ploidy is not None:
        components["ploidy_range"] = [summary.min_ploidy, summary.max_ploidy]
    if summary.whole_genome_duplication is not None:
        components["whole_genome_duplication"] = summary.whole_genome_duplication
    if summary.fit_method:
        components["fit_method"] = summary.fit_method
    if manifest.collection_order is not None:
        components["collection_order"] = manifest.collection_order
    if manifest.library_id:
        components["library_id"] = manifest.library_id
    if manifest.source_run_id:
        components["source_run_id"] = manifest.source_run_id
    if summary.somatic_variant_count is not None:
        components["somatic_variant_count"] = summary.somatic_variant_count

    caveats: list[str] = []
    if manifest.somatic_mode == "no_small_variant":
        caveats.append("PURPLE fitted in no_small_variant mode (AMBER BAF + COBALT depth ratios only).")

    eid = estimate_id or f"purple_{manifest.pair_id}"
    return PurityEstimate(
        estimate_id=eid,
        specimen=manifest.specimen,
        assay=manifest.assay,
        modality="dna",
        quantity="dna_tumor_cell_fraction",
        units="fraction_of_cells",
        point_estimate=pt,
        uncertainty=uncertainty,
        method=PurityMethod(
            name="purple",
            version=manifest.tool_versions.purple,
            calibration_reference=f"{manifest.genome_build}:hmftools-{manifest.tool_versions.resource_bundle_version}",
            fallback_path="no_small_variant" if manifest.somatic_mode == "no_small_variant" else None,
            components=components,
        ),
        qc=PurityQC(status=qc_status, flags=summary.qc_flags, caveats=tuple(caveats)),
        source=SourceReceipt(
            uri=str(_resolve_manifest_path(manifest.purity_tsv, Path(base_dir) if base_dir else None)),
            format="purple.purity.tsv",
            producer=f"purple@{manifest.tool_versions.purple}",
        ),
    )


def build_scoped_purity_evidence_records(
    manifests: Sequence[HmfOutputManifest],
    *,
    base_dir: str | Path | None = None,
) -> dict[str, PurityEvidenceRecord]:
    """Build one ``openvax2.purity_evidence.v1`` record per distinct ``specimen_id``.

    Keeps separate tumors/specimens in distinct records and keeps technical replicates /
    enriched aliquots / platforms distinct within a specimen without ever silently pooling.
    """
    grouped: dict[str, list[PurityEstimate]] = defaultdict(list)
    for m in manifests:
        est = purple_outputs_to_purity_estimate(m, base_dir=base_dir)
        grouped[m.specimen.specimen_id].append(est)

    records: dict[str, PurityEvidenceRecord] = {}
    for spec_id, ests in grouped.items():
        est_tuple = tuple(ests)
        conflicts = detect_purity_conflicts(est_tuple)
        records[spec_id] = PurityEvidenceRecord(
            specimen_id=spec_id,
            estimates=est_tuple,
            conflicts=conflicts,
        )
    return records


# ---------------------------------------------------------------------------
# 7. Concurrent AMBER+COBALT -> Verified Barrier PURPLE -> LILAC Stage Wiring
# ---------------------------------------------------------------------------
def build_hmf_workflow_stages(
    pair: HmfSpecimenPair,
    *,
    bundle: HmfBundleManifest,
    aln_deps: tuple[str, ...] = (),
    snv_stage_id: str | None = None,
    sv_stage_id: str | None = None,
    somatic_vcf_path: str | None = None,
    sv_vcf_path: str | None = None,
    include_lilac: bool = True,
    somatic_mode: str = "with_somatic_vcf",
    compute_budget: HmfComputeBudget | None = None,
    segmentation: HmfSegmentationConfig | None = None,
) -> tuple[list[StageSpec], HmfOutputManifest]:
    """Emit concurrent AMBER + COBALT, barrier-gated PURPLE, and optional LILAC stages for one pair.

    DAG guarantees:
    - ``amber_{slug}`` and ``cobalt_{slug}`` depend ONLY on ``aln_deps`` so they execute
      concurrently under one combined CPU/RAM/I/O budget while SNV/SV callers & RNA run in parallel.
    - ``purple_{slug}`` starts only after AMBER, COBALT, and its selected somatic/SV inputs finish.
    - ``lilac_{slug}`` depends on ``(*aln_deps, purple_{slug})`` and binds ``-gene_copy_number``
      directly to this specimen's ``*.purple.cnv.gene.tsv``.
    """
    from .workflow import ResourceProfile, StageSpec

    if somatic_mode not in VALID_HMF_SOMATIC_MODES:
        raise ValueError(f"Invalid somatic_mode {somatic_mode!r}; expected one of {VALID_HMF_SOMATIC_MODES}.")

    budget = compute_budget or plan_hmf_compute_budget()
    seg = segmentation or HmfSegmentationConfig.default_for_platform(pair.platform)
    slug = pair.stage_slug
    res = bundle.resources
    tv = bundle.tools
    t_name = pair.tumor_sample_name

    amber_dir = f"{slug}/amber"
    cobalt_dir = f"{slug}/cobalt"
    purple_dir = f"{slug}/purple"
    lilac_dir = f"{slug}/lilac"

    out_manifest = HmfOutputManifest.for_pair(
        pair,
        purple_dir=purple_dir,
        amber_dir=amber_dir,
        cobalt_dir=cobalt_dir,
        somatic_mode=somatic_mode,
        has_sv_vcf=bool(sv_vcf_path),
        tool_versions=tv,
    )

    base_meta = {
        **pair.metadata_params(),
        "hmf_bundle_version": tv.resource_bundle_version,
        "segmentation_profile": seg.profile,
    }

    # 1. AMBER stage (concurrent with COBALT on completed indexed alignments)
    amber_id = f"amber_{slug}"
    amber_cmd = build_amber_command(
        tumor_name="{tumor_sample}",
        normal_name="{normal_sample}",
        tumor_bam="{tumor_bam}",
        normal_bam="{normal_bam}",
        ref_genome="{ref}",
        ref_genome_version=res.ref_genome_version,
        loci="{amber_loci}",
        output_dir="{amber_output_dir}",
        threads="{cpus}",
        java_xmx_gb=budget.amber_java_xmx_gb,
        min_mapping_quality=seg.amber_min_mapping_quality,
        min_base_quality=seg.amber_min_base_quality,
        target_regions_bed="{target_regions_bed}" if res.target_regions_bed else None,
    )
    amber_inputs: dict[str, str] = {
        "tumor_bam": pair.tumor_alignment,
        "normal_bam": pair.normal_alignment,
        "ref": res.reference_fasta,
        "amber_loci": res.amber_loci,
    }
    if res.target_regions_bed:
        amber_inputs["target_regions_bed"] = res.target_regions_bed

    amber_shell_cmd = " ".join(
        '"$(dirname {amber_baf})"' if tok == "{amber_output_dir}" else tok for tok in amber_cmd
    )
    amber_shell = (
        'mkdir -p "$(dirname {amber_baf})"\n'
        + amber_shell_cmd
        + "\ntest -s {amber_baf} && test -s {amber_qc}"
    )
    amber_stage = StageSpec(
        stage_id=amber_id,
        tool="amber",
        modality=pair.modality_key,
        container_image=tv.amber_image,
        resources=ResourceProfile(
            min_cpu=budget.amber_cpus,
            min_memory_gb=budget.amber_memory_gb,
            timeout_seconds=7200,
        ),
        depends_on=aln_deps,
        inputs=amber_inputs,
        outputs={
            "amber_baf": f"{amber_dir}/{t_name}.amber.baf.tsv.gz",
            "amber_qc": f"{amber_dir}/{t_name}.amber.qc",
        },
        params={**base_meta, "amber_output_dir": amber_dir},
        command_template=amber_cmd,
        shell=amber_shell,
        notes=(
            f"Hartwig AMBER {tv.amber} BAF profiling for specimen {pair.specimen_id} "
            f"(concurrent with COBALT under {budget.total_cpus}c/{budget.total_memory_gb}G budget)."
        ),
    )

    # 2. COBALT stage (concurrent with AMBER on completed indexed alignments)
    cobalt_id = f"cobalt_{slug}"
    cobalt_cmd = build_cobalt_command(
        tumor_name="{tumor_sample}",
        normal_name="{normal_sample}",
        tumor_bam="{tumor_bam}",
        normal_bam="{normal_bam}",
        ref_genome="{ref}",
        ref_genome_version=res.ref_genome_version,
        gc_profile="{gc_profile}",
        output_dir="{cobalt_output_dir}",
        threads="{cpus}",
        java_xmx_gb=budget.cobalt_java_xmx_gb,
        pcf_gamma=seg.cobalt_pcf_gamma,
        min_mapping_quality=seg.cobalt_min_mapping_quality,
        target_regions_normalisation="{target_regions_ratios}" if res.target_regions_ratios else None,
    )
    cobalt_inputs: dict[str, str] = {
        "tumor_bam": pair.tumor_alignment,
        "normal_bam": pair.normal_alignment,
        "ref": res.reference_fasta,
        "gc_profile": res.gc_profile,
    }
    if res.target_regions_ratios:
        cobalt_inputs["target_regions_ratios"] = res.target_regions_ratios

    cobalt_shell_cmd = " ".join(
        '"$(dirname {cobalt_ratio})"' if tok == "{cobalt_output_dir}" else tok for tok in cobalt_cmd
    )
    cobalt_shell = (
        'mkdir -p "$(dirname {cobalt_ratio})"\n'
        + cobalt_shell_cmd
        + "\ntest -s {cobalt_ratio}"
    )
    cobalt_stage = StageSpec(
        stage_id=cobalt_id,
        tool="cobalt",
        modality=pair.modality_key,
        container_image=tv.cobalt_image,
        resources=ResourceProfile(
            min_cpu=budget.cobalt_cpus,
            min_memory_gb=budget.cobalt_memory_gb,
            timeout_seconds=7200,
        ),
        depends_on=aln_deps,
        inputs=cobalt_inputs,
        outputs={
            "cobalt_ratio": f"{cobalt_dir}/{t_name}.cobalt.ratio.tsv.gz",
        },
        params={
            **base_meta,
            "cobalt_output_dir": cobalt_dir,
            **({"pcf_gamma": str(seg.cobalt_pcf_gamma)} if seg.cobalt_pcf_gamma is not None else {}),
        },
        command_template=cobalt_cmd,
        shell=cobalt_shell,
        notes=(
            f"Hartwig COBALT {tv.cobalt} depth ratio profiling for specimen {pair.specimen_id} "
            f"(concurrent with AMBER under {budget.total_cpus}c/{budget.total_memory_gb}G budget)."
        ),
    )

    # 3. PURPLE stage (starts only after AMBER, COBALT, and selected verified somatic/SV inputs)
    purple_id = f"purple_{slug}"
    use_somatic = somatic_mode != "no_small_variant" and bool(somatic_vcf_path)
    purple_deps_list: list[str] = [amber_id, cobalt_id]
    if use_somatic and snv_stage_id:
        purple_deps_list.append(snv_stage_id)
    if sv_vcf_path and sv_stage_id:
        purple_deps_list.append(sv_stage_id)
    purple_deps = tuple(dict.fromkeys(purple_deps_list))

    purple_inputs: dict[str, str] = {
        "amber_baf": amber_stage.outputs["amber_baf"],
        "cobalt_ratio": cobalt_stage.outputs["cobalt_ratio"],
        "gc_profile": res.gc_profile,
        "ref": res.reference_fasta,
        "ensembl_data_dir": res.ensembl_data_dir,
    }
    if res.driver_gene_panel:
        purple_inputs["driver_gene_panel"] = res.driver_gene_panel
    if res.somatic_hotspots:
        purple_inputs["somatic_hotspots"] = res.somatic_hotspots
    if use_somatic and somatic_vcf_path:
        purple_inputs["somatic_vcf"] = somatic_vcf_path
    if sv_vcf_path:
        purple_inputs["somatic_sv_vcf"] = sv_vcf_path

    purple_cmd = build_purple_command(
        tumor_name="{tumor_sample}",
        normal_name="{normal_sample}",
        amber_dir="{amber_dir}",
        cobalt_dir="{cobalt_dir}",
        gc_profile="{gc_profile}",
        ref_genome="{ref}",
        ref_genome_version=res.ref_genome_version,
        ensembl_data_dir="{ensembl_data_dir}",
        output_dir="{purple_output_dir}",
        threads="{cpus}",
        java_xmx_gb=budget.purple_java_xmx_gb,
        driver_gene_panel="{driver_gene_panel}" if res.driver_gene_panel else None,
        somatic_hotspots="{somatic_hotspots}" if res.somatic_hotspots else None,
        somatic_vcf="{somatic_vcf}" if use_somatic else None,
        somatic_sv_vcf="{somatic_sv_vcf}" if sv_vcf_path else None,
        no_charts=True,
        somatic_mode=somatic_mode,
    )
    purple_outputs = out_manifest.expected_required_files()
    purple_checks = " && ".join(f"test -s {{{k}}}" for k in purple_outputs)
    _p_sub = {
        "{amber_dir}": '"$(dirname {amber_baf})"',
        "{cobalt_dir}": '"$(dirname {cobalt_ratio})"',
        "{purple_output_dir}": '"$(dirname {purity_tsv})"',
    }
    purple_shell_cmd = " ".join(_p_sub.get(tok, tok) for tok in purple_cmd)
    purple_shell = (
        'mkdir -p "$(dirname {purity_tsv})"\n'
        + purple_shell_cmd
        + (f"\n{purple_checks}" if purple_checks else "")
    )
    purple_stage = StageSpec(
        stage_id=purple_id,
        tool="purple",
        modality=pair.modality_key,
        container_image=tv.purple_image,
        resources=ResourceProfile(
            min_cpu=budget.purple_cpus,
            min_memory_gb=budget.purple_memory_gb,
            timeout_seconds=10800,
        ),
        depends_on=purple_deps,
        inputs=purple_inputs,
        outputs=purple_outputs,
        params={
            **base_meta,
            "somatic_mode": somatic_mode,
            "amber_dir": amber_dir,
            "cobalt_dir": cobalt_dir,
            "purple_output_dir": purple_dir,
        },
        command_template=purple_cmd,
        shell=purple_shell,
        notes=(
            f"Hartwig PURPLE {tv.purple} purity/ploidy/CN for specimen {pair.specimen_id} "
            f"(somatic_mode={somatic_mode}; feeds LILAC and scoped purity_evidence.v1)."
        ),
    )

    stages: list[StageSpec] = [amber_stage, cobalt_stage, purple_stage]

    # 4. LILAC stage receiving this specimen's exact PURPLE gene copy-number table
    if include_lilac:
        handoff = out_manifest.lilac_handoff()
        handoff.verify_matches_pair(pair)
        lilac_id = f"lilac_{slug}"
        lilac_res_dir = res.lilac_resource_dir or f"hmf_resources/{res.ref_genome_version}/lilac"
        lilac_inputs: dict[str, str] = {
            "tumor_bam": pair.tumor_alignment,
            "normal_bam": pair.normal_alignment,
            "ref": res.reference_fasta,
            "lilac_resource_dir": lilac_res_dir,
            "gene_copy_number": handoff.gene_copy_number_tsv,
        }
        lilac_cmd = build_lilac_command(
            sample_name="{tumor_sample}",
            ref_genome="{ref}",
            ref_genome_version=res.lilac_ref_genome_version,
            resource_dir="{lilac_resource_dir}",
            output_dir="{lilac_output_dir}",
            threads="{cpus}",
            reference_bam="{normal_bam}",
            tumor_bam="{tumor_bam}",
            gene_copy_number="{gene_copy_number}",
            write_types="SUMMARY",
            java_xmx_gb=budget.lilac_java_xmx_gb,
        )
        lilac_stage = StageSpec(
            stage_id=lilac_id,
            tool="lilac",
            modality=pair.modality_key,
            container_image=tv.lilac_image,
            resources=ResourceProfile(
                min_cpu=budget.lilac_cpus,
                min_memory_gb=budget.lilac_memory_gb,
                timeout_seconds=3600,
            ),
            depends_on=(*aln_deps, purple_id),
            inputs=lilac_inputs,
            outputs={
                "lilac_tsv": f"{lilac_dir}/{t_name}.lilac.tsv",
                "lilac_qc_tsv": f"{lilac_dir}/{t_name}.lilac.qc.tsv",
            },
            params={
                **base_meta,
                "lilac_output_dir": lilac_dir,
                "lilac_purple_pair_id": handoff.pair_id,
            },
            command_template=lilac_cmd,
            notes=(
                f"Hartwig LILAC {tv.lilac} HLA typing & LOH for specimen {pair.specimen_id} "
                f"using PURPLE gene copy numbers from {purple_id}."
            ),
        )
        stages.append(lilac_stage)

    return stages, out_manifest


# ---------------------------------------------------------------------------
# 8. Run Receipts & Opt-In Public Matched Mixture Concordance Validation
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class HmfRunReceipt:
    """Auditable per-specimen execution receipt capturing outputs, versions, wall time, and peak resources."""

    pair_id: str
    specimen_id: str
    tumor_sample: str
    normal_sample: str
    genome_build: str
    somatic_mode: str
    stage_timings_s: dict[str, float]
    total_wall_time_s: float
    peak_rss_mb: float
    peak_cpus: int
    outputs: HmfOutputManifest
    aliquot_id: str | None = None
    site: str | None = None
    timepoint: str | None = None
    collection_order: int | None = None
    fraction: str | None = None
    library_id: str | None = None
    assay: str = "dna_wgs"
    platform: str = "illumina"
    source_run_id: str | None = None
    tool_versions: HmfToolVersions = field(default_factory=HmfToolVersions)
    status: str = "ok"
    generated_at: str = field(default_factory=lambda: datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z"))
    schema: str = HMF_RUN_RECEIPT_SCHEMA

    def __post_init__(self) -> None:
        if self.total_wall_time_s < 0 or not math.isfinite(self.total_wall_time_s):
            raise ValueError(f"total_wall_time_s must be non-negative finite; got {self.total_wall_time_s!r}")
        if self.peak_rss_mb < 0 or not math.isfinite(self.peak_rss_mb):
            raise ValueError(f"peak_rss_mb must be non-negative finite; got {self.peak_rss_mb!r}")
        if self.peak_cpus < 1:
            raise ValueError(f"peak_cpus must be >= 1; got {self.peak_cpus!r}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "pair_id": self.pair_id,
            "specimen_id": self.specimen_id,
            "aliquot_id": self.aliquot_id,
            "site": self.site,
            "timepoint": self.timepoint,
            "collection_order": self.collection_order,
            "fraction": self.fraction,
            "library_id": self.library_id,
            "assay": self.assay,
            "platform": self.platform,
            "source_run_id": self.source_run_id,
            "tumor_sample": self.tumor_sample,
            "normal_sample": self.normal_sample,
            "genome_build": self.genome_build,
            "somatic_mode": self.somatic_mode,
            "stage_timings_s": dict(self.stage_timings_s),
            "total_wall_time_s": self.total_wall_time_s,
            "peak_rss_mb": self.peak_rss_mb,
            "peak_cpus": self.peak_cpus,
            "outputs": self.outputs.to_dict(),
            "tool_versions": self.tool_versions.to_dict(),
            "status": self.status,
            "generated_at": self.generated_at,
        }

    def to_json(self, *, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent) + "\n"

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> HmfRunReceipt:
        return cls(
            schema=str(payload.get("schema") or HMF_RUN_RECEIPT_SCHEMA),
            pair_id=str(payload["pair_id"]),
            specimen_id=str(payload["specimen_id"]),
            aliquot_id=payload.get("aliquot_id"),
            site=payload.get("site"),
            timepoint=payload.get("timepoint"),
            collection_order=payload.get("collection_order"),
            fraction=payload.get("fraction"),
            library_id=payload.get("library_id"),
            assay=str(payload.get("assay") or "dna_wgs"),
            platform=str(payload.get("platform") or "illumina"),
            source_run_id=payload.get("source_run_id"),
            tumor_sample=str(payload["tumor_sample"]),
            normal_sample=str(payload["normal_sample"]),
            genome_build=str(payload.get("genome_build") or "GRCh38"),
            somatic_mode=str(payload["somatic_mode"]),
            stage_timings_s={str(k): float(v) for k, v in (payload.get("stage_timings_s") or {}).items()},
            total_wall_time_s=float(payload["total_wall_time_s"]),
            peak_rss_mb=float(payload["peak_rss_mb"]),
            peak_cpus=int(payload["peak_cpus"]),
            outputs=HmfOutputManifest.from_dict(payload["outputs"]),
            tool_versions=HmfToolVersions.from_dict(payload.get("tool_versions") or {}),
            status=str(payload.get("status") or "ok"),
            generated_at=str(payload.get("generated_at") or ""),
        )

    @classmethod
    def from_json(cls, text: str) -> HmfRunReceipt:
        return cls.from_dict(json.loads(text))


@dataclass(frozen=True)
class MixtureReferencePoint:
    """One independently measured tumor/normal titration mixture point for public validation."""

    specimen_id: str
    expected_purity: float
    expected_ploidy: float | None = None
    mixture_source: str = ""
    platform: str = "illumina"

    def __post_init__(self) -> None:
        if not (0.0 <= float(self.expected_purity) <= 1.0):
            raise ValueError(f"expected_purity must be in [0.0, 1.0]; got {self.expected_purity!r}")


@dataclass(frozen=True)
class MixtureConcordancePoint:
    """Observed vs independently measured mixture point with resource/timing provenance."""

    specimen_id: str
    expected_purity: float
    observed_purity: float | None
    purity_abs_error: float | None
    within_tolerance: bool
    expected_ploidy: float | None
    observed_ploidy: float | None
    ploidy_abs_error: float | None
    qc_status: str
    somatic_mode: str
    wall_time_s: float | None
    peak_rss_mb: float | None
    pair_id: str | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class HmfMixtureValidationReport:
    """Concordance report comparing PURPLE estimates to independently measured tumor/normal mixtures."""

    dataset_name: str
    platform: str
    purity_tolerance: float
    ploidy_tolerance: float
    points: tuple[MixtureConcordancePoint, ...]
    receipts: tuple[HmfRunReceipt, ...]
    mae_purity: float | None
    max_abs_error_purity: float | None
    pearson_r: float | None
    total_wall_time_s: float
    max_peak_rss_mb: float
    passed: bool
    notes: tuple[str, ...] = field(default_factory=tuple)
    schema: str = HMF_MIXTURE_VALIDATION_SCHEMA

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "dataset_name": self.dataset_name,
            "platform": self.platform,
            "purity_tolerance": self.purity_tolerance,
            "ploidy_tolerance": self.ploidy_tolerance,
            "points": [p.to_dict() for p in self.points],
            "receipts": [r.to_dict() for r in self.receipts],
            "mae_purity": self.mae_purity,
            "max_abs_error_purity": self.max_abs_error_purity,
            "pearson_r": self.pearson_r,
            "total_wall_time_s": self.total_wall_time_s,
            "max_peak_rss_mb": self.max_peak_rss_mb,
            "passed": self.passed,
            "notes": list(self.notes),
        }

    def to_json(self, *, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent) + "\n"


PUBLIC_MATCHED_VALIDATION_DATASETS: dict[str, dict[str, Any]] = {
    "colo829_dilution_series": {
        "description": "COLO829 / COLO829BL matched melanoma dilution titration series (independently measured tumor/normal mixtures; replaces hardcoded purity 1.0).",
        "reference_ploidy": 3.1,
        "reference_points": (
            MixtureReferencePoint("COLO829_MIX_20", expected_purity=0.20, expected_ploidy=3.1, mixture_source="COLO829/COLO829BL_titration"),
            MixtureReferencePoint("COLO829_MIX_40", expected_purity=0.40, expected_ploidy=3.1, mixture_source="COLO829/COLO829BL_titration"),
            MixtureReferencePoint("COLO829_MIX_60", expected_purity=0.60, expected_ploidy=3.1, mixture_source="COLO829/COLO829BL_titration"),
            MixtureReferencePoint("COLO829_MIX_80", expected_purity=0.80, expected_ploidy=3.1, mixture_source="COLO829/COLO829BL_titration"),
            MixtureReferencePoint("COLO829_MIX_100", expected_purity=1.00, expected_ploidy=3.1, mixture_source="COLO829/COLO829BL_titration"),
        ),
    },
    "seqc2_hcc1395_dilution_series": {
        "description": "SEQC2 HCC1395 / HCC1395BL public matched tumor-normal dilution series (5%-100% independently titrated mixtures).",
        "reference_ploidy": 2.9,
        "reference_points": (
            MixtureReferencePoint("HCC1395_MIX_20", expected_purity=0.20, expected_ploidy=2.9, mixture_source="SEQC2_HCC1395_titration"),
            MixtureReferencePoint("HCC1395_MIX_50", expected_purity=0.50, expected_ploidy=2.9, mixture_source="SEQC2_HCC1395_titration"),
            MixtureReferencePoint("HCC1395_MIX_75", expected_purity=0.75, expected_ploidy=2.9, mixture_source="SEQC2_HCC1395_titration"),
            MixtureReferencePoint("HCC1395_MIX_100", expected_purity=1.00, expected_ploidy=2.9, mixture_source="SEQC2_HCC1395_titration"),
        ),
    },
}


def _pearson_r(xs: Sequence[float], ys: Sequence[float]) -> float | None:
    if len(xs) < 2 or len(xs) != len(ys):
        return None
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    if dx == 0.0 or dy == 0.0:
        return None
    return round(num / (dx * dy), 6)


def validate_hmf_mixture_concordance(
    reference_points: Sequence[MixtureReferencePoint],
    observed_receipts: Sequence[HmfRunReceipt],
    *,
    base_dir: str | Path | None = None,
    dataset_name: str = "public_matched_mixture",
    purity_tolerance: float = 0.08,
    ploidy_tolerance: float = 0.25,
) -> HmfMixtureValidationReport:
    """Compare measured PURPLE outputs (from run receipts) against independently measured mixtures."""
    if not reference_points:
        raise ValueError("reference_points must be non-empty")
    receipt_by_specimen: dict[str, HmfRunReceipt] = {}
    for rcpt in observed_receipts:
        if rcpt.specimen_id in receipt_by_specimen:
            raise ValueError(f"Duplicate run receipt for specimen_id={rcpt.specimen_id!r} in mixture validation.")
        receipt_by_specimen[rcpt.specimen_id] = rcpt

    points: list[MixtureConcordancePoint] = []
    matched_receipts: list[HmfRunReceipt] = []
    expected_vals: list[float] = []
    observed_vals: list[float] = []
    abs_errors: list[float] = []
    notes: list[str] = []
    all_ok = True

    for ref in reference_points:
        rcpt = receipt_by_specimen.get(ref.specimen_id)
        if rcpt is None:
            all_ok = False
            notes.append(f"Missing HMF run receipt for reference mixture specimen {ref.specimen_id!r}.")
            points.append(
                MixtureConcordancePoint(
                    specimen_id=ref.specimen_id,
                    expected_purity=ref.expected_purity,
                    observed_purity=None,
                    purity_abs_error=None,
                    within_tolerance=False,
                    expected_ploidy=ref.expected_ploidy,
                    observed_ploidy=None,
                    ploidy_abs_error=None,
                    qc_status="missing_receipt",
                    somatic_mode="unknown",
                    wall_time_s=None,
                    peak_rss_mb=None,
                    pair_id=None,
                )
            )
            continue

        matched_receipts.append(rcpt)
        summary = parse_purple_outputs(rcpt.outputs, base_dir=base_dir)
        obs_p = summary.purity
        obs_pl = summary.ploidy
        p_err = round(abs(obs_p - ref.expected_purity), 4) if obs_p is not None else None
        pl_err = (
            round(abs(obs_pl - ref.expected_ploidy), 4)
            if (obs_pl is not None and ref.expected_ploidy is not None)
            else None
        )
        p_ok = p_err is not None and p_err <= purity_tolerance
        pl_ok = pl_err is None or pl_err <= ploidy_tolerance
        qc_failed = any("fail" in f for f in summary.qc_flags)
        within = bool(p_ok and pl_ok and not qc_failed)
        if not within:
            all_ok = False
        if obs_p is not None and p_err is not None:
            expected_vals.append(ref.expected_purity)
            observed_vals.append(obs_p)
            abs_errors.append(p_err)

        points.append(
            MixtureConcordancePoint(
                specimen_id=ref.specimen_id,
                expected_purity=ref.expected_purity,
                observed_purity=obs_p,
                purity_abs_error=p_err,
                within_tolerance=within,
                expected_ploidy=ref.expected_ploidy,
                observed_ploidy=obs_pl,
                ploidy_abs_error=pl_err,
                qc_status=summary.qc_status_raw,
                somatic_mode=rcpt.somatic_mode,
                wall_time_s=rcpt.total_wall_time_s,
                peak_rss_mb=rcpt.peak_rss_mb,
                pair_id=rcpt.pair_id,
            )
        )

    platforms = sorted({r.platform for r in matched_receipts} or {p.platform for p in reference_points})
    platform_label = platforms[0] if len(platforms) == 1 else ",".join(platforms)
    return HmfMixtureValidationReport(
        dataset_name=dataset_name,
        platform=platform_label,
        purity_tolerance=purity_tolerance,
        ploidy_tolerance=ploidy_tolerance,
        points=tuple(points),
        receipts=tuple(matched_receipts),
        mae_purity=round(sum(abs_errors) / len(abs_errors), 4) if abs_errors else None,
        max_abs_error_purity=round(max(abs_errors), 4) if abs_errors else None,
        pearson_r=_pearson_r(expected_vals, observed_vals),
        total_wall_time_s=round(sum(r.total_wall_time_s for r in matched_receipts), 2),
        max_peak_rss_mb=round(max((r.peak_rss_mb for r in matched_receipts), default=0.0), 2),
        passed=all_ok and len(abs_errors) == len(reference_points),
        notes=tuple(notes),
    )


__all__ = [
    "HMF_BUNDLE_SCHEMA",
    "HMF_BUNDLE_SCHEMA_VERSION",
    "HMF_LILAC_REF_VERSION_MAP",
    "HMF_MIXTURE_VALIDATION_SCHEMA",
    "HMF_OUTPUT_MANIFEST_SCHEMA",
    "HMF_REF_GENOME_VERSION_MAP",
    "HMF_RUN_RECEIPT_SCHEMA",
    "PUBLIC_MATCHED_VALIDATION_DATASETS",
    "SUPPORTED_HMF_GENOME_BUILDS",
    "VALID_HMF_SOMATIC_MODES",
    "HmfBundleManifest",
    "HmfComputeBudget",
    "HmfLilacHandoff",
    "HmfMixtureValidationReport",
    "HmfOutputManifest",
    "HmfPurpleAlternative",
    "HmfPurpleParsedSummary",
    "HmfResourceBundle",
    "HmfRunReceipt",
    "HmfSegmentationBenchmarkSummary",
    "HmfSegmentationConfig",
    "HmfSetupValidationResult",
    "HmfSpecimenPair",
    "HmfToolVersions",
    "MixtureConcordancePoint",
    "MixtureReferencePoint",
    "SomaticVcfDepthReport",
    "benchmark_hifi_segmentation",
    "build_amber_command",
    "build_cobalt_command",
    "build_hmf_workflow_stages",
    "build_lilac_command",
    "build_purple_command",
    "build_scoped_purity_evidence_records",
    "parse_purple_outputs",
    "plan_hmf_compute_budget",
    "purple_outputs_to_purity_estimate",
    "resolve_hmf_specimen_pairs",
    "resolve_purple_somatic_vcf_input",
    "validate_hmf_mixture_concordance",
    "validate_hmf_setup",
    "validate_somatic_vcf_depths",
]
