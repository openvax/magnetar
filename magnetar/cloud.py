"""Stable property-driven GCP placement synthesis, equivalence selection, and image baking.

Moves machine-shape resolution, GPU equivalence reasoning, disk/zone/provisioning policy,
GCS soft-delete checks, and ``runplz 5.21`` ``NativeEnvironment`` image baking into reusable
library code so workflow drivers only declare stage resource demands (min/desired CPU, RAM,
NVMe, per-GPU & aggregate VRAM, Tensor Cores, TFLOPS, optional soft ``preferred_gpu``).
"""

from __future__ import annotations

import base64
import json
import math
import re
import shlex
import subprocess
import tempfile
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .matching import (
    canonical_gpu_name,
    capability_rank_key,
    evaluate_property_equivalence,
    gpu_capabilities,
)
from .workflow import ResourceProfile

# Known GCE regional zone maps for families that are not present in every zone.
_GCP_FAMILY_ZONES: dict[str, dict[str, tuple[str, ...]]] = {
    "g4-standard": {
        "us-east1": ("us-east1-b", "us-east1-d"),
        "us-central1": ("us-central1-b", "us-central1-c", "us-central1-f"),
        "us-east5": ("us-east5-a", "us-east5-b", "us-east5-c"),
    },
    "g2-standard": {
        "us-east1": ("us-east1-b", "us-east1-c", "us-east1-d"),
        "us-central1": ("us-central1-a", "us-central1-b", "us-central1-c"),
    },
    "a2-highgpu": {
        "us-east1": ("us-east1-b",),
        "us-central1": ("us-central1-a", "us-central1-b", "us-central1-c", "us-central1-f"),
    },
    "a2-ultragpu": {
        "us-central1": ("us-central1-a",),
    },
    "a3-highgpu": {
        "us-central1": ("us-central1-a", "us-central1-b", "us-central1-c"),
    },
}

# Approximate reference on-demand/Flex-start hourly USD rates (compute + GPU, before boot disk)
# used for budget ceilings when runplz pricing tables do not cover a provisioning/region pair.
_GCP_HOURLY_USD: dict[str, float] = {
    "n2-standard-8": 0.39,
    "n2-standard-16": 0.78,
    "n2-standard-32": 1.56,
    "n2-standard-48": 2.33,
    "n2-standard-64": 3.11,
    "n2-standard-80": 3.89,
    "n2-standard-96": 4.67,
    "n2-standard-128": 6.22,
    "n2d-standard-128": 5.41,
    "n2d-standard-224": 9.46,
    "c2d-standard-112": 5.07,
    "c3-standard-44": 2.22,
    "c3-standard-88": 4.44,
    "c3-standard-176": 8.88,
    "c3-standard-44-lssd": 2.55,
    "c3-standard-88-lssd": 5.10,
    "c3-standard-176-lssd": 10.20,
    "n1-highmem-32": 2.60,
    "n1-highmem-64": 5.19,
    "n1-highmem-96": 7.08,
    "g2-standard-8": 0.84,
    "g2-standard-12": 1.00,
    "g2-standard-16": 1.18,
    "g2-standard-24": 2.01,
    "g2-standard-48": 4.01,
    "g2-standard-96": 8.01,
    "a2-highgpu-1g": 3.67,
    "a2-highgpu-2g": 7.35,
    "a2-highgpu-4g": 14.70,
    "a2-highgpu-8g": 29.39,
    "a2-ultragpu-1g": 5.07,
    "a2-ultragpu-2g": 10.14,
    "a2-ultragpu-4g": 20.28,
    "a2-ultragpu-8g": 40.55,
    "a3-highgpu-1g": 7.00,
    "a3-highgpu-2g": 14.00,
    "a3-highgpu-4g": 28.00,
    "a3-highgpu-8g": 56.00,
    "g4-standard-48": 4.50,
    "g4-standard-96": 9.00,
    "g4-standard-192": 18.00,
    "g4-standard-384": 36.00,
}


def _default_attachable_nvme_gb(machine_name: str) -> int:
    """Return max attachable Local NVMe SSD GiB for GCE GPU families that support --local-ssd."""
    if machine_name.startswith(("g2-", "g4-", "a2-highgpu-")):
        return 9000  # Up to 24 x 375 GiB NVMe partitions attachable via runplz local_nvme_gb
    return 0


@dataclass(frozen=True)
class MachineOfferingSpec:
    """Normalized cloud machine offering with compute, RAM, NVMe, and accelerator properties."""

    name: str
    vcpus: int
    memory_gb: int
    gpu: str | None = None
    gpu_count: int = 0
    gpu_memory_gb: int = 0
    bundled_nvme_gb: int = 0
    hourly_usd: float | None = None
    boot_disk_type: str = "pd-ssd"
    family: str = ""

    @property
    def family_key(self) -> str:
        if self.gpu:
            return canonical_gpu_name(self.gpu) or self.gpu
        if self.bundled_nvme_gb > 0:
            return f"{self.family or self.name.split('-')[0]}-lssd"
        return self.family or self.name.split("-")[0]

    def to_candidate_dict(self, *, region: str = "", zone: str = "", provisioning: str = "on_demand") -> dict[str, Any]:
        out: dict[str, Any] = {
            "provider": "gcp",
            "region": region,
            "zone": zone,
            "machine": self.name,
            "vcpus": self.vcpus,
            "memory_gb": self.memory_gb,
            "bundled_nvme_gb": self.bundled_nvme_gb,
            "local_ssd_gb": max(self.bundled_nvme_gb, _default_attachable_nvme_gb(self.name)),
            "gpu": self.gpu,
            "gpu_count": self.gpu_count,
            "gpu_memory_gb": self.gpu_memory_gb or None,
            "provisioning": provisioning,
            "boot_type": self.boot_disk_type,
        }
        if self.hourly_usd is not None:
            out["hourly_usd"] = self.hourly_usd
        return out

    def supported_zones(self, region: str, requested_zones: Sequence[str]) -> tuple[str, ...]:
        family_prefix = "-".join(self.name.split("-")[:2])
        family_regions = _GCP_FAMILY_ZONES.get(family_prefix)
        if not family_regions:
            return tuple(requested_zones)
        if region not in family_regions:
            if family_prefix in ("g4-standard", "a2-highgpu", "a2-ultragpu", "a3-highgpu"):
                return ()
            return tuple(requested_zones)
        allowed_set = set(family_regions[region])
        return tuple(z for z in requested_zones if z in allowed_set)


DEFAULT_FLEX_START_WAIT_SECONDS: int = 180


@dataclass(frozen=True)
class GcpSite:
    """Approved GCE execution site (project, region, private subnet, zones, provisioning policy)."""

    project: str
    region: str
    zones: tuple[str, ...]
    subnet: str
    no_address: bool = True
    iap_tunnel: bool = True
    scopes: str = "storage-rw"
    provisioning_by_gpu: Mapping[str, str] = field(default_factory=lambda: {"G4": "flex_start", "H100": "flex_start"})
    flex_start_wait_seconds: int = DEFAULT_FLEX_START_WAIT_SECONDS
    boot_disk_gb: int = 1000
    is_home: bool = True

    def provisioning_for(self, gpu: str | None) -> str:
        if not gpu:
            return "on_demand"
        canon = canonical_gpu_name(gpu) or gpu
        for key in (gpu, canon):
            if key in self.provisioning_by_gpu:
                return self.provisioning_by_gpu[key]
        return "on_demand"


@dataclass(frozen=True)
class ResolvedGcpCandidate:
    """One property-validated GCE candidate pairing an offering, site, zones, and equivalence proof."""

    offering: MachineOfferingSpec
    site: GcpSite
    zones: tuple[str, ...]
    provisioning: str
    equivalence: dict[str, Any]

    @property
    def label(self) -> str:
        return self.offering.gpu or self.offering.name

    def upper_usd(self, timeout_seconds: int, *, disk_hourly_usd: float = 0.24, buffer_minutes: int = 2) -> float:
        hourly = self.offering.hourly_usd or _GCP_HOURLY_USD.get(self.offering.name, 10.0)
        minutes = timeout_seconds / 60.0
        return math.ceil((hourly + disk_hourly_usd) * (minutes + buffer_minutes) / 60.0 * 100) / 100

    def gcp_config_kwargs(
        self,
        *,
        timeout_seconds: int,
        baked_env: Any | None = None,
        native_image: str | None = None,
        native_image_id: str | None = None,
        native_python: str = "/opt/magnetar-venv/bin/python",
        capacity_wait_seconds: int | None = None,
    ) -> dict[str, Any]:
        """Build kwargs for ``runplz.GcpConfig(**kwargs)`` for this resolved candidate."""
        from runplz import FlexStart

        uses_gpu = bool(self.offering.gpu and self.offering.gpu_count > 0)
        family = "ubuntu-accelerator-2404-amd64-with-nvidia-595" if uses_gpu else "ubuntu-2404-lts-amd64"
        default_wait = 0 if self.provisioning in ("flex_start", "spot") else (120 if uses_gpu else 0)
        cfg: dict[str, Any] = {
            "project": self.site.project,
            "zone": self.zones[0],
            "fallback_zones": self.zones[1:],
            "subnet": self.site.subnet,
            "no_address": self.site.no_address,
            "iap_tunnel": self.site.iap_tunnel,
            "scopes": self.site.scopes,
            "machine_type": self.offering.name,
            "image_family": family,
            "image_project": "ubuntu-os-accelerator-images" if uses_gpu else "ubuntu-os-cloud",
            "use_docker": False,
            "boot_disk_type": self.offering.boot_disk_type,
            "boot_disk_gb": self.site.boot_disk_gb,
            "capacity_wait_seconds": default_wait if capacity_wait_seconds is None else capacity_wait_seconds,
        }
        if self.provisioning == "flex_start":
            cfg["flex_start"] = FlexStart(self.site.flex_start_wait_seconds, timeout_seconds)
            cfg["spot"] = False
        elif self.provisioning == "spot":
            cfg["spot"] = True
        if baked_env is not None:
            cfg["image_project"] = baked_env.image_project
            cfg["native_environment"] = baked_env.native_environment
            if baked_env.readiness_receipt is not None and cfg.get("readiness") is not None:
                cfg["readiness_receipt"] = baked_env.readiness_receipt
        elif native_image and native_image_id:
            from runplz.readiness import NativeEnvironment

            cfg["native_environment"] = NativeEnvironment(
                image=native_image,
                image_id=native_image_id,
                python=native_python,
            )
        return cfg

    def to_metadata(self) -> dict[str, Any]:
        return {
            "machine": self.offering.name,
            "region": self.site.region,
            "zones": list(self.zones),
            "provisioning": self.provisioning,
            "boot_type": self.offering.boot_disk_type,
            "gpu": self.offering.gpu,
            "gpu_count": self.offering.gpu_count,
            "equivalence": self.equivalence["summary"],
            "preferred_match": self.equivalence["preferred_match"],
            "meets_desired": self.equivalence["meets_desired"],
            "properties": self.equivalence["properties"],
        }


def _default_boot_disk_type(machine_name: str) -> str:
    if machine_name.startswith(("g4-", "c4-")):
        return "hyperdisk-balanced"
    return "pd-ssd"


def _builtin_gcp_offerings() -> list[MachineOfferingSpec]:
    """Static fallback offerings (used when runplz is absent or to supplement C3-LSSD & N1-highmem)."""
    offerings: list[MachineOfferingSpec] = [
        # Bundled Local NVMe C3 shapes (12 TB on 176, 6 TB on 88, 3 TB on 44) + standard C3.
        MachineOfferingSpec("c3-standard-44", 44, 176, hourly_usd=2.22, family="c3"),
        MachineOfferingSpec("c3-standard-88", 88, 352, hourly_usd=4.44, family="c3"),
        MachineOfferingSpec("c3-standard-176", 176, 704, hourly_usd=8.88, family="c3"),
        MachineOfferingSpec("c3-standard-44-lssd", 44, 176, bundled_nvme_gb=3000, hourly_usd=2.55, family="c3"),
        MachineOfferingSpec("c3-standard-88-lssd", 88, 352, bundled_nvme_gb=6000, hourly_usd=5.10, family="c3"),
        MachineOfferingSpec("c3-standard-176-lssd", 176, 704, bundled_nvme_gb=12000, hourly_usd=10.20, family="c3"),
        # High-core non-C3 CPU shapes (N2D 5000 vCPU & C2D 2500 vCPU regional pools) to avoid C3_CPUS congestion.
        MachineOfferingSpec("c2d-standard-112", 112, 448, hourly_usd=5.07, family="c2d"),
        MachineOfferingSpec("n2d-standard-128", 128, 512, hourly_usd=5.41, family="n2d"),
        MachineOfferingSpec("n2d-standard-224", 224, 896, hourly_usd=9.46, family="n2d"),
        # High-memory N1 + attached T4 shapes required by memory-heavy genomics callers.
        MachineOfferingSpec("n1-highmem-32", 32, 208, gpu="T4", gpu_count=2, gpu_memory_gb=16, hourly_usd=2.60, family="n1-highmem"),
        MachineOfferingSpec("n1-highmem-64", 64, 416, gpu="T4", gpu_count=4, gpu_memory_gb=16, hourly_usd=5.19, family="n1-highmem"),
        MachineOfferingSpec("n1-highmem-96", 96, 624, gpu="T4", gpu_count=4, gpu_memory_gb=16, hourly_usd=7.08, family="n1-highmem"),
    ]
    return offerings


def gcp_machine_catalog(*, extra_offerings: Sequence[MachineOfferingSpec] = ()) -> list[MachineOfferingSpec]:
    """Assemble normalized GCE CPU & GPU machine offerings from runplz + C3-LSSD/N1-highmem supplements."""
    seen: dict[tuple[str, str | None, int], MachineOfferingSpec] = {}

    def register(item: MachineOfferingSpec) -> None:
        key = (item.name, canonical_gpu_name(item.gpu), item.gpu_count)
        if key not in seen:
            seen[key] = item

    try:
        from runplz.backends import provisioning

        for shape in provisioning.GCP_CPU_SHAPES:
            register(
                MachineOfferingSpec(
                    name=shape.name,
                    vcpus=int(shape.vcpus),
                    memory_gb=int(shape.memory_gb),
                    bundled_nvme_gb=int(shape.bundled_nvme_gb),
                    hourly_usd=_GCP_HOURLY_USD.get(shape.name),
                    boot_disk_type=_default_boot_disk_type(shape.name),
                    family=shape.name.split("-")[0],
                )
            )
        for gpu_label, entry in provisioning.GCP_GPUS.items():
            # Map runplz's A100-40GB label cleanly to "A100" for GCE compatibility while preserving VRAM.
            pub_label = "A100" if gpu_label == "A100-40GB" else gpu_label
            for shape in entry.offerings:
                register(
                    MachineOfferingSpec(
                        name=shape.name,
                        vcpus=int(shape.vcpus),
                        memory_gb=int(shape.memory_gb),
                        gpu=pub_label,
                        gpu_count=int(shape.gpus),
                        gpu_memory_gb=int(entry.vram_gb),
                        bundled_nvme_gb=int(shape.bundled_nvme_gb),
                        hourly_usd=_GCP_HOURLY_USD.get(shape.name),
                        boot_disk_type=_default_boot_disk_type(shape.name),
                        family=entry.family,
                    )
                )
    except ImportError:
        # Pure-stdlib fallback catalog when runplz is not installed.
        fallback_specs = [
            MachineOfferingSpec("n2-standard-16", 16, 64, hourly_usd=0.78, family="n2"),
            MachineOfferingSpec("n2-standard-64", 64, 256, hourly_usd=3.11, family="n2"),
            MachineOfferingSpec("n2-standard-128", 128, 512, hourly_usd=6.22, family="n2"),
            MachineOfferingSpec("g2-standard-24", 24, 96, gpu="L4", gpu_count=2, gpu_memory_gb=24, hourly_usd=2.01, family="g2-standard"),
            MachineOfferingSpec("g2-standard-48", 48, 192, gpu="L4", gpu_count=4, gpu_memory_gb=24, hourly_usd=4.01, family="g2-standard"),
            MachineOfferingSpec("g2-standard-96", 96, 384, gpu="L4", gpu_count=8, gpu_memory_gb=24, hourly_usd=8.01, family="g2-standard"),
            MachineOfferingSpec("a2-highgpu-4g", 48, 340, gpu="A100", gpu_count=4, gpu_memory_gb=40, hourly_usd=14.70, family="a2-highgpu"),
            MachineOfferingSpec("a2-highgpu-8g", 96, 680, gpu="A100", gpu_count=8, gpu_memory_gb=40, hourly_usd=29.39, family="a2-highgpu"),
            MachineOfferingSpec("a3-highgpu-2g", 52, 468, gpu="H100", gpu_count=2, gpu_memory_gb=80, hourly_usd=14.00, family="a3-highgpu"),
            MachineOfferingSpec("a3-highgpu-8g", 208, 1872, gpu="H100", gpu_count=8, gpu_memory_gb=80, hourly_usd=56.00, family="a3-highgpu"),
            MachineOfferingSpec("g4-standard-48", 48, 180, gpu="G4", gpu_count=1, gpu_memory_gb=96, hourly_usd=4.50, boot_disk_type="hyperdisk-balanced", family="g4-standard"),
            MachineOfferingSpec("g4-standard-96", 96, 360, gpu="G4", gpu_count=2, gpu_memory_gb=96, hourly_usd=9.00, boot_disk_type="hyperdisk-balanced", family="g4-standard"),
            MachineOfferingSpec("g4-standard-192", 192, 720, gpu="G4", gpu_count=4, gpu_memory_gb=96, hourly_usd=18.00, boot_disk_type="hyperdisk-balanced", family="g4-standard"),
        ]
        for item in fallback_specs:
            register(item)

    for item in _builtin_gcp_offerings():
        register(item)
    for item in extra_offerings:
        register(item)
    return list(seen.values())


def resolve_gcp_candidates(
    profile: ResourceProfile,
    sites: Sequence[GcpSite],
    *,
    max_per_family: int = 1,
    allowed_gpus: Sequence[str] | None = None,
    extra_offerings: Sequence[MachineOfferingSpec] = (),
) -> tuple[list[ResolvedGcpCandidate], list[dict[str, Any]]]:
    """Resolve and rank all property-equivalent GCE offerings for ``profile`` across ``sites``.

    Evaluates min/desired CPU, RAM, NVMe, per-GPU & aggregate VRAM, Tensor Cores,
    Tensor Core generation, TFLOPS, vCPU/GPU ratio, and optional soft ``preferred_gpu``.
    Picks the best right-sized shape per ``(region, accelerator/CPU family)`` so the
    scheduler explores genuine hardware equivalents rather than redundant sizes of one SKU.
    """
    if not sites:
        raise ValueError("Supply at least one approved GcpSite")
    catalog = gcp_machine_catalog(extra_offerings=extra_offerings)
    allowed_canon = {canonical_gpu_name(g) for g in allowed_gpus} if allowed_gpus is not None else None
    per_group: dict[tuple[int, str, str], list[tuple[tuple, ResolvedGcpCandidate]]] = {}
    excluded: list[dict[str, Any]] = []

    for site_idx, site in enumerate(sites):
        for offering in catalog:
            if allowed_canon is not None and offering.gpu and canonical_gpu_name(offering.gpu) not in allowed_canon:
                continue
            zones = offering.supported_zones(site.region, site.zones)
            if not zones:
                if profile.uses_accelerator == bool(offering.gpu):
                    excluded.append({
                        "machine": offering.name,
                        "gpu": offering.gpu,
                        "region": site.region,
                        "reason": f"not offered in approved zones {list(site.zones)}",
                    })
                continue
            prov = site.provisioning_for(offering.gpu)
            cand_dict = offering.to_candidate_dict(region=site.region, zone=zones[0], provisioning=prov)
            equiv = evaluate_property_equivalence(profile, cand_dict)
            if not equiv["eligible"]:
                if profile.uses_accelerator == bool(offering.gpu):
                    excluded.append({
                        "machine": offering.name,
                        "gpu": offering.gpu,
                        "gpu_count": offering.gpu_count,
                        "region": site.region,
                        "reason": equiv["summary"],
                    })
                continue
            resolved = ResolvedGcpCandidate(
                offering=offering,
                site=site,
                zones=zones,
                provisioning=prov,
                equivalence=equiv,
            )
            # Rank within one (region, family) by: satisfies desired targets -> right-sized cost -> capability fitness.
            hourly = offering.hourly_usd if offering.hourly_usd is not None else 9999.0
            within_family_key = (
                0 if equiv["meets_desired"] else 1,
                hourly,
                capability_rank_key(cand_dict, profile=profile),
            )
            group_key = (site_idx, site.region, offering.family_key)
            per_group.setdefault(group_key, []).append((within_family_key, resolved))

    chosen: list[tuple[tuple, ResolvedGcpCandidate]] = []
    for (site_idx, _region, _family), entries in per_group.items():
        entries.sort(key=lambda pair: pair[0])
        for _, resolved in entries[:max_per_family]:
            cand_dict = resolved.offering.to_candidate_dict(
                region=resolved.site.region, zone=resolved.zones[0], provisioning=resolved.provisioning,
            )
            locality_tier = 0 if resolved.site.is_home else 1
            hourly = resolved.offering.hourly_usd if resolved.offering.hourly_usd is not None else 9999.0
            global_key = (
                locality_tier,
                capability_rank_key(cand_dict, profile=profile),
                hourly,
                site_idx,
            )
            chosen.append((global_key, resolved))

    chosen.sort(key=lambda pair: pair[0])
    return [c for _, c in chosen], excluded


def gpu_vram_gb(label: str | None) -> int:
    """Return per-device VRAM GiB for a GPU label (canonical or alias), or 0 for CPU-only."""
    caps = gpu_capabilities(label)
    return caps.vram_gb if caps else 0


def bake_native_image(
    cfg: Any,
    *,
    image: str,
    setup_script: str,
    python: str = "/opt/magnetar-venv/bin/python",
    imports: Sequence[str] = (),
    assets: Mapping[str, Path] | None = None,
    env: Mapping[str, str] | None = None,
    output_path: Path | None = None,
    lifetime_seconds: int = 3600,
    profile: Any | None = None,
):
    """Bake a verified GCE NativeEnvironment image via ``runplz 5.21+`` with self-contained assets.

    Embeds any local ``assets`` via base64 into a temporary directory exposed as
    ``MAGNETAR_BAKE_ASSET_DIR`` on the clean builder VM, runs ``setup_script``,
    verifies ``python`` and ``imports`` before imaging, and optionally saves the
    resulting ``BakedEnvironment`` JSON to ``output_path``.
    """
    from runplz import readiness

    header = ["set -euo pipefail"]
    if assets:
        header.extend([
            'MAGNETAR_BAKE_ASSET_DIR="$(mktemp -d)"',
            'trap \'rm -rf "$MAGNETAR_BAKE_ASSET_DIR"\' EXIT',
            "export MAGNETAR_BAKE_ASSET_DIR",
        ])
        for filename, src_path in assets.items():
            encoded = base64.b64encode(Path(src_path).read_bytes()).decode("ascii")
            header.append(f'printf "%s" "{encoded}" | base64 -d > "$MAGNETAR_BAKE_ASSET_DIR/{filename}"')
    for key, value in (env or {}).items():
        header.append(f"export {key}={json.dumps(str(value))}")
    full_setup = "\n".join(header) + "\n" + setup_script
    baked = readiness.bake_native_environment(
        cfg,
        image=image,
        setup=full_setup,
        python=python,
        imports=tuple(imports),
        lifetime_seconds=lifetime_seconds,
        profile=profile,
    )
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(baked.to_json() + "\n", encoding="utf-8")
    return baked


def load_baked_environment(path: Path):
    """Load a ``runplz 5.21+`` ``BakedEnvironment`` JSON artifact."""
    from runplz.readiness import BakedEnvironment, NativeEnvironment, Receipt

    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    native_raw = raw["native_environment"]
    native = NativeEnvironment(
        image=native_raw["image"],
        image_id=str(native_raw["image_id"]),
        python=native_raw["python"],
        imports=tuple(native_raw.get("imports") or ()),
    )
    receipt_raw = raw.get("readiness_receipt")
    receipt = (
        Receipt(
            scope=receipt_raw["scope"],
            observed_at=receipt_raw["observed_at"],
            checks=tuple((k, bool(v)) for k, v in receipt_raw["checks"]),
        )
        if receipt_raw
        else None
    )
    return BakedEnvironment(
        image_project=raw["image_project"],
        native_environment=native,
        readiness_receipt=receipt,
    )


def check_gcs_soft_delete(bucket_uri: str) -> int:
    """Return GCS bucket soft-delete retention in seconds (0 = safe for parallel composite uploads)."""
    bucket = bucket_uri.split("/")[2]
    raw = subprocess.check_output(
        [
            "gcloud",
            "storage",
            "buckets",
            "describe",
            "gs://" + bucket,
            "--format=value(softDeletePolicy.retentionDurationSeconds)",
        ],
        text=True,
        timeout=30,
    ).strip()
    return int(raw) if raw.isdigit() else 0


_DISALLOWED_CONTROLLER_MACHINE_PREFIXES: tuple[str, ...] = ("a2-", "a3-", "a4-", "g2-", "g4-")
_MIN_CONTROLLER_LIFETIME_S = 300
_MAX_CONTROLLER_LIFETIME_S = 24 * 3600
_MIN_CONTROLLER_DISK_GB = 20
_MAX_CONTROLLER_DISK_GB = 2000
_GCP_PROJECT_RE = re.compile(r"^[a-z][a-z0-9-]{1,62}$")
_GCP_ZONE_RE = re.compile(r"^[a-z]+-[a-z0-9]+-[a-z]$")
_GCP_MACHINE_RE = re.compile(r"^[a-z][a-z0-9-]{2,62}$")
_GCP_INSTANCE_RE = re.compile(r"^[a-z](?:[-a-z0-9]{0,61}[a-z0-9])?$")
_GCP_LABEL_KEY_RE = re.compile(r"^[a-z][a-z0-9_-]{0,62}$")
_GCP_LABEL_VAL_RE = re.compile(r"^[a-z0-9_-]{0,63}$")
_ENV_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_SAFE_POSIX_PATH_RE = re.compile(r"^/[A-Za-z0-9._/@:+-]+(?:/[A-Za-z0-9._/@:+-]+)*$")
_SAFE_INPUT_NAME_RE = re.compile(r"^[A-Za-z0-9._-]+$")


@dataclass(frozen=True)
class RemoteControllerSpec:
    """Configuration for a self-terminating remote GCE controller VM (zero laptop dependency).

    Provisions a lightweight CPU controller VM with provider-enforced ``--max-run-duration``
    and ``--instance-termination-action=DELETE``, launches the target workflow command on the
    remote VM, and serves the live Magnetar progress console via ``magnetar status --serve``
    (accessible over IAP SSH port-forwarding and optional GCS snapshot publishing).
    """

    project: str
    workflow_command: str
    zone: str = "us-east1-b"
    subnet: str | None = None
    instance_name: str | None = None
    machine_type: str = "e2-standard-4"
    boot_disk_gb: int = 100
    boot_disk_type: str = "pd-ssd"
    image_family: str = "ubuntu-2404-lts-amd64"
    image_project: str = "ubuntu-os-cloud"
    max_run_duration_seconds: int = 4 * 3600
    console_port: int = 8765
    remote_run_dir: str = "/var/tmp/magnetar-controller/run"
    gcs_console_uri: str | None = None
    gcs_log_uri: str | None = None
    gcs_input_files: Mapping[str, str] = field(default_factory=dict)
    repo_url: str = "https://github.com/openvax/magnetar.git"
    repo_ref: str = "main"
    install_runplz_spec: str = "runplz==5.21.2"
    extra_pip_packages: tuple[str, ...] = ("google-crc32c==1.9.1",)
    service_account: str | None = None
    scopes: str = "cloud-platform"
    no_address: bool = True
    iap_tunnel: bool = True
    delete_on_finish: bool = True
    keep_console_seconds_after_finish: int = 900
    env: Mapping[str, str] = field(default_factory=dict)
    labels: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.project, str) or not _GCP_PROJECT_RE.fullmatch(self.project):
            raise ValueError(f"Invalid GCP project ID: {self.project!r}")
        if not isinstance(self.zone, str) or not _GCP_ZONE_RE.fullmatch(self.zone):
            raise ValueError(f"Invalid GCE zone: {self.zone!r}")
        if not isinstance(self.workflow_command, str) or not self.workflow_command.strip():
            raise ValueError("workflow_command must be a non-empty shell command")
        if not isinstance(self.machine_type, str) or not _GCP_MACHINE_RE.fullmatch(self.machine_type):
            raise ValueError(f"Invalid GCE controller machine_type: {self.machine_type!r}")
        if self.machine_type.startswith(_DISALLOWED_CONTROLLER_MACHINE_PREFIXES):
            raise ValueError(
                f"Controller VM machine_type {self.machine_type!r} is a GPU family; "
                "use a lightweight CPU machine type such as 'e2-standard-4' or 'n2-standard-4'"
            )
        if type(self.max_run_duration_seconds) is not int or not (
            _MIN_CONTROLLER_LIFETIME_S <= self.max_run_duration_seconds <= _MAX_CONTROLLER_LIFETIME_S
        ):
            raise ValueError(
                f"max_run_duration_seconds must be an integer between {_MIN_CONTROLLER_LIFETIME_S} "
                f"and {_MAX_CONTROLLER_LIFETIME_S} (got {self.max_run_duration_seconds!r})"
            )
        if type(self.boot_disk_gb) is not int or not (
            _MIN_CONTROLLER_DISK_GB <= self.boot_disk_gb <= _MAX_CONTROLLER_DISK_GB
        ):
            raise ValueError(
                f"boot_disk_gb must be an integer between {_MIN_CONTROLLER_DISK_GB} "
                f"and {_MAX_CONTROLLER_DISK_GB} (got {self.boot_disk_gb!r})"
            )
        if type(self.console_port) is not int or not (1024 <= self.console_port <= 65535):
            raise ValueError(f"console_port must be an integer in 1024..65535 (got {self.console_port!r})")
        if type(self.keep_console_seconds_after_finish) is not int or not (
            0 <= self.keep_console_seconds_after_finish <= 7200
        ):
            raise ValueError(
                "keep_console_seconds_after_finish must be an integer in 0..7200 "
                f"(got {self.keep_console_seconds_after_finish!r})"
            )
        if self.instance_name is not None and (
            not isinstance(self.instance_name, str) or not _GCP_INSTANCE_RE.fullmatch(self.instance_name)
        ):
            raise ValueError(f"Invalid GCE instance_name: {self.instance_name!r}")
        if not isinstance(self.remote_run_dir, str) or not _SAFE_POSIX_PATH_RE.fullmatch(self.remote_run_dir):
            raise ValueError(f"remote_run_dir must be a safe absolute POSIX path: {self.remote_run_dir!r}")
        if not isinstance(self.scopes, str) or not self.scopes.strip():
            raise ValueError("scopes must be non-empty (e.g. 'cloud-platform')")
        for uri_field in ("gcs_console_uri", "gcs_log_uri"):
            val = getattr(self, uri_field)
            if val is not None and (not isinstance(val, str) or not val.startswith("gs://")):
                raise ValueError(f"{uri_field} must be a gs:// URI (got {val!r})")
        for fname, uri in self.gcs_input_files.items():
            if (
                not isinstance(fname, str)
                or fname in (".", "..")
                or not _SAFE_INPUT_NAME_RE.fullmatch(fname)
            ):
                raise ValueError(f"Invalid gcs_input_files filename: {fname!r}")
            if not isinstance(uri, str) or not uri.startswith("gs://"):
                raise ValueError(f"gcs_input_files[{fname!r}] must be a gs:// URI (got {uri!r})")
        for key in self.env:
            if not isinstance(key, str) or not _ENV_KEY_RE.fullmatch(key):
                raise ValueError(f"Invalid environment variable name: {key!r}")
        for key, val in self.labels.items():
            if not isinstance(key, str) or not _GCP_LABEL_KEY_RE.fullmatch(key):
                raise ValueError(f"Invalid GCE label key: {key!r}")
            if not isinstance(val, str) or not _GCP_LABEL_VAL_RE.fullmatch(val):
                raise ValueError(f"Invalid GCE label value for {key!r}: {val!r}")

    def resolved_labels(self) -> dict[str, str]:
        merged = dict(self.labels)
        merged["magnetar-role"] = "controller"
        return dict(sorted(merged.items()))


@dataclass(frozen=True)
class RemoteControllerHandle:
    """Connection, tunnel, log, and console details for a launched remote GCE controller VM."""

    instance_name: str
    zone: str
    project: str
    remote_run_dir: str
    ssh_tunnel_command: str
    console_url: str
    log_command: str
    gcs_console_uri: str | None = None
    gcs_log_uri: str | None = None
    max_run_duration_seconds: int = 4 * 3600
    gcloud_create_command: tuple[str, ...] = ()
    startup_script_path: str | None = None
    dry_run: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "instance_name": self.instance_name,
            "zone": self.zone,
            "project": self.project,
            "remote_run_dir": self.remote_run_dir,
            "ssh_tunnel_command": self.ssh_tunnel_command,
            "console_url": self.console_url,
            "log_command": self.log_command,
            "gcs_console_uri": self.gcs_console_uri,
            "gcs_log_uri": self.gcs_log_uri,
            "max_run_duration_seconds": self.max_run_duration_seconds,
            "gcloud_create_command": list(self.gcloud_create_command),
            "startup_script_path": self.startup_script_path,
            "dry_run": self.dry_run,
        }


def _default_controller_name() -> str:
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    return f"magnetar-ctrl-{stamp}-{uuid.uuid4().hex[:6]}"


def build_remote_controller_startup_script(
    spec: RemoteControllerSpec,
    *,
    instance_name: str | None = None,
) -> str:
    """Render an autonomous startup script that runs the workflow and live web console on GCE."""
    resolved_name = instance_name or spec.instance_name or ""
    run_dir_q = shlex.quote(spec.remote_run_dir)
    repo_url_q = shlex.quote(spec.repo_url)
    repo_ref_q = shlex.quote(spec.repo_ref)
    pip_specs = " ".join(
        shlex.quote(pkg) for pkg in (spec.install_runplz_spec, *spec.extra_pip_packages) if pkg
    )
    project_q = shlex.quote(spec.project)
    zone_q = shlex.quote(spec.zone)
    ssh_key_ttl_s = max(21600, spec.max_run_duration_seconds + 3600)
    publish_flag = f" --publish-uri {shlex.quote(spec.gcs_console_uri)}" if spec.gcs_console_uri else ""
    env_exports = "\n".join(
        f"export {key}={shlex.quote(str(val))}" for key, val in sorted(spec.env.items())
    )
    stage_inputs_lines: list[str] = []
    if spec.gcs_input_files:
        stage_inputs_lines.append('mkdir -p "$RUN_DIR/inputs"')
        for fname, uri in sorted(spec.gcs_input_files.items()):
            stage_inputs_lines.append(
                f'gcloud storage cp {shlex.quote(uri)} "$RUN_DIR/inputs/{fname}"'
            )
    stage_inputs_block = "\n".join(stage_inputs_lines)
    upload_log_block = ""
    if spec.gcs_log_uri:
        upload_log_block = (
            f'gcloud storage cp "$RUN_DIR/controller.log" {shlex.quote(spec.gcs_log_uri)} '
            ">/dev/null 2>&1 || true"
        )
    delete_block = ""
    if spec.delete_on_finish:
        grace = spec.keep_console_seconds_after_finish
        grace_cmd = (
            f'echo "Keeping live console up for {grace}s before self-deletion..."\nsleep {grace}\n'
            if grace > 0
            else ""
        )
        name_expr = shlex.quote(resolved_name) if resolved_name else '"$(hostname)"'
        delete_block = (
            f"{grace_cmd}"
            f'gcloud compute instances delete {name_expr} '
            f"--project={project_q} --zone={zone_q} --quiet || true"
        )
    return f"""#!/usr/bin/env bash
# Autonomous Magnetar GCE Controller VM startup script (zero laptop dependency).
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive
export HOME="${{HOME:-/root}}"
export PATH="$PATH:/snap/bin:/usr/local/bin:$HOME/.local/bin"

RUN_DIR={run_dir_q}
CTRL_DIR="/opt/magnetar-controller"
VENV_DIR="$CTRL_DIR/venv"
SRC_DIR="$CTRL_DIR/src"
CONSOLE_PORT={spec.console_port}
export MAGNETAR_CONTROLLER_RUN_DIR="$RUN_DIR"
export MAGNETAR_CONSOLE_PORT="$CONSOLE_PORT"
export PREBAKE_PROGRESS_FILE="$RUN_DIR/prebake-progress.json"
{env_exports}

mkdir -p "$RUN_DIR" "$CTRL_DIR"
exec > >(tee -a "$RUN_DIR/controller.log") 2>&1

_upload_controller_log() {{
  {upload_log_block or ":"}
}}
trap _upload_controller_log EXIT

echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] Bootstrapping Magnetar remote controller in $RUN_DIR"
for _i in $(seq 1 30); do
  if ! fuser /var/lib/dpkg/lock-frontend >/dev/null 2>&1; then
    break
  fi
  sleep 4
done
apt-get update -qq
apt-get install -y -q git python3-venv curl rsync openssh-client

# Pre-generate and register the GCE SSH key once so concurrent Wave 1 workers
# never race ssh-keygen or OS Login importSshPublicKey on a fresh controller VM.
mkdir -p "$HOME/.ssh"
chmod 700 "$HOME/.ssh"
if [[ ! -f "$HOME/.ssh/google_compute_engine" ]]; then
  ssh-keygen -q -t rsa -b 2048 -N "" -f "$HOME/.ssh/google_compute_engine"
fi
for _attempt in 1 2 3; do
  if gcloud compute os-login ssh-keys add \
    --project={project_q} \
    --key-file="$HOME/.ssh/google_compute_engine.pub" \
    --ttl={ssh_key_ttl_s}s >/dev/null 2>&1; then
    break
  fi
  sleep 2
done || true

if [[ ! -d "$SRC_DIR/.git" ]]; then
  if ! git clone --depth 1 --branch {repo_ref_q} {repo_url_q} "$SRC_DIR" 2>/dev/null; then
    rm -rf "$SRC_DIR"
    git clone {repo_url_q} "$SRC_DIR"
    git -C "$SRC_DIR" checkout -q {repo_ref_q}
  fi
else
  git -C "$SRC_DIR" fetch --depth 1 origin {repo_ref_q}
  git -C "$SRC_DIR" checkout -q FETCH_HEAD
fi

if [[ ! -x "$VENV_DIR/bin/python" ]]; then
  /usr/bin/python3 -m venv "$VENV_DIR"
fi
"$VENV_DIR/bin/pip" install --upgrade -q pip
"$VENV_DIR/bin/pip" install -q -e "$SRC_DIR" {pip_specs}
export PATH="$VENV_DIR/bin:$PATH"
export PYTHONPATH="$SRC_DIR"

{stage_inputs_block}

# Launch live web console immediately so prebake + DAG progress are visible from second 0.
nohup "$VENV_DIR/bin/magnetar" status "$RUN_DIR" --serve --host 127.0.0.1 --port "$CONSOLE_PORT"{publish_flag} \
  >"$RUN_DIR/console-server.log" 2>&1 &
CONSOLE_PID=$!
echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] Live console listening on http://127.0.0.1:$CONSOLE_PORT (pid=$CONSOLE_PID)"
_upload_controller_log

cd "$SRC_DIR"
set +e
(
  {spec.workflow_command}
)
WORKFLOW_RC=$?
set -e
echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] Workflow exited with status $WORKFLOW_RC"
_upload_controller_log
{delete_block}
exit "$WORKFLOW_RC"
"""


def build_remote_controller_command(
    spec: RemoteControllerSpec,
    *,
    startup_script_path: str | Path | None = None,
    instance_name: str | None = None,
) -> list[str]:
    """Build the ``gcloud compute instances create`` command for a remote GCE controller VM."""
    name = instance_name or spec.instance_name or _default_controller_name()
    if not _GCP_INSTANCE_RE.fullmatch(name):
        raise ValueError(f"Invalid GCE instance_name: {name!r}")
    labels_arg = ",".join(f"{k}={v}" for k, v in spec.resolved_labels().items())
    cmd: list[str] = [
        "gcloud",
        "compute",
        "instances",
        "create",
        name,
        f"--project={spec.project}",
        f"--zone={spec.zone}",
        f"--machine-type={spec.machine_type}",
        f"--boot-disk-size={spec.boot_disk_gb}GB",
        f"--boot-disk-type={spec.boot_disk_type}",
        "--boot-disk-auto-delete",
        f"--image-family={spec.image_family}",
        f"--image-project={spec.image_project}",
        f"--scopes={spec.scopes}",
        f"--max-run-duration={spec.max_run_duration_seconds}s",
        "--instance-termination-action=DELETE",
        f"--labels={labels_arg}",
    ]
    if spec.no_address:
        cmd.append("--no-address")
    if spec.subnet:
        cmd.append(f"--subnet={spec.subnet}")
    if spec.service_account:
        cmd.append(f"--service-account={spec.service_account}")
    if startup_script_path is not None:
        cmd.append(f"--metadata-from-file=startup-script={startup_script_path}")
    return cmd


def launch_remote_controller(
    spec: RemoteControllerSpec,
    *,
    dry_run: bool = False,
    script_dir: str | Path | None = None,
    runner: Callable[..., Any] | None = None,
) -> RemoteControllerHandle:
    """Provision (or dry-run plan) an autonomous GCE controller VM and return connection details."""
    instance_name = spec.instance_name or _default_controller_name()
    startup_script = build_remote_controller_startup_script(spec, instance_name=instance_name)
    temp_script: Path | None = None
    if script_dir is not None:
        target_dir = Path(script_dir)
        target_dir.mkdir(parents=True, exist_ok=True)
        script_path = target_dir / f"{instance_name}.startup.sh"
        script_path.write_text(startup_script, encoding="utf-8")
    elif dry_run:
        script_path = Path(tempfile.gettempdir()) / f"{instance_name}.startup.sh"
    else:
        with tempfile.NamedTemporaryFile(
            mode="w",
            prefix=f"{instance_name}-",
            suffix=".startup.sh",
            encoding="utf-8",
            delete=False,
        ) as fh:
            fh.write(startup_script)
            temp_script = Path(fh.name)
            script_path = temp_script

    cmd = build_remote_controller_command(
        spec,
        startup_script_path=script_path,
        instance_name=instance_name,
    )
    try:
        if not dry_run:
            exec_fn = runner or subprocess.run
            exec_fn(cmd, check=True)
    finally:
        if temp_script is not None:
            temp_script.unlink(missing_ok=True)

    tunnel_flag = " --tunnel-through-iap" if spec.iap_tunnel else ""
    ssh_tunnel_command = (
        f"gcloud compute ssh {instance_name} --project={spec.project} --zone={spec.zone}"
        f"{tunnel_flag} -- -L {spec.console_port}:localhost:{spec.console_port}"
    )
    log_command = (
        f"gcloud compute ssh {instance_name} --project={spec.project} --zone={spec.zone}"
        f"{tunnel_flag} -- tail -n 100 -f {shlex.quote(spec.remote_run_dir + '/controller.log')}"
    )
    return RemoteControllerHandle(
        instance_name=instance_name,
        zone=spec.zone,
        project=spec.project,
        remote_run_dir=spec.remote_run_dir,
        ssh_tunnel_command=ssh_tunnel_command,
        console_url=f"http://127.0.0.1:{spec.console_port}",
        log_command=log_command,
        gcs_console_uri=spec.gcs_console_uri,
        gcs_log_uri=spec.gcs_log_uri,
        max_run_duration_seconds=spec.max_run_duration_seconds,
        gcloud_create_command=tuple(cmd),
        startup_script_path=str(script_path) if (script_dir is not None or dry_run) else None,
        dry_run=dry_run,
    )
