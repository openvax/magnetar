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

"""Scheduler-driven dynamic topology, shard count, and machine-shape planner.

Replaces hardcoded execution constants (such as ``somatic_shards = 6`` and ``1``
alignment VM per DNA assay) with a deterministic, roofline-calibrated,
Pareto-bounded optimizer over Wave 1 alignment chunking, Wave 2 whole-chromosome
sharding, and Wave 3 ranking placement.

Calibration anchors
-------------------
Throughput and overhead constants are calibrated directly against measured
COLO829 cold PacBio HiFi WGS (~55 GiB normal + ~55 GiB tumor) + Kinnex RNA
(~23 GiB) benchmarks (``r23``–``r29``) and ``chr20-smoke-v4``:

- Wave 1 CPU alignment on ``n2d-standard-224`` (224 vCPU): ~2.50 GiB/min DNA,
  ~0.80 GiB/min spliced Kinnex RNA (plus ~37s ``spearfish`` + ~3.5s EM).
- Wave 2 fused ``call_phase_shard`` roofline: host vCPU feed rate caps
  Parabricks DeepVariant/DeepSomatic ``make_examples`` alongside GPU FP16
  TFLOPS, explaining why 96-vCPU ``g4-standard-96`` (2x Blackwell, $9/hr,
  ~6–9m/shard) outperforms 52-vCPU ``a3-highgpu-2g`` (2x H100, $14/hr,
  ~11–17m/shard) by ~1.9–2.3x in wall clock and ~3.1x in price/performance.
- Wave 3 ``rank_unified``: 48-vCPU ``g4-standard-48`` ($4.50/hr, ~11m) beats
  26-vCPU ``a3-highgpu-1g`` ($7.00/hr, ~15m) due to CPU-bound Isovar,
  cross-shard SV sidecar merge, and Vaxrank window scoring.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Literal

from magnetar.cloud import (
    GCP_BOOT_DISK_HOURLY_USD,
    MachineOfferingSpec,
    gcp_machine_catalog,
)
from magnetar.cloud_pipeline.sharding import (
    CALIBRATED_FUSED_SHARD_WEIGHTS,
    GRCH38_CONTIG_LENGTHS,
    whole_chromosome_shards,
)
from magnetar.matching import gpu_capabilities

TOPOLOGY_PLAN_SCHEMA = "magnetar.topology_plan.v1"

OptimizeMode = Literal["speed", "balanced", "cost"]
AssayKind = Literal["hifi_wgs", "ont_wgs", "illumina_wgs", "wes", "rna_only"]

VALID_OPTIMIZE_MODES: tuple[OptimizeMode, ...] = ("speed", "balanced", "cost")
VALID_ASSAY_KINDS: tuple[AssayKind, ...] = ("hifi_wgs", "ont_wgs", "illumina_wgs", "wes", "rna_only")

DEFAULT_WAVE1_TIMEOUT_MINUTES: float = 75.0
DEFAULT_WAVE2_TIMEOUT_MINUTES: float = 45.0
DEFAULT_WAVE3_TIMEOUT_MINUTES: float = 75.0
DEFAULT_SCRATCH_DISK_GIB: float = 1000.0
DEFAULT_CONTROLLER_HOURLY_USD: float = 0.1573  # e2-standard-4 ($0.134/hr) + 100 GB pd-ssd ($0.0233/hr)
DEFAULT_CROSS_REGION_USD_PER_GIB: float = 0.02

# Default safety/tradeoff profiles per optimization mode.
OPTIMIZE_MODE_DEFAULTS: dict[OptimizeMode, dict[str, float]] = {
    "cost": {
        "max_usd_per_minute_saved": 0.15,
        "max_cost_inflation_ratio": 1.05,
        "max_wall_slowdown_ratio": 2.50,
        "min_wall_savings_minutes": 3.0,
        "min_relative_wall_savings": 0.12,
    },
    "balanced": {
        "max_usd_per_minute_saved": 0.60,
        "max_cost_inflation_ratio": 1.65,
        "max_wall_slowdown_ratio": 1.75,
        "min_wall_savings_minutes": 2.0,
        "min_relative_wall_savings": 0.08,
    },
    "speed": {
        "max_usd_per_minute_saved": 2.00,
        "max_cost_inflation_ratio": 2.50,
        "max_wall_slowdown_ratio": 1.15,
        "min_wall_savings_minutes": 1.5,
        "min_relative_wall_savings": 0.05,
    },
}


class TopologyPlanningError(ValueError):
    """Base error raised when dynamic topology planning cannot find a valid plan."""


class BudgetExceededError(TopologyPlanningError):
    """Raised when even the cheapest feasible topology exceeds ``budget_limit_usd``."""

    def __init__(
        self,
        message: str,
        *,
        min_feasible_cost_usd: float,
        budget_limit_usd: float,
    ) -> None:
        super().__init__(message)
        self.min_feasible_cost_usd = float(min_feasible_cost_usd)
        self.budget_limit_usd = float(budget_limit_usd)


class NoFeasibleTopologyError(TopologyPlanningError):
    """Raised when quota, egress, disk, or timeout constraints eliminate every candidate."""


def _validate_finite_nonnegative(name: str, value: float) -> float:
    val = float(value)
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(f"{name} must be a finite non-negative number (got {value!r})")
    return val


def _validate_finite_positive(name: str, value: float) -> float:
    val = float(value)
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"{name} must be a finite positive number (got {value!r})")
    return val


def amdahl_speedup(
    units: float,
    *,
    reference_units: float,
    serial_fraction: float = 0.08,
) -> float:
    """Return Amdahl-law relative throughput multiplier normalized to ``1.0`` at ``reference_units``."""
    u = max(float(units), 1e-6)
    ref = max(float(reference_units), 1e-6)
    s = max(0.0, min(0.95, float(serial_fraction)))
    return 1.0 / (s + (1.0 - s) * (ref / u))


def roofline_call_phase_shard_minutes(
    *,
    offering: MachineOfferingSpec,
    normal_shard_gib: float,
    tumor_shard_gib: float,
    cross_region: bool = False,
    prewarmed: bool = False,
    forecast_wait_minutes: float = 0.0,
    include_lifecycle_overhead: bool = True,
    wgs_format: str = "cram",
) -> dict[str, float]:
    """Estimate Wave 2 fused ``call_phase_shard`` breakdown using a GPU/CPU roofline model.

    Parameters
    ----------
    offering : MachineOfferingSpec
        Candidate GPU worker shape (vCPUs, GPU model/count, RAM).
    normal_shard_gib : float
        Normal DNA input GiB owned by this shard.
    tumor_shard_gib : float
        Tumor DNA input GiB owned by this shard.
    cross_region : bool, optional
        Whether the shard fetches CRAM/BAM handoffs across regions (default ``False``).
    prewarmed : bool, optional
        Whether VM boot is hidden behind Wave 1 prewarming (default ``False``).
    forecast_wait_minutes : float, optional
        Expected Flex-Start / placement queue wait in minutes (default ``0.0``).
    include_lifecycle_overhead : bool, optional
        Include boot/setup and teardown time in total minutes (default ``True``).
    wgs_format : str, optional
        Wave 1 -> Wave 2 DNA handoff format (``"cram"`` or ``"bam"``).

    Returns
    -------
    dict[str, float]
        Per-phase durations in minutes (``boot_m``, ``queue_m``, ``fetch_m``,
        ``cram_decode_m``, ``deepvariant_m``, ``deepsomatic_m``, ``longphase_m``,
        ``severus_cn_m``, ``upload_m``, ``teardown_m``, ``compute_m``, ``wall_m``,
        ``billed_m``).
    """
    n_gib = _validate_finite_nonnegative("normal_shard_gib", normal_shard_gib)
    t_gib = _validate_finite_nonnegative("tumor_shard_gib", tumor_shard_gib)
    q_wait = _validate_finite_nonnegative("forecast_wait_minutes", forecast_wait_minutes)
    dna_gib = n_gib + t_gib

    vcpus = max(4.0, float(offering.vcpus or 16))
    gpu_caps = gpu_capabilities(offering.gpu) if offering.gpu else None
    total_tflops = (
        float(gpu_caps.tflops_fp16) * max(1, int(offering.gpu_count))
        if (gpu_caps is not None and offering.gpu_count > 0)
        else 0.0
    )

    # Transfer sizes: CRAM v3.1 compresses uBAM by ~0.29x (~5 GiB per 18.3 GiB COLO829 shard).
    fmt_scale = 0.29 if str(wgs_format or "cram").strip().lower() == "cram" else 1.05
    fetch_gib = dna_gib * fmt_scale
    fetch_rate_gib_per_min = 4.9 if cross_region else 14.0  # r29 observed ~82 MiB/s cross-region
    fetch_m = 0.15 + fetch_gib / fetch_rate_gib_per_min if dna_gib > 0 else 0.1

    # CRAM decode to scratch BAM (96 vCPU ~80 GiB/min; 52 vCPU ~30 GiB/min).
    cram_speed = amdahl_speedup(vcpus, reference_units=96.0, serial_fraction=0.04) * (
        0.72 if vcpus < 64 else 1.0
    )
    cram_decode_m = (
        (dna_gib / (80.0 * cram_speed))
        if (str(wgs_format or "cram").strip().lower() == "cram" and dna_gib > 0)
        else 0.0
    )

    # Roofline for Parabricks DeepVariant: bounded by min(GPU inference, host vCPU make_examples).
    gpu_dv = (
        amdahl_speedup(max(total_tflops, 65.0), reference_units=990.0, serial_fraction=0.15)
        if total_tflops > 0
        else 0.08
    )
    cpu_dv = amdahl_speedup(vcpus, reference_units=96.0, serial_fraction=0.05)
    dv_eff = min(gpu_dv, cpu_dv)
    deepvariant_m = (0.15 + n_gib / (8.0 * dv_eff)) if n_gib > 0 else 0.0

    # Roofline for Parabricks DeepSomatic overlapped with LongPhase:
    # 96-vCPU hosts run 64 DS + 32 LP cleanly (0 contention); <64-vCPU hosts (e.g. a3-highgpu-2g
    # 52 vCPU) contend between 35 DS + 26 LP threads and drop from 16 to 8 Parabricks workers/GPU.
    gpu_ds = (
        amdahl_speedup(max(total_tflops, 65.0), reference_units=990.0, serial_fraction=0.18)
        if total_tflops > 0
        else 0.06
    )
    cpu_ds = amdahl_speedup(vcpus, reference_units=96.0, serial_fraction=0.02) * (
        0.80 if vcpus < 64 else 1.0
    )
    ds_eff = min(gpu_ds, cpu_ds)
    deepsomatic_m = (0.20 + dna_gib / (6.4 * ds_eff)) if dna_gib > 0 else 0.0

    # LongPhase v2.1.2 runs overlapped behind DeepSomatic.
    lp_cpus = max(4.0, min(32.0, vcpus / 3.0))
    lp_eff = amdahl_speedup(lp_cpus, reference_units=32.0, serial_fraction=0.10) * (
        0.85 if vcpus < 64 else 1.0
    )
    longphase_m = (0.20 + dna_gib / (8.4 * lp_eff)) if dna_gib > 0 else 0.0

    # Severus + CN depth/BAF binning + translocation sidecar extraction (CPU-bound).
    sev_eff = amdahl_speedup(vcpus, reference_units=96.0, serial_fraction=0.20)
    severus_cn_m = (0.25 + dna_gib / (8.5 * sev_eff)) if dna_gib > 0 else 0.0

    # Shard output publish (~1.1 GiB per 18.3 GiB shard at ~36 MiB/s cross-region / ~120 MiB/s local).
    pub_gib = max(0.05, dna_gib * 0.062)
    upload_rate_gib_per_min = 2.1 if cross_region else 7.0
    upload_m = 0.15 + pub_gib / upload_rate_gib_per_min

    compute_m = fetch_m + cram_decode_m + deepvariant_m + max(deepsomatic_m, longphase_m) + severus_cn_m + upload_m

    boot_m = 0.6 if prewarmed else 2.2
    teardown_m = 1.0 if include_lifecycle_overhead else 0.0
    wall_m = (boot_m if include_lifecycle_overhead else 0.0) + q_wait + compute_m
    # GCP does not bill unallocated Flex-Start queue time, but DOES bill boot -> delete finish.
    billed_m = (2.2 if include_lifecycle_overhead else 0.0) + compute_m + teardown_m

    return {
        "boot_m": round(boot_m, 3),
        "queue_m": round(q_wait, 3),
        "fetch_m": round(fetch_m, 3),
        "cram_decode_m": round(cram_decode_m, 3),
        "deepvariant_m": round(deepvariant_m, 3),
        "deepsomatic_m": round(deepsomatic_m, 3),
        "longphase_m": round(longphase_m, 3),
        "severus_cn_m": round(severus_cn_m, 3),
        "upload_m": round(upload_m, 3),
        "teardown_m": round(teardown_m, 3),
        "compute_m": round(compute_m, 3),
        "wall_m": round(wall_m, 3),
        "billed_m": round(billed_m, 3),
    }


def estimate_sidecar_merge_minutes(shard_count: int, *, total_dna_gib: float, vcpus: float = 48.0) -> float:
    """Estimate Wave 3 cross-shard translocation sidecar Severus pass duration (minutes).

    Single-shard runs (``shard_count <= 1``) cover the whole genome on one worker and
    require zero cross-shard sidecar merge. Multi-shard runs incur a base setup plus
    per-shard split-read clustering cost scaled by total DNA volume and Wave 3 vCPUs.
    """
    s = max(1, int(shard_count))
    if s <= 1 or total_dna_gib <= 0.0:
        return 0.0
    dna_scale = max(0.08, total_dna_gib / 110.0)
    cpu_eff = amdahl_speedup(min(max(vcpus, 4.0), 48.0), reference_units=48.0, serial_fraction=0.22)
    # Calibrated to r28 (48 vCPU, S=6 -> 85.9s = 1.43m) and r29 (26 vCPU, S=6 -> 132.7s = 2.21m).
    base_at_48 = (0.71 + 0.12 * s) * dna_scale
    return round(base_at_48 / cpu_eff, 3)


def estimate_wave1_assay_minutes(
    role: Literal["normal", "tumor", "rna"],
    *,
    offering: MachineOfferingSpec,
    data_gib: float,
    chunk_count: int = 1,
    shard_count: int = 6,
    gpu_align: bool = False,
    include_lifecycle_overhead: bool = True,
) -> dict[str, float]:
    """Estimate Wave 1 alignment wall and billed duration for one assay across ``chunk_count`` VMs."""
    gib = _validate_finite_nonnegative("data_gib", data_gib)
    chunks = max(1, int(chunk_count))
    vcpus = max(4.0, float(offering.vcpus or 64))
    gpu_caps = gpu_capabilities(offering.gpu) if offering.gpu else None
    total_tflops = (
        float(gpu_caps.tflops_fp16) * max(1, int(offering.gpu_count))
        if (gpu_caps is not None and offering.gpu_count > 0)
        else 0.0
    )

    chunk_gib = gib / chunks
    if role in ("normal", "tumor"):
        if gpu_align and total_tflops > 0:
            gpu_speed = amdahl_speedup(max(total_tflops, 65.0), reference_units=990.0, serial_fraction=0.20)
            align_m = 1.2 + chunk_gib / (4.5 * gpu_speed)
        else:
            cpu_speed = amdahl_speedup(vcpus, reference_units=224.0, serial_fraction=0.08)
            align_m = 0.8 + chunk_gib / (2.52 * cpu_speed)
        # Emit per-shard CRAMs; slight merge/coordination overhead when chunk_count > 1.
        emit_m = 0.4 + 0.014 * chunk_gib + (0.04 * max(0, shard_count - 1))
        merge_m = (0.85 + 0.35 * (chunks - 1) + 0.012 * gib) if chunks > 1 else 0.0
        compute_m = align_m + emit_m + merge_m
    else:
        if gpu_align and total_tflops > 0:
            gpu_speed = amdahl_speedup(max(total_tflops, 65.0), reference_units=990.0, serial_fraction=0.20)
            compute_m = 1.8 + chunk_gib / (1.8 * gpu_speed)
        else:
            cpu_speed = amdahl_speedup(vcpus, reference_units=224.0, serial_fraction=0.08)
            # Spliced minimap2 (~0.85 GiB/min at 224 vCPU) + spearfish/pbfusion/bam_reset (~3.0m at 23 GiB).
            compute_m = 1.0 + chunk_gib / (0.85 * cpu_speed) + 2.9 * (chunk_gib / 23.0)
        merge_m = (1.5 + 0.5 * (chunks - 1) + 0.02 * gib) if chunks > 1 else 0.0
        compute_m += merge_m

    boot_m = 2.2 if include_lifecycle_overhead else 0.0
    teardown_m = 1.0 if include_lifecycle_overhead else 0.0
    wall_m = boot_m + compute_m
    billed_per_vm_m = boot_m + compute_m + teardown_m
    return {
        "boot_m": round(boot_m, 3),
        "compute_m": round(compute_m, 3),
        "merge_m": round(merge_m, 3),
        "teardown_m": round(teardown_m, 3),
        "wall_m": round(wall_m, 3),
        "billed_per_vm_m": round(billed_per_vm_m, 3),
        "total_billed_vm_minutes": round(billed_per_vm_m * chunks, 3),
    }


def estimate_wave3_rank_minutes(
    *,
    offering: MachineOfferingSpec,
    normal_gib: float,
    tumor_gib: float,
    rna_gib: float,
    shard_count: int,
    cross_region: bool = False,
    prewarmed: bool = True,
    forecast_wait_minutes: float = 0.0,
    include_lifecycle_overhead: bool = True,
) -> dict[str, float]:
    """Estimate Wave 3 ``rank_unified`` wall and billed duration (post-vaxrank#1414 PDF fix)."""
    n_gib = _validate_finite_nonnegative("normal_gib", normal_gib)
    t_gib = _validate_finite_nonnegative("tumor_gib", tumor_gib)
    r_gib = _validate_finite_nonnegative("rna_gib", rna_gib)
    q_wait = _validate_finite_nonnegative("forecast_wait_minutes", forecast_wait_minutes)

    vcpus = max(4.0, float(offering.vcpus or 16))
    gpu_caps = gpu_capabilities(offering.gpu) if offering.gpu else None
    total_tflops = (
        float(gpu_caps.tflops_fp16) * max(1, int(offering.gpu_count))
        if (gpu_caps is not None and offering.gpu_count > 0)
        else 0.0
    )

    dna_gib = n_gib + t_gib
    rank_cpu = amdahl_speedup(min(vcpus, 48.0), reference_units=48.0, serial_fraction=0.18)
    work_scale = max(0.08, 0.70 * (r_gib / 23.0) + 0.30 * (dna_gib / 110.0))

    transfer_m = (0.35 + 0.025 * (r_gib + 0.08 * dna_gib)) * (1.4 if cross_region else 1.0)
    sidecar_m = estimate_sidecar_merge_minutes(shard_count, total_dna_gib=dna_gib, vcpus=vcpus)
    # Fixed startup/load/writers (~1.4m) + Isovar/Vaxrank CPU passes (~7.2m on 48 vCPU at COLO829 scale).
    vaxrank_cpu_m = 1.4 + (7.2 * work_scale) / rank_cpu
    if total_tflops > 0:
        gpu_speed = amdahl_speedup(max(total_tflops, 65.0), reference_units=495.0, serial_fraction=0.25)
        mhc_gpu_m = (0.40 * work_scale) / gpu_speed
    else:
        mhc_gpu_m = 3.5 * work_scale
    publish_m = 0.75 if cross_region else 0.25

    compute_m = transfer_m + sidecar_m + vaxrank_cpu_m + mhc_gpu_m + publish_m
    boot_m = 1.5 if prewarmed else 2.8
    teardown_m = 1.0 if include_lifecycle_overhead else 0.0
    wall_m = (boot_m if include_lifecycle_overhead else 0.0) + q_wait + compute_m
    billed_m = (2.5 if include_lifecycle_overhead else 0.0) + compute_m + teardown_m
    return {
        "boot_m": round(boot_m, 3),
        "queue_m": round(q_wait, 3),
        "transfer_m": round(transfer_m, 3),
        "sidecar_m": round(sidecar_m, 3),
        "vaxrank_cpu_m": round(vaxrank_cpu_m, 3),
        "mhc_gpu_m": round(mhc_gpu_m, 3),
        "publish_m": round(publish_m, 3),
        "teardown_m": round(teardown_m, 3),
        "compute_m": round(compute_m, 3),
        "wall_m": round(wall_m, 3),
        "billed_m": round(billed_m, 3),
    }


def estimate_calibrated_stage_minutes(
    role: str,
    *,
    offering: MachineOfferingSpec,
    input_gib: Mapping[str, float] | None = None,
    genome_fraction: float = 1.0,
    shard_count: int = 1,
    shard_weight_fraction: float | None = None,
    chunk_count: int = 1,
    gpu_align: bool = False,
    cross_region: bool = False,
    wgs_format: str = "cram",
) -> float:
    """Return calibrated stage compute duration in minutes using the roofline model.

    Parameters
    ----------
    role : str
        Stage name or family (``"normal"``, ``"tumor"``, ``"rna"``,
        ``"call_phase_shard_*"``, ``"rank_unified"``).
    offering : MachineOfferingSpec
        Candidate machine offering.
    input_gib : Mapping[str, float], optional
        Input sizes in GiB keyed by ``"normal"``, ``"tumor"``, and ``"rna"``.
    genome_fraction : float, optional
        Fraction of GRCh38 targeted (1.0 for full WGS).
    shard_count : int, optional
        Number of Wave 2 calling shards.
    shard_weight_fraction : float, optional
        Exact fractional weight of this shard (defaults to ``1 / shard_count``).
    chunk_count : int, optional
        Number of parallel Wave 1 alignment VMs for this assay.
    gpu_align : bool, optional
        Whether Wave 1 uses GPU alignment.
    cross_region : bool, optional
        Whether stage transfers inputs/outputs across regions.
    wgs_format : str, optional
        Wave 1 -> Wave 2 DNA handoff format (``"cram"`` or ``"bam"``).

    Returns
    -------
    float
        Estimated stage compute duration in minutes (minimum ``1.0``).
    """
    defaults = {"normal": 55.0, "tumor": 55.0, "rna": 23.0}
    sizes = {
        **defaults,
        **{k: float(v) for k, v in (input_gib or {}).items() if v is not None and float(v) >= 0.0},
    }
    gfrac = max(0.005, min(1.0, float(genome_fraction)))
    shards = max(1, int(shard_count))
    frac = float(shard_weight_fraction) if shard_weight_fraction is not None else (1.0 / shards)
    normal_gib = sizes["normal"] * gfrac
    tumor_gib = sizes["tumor"] * gfrac
    rna_gib = sizes["rna"] * gfrac

    if role in ("normal", "tumor", "rna"):
        data_gib = normal_gib if role == "normal" else (tumor_gib if role == "tumor" else rna_gib)
        res = estimate_wave1_assay_minutes(
            role,
            offering=offering,
            data_gib=data_gib,
            chunk_count=chunk_count,
            shard_count=shards,
            gpu_align=gpu_align,
            include_lifecycle_overhead=False,
        )
        return round(max(1.0, res["compute_m"]), 2)
    if role == "call_phase_shard" or role.startswith("call_phase_shard_"):
        res = roofline_call_phase_shard_minutes(
            offering=offering,
            normal_shard_gib=normal_gib * frac,
            tumor_shard_gib=tumor_gib * frac,
            cross_region=cross_region,
            include_lifecycle_overhead=False,
            wgs_format=wgs_format,
        )
        return round(max(1.0, res["compute_m"]), 2)
    if role == "rank_unified":
        res = estimate_wave3_rank_minutes(
            offering=offering,
            normal_gib=normal_gib,
            tumor_gib=tumor_gib,
            rna_gib=rna_gib,
            shard_count=shards,
            cross_region=cross_region,
            include_lifecycle_overhead=False,
        )
        return round(max(1.0, res["compute_m"]), 2)
    return round(max(1.0, 10.0 * gfrac), 2)


@dataclass(frozen=True, slots=True)
class DatasetProfile:
    """Measured or declared input characteristics driving dynamic topology selection."""

    normal_dna_gib: float
    tumor_dna_gib: float
    rna_gib: float = 0.0
    assay_kind: AssayKind = "hifi_wgs"
    genome_fraction: float = 1.0
    contig_lengths: Mapping[str, int] = field(default_factory=lambda: dict(GRCH38_CONTIG_LENGTHS))
    contig_weights: Mapping[str, float] = field(default_factory=lambda: dict(CALIBRATED_FUSED_SHARD_WEIGHTS))
    wgs_format: str = "cram"
    size_source: str = "verified"

    def __post_init__(self) -> None:
        _validate_finite_nonnegative("normal_dna_gib", self.normal_dna_gib)
        _validate_finite_nonnegative("tumor_dna_gib", self.tumor_dna_gib)
        _validate_finite_nonnegative("rna_gib", self.rna_gib)
        gfrac = _validate_finite_positive("genome_fraction", self.genome_fraction)
        if gfrac > 1.0:
            raise ValueError(f"genome_fraction must be in (0, 1] (got {self.genome_fraction!r})")
        if self.assay_kind not in VALID_ASSAY_KINDS:
            raise ValueError(f"assay_kind must be one of {VALID_ASSAY_KINDS} (got {self.assay_kind!r})")
        if not self.contig_lengths:
            raise ValueError("contig_lengths must be non-empty")
        for chrom, length in self.contig_lengths.items():
            if not chrom or not isinstance(length, int) or length <= 0:
                raise ValueError(f"Invalid contig length entry: {chrom!r}: {length!r}")
        if self.normal_dna_gib + self.tumor_dna_gib + self.rna_gib <= 0.0:
            raise ValueError("DatasetProfile must have positive total input size")
        if self.normal_dna_gib > 50_000.0 or self.tumor_dna_gib > 50_000.0 or self.rna_gib > 50_000.0:
            raise ValueError("Input size exceeds sanity ceiling of 50 TiB per assay; check byte/GiB units")

    @property
    def effective_normal_gib(self) -> float:
        return self.normal_dna_gib * self.genome_fraction

    @property
    def effective_tumor_gib(self) -> float:
        return self.tumor_dna_gib * self.genome_fraction

    @property
    def effective_dna_gib(self) -> float:
        return self.effective_normal_gib + self.effective_tumor_gib

    @property
    def effective_rna_gib(self) -> float:
        return self.rna_gib * self.genome_fraction

    @property
    def supports_wave1_read_chunking(self) -> bool:
        """Long-read single-end DNA assays split cleanly across alignment VMs with exact parity."""
        return self.assay_kind in ("hifi_wgs", "ont_wgs")


@dataclass(frozen=True, slots=True)
class RegionOfferingCapacity:
    """Live availability, queue forecast, and pricing for one offering in one cloud region."""

    region: str
    offering: MachineOfferingSpec
    available_instances: int
    forecast_wait_minutes: float = 0.0
    is_home_region: bool = False
    disk_hourly_usd: float = GCP_BOOT_DISK_HOURLY_USD
    egress_usd_per_gib: float = DEFAULT_CROSS_REGION_USD_PER_GIB
    scratch_disk_gib: float = DEFAULT_SCRATCH_DISK_GIB

    def __post_init__(self) -> None:
        if not self.region.strip():
            raise ValueError("region must be non-empty")
        if not isinstance(self.available_instances, int) or self.available_instances < 0:
            raise ValueError(f"available_instances must be an int >= 0 (got {self.available_instances!r})")
        _validate_finite_nonnegative("forecast_wait_minutes", self.forecast_wait_minutes)
        _validate_finite_nonnegative("disk_hourly_usd", self.disk_hourly_usd)
        _validate_finite_nonnegative("egress_usd_per_gib", self.egress_usd_per_gib)
        _validate_finite_positive("scratch_disk_gib", self.scratch_disk_gib)
        if self.offering.hourly_usd is None:
            raise ValueError(f"offering {self.offering.name!r} must have a finite hourly_usd rate")
        _validate_finite_nonnegative("offering.hourly_usd", self.offering.hourly_usd)

    @property
    def total_hourly_usd(self) -> float:
        hourly = self.offering.hourly_usd
        assert hourly is not None
        return float(hourly) + float(self.disk_hourly_usd)


@dataclass(frozen=True, slots=True)
class CapacitySnapshot:
    """Provider-agnostic snapshot of available regional compute offerings and quotas."""

    offerings: tuple[RegionOfferingCapacity, ...]
    home_region: str = "us-east1"
    regional_vcpu_limits: Mapping[str, int] = field(default_factory=dict)
    regional_gpu_limits: Mapping[tuple[str, str], int] = field(default_factory=dict)
    controller_hourly_usd: float = DEFAULT_CONTROLLER_HOURLY_USD

    def __post_init__(self) -> None:
        if not self.offerings:
            raise ValueError("CapacitySnapshot.offerings must be non-empty")
        _validate_finite_nonnegative("controller_hourly_usd", self.controller_hourly_usd)

    def max_instances_for(self, cap: RegionOfferingCapacity) -> int:
        """Return effective concurrent instance limit after applying regional vCPU/GPU quotas."""
        limit = cap.available_instances
        vcpu_cap = self.regional_vcpu_limits.get(cap.region)
        if vcpu_cap is not None and cap.offering.vcpus > 0:
            limit = min(limit, max(0, int(vcpu_cap) // int(cap.offering.vcpus)))
        if cap.offering.gpu and cap.offering.gpu_count > 0:
            gpu_cap = self.regional_gpu_limits.get((cap.region, cap.offering.gpu))
            if gpu_cap is not None:
                limit = min(limit, max(0, int(gpu_cap) // int(cap.offering.gpu_count)))
        return max(0, limit)


def default_gcp_capacity_snapshot(
    *,
    home_region: str = "us-east1",
    remote_regions: Sequence[str] = ("us-central1",),
    available_overrides: Mapping[tuple[str, str], int] | None = None,
    forecast_wait_overrides: Mapping[tuple[str, str], float] | None = None,
    regional_vcpu_limits: Mapping[str, int] | None = None,
    regional_gpu_limits: Mapping[tuple[str, str], int] | None = None,
    hourly_usd_overrides: Mapping[str, float] | None = None,
) -> CapacitySnapshot:
    """Construct a standard GCP :class:`CapacitySnapshot` from ``magnetar.cloud`` catalog rates.

    Useful for dry-run planning, preflight estimation, and deterministic testing.
    """
    catalog = {spec.name: spec for spec in gcp_machine_catalog()}
    price_ovr = hourly_usd_overrides or {}
    avail_ovr = available_overrides or {}
    wait_ovr = forecast_wait_overrides or {}

    def _spec(name: str) -> MachineOfferingSpec:
        base = catalog[name]
        if name in price_ovr:
            return replace(base, hourly_usd=float(price_ovr[name]))
        return base

    entries: list[RegionOfferingCapacity] = []
    # Home region CPU + GPU shapes
    home_defaults = {
        "n2d-standard-224": (6, 0.0),
        "c3-standard-176-lssd": (4, 0.0),
        "n2d-standard-128": (8, 0.0),
        "g4-standard-96": (0, 35.0),  # us-east1 Flex-Start commonly forecast >30m
        "g4-standard-48": (0, 35.0),
        "g2-standard-32": (4, 0.0),
    }
    for mtype, (def_cnt, def_wait) in home_defaults.items():
        if mtype not in catalog:
            continue
        cnt = avail_ovr.get((home_region, mtype), def_cnt)
        wait = wait_ovr.get((home_region, mtype), def_wait)
        entries.append(
            RegionOfferingCapacity(
                region=home_region,
                offering=_spec(mtype),
                available_instances=cnt,
                forecast_wait_minutes=wait,
                is_home_region=True,
                egress_usd_per_gib=0.0,
            )
        )

    remote_defaults = {
        "g4-standard-96": (6, 0.5),
        "g4-standard-48": (4, 0.5),
        "a3-highgpu-2g": (6, 1.0),
        "a3-highgpu-1g": (4, 1.0),
        "g2-standard-32": (6, 0.0),
    }
    seen_regions = {home_region}
    for reg in remote_regions:
        if not reg or reg in seen_regions:
            continue
        seen_regions.add(reg)
        for mtype, (def_cnt, def_wait) in remote_defaults.items():
            if mtype not in catalog:
                continue
            # a3-highgpu is only in us-central1 / us-east5 among standard US regions
            if mtype.startswith("a3-") and reg not in ("us-central1", "us-east5", "us-west4"):
                default_c = 0
            else:
                default_c = def_cnt
            cnt = avail_ovr.get((reg, mtype), default_c)
            wait = wait_ovr.get((reg, mtype), def_wait)
            entries.append(
                RegionOfferingCapacity(
                    region=reg,
                    offering=_spec(mtype),
                    available_instances=cnt,
                    forecast_wait_minutes=wait,
                    is_home_region=False,
                    egress_usd_per_gib=DEFAULT_CROSS_REGION_USD_PER_GIB,
                )
            )

    return CapacitySnapshot(
        offerings=tuple(entries),
        home_region=home_region,
        regional_vcpu_limits=dict(regional_vcpu_limits or {}),
        regional_gpu_limits=dict(regional_gpu_limits or {}),
    )


@dataclass(frozen=True, slots=True)
class TopologyObjective:
    """Tradeoff policy and hard anti-blowup envelope for :func:`plan_optimal_topology`."""

    mode: OptimizeMode = "balanced"
    budget_limit_usd: float | None = None
    prior_spend_usd: float = 0.0
    target_minutes: float | None = None
    max_cross_region_gib: float = 512.0
    max_wave1_chunks_per_assay: int = 4
    max_wave2_shards: int = 12
    max_total_vms: int = 24
    allow_wave1_chunking: bool = False
    allow_t4: bool = False
    pinned_gpu: str | None = None
    fixed_wave2_shards: int | None = None
    contingency_factor: float = 1.25
    wave1_timeout_minutes: float = DEFAULT_WAVE1_TIMEOUT_MINUTES
    wave2_timeout_minutes: float = DEFAULT_WAVE2_TIMEOUT_MINUTES
    wave3_timeout_minutes: float = DEFAULT_WAVE3_TIMEOUT_MINUTES
    max_usd_per_minute_saved: float | None = None
    max_cost_inflation_ratio: float | None = None
    max_wall_slowdown_ratio: float | None = None
    min_wall_savings_minutes: float | None = None
    min_relative_wall_savings: float | None = None

    def __post_init__(self) -> None:
        if self.mode not in VALID_OPTIMIZE_MODES:
            raise ValueError(f"mode must be one of {VALID_OPTIMIZE_MODES} (got {self.mode!r})")
        if self.budget_limit_usd is not None:
            _validate_finite_nonnegative("budget_limit_usd", self.budget_limit_usd)
        _validate_finite_nonnegative("prior_spend_usd", self.prior_spend_usd)
        if self.target_minutes is not None:
            _validate_finite_positive("target_minutes", self.target_minutes)
        _validate_finite_nonnegative("max_cross_region_gib", self.max_cross_region_gib)
        if self.max_wave1_chunks_per_assay < 1:
            raise ValueError("max_wave1_chunks_per_assay must be >= 1")
        if self.max_wave2_shards < 1:
            raise ValueError("max_wave2_shards must be >= 1")
        if self.max_total_vms < 1:
            raise ValueError("max_total_vms must be >= 1")
        if self.fixed_wave2_shards is not None and self.fixed_wave2_shards < 1:
            raise ValueError("fixed_wave2_shards must be >= 1")
        _validate_finite_positive("contingency_factor", self.contingency_factor)
        if self.contingency_factor < 1.0:
            raise ValueError("contingency_factor must be >= 1.0")

    def resolved_max_usd_per_min(self) -> float:
        return (
            float(self.max_usd_per_minute_saved)
            if self.max_usd_per_minute_saved is not None
            else OPTIMIZE_MODE_DEFAULTS[self.mode]["max_usd_per_minute_saved"]
        )

    def resolved_max_cost_inflation(self) -> float:
        return (
            float(self.max_cost_inflation_ratio)
            if self.max_cost_inflation_ratio is not None
            else OPTIMIZE_MODE_DEFAULTS[self.mode]["max_cost_inflation_ratio"]
        )

    def resolved_max_wall_slowdown(self) -> float:
        return (
            float(self.max_wall_slowdown_ratio)
            if self.max_wall_slowdown_ratio is not None
            else OPTIMIZE_MODE_DEFAULTS[self.mode]["max_wall_slowdown_ratio"]
        )

    def resolved_min_wall_savings(self) -> float:
        return (
            float(self.min_wall_savings_minutes)
            if self.min_wall_savings_minutes is not None
            else OPTIMIZE_MODE_DEFAULTS[self.mode]["min_wall_savings_minutes"]
        )

    def resolved_min_relative_savings(self) -> float:
        return (
            float(self.min_relative_wall_savings)
            if self.min_relative_wall_savings is not None
            else OPTIMIZE_MODE_DEFAULTS[self.mode]["min_relative_wall_savings"]
        )


@dataclass(frozen=True, slots=True)
class ShardPlacementPlan:
    """Placement assignment of one or more Wave 2 shards onto a regional offering."""

    region: str
    machine_type: str
    gpu: str | None
    gpu_count: int
    vcpus: int
    shard_count: int
    hourly_usd: float


@dataclass(frozen=True, slots=True)
class CandidatePlanSummary:
    """Fully evaluated execution topology candidate with timing, cost, and feasibility metadata."""

    wave1_chunks_per_dna: int
    wave1_region: str
    wave1_machine: str
    wave2_shards: int
    wave2_assignments: tuple[ShardPlacementPlan, ...]
    wave3_region: str
    wave3_machine: str
    wave1_dna_minutes: float
    wave1_rna_minutes: float
    wave2_minutes: float
    wave3_minutes: float
    wall_minutes: float
    wave1_cost_usd: float
    wave2_cost_usd: float
    wave3_cost_usd: float
    egress_cost_usd: float
    controller_cost_usd: float
    expected_cost_usd: float
    worst_case_cost_usd: float
    egress_gib: float
    total_vms: int
    peak_vms: int
    bottleneck_wave: str
    feasible: bool = True
    rejection_reason: str | None = None

    def label(self) -> str:
        w2_desc = " + ".join(
            f"{a.shard_count}x{a.machine_type}@{a.region}" for a in self.wave2_assignments
        )
        return (
            f"W1={self.wave1_chunks_per_dna}x{self.wave1_machine} "
            f"W2({self.wave2_shards})=[{w2_desc}] "
            f"W3={self.wave3_machine}@{self.wave3_region}"
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "wave1_chunks_per_dna": self.wave1_chunks_per_dna,
            "wave1_region": self.wave1_region,
            "wave1_machine": self.wave1_machine,
            "wave2_shards": self.wave2_shards,
            "wave2_assignments": [
                {
                    "region": a.region,
                    "machine_type": a.machine_type,
                    "gpu": a.gpu,
                    "gpu_count": a.gpu_count,
                    "vcpus": a.vcpus,
                    "shard_count": a.shard_count,
                    "hourly_usd": a.hourly_usd,
                }
                for a in self.wave2_assignments
            ],
            "wave3_region": self.wave3_region,
            "wave3_machine": self.wave3_machine,
            "wave1_dna_minutes": self.wave1_dna_minutes,
            "wave1_rna_minutes": self.wave1_rna_minutes,
            "wave2_minutes": self.wave2_minutes,
            "wave3_minutes": self.wave3_minutes,
            "wall_minutes": self.wall_minutes,
            "wave1_cost_usd": self.wave1_cost_usd,
            "wave2_cost_usd": self.wave2_cost_usd,
            "wave3_cost_usd": self.wave3_cost_usd,
            "egress_cost_usd": self.egress_cost_usd,
            "controller_cost_usd": self.controller_cost_usd,
            "expected_cost_usd": self.expected_cost_usd,
            "worst_case_cost_usd": self.worst_case_cost_usd,
            "egress_gib": self.egress_gib,
            "total_vms": self.total_vms,
            "peak_vms": self.peak_vms,
            "bottleneck_wave": self.bottleneck_wave,
            "feasible": self.feasible,
            "rejection_reason": self.rejection_reason,
        }


@dataclass(frozen=True, slots=True)
class TopologyPlan:
    """Selected optimal execution topology plus its Pareto frontier and applied guardrails."""

    selected: CandidatePlanSummary
    pareto_frontier: tuple[CandidatePlanSummary, ...]
    mode: OptimizeMode
    candidates_evaluated: int
    candidates_feasible: int
    guardrails_applied: tuple[str, ...]
    rationale: str

    @property
    def wave1_chunks_per_dna(self) -> int:
        return self.selected.wave1_chunks_per_dna

    @property
    def wave2_shards(self) -> int:
        return self.selected.wave2_shards

    @property
    def estimated_wall_minutes(self) -> float:
        return self.selected.wall_minutes

    @property
    def estimated_cost_usd(self) -> float:
        return self.selected.expected_cost_usd

    @property
    def worst_case_cost_usd(self) -> float:
        return self.selected.worst_case_cost_usd

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": TOPOLOGY_PLAN_SCHEMA,
            "mode": self.mode,
            "selected": self.selected.to_dict(),
            "pareto_frontier": [c.to_dict() for c in self.pareto_frontier],
            "candidates_evaluated": self.candidates_evaluated,
            "candidates_feasible": self.candidates_feasible,
            "guardrails_applied": list(self.guardrails_applied),
            "rationale": self.rationale,
        }


def extract_pareto_frontier(candidates: Sequence[CandidatePlanSummary]) -> tuple[CandidatePlanSummary, ...]:
    """Return strictly non-dominated feasible candidates ordered from cheapest to fastest."""
    feasible = [c for c in candidates if c.feasible]
    if not feasible:
        return ()
    ordered = sorted(
        feasible,
        key=lambda c: (round(c.expected_cost_usd, 4), round(c.wall_minutes, 4), c.total_vms, c.wave2_shards),
    )
    frontier: list[CandidatePlanSummary] = []
    best_wall = math.inf
    for cand in ordered:
        if cand.wall_minutes < best_wall - 1e-6:
            frontier.append(cand)
            best_wall = cand.wall_minutes
    return tuple(frontier)


def evaluate_topology_candidate(
    dataset: DatasetProfile,
    *,
    wave1_cap: RegionOfferingCapacity,
    wave1_chunks_per_dna: int,
    wave2_caps_and_counts: Sequence[tuple[RegionOfferingCapacity, int]],
    wave3_cap: RegionOfferingCapacity,
    objective: TopologyObjective,
    controller_hourly_usd: float = DEFAULT_CONTROLLER_HOURLY_USD,
    timeout_headroom: float = 0.70,
    capacity: CapacitySnapshot | None = None,
) -> CandidatePlanSummary:
    """Evaluate exact critical-path wall clock, all-in USD, egress, and feasibility for one topology."""
    n_chunks = max(1, int(wave1_chunks_per_dna))
    total_shards = sum(int(cnt) for _, cnt in wave2_caps_and_counts)
    has_rna = dataset.effective_rna_gib > 0.0
    has_dna = dataset.effective_dna_gib > 0.0

    # 1. Wave 1 wall & cost
    w1_norm = (
        estimate_wave1_assay_minutes(
            "normal",
            offering=wave1_cap.offering,
            data_gib=dataset.effective_normal_gib,
            chunk_count=n_chunks,
            shard_count=max(1, total_shards),
        )
        if dataset.effective_normal_gib > 0.0
        else {"wall_m": 0.0, "compute_m": 0.0, "total_billed_vm_minutes": 0.0}
    )
    w1_tum = (
        estimate_wave1_assay_minutes(
            "tumor",
            offering=wave1_cap.offering,
            data_gib=dataset.effective_tumor_gib,
            chunk_count=n_chunks,
            shard_count=max(1, total_shards),
        )
        if dataset.effective_tumor_gib > 0.0
        else {"wall_m": 0.0, "compute_m": 0.0, "total_billed_vm_minutes": 0.0}
    )
    w1_rna = (
        estimate_wave1_assay_minutes(
            "rna",
            offering=wave1_cap.offering,
            data_gib=dataset.effective_rna_gib,
            chunk_count=1,
            shard_count=max(1, total_shards),
        )
        if has_rna
        else {"wall_m": 0.0, "compute_m": 0.0, "total_billed_vm_minutes": 0.0}
    )

    w1_dna_m = max(w1_norm["wall_m"], w1_tum["wall_m"])
    w1_rna_m = w1_rna["wall_m"]
    w1_billed_vm_m = (
        w1_norm["total_billed_vm_minutes"]
        + w1_tum["total_billed_vm_minutes"]
        + w1_rna["total_billed_vm_minutes"]
    )
    w1_cost_usd = (w1_billed_vm_m / 60.0) * wave1_cap.total_hourly_usd
    w1_vms = (
        (n_chunks if dataset.effective_normal_gib > 0.0 else 0)
        + (n_chunks if dataset.effective_tumor_gib > 0.0 else 0)
        + (1 if has_rna else 0)
    )
    w1_avail = capacity.max_instances_for(wave1_cap) if capacity else wave1_cap.available_instances
    # If single-chunk Wave 1 has fewer concurrent CPU slots than assays (e.g. 2 slots for N+T+RNA),
    # serialize the overflow assay instead of rejecting; multi-chunk Wave 1 strictly requires full concurrency.
    if n_chunks == 1 and 0 < w1_avail < w1_vms:
        assays_m = sorted(
            [m for m in (w1_norm["wall_m"], w1_tum["wall_m"], w1_rna["wall_m"]) if m > 0.0],
            reverse=True,
        )
        slot_finish = [0.0] * w1_avail
        for dur in assays_m:
            idx_min = min(range(w1_avail), key=lambda i: slot_finish[i])
            slot_finish[idx_min] += dur
        serialized_w1_m = max(slot_finish)
        w1_dna_m = serialized_w1_m
        w1_rna_m = serialized_w1_m

    # 2. Wave 2 whole-chromosome shard weights & heterogeneous assignment (heaviest shards -> fastest GPUs)
    shards = whole_chromosome_shards(
        max(1, total_shards),
        contig_lengths=dict(dataset.contig_lengths),
        contig_weights=dict(dataset.contig_weights),
    )
    total_w = sum(s.estimated_weight for s in shards) or 1.0
    shard_fracs = sorted((s.estimated_weight / total_w for s in shards), reverse=True)

    # Expand Wave 2 slots ordered fastest-first (lower single-shard wall for reference 18 GiB shard).
    expanded_slots: list[RegionOfferingCapacity] = []
    for cap, cnt in wave2_caps_and_counts:
        expanded_slots.extend([cap] * int(cnt))
    expanded_slots.sort(
        key=lambda c: roofline_call_phase_shard_minutes(
            offering=c.offering,
            normal_shard_gib=9.0,
            tumor_shard_gib=9.0,
            cross_region=not c.is_home_region,
            forecast_wait_minutes=c.forecast_wait_minutes,
            wgs_format=dataset.wgs_format,
        )["wall_m"]
    )

    w2_max_wall_m = 0.0
    w2_max_compute_m = 0.0
    w2_cost_usd = 0.0
    egress_gib = 0.0
    egress_usd = 0.0
    fmt_scale = 0.29 if str(dataset.wgs_format or "cram").strip().lower() == "cram" else 1.05
    max_shard_scratch_gib = 0.0

    for frac, cap in zip(shard_fracs, expanded_slots, strict=True):
        n_sh = dataset.effective_normal_gib * frac
        t_sh = dataset.effective_tumor_gib * frac
        # Prewarming hides boot when Wave 1 DNA runs >= 10 min and queue wait is short.
        prewarmed = w1_dna_m >= 10.0 and cap.forecast_wait_minutes <= 5.0
        sh_est = roofline_call_phase_shard_minutes(
            offering=cap.offering,
            normal_shard_gib=n_sh,
            tumor_shard_gib=t_sh,
            cross_region=not cap.is_home_region,
            prewarmed=prewarmed,
            forecast_wait_minutes=cap.forecast_wait_minutes,
            wgs_format=dataset.wgs_format,
        )
        w2_max_wall_m = max(w2_max_wall_m, sh_est["wall_m"])
        w2_max_compute_m = max(w2_max_compute_m, sh_est["compute_m"])
        w2_cost_usd += (sh_est["billed_m"] / 60.0) * cap.total_hourly_usd
        # Working set on scratch disk: decoded BAMs + phased BAMs + temp sort (~2.4x shard DNA).
        max_shard_scratch_gib = max(max_shard_scratch_gib, (n_sh + t_sh) * 2.4 + 25.0)
        if not cap.is_home_region:
            sh_egress = (n_sh + t_sh) * fmt_scale
            egress_gib += sh_egress
            egress_usd += sh_egress * cap.egress_usd_per_gib

    # 3. Wave 3 rank_unified
    w3_cross = not wave3_cap.is_home_region
    w3_prewarmed = max(w1_dna_m + w2_max_wall_m, w1_rna_m) >= 12.0 and wave3_cap.forecast_wait_minutes <= 5.0
    w3_est = estimate_wave3_rank_minutes(
        offering=wave3_cap.offering,
        normal_gib=dataset.effective_normal_gib,
        tumor_gib=dataset.effective_tumor_gib,
        rna_gib=dataset.effective_rna_gib,
        shard_count=max(1, total_shards),
        cross_region=w3_cross,
        prewarmed=w3_prewarmed,
        forecast_wait_minutes=wave3_cap.forecast_wait_minutes,
    )
    w3_wall_m = w3_est["wall_m"]
    w3_cost_usd = (w3_est["billed_m"] / 60.0) * wave3_cap.total_hourly_usd
    if w3_cross:
        w3_egress = dataset.effective_rna_gib * 0.48 + dataset.effective_dna_gib * 0.062
        egress_gib += w3_egress
        egress_usd += w3_egress * wave3_cap.egress_usd_per_gib

    # 4. Critical path & totals
    dna_branch_m = w1_dna_m + w2_max_wall_m
    pre_w3_m = max(dna_branch_m, w1_rna_m)
    wall_m = pre_w3_m + w3_wall_m

    if w1_rna_m > dna_branch_m:
        bottleneck = "wave1_rna"
    elif w1_dna_m >= w2_max_wall_m and w1_dna_m >= w3_wall_m:
        bottleneck = "wave1_dna"
    elif w2_max_wall_m >= w3_wall_m:
        bottleneck = "wave2_call_phase"
    else:
        bottleneck = "wave3_rank"

    controller_cost_usd = ((wall_m + 6.0) / 60.0) * controller_hourly_usd
    storage_ops_usd = max(0.05, 0.002 * (dataset.effective_dna_gib + dataset.effective_rna_gib))
    egress_total_usd = egress_usd + storage_ops_usd
    expected_cost_usd = (
        w1_cost_usd + w2_cost_usd + w3_cost_usd + egress_total_usd + controller_cost_usd + objective.prior_spend_usd
    )
    worst_case_cost_usd = objective.prior_spend_usd + (expected_cost_usd - objective.prior_spend_usd) * objective.contingency_factor

    total_vms = w1_vms + total_shards + 1
    peak_vms = max(min(w1_vms, max(1, w1_avail)), total_shards, 1)

    # 5. Hard feasibility guardrails (G2, G5, G6, G7)
    rejection: str | None = None
    if total_vms > objective.max_total_vms:
        rejection = f"total_vms={total_vms} exceeds max_total_vms={objective.max_total_vms}"
    elif has_dna and total_shards > len(dataset.contig_lengths):
        rejection = f"wave2_shards={total_shards} exceeds contig count={len(dataset.contig_lengths)}"
    elif w1_avail < 1 or (n_chunks > 1 and w1_vms > w1_avail):
        rejection = f"wave1_vms={w1_vms} exceeds available {wave1_cap.offering.name} in {wave1_cap.region}"
    elif any(
        cnt > (capacity.max_instances_for(cap) if capacity else cap.available_instances)
        for cap, cnt in wave2_caps_and_counts
    ):
        rejection = "wave2 shard count exceeds regional offering availability/quota"
    elif (capacity.max_instances_for(wave3_cap) if capacity else wave3_cap.available_instances) < 1:
        rejection = f"wave3 {wave3_cap.offering.name} unavailable in {wave3_cap.region}"
    elif max(w1_norm["compute_m"], w1_tum["compute_m"], w1_rna["compute_m"]) > timeout_headroom * objective.wave1_timeout_minutes:
        rejection = f"wave1 compute exceeds {timeout_headroom:.0%} of {objective.wave1_timeout_minutes}m timeout"
    elif w2_max_compute_m > timeout_headroom * objective.wave2_timeout_minutes:
        rejection = f"wave2 shard compute {w2_max_compute_m:.1f}m exceeds {timeout_headroom:.0%} of {objective.wave2_timeout_minutes}m timeout"
    elif w3_est["compute_m"] > timeout_headroom * objective.wave3_timeout_minutes:
        rejection = f"wave3 compute {w3_est['compute_m']:.1f}m exceeds {timeout_headroom:.0%} of {objective.wave3_timeout_minutes}m timeout"
    elif any(max_shard_scratch_gib > 0.85 * cap.scratch_disk_gib for cap, _ in wave2_caps_and_counts):
        rejection = f"shard scratch working set {max_shard_scratch_gib:.0f} GiB exceeds 85% disk ceiling"
    elif egress_gib > objective.max_cross_region_gib + 1e-6:
        rejection = f"egress {egress_gib:.1f} GiB exceeds max_cross_region_gib={objective.max_cross_region_gib:.1f}"
    elif (
        objective.budget_limit_usd is not None
        and objective.budget_limit_usd > 0.0
        and worst_case_cost_usd > objective.budget_limit_usd + 1e-6
    ):
        rejection = (
            f"worst_case_cost_usd=${worst_case_cost_usd:.2f} exceeds "
            f"budget_limit_usd=${objective.budget_limit_usd:.2f}"
        )

    # Check aggregate regional GPU/vCPU limits across heterogeneous Wave 2 entries in the same region.
    if rejection is None and capacity is not None:
        reg_vcpus: dict[str, int] = {}
        reg_gpus: dict[tuple[str, str], int] = {}
        for cap, cnt in wave2_caps_and_counts:
            reg_vcpus[cap.region] = reg_vcpus.get(cap.region, 0) + cnt * cap.offering.vcpus
            if cap.offering.gpu:
                key = (cap.region, cap.offering.gpu)
                reg_gpus[key] = reg_gpus.get(key, 0) + cnt * cap.offering.gpu_count
        for reg, used_vcpus in reg_vcpus.items():
            lim = capacity.regional_vcpu_limits.get(reg)
            if lim is not None and used_vcpus > lim:
                rejection = f"wave2 vCPUs {used_vcpus} exceeds {reg} limit {lim}"
                break
        if rejection is None:
            for (reg, gpu), used_gpus in reg_gpus.items():
                lim = capacity.regional_gpu_limits.get((reg, gpu))
                if lim is not None and used_gpus > lim:
                    rejection = f"wave2 {gpu} count {used_gpus} exceeds {reg} limit {lim}"
                    break

    assignments = tuple(
        ShardPlacementPlan(
            region=cap.region,
            machine_type=cap.offering.name,
            gpu=cap.offering.gpu,
            gpu_count=cap.offering.gpu_count,
            vcpus=cap.offering.vcpus,
            shard_count=int(cnt),
            hourly_usd=round(cap.total_hourly_usd, 4),
        )
        for cap, cnt in wave2_caps_and_counts
        if int(cnt) > 0
    )

    return CandidatePlanSummary(
        wave1_chunks_per_dna=n_chunks,
        wave1_region=wave1_cap.region,
        wave1_machine=wave1_cap.offering.name,
        wave2_shards=total_shards,
        wave2_assignments=assignments,
        wave3_region=wave3_cap.region,
        wave3_machine=wave3_cap.offering.name,
        wave1_dna_minutes=round(w1_dna_m, 2),
        wave1_rna_minutes=round(w1_rna_m, 2),
        wave2_minutes=round(w2_max_wall_m, 2),
        wave3_minutes=round(w3_wall_m, 2),
        wall_minutes=round(wall_m, 2),
        wave1_cost_usd=round(w1_cost_usd, 2),
        wave2_cost_usd=round(w2_cost_usd, 2),
        wave3_cost_usd=round(w3_cost_usd, 2),
        egress_cost_usd=round(egress_total_usd, 2),
        controller_cost_usd=round(controller_cost_usd, 2),
        expected_cost_usd=round(expected_cost_usd, 2),
        worst_case_cost_usd=round(worst_case_cost_usd, 2),
        egress_gib=round(egress_gib, 2),
        total_vms=total_vms,
        peak_vms=peak_vms,
        bottleneck_wave=bottleneck,
        feasible=rejection is None,
        rejection_reason=rejection,
    )


def select_from_pareto_frontier(
    frontier: tuple[CandidatePlanSummary, ...],
    objective: TopologyObjective,
) -> tuple[CandidatePlanSummary, tuple[str, ...]]:
    """Select the winning Pareto candidate under anti-blowup cost/wall/marginal guardrails."""
    guardrails: list[str] = []
    min_cost = min(c.expected_cost_usd for c in frontier)
    min_wall = min(c.wall_minutes for c in frontier)

    max_cost_allowed = min_cost * objective.resolved_max_cost_inflation()
    max_wall_allowed = min_wall * objective.resolved_max_wall_slowdown()

    # Step 1: Apply G2 (no latency blowup) & G3 (no cost explosion) envelope.
    in_envelope = [
        c
        for c in frontier
        if c.expected_cost_usd <= max_cost_allowed + 1e-6 and c.wall_minutes <= max_wall_allowed + 1e-6
    ]
    if not in_envelope:
        # Extreme price/speed spread: honor wall cap for speed mode, cost cap for cost mode,
        # or minimum Euclidean normalized regret for balanced mode — always strictly on Pareto frontier.
        guardrails.append("envelope_relaxed_to_pareto")
        if objective.mode == "cost":
            in_envelope = [frontier[0]]
        elif objective.mode == "speed":
            in_envelope = [frontier[-1]]
        else:
            best = min(
                frontier,
                key=lambda c: (c.expected_cost_usd / max(min_cost, 0.01)) + (c.wall_minutes / max(min_wall, 0.1)),
            )
            in_envelope = [best]

    # Step 2: Explicit target_minutes override (cheapest Pareto point meeting target).
    if objective.target_minutes is not None:
        meeting = [c for c in frontier if c.wall_minutes <= objective.target_minutes + 1e-6]
        if meeting:
            guardrails.append(f"target_minutes_met:{objective.target_minutes:g}m")
            return meeting[0], tuple(guardrails)
        guardrails.append(f"target_minutes_unachievable:{objective.target_minutes:g}m")
        return frontier[-1], tuple(guardrails)

    # Step 3: Walk envelope cheapest -> fastest applying G1 marginal efficiency gate.
    max_usd_per_min = objective.resolved_max_usd_per_min()
    min_saved = objective.resolved_min_wall_savings()
    min_rel = objective.resolved_min_relative_savings()

    current = in_envelope[0]
    if current.expected_cost_usd > min_cost + 1e-6:
        guardrails.append("slowdown_ceiling_lifted_floor")

    idx = 0
    while idx < len(in_envelope) - 1:
        best_next_idx: int | None = None
        best_next_rate = math.inf
        for nxt_i in range(idx + 1, len(in_envelope)):
            nxt = in_envelope[nxt_i]
            saved = current.wall_minutes - nxt.wall_minutes
            if saved <= 1e-6:
                continue
            rel_saved = saved / max(current.wall_minutes, 1e-6)
            if saved < min_saved and rel_saved < min_rel:
                continue
            delta_usd = max(0.0, nxt.expected_cost_usd - current.expected_cost_usd)
            rate = delta_usd / saved
            # Also enforce marginal efficiency on the final step (prev -> nxt) so lookahead
            # cannot bundle a wasteful tail onto an earlier bargain.
            prev = in_envelope[nxt_i - 1]
            tail_saved = prev.wall_minutes - nxt.wall_minutes
            tail_delta = max(0.0, nxt.expected_cost_usd - prev.expected_cost_usd)
            tail_rate = (tail_delta / tail_saved) if tail_saved > 1e-6 else math.inf
            if (
                rate <= max_usd_per_min + 1e-9
                and tail_rate <= max_usd_per_min + 1e-9
                and (
                    rate < best_next_rate - 1e-9
                    or (abs(rate - best_next_rate) <= 1e-9 and best_next_idx is None)
                )
            ):
                best_next_rate = rate
                best_next_idx = nxt_i
        if best_next_idx is None:
            guardrails.append(f"marginal_efficiency_stop:${max_usd_per_min:.2f}/min")
            break
        current = in_envelope[best_next_idx]
        idx = best_next_idx

    return current, tuple(guardrails)


def plan_optimal_topology(
    dataset: DatasetProfile,
    capacity: CapacitySnapshot,
    objective: TopologyObjective | None = None,
) -> TopologyPlan:
    """Select the Pareto-optimal Wave 1/2/3 topology for ``dataset`` under live ``capacity``.

    Enumerates a finite, deterministic discrete search space (typically 20–180 candidates,
    completing in <5 ms) across Wave 1 CPU chunk counts, Wave 2 whole-chromosome shard
    counts and GPU offering mixes (both homogeneous and heterogeneous), and Wave 3 GPU
    offerings, enforcing hard timeout, disk, quota, egress, budget, and anti-blowup bounds.

    Parameters
    ----------
    dataset : DatasetProfile
        Measured input sizes, assay modality, and target contig set.
    capacity : CapacitySnapshot
        Available regional offerings, queue wait forecasts, pricing, and quotas.
    objective : TopologyObjective, optional
        Optimization mode (``"balanced"`` default) and safety bounds.

    Returns
    -------
    TopologyPlan
        Selected topology, Pareto frontier, applied guardrails, and human-readable rationale.
    """
    obj = objective or TopologyObjective()
    guardrails: list[str] = []
    if dataset.size_source != "verified":
        guardrails.append(f"size_source:{dataset.size_source}")

    # 1. Eligible Wave 1 CPU offerings (home region only to avoid egressing 100+ GiB raw reads).
    w1_caps = [
        c
        for c in capacity.offerings
        if c.is_home_region
        and c.offering.gpu is None
        and c.offering.vcpus >= 32
        and c.offering.memory_gb >= 128
        and capacity.max_instances_for(c) >= 1
    ]
    if not w1_caps:
        raise NoFeasibleTopologyError(
            f"No eligible CPU offering available in home region {capacity.home_region!r} for Wave 1 alignment"
        )
    # Keep top 2 distinct home CPU offerings (e.g. n2d-standard-224 + c3-standard-176-lssd / n2d-standard-128).
    w1_caps.sort(key=lambda c: (-c.offering.vcpus, c.total_hourly_usd))
    w1_caps = w1_caps[:2]

    # 2. Eligible Wave 2 GPU offerings (across home and allowed remote regions).
    pinned = obj.pinned_gpu.upper() if obj.pinned_gpu and obj.pinned_gpu.lower() != "auto" else None
    w2_gpu_caps = [
        c
        for c in capacity.offerings
        if c.offering.gpu is not None
        and c.offering.gpu_count >= 1
        and capacity.max_instances_for(c) >= 1
        and (obj.allow_t4 or c.offering.gpu != "T4")
        and (pinned is None or c.offering.gpu.upper() == pinned)
    ]
    if not w2_gpu_caps:
        raise NoFeasibleTopologyError(
            f"No eligible GPU offering available for Wave 2 calling (pinned_gpu={pinned!r}, allow_t4={obj.allow_t4})"
        )

    # Order Wave 2 GPU offerings by single-shard speed then price/performance.
    w2_gpu_caps.sort(
        key=lambda c: (
            roofline_call_phase_shard_minutes(
                offering=c.offering,
                normal_shard_gib=9.0,
                tumor_shard_gib=9.0,
                cross_region=not c.is_home_region,
                forecast_wait_minutes=c.forecast_wait_minutes,
                wgs_format=dataset.wgs_format,
            )["wall_m"],
            c.total_hourly_usd,
        )
    )

    # 3. Eligible Wave 3 GPU offerings (prefer 1-GPU right-sized hosts, then fastest available).
    w3_gpu_caps = [
        c
        for c in capacity.offerings
        if c.offering.gpu is not None
        and c.offering.gpu_count >= 1
        and capacity.max_instances_for(c) >= 1
        and (obj.allow_t4 or c.offering.gpu != "T4")
        and (pinned is None or c.offering.gpu.upper() == pinned)
    ]
    w3_gpu_caps.sort(
        key=lambda c: (
            estimate_wave3_rank_minutes(
                offering=c.offering,
                normal_gib=dataset.effective_normal_gib,
                tumor_gib=dataset.effective_tumor_gib,
                rna_gib=dataset.effective_rna_gib,
                shard_count=min(6, len(dataset.contig_lengths)),
                cross_region=not c.is_home_region,
                forecast_wait_minutes=c.forecast_wait_minutes,
            )["wall_m"]
            * (1.0 + 0.04 * c.total_hourly_usd),
            c.total_hourly_usd,
        )
    )
    # Keep top 2 Wave 3 choices (e.g. home/remote G4-48 + fastest fallback like a3-highgpu-1g or g2-standard-32).
    best_w3_caps: list[RegionOfferingCapacity] = []
    seen_w3: set[tuple[str, str]] = set()
    for c in w3_gpu_caps:
        key = (c.region, c.offering.name)
        if key not in seen_w3:
            seen_w3.add(key)
            best_w3_caps.append(c)
        if len(best_w3_caps) >= 3:
            break
    # Also ensure home-region Wave 3 option is included when egress cap is tight.
    for c in w3_gpu_caps:
        if c.is_home_region and (c.region, c.offering.name) not in seen_w3:
            best_w3_caps.append(c)
            break

    # 4. Enumerate candidate Wave 1 chunk counts and Wave 2 shard counts / mixes.
    max_contigs = len(dataset.contig_lengths)
    if obj.fixed_wave2_shards is not None:
        shard_choices = [min(obj.fixed_wave2_shards, max_contigs)]
        guardrails.append(f"fixed_wave2_shards:{shard_choices[0]}")
    else:
        cap_s = min(obj.max_wave2_shards, max_contigs)
        # Include 1, 2, 3, 4, 6, 8, 10, 12 (plus any exact available GPU count <= cap_s so partial
        # stockouts like 3 or 5 Blackwells are always evaluated directly!).
        s_set = {s for s in (1, 2, 3, 4, 5, 6, 8, 10, 12) if 1 <= s <= cap_s}
        for c in w2_gpu_caps:
            avail_c = capacity.max_instances_for(c)
            if 1 <= avail_c <= cap_s:
                s_set.add(avail_c)
        shard_choices = sorted(s_set)

    can_chunk_w1 = (
        obj.allow_wave1_chunking
        and dataset.supports_wave1_read_chunking
        and dataset.size_source == "verified"
    )
    chunk_choices = (
        list(range(1, obj.max_wave1_chunks_per_assay + 1)) if can_chunk_w1 else [1]
    )

    def _enumerate(timeout_headroom: float) -> list[CandidatePlanSummary]:
        evaluated: list[CandidatePlanSummary] = []
        # Build unique Wave 2 mix tuples for each shard count S.
        w2_mixes_by_s: dict[int, list[tuple[tuple[RegionOfferingCapacity, int], ...]]] = {}
        for s in shard_choices:
            mixes: list[tuple[tuple[RegionOfferingCapacity, int], ...]] = []
            # Homogeneous mixes across each viable offering
            for cap in w2_gpu_caps:
                if capacity.max_instances_for(cap) >= s:
                    mixes.append(((cap, s),))
            # Heterogeneous 2-offering spillover mixes (use all available primary fast GPUs + fill remainder)
            if len(w2_gpu_caps) >= 2 and s >= 2:
                primary = w2_gpu_caps[0]
                p_avail = capacity.max_instances_for(primary)
                if 0 < p_avail < s:
                    rem = s - p_avail
                    for sec in w2_gpu_caps[1:4]:
                        if capacity.max_instances_for(sec) >= rem:
                            mixes.append(((primary, p_avail), (sec, rem)))
            w2_mixes_by_s[s] = mixes

        for w1_cap in w1_caps:
            w1_avail = capacity.max_instances_for(w1_cap)
            for n_chunks in chunk_choices:
                needed_w1 = (
                    (n_chunks if dataset.effective_normal_gib > 0.0 else 0)
                    + (n_chunks if dataset.effective_tumor_gib > 0.0 else 0)
                    + (1 if dataset.effective_rna_gib > 0.0 else 0)
                )
                if n_chunks > 1 and needed_w1 > w1_avail:
                    continue
                for s in shard_choices:
                    for mix in w2_mixes_by_s[s]:
                        # Match Wave 3 region to Wave 2 region when possible, plus best Wave 3 overall.
                        w2_regions = {cap.region for cap, _ in mix}
                        w3_candidates = [
                            c for c in best_w3_caps if c.region in w2_regions or c.is_home_region
                        ] or best_w3_caps[:1]
                        for w3_cap in w3_candidates[:2]:
                            evaluated.append(
                                evaluate_topology_candidate(
                                    dataset,
                                    wave1_cap=w1_cap,
                                    wave1_chunks_per_dna=n_chunks,
                                    wave2_caps_and_counts=mix,
                                    wave3_cap=w3_cap,
                                    objective=obj,
                                    controller_hourly_usd=capacity.controller_hourly_usd,
                                    timeout_headroom=timeout_headroom,
                                    capacity=capacity,
                                )
                            )
        return evaluated

    all_candidates = _enumerate(timeout_headroom=0.70)
    feasible = [c for c in all_candidates if c.feasible]
    if not feasible:
        # Retry once with relaxed 95% timeout headroom before diagnosing failure cause.
        relaxed = _enumerate(timeout_headroom=0.95)
        feasible_relaxed = [c for c in relaxed if c.feasible]
        if feasible_relaxed:
            all_candidates = relaxed
            feasible = feasible_relaxed
            guardrails.append("relaxed_timeout_headroom_to_95pct")
        else:
            # Distinguish BudgetExceededError from pure quota/egress/timeout infeasibility.
            if obj.budget_limit_usd is not None and obj.budget_limit_usd > 0.0:
                no_budget_feasible = [
                    c
                    for c in relaxed
                    if c.rejection_reason is not None and c.rejection_reason.startswith("worst_case_cost_usd=")
                ]
                if no_budget_feasible:
                    min_worst = min(c.worst_case_cost_usd for c in no_budget_feasible)
                    min_exp = min(c.expected_cost_usd for c in no_budget_feasible)
                    raise BudgetExceededError(
                        f"Minimum feasible topology requires ${min_worst:.2f} worst-case "
                        f"(${min_exp:.2f} expected), exceeding budget_limit_usd=${obj.budget_limit_usd:.2f}",
                        min_feasible_cost_usd=min_worst,
                        budget_limit_usd=obj.budget_limit_usd,
                    )
            reasons = sorted({c.rejection_reason for c in relaxed if c.rejection_reason})[:4]
            raise NoFeasibleTopologyError(
                f"No feasible topology found across {len(relaxed)} candidate(s); "
                f"sample rejections: {'; '.join(reasons) or 'none'}"
            )

    frontier = extract_pareto_frontier(feasible)
    selected, sel_guardrails = select_from_pareto_frontier(frontier, obj)
    all_guardrails = (*guardrails, *sel_guardrails)

    min_cost_plan = frontier[0]
    fastest_plan = frontier[-1]
    rationale = (
        f"mode={obj.mode}: chose {selected.label()} "
        f"(est {selected.wall_minutes:.1f}m wall, ${selected.expected_cost_usd:.2f} expected / "
        f"${selected.worst_case_cost_usd:.2f} w/ contingency, bottleneck={selected.bottleneck_wave}) "
        f"from {len(frontier)} Pareto point(s) spanning "
        f"[cheapest: ${min_cost_plan.expected_cost_usd:.2f} / {min_cost_plan.wall_minutes:.1f}m, "
        f"fastest: ${fastest_plan.expected_cost_usd:.2f} / {fastest_plan.wall_minutes:.1f}m]."
    )

    return TopologyPlan(
        selected=selected,
        pareto_frontier=frontier,
        mode=obj.mode,
        candidates_evaluated=len(all_candidates),
        candidates_feasible=len(feasible),
        guardrails_applied=all_guardrails,
        rationale=rationale,
    )


def format_topology_plan_table(plan: TopologyPlan) -> str:
    """Format a compact human-readable summary of ``plan`` and its Pareto frontier."""
    lines = [
        f"Topology plan ({plan.mode}): {plan.selected.label()}",
        (
            f"  Estimated wall: {plan.selected.wall_minutes:.1f}m "
            f"(W1 DNA {plan.selected.wave1_dna_minutes:.1f}m / RNA {plan.selected.wave1_rna_minutes:.1f}m, "
            f"W2 {plan.selected.wave2_minutes:.1f}m, W3 {plan.selected.wave3_minutes:.1f}m; "
            f"bottleneck={plan.selected.bottleneck_wave})"
        ),
        (
            f"  Estimated cost: ${plan.selected.expected_cost_usd:.2f} expected "
            f"(${plan.selected.worst_case_cost_usd:.2f} w/ contingency; "
            f"egress {plan.selected.egress_gib:.1f} GiB = ${plan.selected.egress_cost_usd:.2f})"
        ),
    ]
    if plan.guardrails_applied:
        lines.append(f"  Guardrails: {', '.join(plan.guardrails_applied)}")
    if plan.pareto_frontier:
        lines.append("  Pareto frontier:")
        for cand in plan.pareto_frontier:
            marker = "*" if cand == plan.selected else " "
            lines.append(
                f"  {marker} {cand.wall_minutes:5.1f}m | ${cand.expected_cost_usd:6.2f} | "
                f"{cand.total_vms:2d} VMs | {cand.label()}"
            )
    return "\n".join(lines)


__all__ = [
    "DEFAULT_CONTROLLER_HOURLY_USD",
    "DEFAULT_CROSS_REGION_USD_PER_GIB",
    "DEFAULT_SCRATCH_DISK_GIB",
    "DEFAULT_WAVE1_TIMEOUT_MINUTES",
    "DEFAULT_WAVE2_TIMEOUT_MINUTES",
    "DEFAULT_WAVE3_TIMEOUT_MINUTES",
    "OPTIMIZE_MODE_DEFAULTS",
    "TOPOLOGY_PLAN_SCHEMA",
    "VALID_ASSAY_KINDS",
    "VALID_OPTIMIZE_MODES",
    "AssayKind",
    "BudgetExceededError",
    "CandidatePlanSummary",
    "CapacitySnapshot",
    "DatasetProfile",
    "NoFeasibleTopologyError",
    "OptimizeMode",
    "RegionOfferingCapacity",
    "ShardPlacementPlan",
    "TopologyObjective",
    "TopologyPlan",
    "TopologyPlanningError",
    "amdahl_speedup",
    "default_gcp_capacity_snapshot",
    "estimate_calibrated_stage_minutes",
    "estimate_sidecar_merge_minutes",
    "estimate_wave1_assay_minutes",
    "estimate_wave3_rank_minutes",
    "evaluate_topology_candidate",
    "extract_pareto_frontier",
    "format_topology_plan_table",
    "plan_optimal_topology",
    "roofline_call_phase_shard_minutes",
    "select_from_pareto_frontier",
]
