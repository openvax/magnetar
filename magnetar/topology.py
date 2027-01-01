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
    GcpSite,
    MachineOfferingSpec,
    default_zones_for_region,
    gcp_machine_catalog,
)
from magnetar.cloud_pipeline.sharding import (
    CALIBRATED_FUSED_SHARD_WEIGHTS,
    GRCH38_CONTIG_LENGTHS,
    SomaticShard,
    whole_chromosome_shards,
)
from magnetar.matching import canonical_gpu_name, gpu_capabilities
from magnetar.ultra_dag import is_call_phase_shard_role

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
# Measured source bytes of the COLO829 Kinnex BAM used to calibrate r28 and r29.
REFERENCE_RNA_GIB = 13_592_276_300 / (1 << 30)
DEFAULT_INPUT_GIB: dict[str, float] = {"normal": 55.0, "tumor": 55.0, "rna": REFERENCE_RNA_GIB}

# Mapping from GCE regional quota metric names to canonical GPU family labels.
GCP_QUOTA_METRIC_TO_GPU: dict[str, str] = {
    "NVIDIA_RTX_PRO_6000_GPUS": "G4",
    "PREEMPTIBLE_NVIDIA_RTX_PRO_6000_GPUS": "G4",
    "NVIDIA_H100_GPUS": "H100",
    "PREEMPTIBLE_NVIDIA_H100_GPUS": "H100",
    "NVIDIA_H100_MEGA_GPUS": "H100_MEGA",
    "PREEMPTIBLE_NVIDIA_H100_MEGA_GPUS": "H100_MEGA",
    "NVIDIA_H200_GPUS": "H200",
    "PREEMPTIBLE_NVIDIA_H200_GPUS": "H200",
    "NVIDIA_B200_GPUS": "B200",
    "PREEMPTIBLE_NVIDIA_B200_GPUS": "B200",
    "NVIDIA_A100_GPUS": "A100",
    "PREEMPTIBLE_NVIDIA_A100_GPUS": "A100",
    "NVIDIA_A100_80GB_GPUS": "A100_80GB",
    "PREEMPTIBLE_NVIDIA_A100_80GB_GPUS": "A100_80GB",
    "NVIDIA_L4_GPUS": "L4",
    "PREEMPTIBLE_NVIDIA_L4_GPUS": "L4",
    "NVIDIA_T4_GPUS": "T4",
    "PREEMPTIBLE_NVIDIA_T4_GPUS": "T4",
}

# Family-specific GCE CPU quota metrics that constrain specific CPU machine families.
GCP_FAMILY_CPU_QUOTA_METRICS: dict[str, str] = {
    "n2d": "N2D_CPUS",
    "n2": "N2_CPUS",
    "c3": "C3_CPUS",
    "c2d": "C2D_CPUS",
    "c2": "C2_CPUS",
}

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
    if gpu_caps is not None and offering.gpu_count > 0:
        # Sharded single-chromosome Parabricks DeepVariant/DeepSomatic saturates past 2 GPUs;
        # lower-bandwidth 24 GB L4/T4 cards also trail HBM/GDDR7 Blackwell/Hopper/Ampere per TFLOP.
        eff_gpu_count = (
            float(offering.gpu_count)
            if offering.gpu_count <= 2
            else 2.0 + 0.25 * float(offering.gpu_count - 2)
        )
        bw_factor = 0.70 if gpu_caps.vram_gb <= 24 else 1.0
        total_tflops = float(gpu_caps.tflops_fp16) * eff_gpu_count * bw_factor
    else:
        total_tflops = 0.0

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
            # Each worker still scans every byte. Assume a 128 MiB/s stream per
            # worker until we have paired multi-VM measurements. Reading overlaps mapping.
            align_m = 0.8 + max(chunk_gib / (2.52 * cpu_speed), gib / 7.5)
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
            # ~26.4 min mapping and ~3 min quantification per reference input at 224 vCPU.
            compute_m = 1.0 + chunk_gib / (0.48 * cpu_speed) + 3.0 * (chunk_gib / REFERENCE_RNA_GIB)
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
    # The fused worker gives Vaxrank CUDA_VISIBLE_DEVICES=0. Additional
    # devices on the same VM affect price but do not accelerate this step.
    device_tflops = float(gpu_caps.tflops_fp16) if gpu_caps and offering.gpu_count > 0 else 0.0

    dna_gib = n_gib + t_gib
    rank_cpu = amdahl_speedup(min(vcpus, 48.0), reference_units=48.0, serial_fraction=0.18)
    work_scale = max(0.08, 0.70 * (r_gib / REFERENCE_RNA_GIB) + 0.30 * (dna_gib / 110.0))

    transfer_m = (0.35 + 0.025 * (r_gib + 0.08 * dna_gib)) * (1.4 if cross_region else 1.0)
    sidecar_m = estimate_sidecar_merge_minutes(shard_count, total_dna_gib=dna_gib, vcpus=vcpus)
    # Fixed startup/load/writers (~1.4m) + Isovar/Vaxrank CPU passes (~7.2m on 48 vCPU at COLO829 scale).
    # r31 had slower host-side passes even after allowing for its 32 vCPUs.
    # Treat this as a G2 host estimate, separate from single-device inference.
    host_factor = 1.5 if offering.family == "g2-standard" else 1.0
    sidecar_m *= host_factor
    vaxrank_cpu_m = 1.4 + (7.2 * work_scale * host_factor) / rank_cpu
    if device_tflops > 0 and offering.gpu == "L4":
        mhc_gpu_m = (40.0 / 60.0) * work_scale  # r31, 199,710 rows
    elif device_tflops > 0:
        gpu_speed = amdahl_speedup(max(device_tflops, 65.0), reference_units=495.0, serial_fraction=0.25)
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
    sizes = {
        **DEFAULT_INPUT_GIB,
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
        """Whether the assay permits partitioning by independent long reads."""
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
    # Missing lists mean offline planning. Empty lists explicitly disallow a wave.
    calling_offers: frozenset[tuple[str, str]] | None = None
    ranking_offers: frozenset[tuple[str, str]] | None = None

    def __post_init__(self) -> None:
        if not self.offerings:
            raise ValueError("CapacitySnapshot.offerings must be non-empty")
        _validate_finite_nonnegative("controller_hourly_usd", self.controller_hourly_usd)

    def eligible_gpus(
        self, objective: TopologyObjective, *, stage: Literal["calling", "ranking"]
    ) -> list[RegionOfferingCapacity]:
        """Return only quota-eligible shapes offered to this stage by the live placement pools."""
        allowed = self.calling_offers if stage == "calling" else self.ranking_offers
        pinned = (objective.pinned_gpu or "auto").upper()
        choices = [
            cap for cap in self.offerings
            if cap.offering.gpu and cap.offering.gpu_count >= 1
            and (allowed is None or (cap.region, cap.offering.name) in allowed)
            and self.max_instances_for(cap) >= 1
            and (objective.allow_t4 or cap.offering.gpu != "T4")
            and (pinned == "AUTO" or cap.offering.gpu.upper() == pinned)
        ]
        if stage == "calling":
            choices = [c for c in choices if c.offering.vcpus >= 24 and c.offering.memory_gb >= 128]
            choices = [c for c in choices if c.offering.gpu_count <= 4] or choices
        if not choices:
            wave = "Wave 2 calling" if stage == "calling" else "Wave 3 ranking"
            raise NoFeasibleTopologyError(
                f"No eligible GPU offering available for {wave} (pinned_gpu={pinned!r}, allow_t4={objective.allow_t4})"
            )
        return choices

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
    fixed_wave1_chunks: int | None = None
    dna_timeout_minutes: float | None = None

    def __post_init__(self) -> None:
        if self.mode not in VALID_OPTIMIZE_MODES:
            raise ValueError(f"mode must be one of {VALID_OPTIMIZE_MODES} (got {self.mode!r})")
        if self.budget_limit_usd is not None:
            _validate_finite_nonnegative("budget_limit_usd", self.budget_limit_usd)
        _validate_finite_nonnegative("prior_spend_usd", self.prior_spend_usd)
        if self.target_minutes is not None:
            _validate_finite_positive("target_minutes", self.target_minutes)
        _validate_finite_nonnegative("max_cross_region_gib", self.max_cross_region_gib)
        if type(self.max_wave1_chunks_per_assay) is not int or not 1 <= self.max_wave1_chunks_per_assay <= 4:
            raise ValueError("max_wave1_chunks_per_assay must be between 1 and 4")
        if self.fixed_wave1_chunks is not None and (
            type(self.fixed_wave1_chunks) is not int or not 1 <= self.fixed_wave1_chunks <= self.max_wave1_chunks_per_assay
        ):
            raise ValueError("fixed_wave1_chunks must be between 1 and max_wave1_chunks_per_assay")
        if self.dna_timeout_minutes is not None:
            _validate_finite_positive("dna_timeout_minutes", self.dna_timeout_minutes)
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
    n_chunks = wave1_chunks_per_dna
    if type(n_chunks) is not int or not 1 <= n_chunks <= objective.max_wave1_chunks_per_assay:
        raise ValueError("wave1_chunks_per_dna must be between 1 and max_wave1_chunks_per_assay")
    if n_chunks > 1 and (not dataset.supports_wave1_read_chunking or dataset.size_source != "verified"):
        raise ValueError("Wave 1 chunking requires verified long-read WGS inputs")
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
        w3_egress = dataset.effective_rna_gib * 0.82 + dataset.effective_dna_gib * 0.062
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
    storage_ops_usd = max(0.05, 0.002 * (n_chunks * dataset.effective_dna_gib + dataset.effective_rna_gib))
    egress_total_usd = egress_usd + storage_ops_usd
    expected_cost_usd = (
        w1_cost_usd + w2_cost_usd + w3_cost_usd + egress_total_usd + controller_cost_usd + objective.prior_spend_usd
    )
    worst_case_cost_usd = objective.prior_spend_usd + (expected_cost_usd - objective.prior_spend_usd) * objective.contingency_factor

    total_vms = w1_vms + total_shards + 1
    rna_overlap = int(w1_rna_m > w1_dna_m)
    peak_vms = max(min(w1_vms, max(1, w1_avail)), total_shards + rna_overlap, 1)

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
    elif objective.dna_timeout_minutes is not None and (
        max(w1_norm["compute_m"], w1_tum["compute_m"]) > timeout_headroom * objective.dna_timeout_minutes
    ):
        rejection = f"wave1 DNA compute exceeds {timeout_headroom:.0%} of {objective.dna_timeout_minutes}m timeout"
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

    # Check both the whole upgrade and its last step, including the first
    # point that clears the wall ceiling and any explicit deadline choice.
    max_usd_per_min = objective.resolved_max_usd_per_min()
    in_envelope = []
    for i, c in enumerate(frontier):
        if c.expected_cost_usd > max_cost_allowed + 1e-6 or c.wall_minutes > max_wall_allowed + 1e-6:
            continue
        if i and objective.mode == "balanced" and any(
            c.expected_cost_usd - base.expected_cost_usd > max_usd_per_min * (base.wall_minutes - c.wall_minutes) + 1e-6
            for base in (frontier[0], frontier[i - 1])
        ):
            continue
        in_envelope.append(c)
    if not in_envelope:
        raise NoFeasibleTopologyError(
            f"No Pareto plan meets both the cost ceiling (${max_cost_allowed:.2f}) "
            f"and the wall-time ceiling ({max_wall_allowed:.2f} min) within the {objective.mode} spending policy"
        )

    # Step 2: Explicit target_minutes override (cheapest Pareto point meeting target).
    if objective.target_minutes is not None:
        meeting = [c for c in in_envelope if c.wall_minutes <= objective.target_minutes + 1e-6]
        if meeting:
            guardrails.append(f"target_minutes_met:{objective.target_minutes:g}m")
            return meeting[0], tuple(guardrails)
        guardrails.append(f"target_minutes_unachievable:{objective.target_minutes:g}m")
        return in_envelope[-1], tuple(guardrails)

    # Step 3: Walk envelope cheapest -> fastest applying G1 marginal efficiency gate.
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
    w2_gpu_caps = capacity.eligible_gpus(obj, stage="calling")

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
    w3_gpu_caps = capacity.eligible_gpus(obj, stage="ranking")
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
        and dataset.genome_fraction == 1.0
        and dataset.effective_dna_gib > 0
    )
    if obj.fixed_wave1_chunks is not None:
        if obj.fixed_wave1_chunks > 1 and not can_chunk_w1:
            raise ValueError("Wave 1 chunking requires enabled, verified full-genome long-read WGS inputs")
        chunk_choices = [obj.fixed_wave1_chunks]
        guardrails.append(f"fixed_wave1_chunks:{obj.fixed_wave1_chunks}")
    elif can_chunk_w1 and max(dataset.effective_normal_gib, dataset.effective_tumor_gib) >= 30.0:
        # Each worker streams the entire source. Avoid duplicating that I/O for small assays.
        chunk_choices = list(range(1, obj.max_wave1_chunks_per_assay + 1))
    else:
        chunk_choices = [1]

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
            if not relaxed and obj.fixed_wave1_chunks:
                raise NoFeasibleTopologyError(
                    f"Insufficient quota for {obj.fixed_wave1_chunks} Wave 1 chunks per DNA assay"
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


def _quota_headroom_from_entry(entry: Any) -> int | None:
    """Extract non-negative integer quota headroom from a ``runplz.quota`` or numeric entry."""
    if isinstance(entry, bool):
        return None
    if isinstance(entry, (int, float)):
        val = float(entry)
        return max(0, math.floor(val)) if math.isfinite(val) else None
    if isinstance(entry, Mapping):
        if entry.get("headroom") is not None:
            raw_h = float(entry["headroom"])
            return max(0, math.floor(raw_h)) if math.isfinite(raw_h) else None
        if entry.get("limit") is not None:
            lim = float(entry["limit"])
            used = float(entry.get("usage") or 0.0)
            if math.isfinite(lim) and math.isfinite(used):
                return max(0, math.floor(lim - used))
    return None


def capacity_snapshot_from_preflight(
    preflight_report: Mapping[str, Any],
    sites: Sequence[GcpSite | Mapping[str, Any]],
    *,
    stockout_ledger: Any | None = None,
    catalog: Sequence[MachineOfferingSpec] | None = None,
    default_instances_per_offering: int | None = None,
    home_region: str | None = None,
    hourly_usd_overrides: Mapping[str, float] | None = None,
) -> CapacitySnapshot:
    """Translate a live ``preflight_gcp_placements()`` report and ``StockoutLedger`` into a ``CapacitySnapshot``.

    Combines regional quota headroom (general ``CPUS``, family-specific ``N2D_CPUS``/``C3_CPUS``,
    and per-accelerator ``NVIDIA_*_GPUS`` / ``PREEMPTIBLE_NVIDIA_*_GPUS`` metrics), Flex-Start
    zone wait forecasts, seeded dry-pool stockouts, per-stage quota-fit assessments, and active
    ``StockoutLedger`` bans into a provider-agnostic :class:`CapacitySnapshot` ready for
    :func:`plan_optimal_topology` or :func:`replan_wave2_from_chrom_crams`.

    Parameters
    ----------
    preflight_report : Mapping[str, Any]
        Structured output returned by :func:`magnetar.cloud.preflight_gcp_placements`.
    sites : sequence of GcpSite or Mapping
        Approved cloud sites (home region + any authorized remote spillover regions).
    stockout_ledger : StockoutLedger | None, optional
        Optional live stockout ledger whose active bans / proven families override static defaults.
    catalog : sequence of MachineOfferingSpec, optional
        Machine catalog to evaluate (defaults to :func:`magnetar.cloud.gcp_machine_catalog`).
    default_instances_per_offering : int, optional
        Ceiling before quota checks. Defaults to six, or nine for CPU workers
        with observed regional headroom (four per DNA assay plus one RNA worker).
    home_region : str, optional
        Explicit home storage region override (defaults to the first ``is_home=True`` site).
    hourly_usd_overrides : Mapping[str, float], optional
        Optional per-machine hourly USD rate overrides.

    Returns
    -------
    CapacitySnapshot
        Live capacity snapshot reflecting current quotas, Flex-Start waits, and stockouts.
    """
    if not sites:
        raise ValueError("sites must be non-empty")
    if default_instances_per_offering is not None and default_instances_per_offering < 1:
        raise ValueError("default_instances_per_offering must be >= 1")

    specs = list(catalog) if catalog is not None else list(gcp_machine_catalog())
    price_ovr = hourly_usd_overrides or {}

    # Normalize sites and deduplicate by region while preserving preference order.
    norm_sites: list[tuple[str, bool, tuple[str, ...], Mapping[str, str]]] = []
    seen_regions: set[str] = set()
    resolved_home: str | None = home_region
    for item in sites:
        if isinstance(item, GcpSite):
            reg = item.region
            is_home = bool(item.is_home)
            zones = tuple(item.zones) if item.zones else default_zones_for_region(reg)
            prov_map: Mapping[str, str] = item.provisioning_by_gpu
        elif isinstance(item, Mapping):
            reg = str(item.get("region") or "").strip()
            is_home = bool(item.get("is_home", False))
            raw_z = item.get("zones")
            zones = tuple(str(z) for z in raw_z) if raw_z else default_zones_for_region(reg)
            raw_p = item.get("provisioning_by_gpu")
            prov_map = dict(raw_p) if isinstance(raw_p, Mapping) else {}
        else:
            raise TypeError(f"Unsupported site entry: {type(item).__name__}")
        if not reg or reg in seen_regions:
            continue
        seen_regions.add(reg)
        if is_home and resolved_home is None:
            resolved_home = reg
        norm_sites.append((reg, is_home, zones, prov_map))

    if not norm_sites:
        raise ValueError("No valid regions found in sites")
    if resolved_home is None:
        resolved_home = norm_sites[0][0]

    # Parse regional quotas from preflight_report["regional_quotas"].
    raw_reg_quotas = preflight_report.get("regional_quotas")
    quotas_by_region: dict[str, dict[str, int]] = {}
    if isinstance(raw_reg_quotas, Mapping):
        for reg, metrics in raw_reg_quotas.items():
            if not isinstance(metrics, Mapping):
                continue
            parsed_m: dict[str, int] = {}
            for m_name, m_val in metrics.items():
                headroom = _quota_headroom_from_entry(m_val)
                if headroom is not None:
                    parsed_m[str(m_name)] = headroom
            quotas_by_region[str(reg)] = parsed_m

    # Index stage candidate quota assessments by (region, machine).
    stage_fits: dict[tuple[str, str], list[bool]] = {}
    calling_offers: list[frozenset[tuple[str, str]]] = []
    ranking_offers: frozenset[tuple[str, str]] | None = None
    raw_stages = preflight_report.get("stages")
    if isinstance(raw_stages, Mapping):
        for sid, st_rep in raw_stages.items():
            if not isinstance(st_rep, Mapping):
                continue
            offers = set()
            for crow in st_rep.get("candidates") or ():
                if not isinstance(crow, Mapping):
                    continue
                reg = str(crow.get("region") or "")
                mach = str(crow.get("machine") or "")
                if reg and mach:
                    fits = bool(crow.get("fits_quota", True))
                    stage_fits.setdefault((reg, mach), []).append(fits)
                    if fits:
                        offers.add((reg, mach))
            if "candidates" in st_rep:
                if is_call_phase_shard_role(str(sid)):
                    calling_offers.append(frozenset(offers))
                elif sid == "rank_unified":
                    ranking_offers = frozenset(offers)

    # Index Flex-Start forecasts by (region, machine, provisioning) and (region, machine).
    forecasts_exact: dict[tuple[str, str, str], Mapping[str, Any]] = {}
    forecasts_any: dict[tuple[str, str], Mapping[str, Any]] = {}
    raw_forecasts = preflight_report.get("forecasts")
    if isinstance(raw_forecasts, Mapping):
        for fval in raw_forecasts.values():
            if not isinstance(fval, Mapping):
                continue
            reg = str(fval.get("region") or "")
            mach = str(fval.get("machine") or "")
            prov = str(fval.get("provisioning") or "")
            if reg and mach:
                if prov:
                    forecasts_exact[(reg, mach, prov)] = fval
                forecasts_any[(reg, mach)] = fval

    # Index seeded dry stockouts by (region, machine) and monotonically by (region, gpu_family).
    spec_by_name = {s.name: s for s in specs}
    seeded_pairs: set[tuple[str, str]] = set()
    seeded_family_min_gpus: dict[tuple[str, str], int] = {}
    dry_family_min_gpus: dict[tuple[str, str], int] = {}
    for row in preflight_report.get("seeded_stockouts") or ():
        if isinstance(row, Mapping):
            reg = str(row.get("region") or "")
            mach = str(row.get("machine") or "")
            if reg and mach:
                seeded_pairs.add((reg, mach))
                sp = spec_by_name.get(mach)
                if sp is not None and sp.gpu and sp.gpu_count > 0:
                    fam = canonical_gpu_name(sp.gpu) or sp.gpu
                    prev_g = seeded_family_min_gpus.get((reg, fam))
                    seeded_family_min_gpus[(reg, fam)] = sp.gpu_count if prev_g is None else min(prev_g, sp.gpu_count)
    for (reg, mach), fval in forecasts_any.items():
        if fval.get("dry") or fval.get("all_slow") or fval.get("all_unlisted"):
            sp = spec_by_name.get(mach)
            if sp is not None and sp.gpu and sp.gpu_count > 0:
                fam = canonical_gpu_name(sp.gpu) or sp.gpu
                prev_g = dry_family_min_gpus.get((reg, fam))
                dry_family_min_gpus[(reg, fam)] = sp.gpu_count if prev_g is None else min(prev_g, sp.gpu_count)

    # Legacy GCE GPU metrics are always reported in regional_quotas when quota exists;
    # Cloud-Quotas-v2-only families (G4/H100/H200/B200) may be omitted by legacy describe calls.
    legacy_reported_gpu_families = {"A100", "A100_80GB", "L4", "T4"}
    regional_vcpu_limits: dict[str, int] = {}
    regional_gpu_limits: dict[tuple[str, str], int] = {}
    entries: list[RegionOfferingCapacity] = []

    for reg, is_home, zones, prov_map in norm_sites:
        reg_q = quotas_by_region.get(reg, {})
        if "CPUS" in reg_q:
            regional_vcpu_limits[reg] = reg_q["CPUS"]

        # Aggregate regional GPU limits per canonical GPU family for this region.
        gpu_metrics_by_fam: dict[str, dict[str, int]] = {}
        for m_name, headroom in reg_q.items():
            fam = GCP_QUOTA_METRIC_TO_GPU.get(m_name)
            if fam is not None:
                gpu_metrics_by_fam.setdefault(fam, {})[m_name] = headroom
        for fam, m_dict in gpu_metrics_by_fam.items():
            default_prov = str(prov_map.get(fam) or ("flex_start" if fam in ("G4", "H100") else "on_demand")).lower()
            preempt_vals = [v for k, v in m_dict.items() if k.startswith("PREEMPTIBLE_")]
            regular_vals = [v for k, v in m_dict.items() if not k.startswith("PREEMPTIBLE_")]
            if default_prov in ("flex_start", "spot") and preempt_vals:
                regional_gpu_limits[(reg, fam)] = min(preempt_vals)
            elif default_prov == "on_demand" and regular_vals:
                regional_gpu_limits[(reg, fam)] = min(regular_vals)
            else:
                regional_gpu_limits[(reg, fam)] = min(m_dict.values())

        for base_spec in specs:
            if base_spec.hourly_usd is None:
                continue
            supported = base_spec.supported_zones(reg, zones)
            if not supported:
                continue
            offering = (
                replace(base_spec, hourly_usd=float(price_ovr[base_spec.name]))
                if base_spec.name in price_ovr
                else base_spec
            )
            gpu_fam = canonical_gpu_name(offering.gpu) if offering.gpu else None
            if gpu_fam:
                prov = str(
                    prov_map.get(gpu_fam)
                    or prov_map.get(offering.gpu or "")
                    or ("flex_start" if gpu_fam in ("G4", "H100") else "on_demand")
                ).lower()
            else:
                prov = "on_demand"

            avail = default_instances_per_offering
            if avail is None:
                avail = 9 if not gpu_fam and "CPUS" in reg_q else 6
            wait_m = 0.0 if not gpu_fam else 0.5

            # Apply general and family-specific CPU quotas.
            if "CPUS" in reg_q and offering.vcpus > 0:
                avail = min(avail, max(0, reg_q["CPUS"] // offering.vcpus))
            fam_prefix = offering.name.split("-", 1)[0].lower()
            fam_cpu_metric = GCP_FAMILY_CPU_QUOTA_METRICS.get(fam_prefix)
            if fam_cpu_metric and fam_cpu_metric in reg_q and offering.vcpus > 0:
                avail = min(avail, max(0, reg_q[fam_cpu_metric] // offering.vcpus))

            # Apply regional GPU quota for this offering's GPU family.
            obs_fits = stage_fits.get((reg, offering.name))
            if gpu_fam and offering.gpu_count > 0:
                gpu_cap = regional_gpu_limits.get((reg, gpu_fam))
                if gpu_cap is not None:
                    avail = min(avail, max(0, gpu_cap // offering.gpu_count))
                elif reg_q and gpu_fam in legacy_reported_gpu_families and not (obs_fits and any(obs_fits)):
                    # Legacy GPU family absent from regional_quotas snapshot and unverified in stages.
                    avail = 0

            # Apply stage quota-fit failures observed during preflight.
            if obs_fits and not any(obs_fits):
                avail = 0

            # Apply Flex-Start zone wait forecast (exact match + monotonic same-family propagation).
            finfo = forecasts_exact.get((reg, offering.name, prov)) or forecasts_any.get((reg, offering.name))
            has_explicit_fast = bool(finfo and finfo.get("fast_zones") and not finfo.get("dry"))
            if finfo is not None:
                if finfo.get("all_unlisted"):
                    avail = 0
                    wait_m = 60.0
                elif finfo.get("dry") or finfo.get("all_slow"):
                    wait_m = 35.0
                elif finfo.get("fast_zones"):
                    wait_m = 0.5 if not finfo.get("slow_zones") else 2.0
            if gpu_fam and not has_explicit_fast:
                dry_min = dry_family_min_gpus.get((reg, gpu_fam))
                if dry_min is not None and offering.gpu_count >= dry_min:
                    wait_m = max(wait_m, 35.0)

            # Apply preflight seeded dry-pool stockouts (exact + monotonic family propagation).
            if (reg, offering.name) in seeded_pairs:
                avail = 0
                wait_m = max(wait_m, 35.0)
            elif gpu_fam and not has_explicit_fast:
                seeded_min = seeded_family_min_gpus.get((reg, gpu_fam))
                if seeded_min is not None:
                    wait_m = max(wait_m, 35.0)
                    if offering.gpu_count >= seeded_min:
                        avail = 0

            # Apply live StockoutLedger bans and proven-available hints.
            if stockout_ledger is not None:
                cand_dict = offering.to_candidate_dict(region=reg, zone=supported[0], provisioning=prov)
                if stockout_ledger.is_stocked_out(cand_dict):
                    avail = 0
                    wait_m = max(wait_m, 35.0)
                elif gpu_fam and stockout_ledger.is_proven_available(cand_dict):
                    wait_m = min(wait_m, 0.5)

            entries.append(
                RegionOfferingCapacity(
                    region=reg,
                    offering=offering,
                    available_instances=max(0, avail),
                    forecast_wait_minutes=wait_m,
                    is_home_region=is_home or reg == resolved_home,
                    egress_usd_per_gib=0.0 if (is_home or reg == resolved_home) else DEFAULT_CROSS_REGION_USD_PER_GIB,
                )
            )

    if not entries:
        raise NoFeasibleTopologyError("No catalog offerings match approved sites and zones")

    return CapacitySnapshot(
        offerings=tuple(entries),
        home_region=resolved_home,
        # The packing model can assign any chromosome to any calling worker.
        calling_offers=frozenset.intersection(*calling_offers) if calling_offers else None,
        ranking_offers=ranking_offers,
        regional_vcpu_limits=regional_vcpu_limits,
        regional_gpu_limits=regional_gpu_limits,
    )


def replan_wave2_from_chrom_crams(
    chrom_normal_bytes: Mapping[str, int],
    chrom_tumor_bytes: Mapping[str, int],
    *,
    capacity: CapacitySnapshot,
    objective: TopologyObjective | None = None,
    rna_gib: float = 0.0,
    remaining_rna_minutes: float = 0.0,
    wgs_format: str = "cram",
    contig_lengths: Mapping[str, int] | None = None,
    contig_weights: Mapping[str, float] | None = None,
) -> tuple[TopologyPlan, tuple[SomaticShard, ...]]:
    """Re-pack Wave 2 shards just-in-time from measured per-chromosome CRAMs and live capacity.

    Called at ``t = Wave 1 end`` when Wave 1 emits per-chromosome CRAMs (e.g., 24 primary
    GRCh38 chromosomes). Optimizes strictly over remaining Wave 2 + Wave 3 wall time and
    cost without re-aligning Wave 1, factoring in exact measured per-chromosome byte weights,
    any remaining Wave 1 RNA wall overlap, local multi-chromosome CRAM merge overhead on
    Wave 2 workers, sunk Wave 1 spend (``objective.prior_spend_usd``), and refreshed live
    regional GPU availability/stockouts.

    Parameters
    ----------
    chrom_normal_bytes : Mapping[str, int]
        Measured byte size of each emitted normal chromosome CRAM/BAM keyed by contig name.
    chrom_tumor_bytes : Mapping[str, int]
        Measured byte size of each emitted tumor chromosome CRAM/BAM keyed by contig name.
    capacity : CapacitySnapshot
        Refreshed live capacity snapshot at the end of Wave 1.
    objective : TopologyObjective, optional
        Optimization policy, budget cap (including ``prior_spend_usd``), and anti-blowup bounds.
    rna_gib : float, default=0.0
        Bulk RNA input GiB fed into Wave 3 ``rank_unified``.
    remaining_rna_minutes : float, default=0.0
        Remaining Wave 1 RNA alignment wall minutes still running concurrently with Wave 2.
    wgs_format : str, default="cram"
        Wave 1 -> Wave 2 DNA handoff format (``"cram"`` or ``"bam"``).
    contig_lengths : Mapping[str, int], optional
        Optional contig lengths (defaults to GRCh38 lengths for known contigs).
    contig_weights : Mapping[str, float], optional
        Optional explicit per-contig runtime weights overriding measured byte + calibrated blend.

    Returns
    -------
    tuple[TopologyPlan, tuple[SomaticShard, ...]]
        ``(plan, packed_shards)`` where ``packed_shards`` partitions every emitted chromosome
        across ``plan.wave2_shards`` balanced whole-chromosome shards with zero gaps or overlaps.
    """
    obj = objective or TopologyObjective()
    rem_rna_m = _validate_finite_nonnegative("remaining_rna_minutes", remaining_rna_minutes)
    r_gib = _validate_finite_nonnegative("rna_gib", rna_gib)

    # Canonicalize emitted contig list (GRCh38 order first, then any custom contigs).
    raw_contigs = list(dict.fromkeys([*chrom_normal_bytes.keys(), *chrom_tumor_bytes.keys()]))
    if not raw_contigs:
        raise ValueError("chrom_normal_bytes and chrom_tumor_bytes must contain at least one contig")
    grch38_rank = {c: idx for idx, c in enumerate(GRCH38_CONTIG_LENGTHS)}
    contigs = sorted(raw_contigs, key=lambda c: (grch38_rank.get(c, 10_000), c))

    per_chr_n: dict[str, int] = {}
    per_chr_t: dict[str, int] = {}
    for chrom in contigs:
        nb = int(chrom_normal_bytes.get(chrom, 0))
        tb = int(chrom_tumor_bytes.get(chrom, 0))
        if nb < 0 or tb < 0:
            raise ValueError(f"Negative chromosome byte size for {chrom!r}: normal={nb}, tumor={tb}")
        per_chr_n[chrom] = nb
        per_chr_t[chrom] = tb

    total_n_bytes = sum(per_chr_n.values())
    total_t_bytes = sum(per_chr_t.values())
    if total_n_bytes + total_t_bytes <= 0:
        raise ValueError("Total measured chromosome bytes must be positive")

    fmt = str(wgs_format or "cram").strip().lower()
    fmt_scale = 0.29 if fmt == "cram" else 1.05
    eff_n_gib = (total_n_bytes / float(1 << 30)) / fmt_scale
    eff_t_gib = (total_t_bytes / float(1 << 30)) / fmt_scale
    eff_dna_gib = eff_n_gib + eff_t_gib

    # Resolve contig lengths & measured+calibrated runtime weights.
    lengths: dict[str, int] = {}
    for chrom in contigs:
        if contig_lengths is not None and chrom in contig_lengths:
            lengths[chrom] = int(contig_lengths[chrom])
        elif chrom in GRCH38_CONTIG_LENGTHS:
            lengths[chrom] = GRCH38_CONTIG_LENGTHS[chrom]
        else:
            lengths[chrom] = max(1_000_000, per_chr_n[chrom] + per_chr_t[chrom])

    if contig_weights is not None:
        weights = {c: float(contig_weights.get(c, 1.0)) for c in contigs}
    else:
        total_b = float(total_n_bytes + total_t_bytes)
        all_known = all(c in CALIBRATED_FUSED_SHARD_WEIGHTS for c in contigs)
        cal_total = sum(CALIBRATED_FUSED_SHARD_WEIGHTS[c] for c in contigs) if all_known else 1.0
        weights = {}
        for chrom in contigs:
            byte_frac = (per_chr_n[chrom] + per_chr_t[chrom]) / total_b
            if all_known and cal_total > 0.0:
                cal_frac = CALIBRATED_FUSED_SHARD_WEIGHTS[chrom] / cal_total
                weights[chrom] = round(100.0 * (0.65 * byte_frac + 0.35 * cal_frac), 4)
            else:
                weights[chrom] = round(100.0 * byte_frac, 4)

    w2_gpu_caps = capacity.eligible_gpus(obj, stage="calling")
    w2_gpu_caps.sort(
        key=lambda c: (
            roofline_call_phase_shard_minutes(
                offering=c.offering,
                normal_shard_gib=9.0,
                tumor_shard_gib=9.0,
                cross_region=not c.is_home_region,
                forecast_wait_minutes=c.forecast_wait_minutes,
                wgs_format=fmt,
            )["wall_m"],
            c.total_hourly_usd,
        )
    )

    w3_gpu_caps = sorted(
        capacity.eligible_gpus(obj, stage="ranking"),
        key=lambda c: (
            estimate_wave3_rank_minutes(
                offering=c.offering,
                normal_gib=eff_n_gib,
                tumor_gib=eff_t_gib,
                rna_gib=r_gib,
                shard_count=min(6, len(contigs)),
                cross_region=not c.is_home_region,
                forecast_wait_minutes=c.forecast_wait_minutes,
            )["wall_m"]
            * (1.0 + 0.04 * c.total_hourly_usd),
            c.total_hourly_usd,
        ),
    )
    best_w3_caps: list[RegionOfferingCapacity] = []
    seen_w3: set[tuple[str, str]] = set()
    for c in w3_gpu_caps:
        key = (c.region, c.offering.name)
        if key not in seen_w3:
            seen_w3.add(key)
            best_w3_caps.append(c)
        if len(best_w3_caps) >= 3:
            break
    for c in w3_gpu_caps:
        if c.is_home_region and (c.region, c.offering.name) not in seen_w3:
            best_w3_caps.append(c)
            break

    guardrails: list[str] = ["jit_wave2_replan_from_chrom_crams"]
    max_contigs = len(contigs)
    if obj.fixed_wave2_shards is not None:
        if obj.fixed_wave2_shards > max_contigs:
            raise NoFeasibleTopologyError("Fixed shard count exceeds the number of delivered chromosomes")
        shard_choices = [obj.fixed_wave2_shards]
        guardrails.append(f"fixed_wave2_shards:{shard_choices[0]}")
    else:
        cap_s = min(obj.max_wave2_shards, max_contigs)
        s_set = {s for s in (1, 2, 3, 4, 5, 6, 8, 10, 12) if 1 <= s <= cap_s}
        for c in w2_gpu_caps:
            avail_c = capacity.max_instances_for(c)
            if 1 <= avail_c <= cap_s:
                s_set.add(avail_c)
        shard_choices = sorted(s_set)

    shards_cache: dict[int, tuple[SomaticShard, ...]] = {
        s: whole_chromosome_shards(s, contig_lengths=lengths, contig_weights=weights)
        for s in shard_choices
    }

    def _evaluate_jit(
        s: int,
        mix: tuple[tuple[RegionOfferingCapacity, int], ...],
        w3_cap: RegionOfferingCapacity,
        timeout_headroom: float,
    ) -> CandidatePlanSummary:
        packed = shards_cache[s]
        expanded: list[RegionOfferingCapacity] = []
        for cap, cnt in mix:
            expanded.extend([cap] * int(cnt))
        expanded.sort(
            key=lambda c: roofline_call_phase_shard_minutes(
                offering=c.offering,
                normal_shard_gib=9.0,
                tumor_shard_gib=9.0,
                cross_region=not c.is_home_region,
                forecast_wait_minutes=c.forecast_wait_minutes,
                wgs_format=fmt,
            )["wall_m"]
        )

        w2_max_wall_m = 0.0
        w2_max_compute_m = 0.0
        w2_cost_usd = 0.0
        egress_gib = 0.0
        egress_usd = 0.0
        max_scratch_gib = 0.0
        for sh, cap in zip(packed, expanded, strict=True):
            sh_chroms = [r[0] for r in sh.regions]
            n_sh_bytes = sum(per_chr_n[c] for c in sh_chroms)
            t_sh_bytes = sum(per_chr_t[c] for c in sh_chroms)
            n_sh = (n_sh_bytes / float(1 << 30)) / fmt_scale
            t_sh = (t_sh_bytes / float(1 << 30)) / fmt_scale
            # The final workers cannot be prewarmed before measured packing.
            prewarmed = False
            sh_est = roofline_call_phase_shard_minutes(
                offering=cap.offering,
                normal_shard_gib=n_sh,
                tumor_shard_gib=t_sh,
                cross_region=not cap.is_home_region,
                prewarmed=prewarmed,
                forecast_wait_minutes=cap.forecast_wait_minutes,
                wgs_format=fmt,
            )
            # Local multi-chromosome CRAM concat/merge overhead on NVMe (~5-15s for 2-6 chroms).
            concat_m = (0.08 + 0.025 * max(0, len(sh_chroms) - 1)) if len(sh_chroms) > 1 else 0.0
            sh_wall = sh_est["wall_m"] + concat_m
            sh_compute = sh_est["compute_m"] + concat_m
            sh_billed = sh_est["billed_m"] + concat_m
            w2_max_wall_m = max(w2_max_wall_m, sh_wall)
            w2_max_compute_m = max(w2_max_compute_m, sh_compute)
            w2_cost_usd += (sh_billed / 60.0) * cap.total_hourly_usd
            max_scratch_gib = max(max_scratch_gib, (n_sh + t_sh) * 2.4 + 25.0)
            if not cap.is_home_region:
                sh_egress = (n_sh_bytes + t_sh_bytes) / float(1 << 30)
                egress_gib += sh_egress
                egress_usd += sh_egress * cap.egress_usd_per_gib

        w3_cross = not w3_cap.is_home_region
        w3_prewarmed = False
        w3_est = estimate_wave3_rank_minutes(
            offering=w3_cap.offering,
            normal_gib=eff_n_gib,
            tumor_gib=eff_t_gib,
            rna_gib=r_gib,
            shard_count=s,
            cross_region=w3_cross,
            prewarmed=w3_prewarmed,
            forecast_wait_minutes=w3_cap.forecast_wait_minutes,
        )
        w3_wall_m = w3_est["wall_m"]
        w3_cost_usd = (w3_est["billed_m"] / 60.0) * w3_cap.total_hourly_usd
        if w3_cross:
            w3_egress = r_gib * 0.82 + eff_dna_gib * 0.062
            egress_gib += w3_egress
            egress_usd += w3_egress * w3_cap.egress_usd_per_gib

        pre_w3_m = max(w2_max_wall_m, rem_rna_m)
        wall_m = pre_w3_m + w3_wall_m
        bottleneck = (
            "wave1_rna"
            if rem_rna_m > w2_max_wall_m
            else ("wave2_call_phase" if w2_max_wall_m >= w3_wall_m else "wave3_rank")
        )
        controller_cost = ((wall_m + 3.0) / 60.0) * capacity.controller_hourly_usd
        storage_ops = max(0.03, 0.001 * (eff_dna_gib + r_gib))
        egress_total = egress_usd + storage_ops
        remaining_cost = w2_cost_usd + w3_cost_usd + egress_total + controller_cost
        expected_cost = obj.prior_spend_usd + remaining_cost
        worst_case = obj.prior_spend_usd + remaining_cost * obj.contingency_factor

        total_vms = s + 1
        rejection: str | None = None
        if total_vms > obj.max_total_vms:
            rejection = f"total_vms={total_vms} exceeds max_total_vms={obj.max_total_vms}"
        elif any(cnt > capacity.max_instances_for(cap) for cap, cnt in mix):
            rejection = "wave2 shard count exceeds regional offering availability/quota"
        elif capacity.max_instances_for(w3_cap) < 1:
            rejection = f"wave3 {w3_cap.offering.name} unavailable in {w3_cap.region}"
        elif w2_max_compute_m > timeout_headroom * obj.wave2_timeout_minutes:
            rejection = f"wave2 shard compute {w2_max_compute_m:.1f}m exceeds timeout headroom"
        elif w3_est["compute_m"] > timeout_headroom * obj.wave3_timeout_minutes:
            rejection = f"wave3 compute {w3_est['compute_m']:.1f}m exceeds timeout headroom"
        elif any(max_scratch_gib > 0.85 * cap.scratch_disk_gib for cap, _ in mix):
            rejection = f"shard scratch working set {max_scratch_gib:.0f} GiB exceeds 85% disk ceiling"
        elif egress_gib > obj.max_cross_region_gib + 1e-6:
            rejection = f"egress {egress_gib:.1f} GiB exceeds max_cross_region_gib={obj.max_cross_region_gib:.1f}"
        elif obj.budget_limit_usd is not None and obj.budget_limit_usd > 0.0 and worst_case > obj.budget_limit_usd + 1e-6:
            rejection = f"worst_case_cost_usd=${worst_case:.2f} exceeds budget_limit_usd=${obj.budget_limit_usd:.2f}"

        if rejection is None:
            reg_vcpus: dict[str, int] = {}
            reg_gpus: dict[tuple[str, str], int] = {}
            for cap, cnt in mix:
                reg_vcpus[cap.region] = reg_vcpus.get(cap.region, 0) + cnt * cap.offering.vcpus
                if cap.offering.gpu:
                    k = (cap.region, cap.offering.gpu)
                    reg_gpus[k] = reg_gpus.get(k, 0) + cnt * cap.offering.gpu_count
            for reg, used in reg_vcpus.items():
                lim = capacity.regional_vcpu_limits.get(reg)
                if lim is not None and used > lim:
                    rejection = f"wave2 vCPUs {used} exceeds {reg} limit {lim}"
                    break
            if rejection is None:
                for (reg, gpu), used in reg_gpus.items():
                    lim = capacity.regional_gpu_limits.get((reg, gpu))
                    if lim is not None and used > lim:
                        rejection = f"wave2 {gpu} count {used} exceeds {reg} limit {lim}"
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
            for cap, cnt in mix
            if int(cnt) > 0
        )
        return CandidatePlanSummary(
            wave1_chunks_per_dna=1,
            wave1_region=capacity.home_region,
            wave1_machine="completed",
            wave2_shards=s,
            wave2_assignments=assignments,
            wave3_region=w3_cap.region,
            wave3_machine=w3_cap.offering.name,
            wave1_dna_minutes=0.0,
            wave1_rna_minutes=round(rem_rna_m, 2),
            wave2_minutes=round(w2_max_wall_m, 2),
            wave3_minutes=round(w3_wall_m, 2),
            wall_minutes=round(wall_m, 2),
            wave1_cost_usd=0.0,
            wave2_cost_usd=round(w2_cost_usd, 2),
            wave3_cost_usd=round(w3_cost_usd, 2),
            egress_cost_usd=round(egress_total, 2),
            controller_cost_usd=round(controller_cost, 2),
            expected_cost_usd=round(expected_cost, 2),
            worst_case_cost_usd=round(worst_case, 2),
            egress_gib=round(egress_gib, 2),
            total_vms=total_vms,
            peak_vms=s + int(rem_rna_m > 0),
            bottleneck_wave=bottleneck,
            feasible=rejection is None,
            rejection_reason=rejection,
        )

    def _enumerate_jit(timeout_headroom: float) -> list[CandidatePlanSummary]:
        out: list[CandidatePlanSummary] = []
        for s in shard_choices:
            mixes: list[tuple[tuple[RegionOfferingCapacity, int], ...]] = []
            for cap in w2_gpu_caps:
                if capacity.max_instances_for(cap) >= s:
                    mixes.append(((cap, s),))
            if len(w2_gpu_caps) >= 2 and s >= 2:
                primary = w2_gpu_caps[0]
                p_avail = capacity.max_instances_for(primary)
                if 0 < p_avail < s:
                    rem = s - p_avail
                    for sec in w2_gpu_caps[1:4]:
                        if capacity.max_instances_for(sec) >= rem:
                            mixes.append(((primary, p_avail), (sec, rem)))
            for mix in mixes:
                w2_regions = {cap.region for cap, _ in mix}
                w3_cands = [
                    c for c in best_w3_caps if c.region in w2_regions or c.is_home_region
                ] or best_w3_caps[:1]
                for w3_cap in w3_cands[:2]:
                    out.append(_evaluate_jit(s, mix, w3_cap, timeout_headroom))
        return out

    all_cands = _enumerate_jit(0.70)
    feasible = [c for c in all_cands if c.feasible]
    if not feasible:
        relaxed = _enumerate_jit(0.95)
        feasible_rel = [c for c in relaxed if c.feasible]
        if feasible_rel:
            all_cands = relaxed
            feasible = feasible_rel
            guardrails.append("relaxed_timeout_headroom_to_95pct")
        else:
            if obj.budget_limit_usd is not None and obj.budget_limit_usd > 0.0:
                budget_only = [
                    c
                    for c in relaxed
                    if c.rejection_reason is not None and c.rejection_reason.startswith("worst_case_cost_usd=")
                ]
                if budget_only:
                    min_w = min(c.worst_case_cost_usd for c in budget_only)
                    raise BudgetExceededError(
                        f"JIT Wave 2 replan requires ${min_w:.2f} worst-case, exceeding budget_limit_usd=${obj.budget_limit_usd:.2f}",
                        min_feasible_cost_usd=min_w,
                        budget_limit_usd=obj.budget_limit_usd,
                    )
            reasons = sorted({c.rejection_reason for c in relaxed if c.rejection_reason})[:4]
            raise NoFeasibleTopologyError(
                f"No feasible JIT Wave 2 topology across {len(relaxed)} candidate(s): {'; '.join(reasons) or 'none'}"
            )

    frontier = extract_pareto_frontier(feasible)
    selected, sel_guardrails = select_from_pareto_frontier(frontier, obj)
    packed_shards = shards_cache[selected.wave2_shards]
    rationale = (
        f"JIT Wave 2 replan ({obj.mode}): packed {len(contigs)} chromosome CRAMs into "
        f"{selected.wave2_shards} shard(s) via {selected.label()} "
        f"(est {selected.wall_minutes:.1f}m remaining, ${selected.expected_cost_usd:.2f} total expected)."
    )
    plan = TopologyPlan(
        selected=selected,
        pareto_frontier=frontier,
        mode=obj.mode,
        candidates_evaluated=len(all_cands),
        candidates_feasible=len(feasible),
        guardrails_applied=(*guardrails, *sel_guardrails),
        rationale=rationale,
    )
    return plan, packed_shards


__all__ = [
    "DEFAULT_CONTROLLER_HOURLY_USD",
    "DEFAULT_CROSS_REGION_USD_PER_GIB",
    "DEFAULT_SCRATCH_DISK_GIB",
    "DEFAULT_WAVE1_TIMEOUT_MINUTES",
    "DEFAULT_WAVE2_TIMEOUT_MINUTES",
    "DEFAULT_WAVE3_TIMEOUT_MINUTES",
    "GCP_FAMILY_CPU_QUOTA_METRICS",
    "GCP_QUOTA_METRIC_TO_GPU",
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
    "capacity_snapshot_from_preflight",
    "default_gcp_capacity_snapshot",
    "estimate_calibrated_stage_minutes",
    "estimate_sidecar_merge_minutes",
    "estimate_wave1_assay_minutes",
    "estimate_wave3_rank_minutes",
    "evaluate_topology_candidate",
    "extract_pareto_frontier",
    "format_topology_plan_table",
    "plan_optimal_topology",
    "replan_wave2_from_chrom_crams",
    "roofline_call_phase_shard_minutes",
    "select_from_pareto_frontier",
]
