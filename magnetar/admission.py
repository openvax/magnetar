"""Admission for independent subprocesses on one exclusively allocated worker.

Also provides phase-aware dynamic CPU/GPU admission, explicit GPU device leases,
per-worker capacity ledgers with headroom and measured peaks, remote-worker and
cross-driver isolation, stale/missing telemetry conservative fallback,
critical-path priority, anti-starvation backfill, and structured decision logs.
"""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import threading
import time
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, TextIO

from .execution import ACCESS_BY_TOOL, tool_policy

GIB = 1 << 30

PhaseKind = Literal["stage_cpu", "compute_gpu", "verify_publish"]
LocalityKind = Literal["local", "remote"]
TelemetryStatus = Literal["fresh", "stale", "missing"]

PHASE_KINDS: tuple[PhaseKind, ...] = ("stage_cpu", "compute_gpu", "verify_publish")

DECISION_REASONS: frozenset[str] = frozenset(
    {
        "admitted",
        "backfilled",
        "waiting_dependency",
        "waiting_cpu",
        "waiting_ram",
        "waiting_vram",
        "waiting_device_lease",
        "waiting_scratch",
        "waiting_transfer",
        "waiting_quota",
        "waiting_budget",
        "waiting_anti_starvation",
        "waiting_stale_telemetry_conservative",
        "waiting_placement",
        "waiting_worker_scope",
        "failed_upstream",
        "released",
        "failed",
    }
)

# Curated GPU tools with safe, verifiable boundaries between CPU input prep,
# GPU compute, and final output verification/publication.
PHASE_SPLITTABLE_GPU_TOOLS: frozenset[str] = frozenset(
    {
        "clairs",
        "deepsomatic",
        "deepvariant",
        "parabricks",
        "vaxrank+isovar+topiary",
    }
)


@dataclass(frozen=True)
class Task:
    run: Callable
    cpu: int
    ram: int
    scratch: int = 0
    transfers: int = 0
    vram: int = 0  # GiB on one exclusive device, zero for CPU work
    priority: int = 0


def snapshot(devices):
    """Sample this worker only. Never turn idle GPU percentages into capacity."""
    free = {}
    try:
        mem = dict(line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines())
        free["ram"] = int(mem["MemAvailable"].split()[0]) * 1024 // GIB
        group = Path("/sys/fs/cgroup")
        limit = (group / "memory.max").read_text().strip()
        if limit != "max":
            remaining = int(limit) - int((group / "memory.current").read_text())
            free["ram"] = min(free["ram"], max(0, remaining // GIB))
    except (OSError, KeyError, ValueError, IndexError):
        pass
    free["scratch"] = shutil.disk_usage(".").free // GIB
    if devices:
        try:
            rows = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
                text=True,
                timeout=5,
            )
            free["devices"] = {int(i): int(n) // 1024 for i, n in (line.split(",") for line in rows.splitlines())}
        except (OSError, subprocess.SubprocessError, ValueError):
            pass
    return free


def schedule(tasks, *, cpu, ram, scratch, devices, transfers, log, sample=snapshot, timeout=300):
    """Run a finite batch, drain on failure and keep device leases until subprocess exit.

    All quantities except CPU and transfer slots are GiB. Static capacity is
    a ceiling even when a task is still warming up. Missing observations can
    never increase the ceiling. Each batch belongs to exactly one worker.
    """
    capacity = {"cpu": cpu, "ram": ram, "scratch": scratch, "transfers": transfers}
    if any(type(n) is not int or n < 0 for n in (*capacity.values(), *devices.values())):
        raise ValueError("Invalid worker capacity")
    for name, task in tasks.items():
        if (
            any(type(n) is not int or n < 0 for n in (task.cpu, task.ram, task.scratch, task.transfers, task.vram))
            or min(task.ram, task.cpu) < 1
            or any(getattr(task, k) > v for k, v in capacity.items())
            or task.vram > max(devices.values(), default=0)
        ):
            raise ValueError(f"{name} exceeds worker capacity")
    pending = sorted(tasks, key=lambda k: (tasks[k].priority, bool(tasks[k].vram)), reverse=True)
    active = {}
    done = {}
    reasons = {}
    stalled = None

    def record(name, event, **fields):
        print(json.dumps(dict(task=name, at=time.time(), event=event, **fields)), file=log, flush=True)

    with ThreadPoolExecutor(max_workers=max(1, len(tasks))) as pool:
        while pending or active:
            for future in list(active):
                if future.done():
                    name, device = active.pop(future)
                    try:
                        done[name] = future.result()
                    except BaseException:
                        record(name, "failed", device=device)
                        raise
                    record(name, "released", device=device)
            if pending:
                free = sample(devices)
                available = {
                    k: min(v - sum(getattr(tasks[name], k) for name, _ in active.values()), free.get(k, v))
                    for k, v in capacity.items()
                }
                idle = {
                    i: min(v, free.get("devices", devices).get(i, 0))
                    for i, v in devices.items()
                    if all(i != gpu for _, gpu in active.values())
                }
                for name in pending.copy():
                    task = tasks[name]
                    need = {k: getattr(task, k) for k in capacity}
                    device = next((i for i, v in idle.items() if v >= task.vram), None) if task.vram else None
                    blocked = [k for k, v in need.items() if available[k] < v]
                    if task.vram and device is None:
                        blocked.append("gpu")
                    if blocked:
                        if reasons.get(name) != blocked:
                            record(name, "wait", blocked=blocked, available=available, idle=idle)
                            reasons[name] = blocked
                        continue
                    for k, v in need.items():
                        available[k] -= v
                    if device is not None:
                        del idle[device]
                    record(name, "start", request=need, device=device, vram=task.vram, observed=free)
                    active[pool.submit(task.run, device)] = (name, device)
                    pending.remove(name)
            if active:
                stalled = None
                wait(active, timeout=2, return_when=FIRST_COMPLETED)
            elif pending:
                if stalled is None:
                    stalled = time.monotonic()
                if time.monotonic() - stalled >= timeout:
                    raise TimeoutError(f"Worker pressure blocked {pending} for {timeout}s")
                time.sleep(1)
    return done


# ---------------------------------------------------------------------------
# Phase-aware dynamic scheduling, explicit GPU device leases, and capacity ledgers
# ---------------------------------------------------------------------------

_EPS = 1e-6


def _validate_nonnegative_number(value: float, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be a finite non-negative number, got {value!r}")


@dataclass(frozen=True)
class PhaseTask:
    """Schedulable execution phase with explicit CPU, memory, VRAM, scratch, I/O and placement bounds."""

    task_id: str
    stage_id: str
    phase: PhaseKind
    cpu: int
    ram_gb: float
    vram_gb: float = 0.0
    gpus: int = 0
    shared_gpu: bool = False
    scratch_gb: float = 0.0
    transfer_slots: int = 0
    depends_on: tuple[str, ...] = ()
    estimated_duration_s: float = 0.0
    critical_path_weight: float = 0.0
    priority: int = 0
    worker_id: str | None = None
    required_locality: LocalityKind | None = None
    required_gpu_type: str | None = None
    required_zone: str | None = None
    quota_requirements: tuple[tuple[str, int], ...] = ()
    estimated_cost_usd: float = 0.0
    allow_backfill: bool = True
    requires_verified_outputs: bool = True
    run: Callable[[ResourceReservation], Any] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.task_id, str) or not self.task_id.strip():
            raise ValueError("task_id must be a non-empty string")
        if not isinstance(self.stage_id, str) or not self.stage_id.strip():
            raise ValueError("stage_id must be a non-empty string")
        if self.phase not in PHASE_KINDS:
            raise ValueError(f"Invalid phase {self.phase!r}; expected one of {PHASE_KINDS}")
        if type(self.cpu) is not int or self.cpu < 1:
            raise ValueError(f"{self.task_id}: cpu must be a positive int, got {self.cpu!r}")
        _validate_nonnegative_number(self.ram_gb, f"{self.task_id}.ram_gb")
        if self.ram_gb <= 0:
            raise ValueError(f"{self.task_id}: ram_gb must be > 0")
        _validate_nonnegative_number(self.vram_gb, f"{self.task_id}.vram_gb")
        if type(self.gpus) is not int or self.gpus < 0:
            raise ValueError(f"{self.task_id}: gpus must be a non-negative int")
        _validate_nonnegative_number(self.scratch_gb, f"{self.task_id}.scratch_gb")
        if type(self.transfer_slots) is not int or self.transfer_slots < 0:
            raise ValueError(f"{self.task_id}: transfer_slots must be a non-negative int")
        _validate_nonnegative_number(self.estimated_duration_s, f"{self.task_id}.estimated_duration_s")
        _validate_nonnegative_number(self.critical_path_weight, f"{self.task_id}.critical_path_weight")
        _validate_nonnegative_number(self.estimated_cost_usd, f"{self.task_id}.estimated_cost_usd")
        if self.required_locality is not None and self.required_locality not in ("local", "remote"):
            raise ValueError(f"{self.task_id}: invalid required_locality {self.required_locality!r}")
        for q_key, q_amount in self.quota_requirements:
            if not isinstance(q_key, str) or not q_key:
                raise ValueError(f"{self.task_id}: invalid quota key {q_key!r}")
            if type(q_amount) is not int or q_amount < 0:
                raise ValueError(f"{self.task_id}: invalid quota amount {q_amount!r} for {q_key!r}")

    @property
    def required_gpus(self) -> int:
        if self.gpus > 0:
            return self.gpus
        return 1 if self.vram_gb > 0 else 0


@dataclass(frozen=True)
class DeviceLease:
    """Explicit GPU device lease token.

    A leased GPU can NEVER be reused solely because sampled utilization is low.
    Only explicit release (setting ``released_at`` via the ledger) frees the device.
    """

    lease_id: str
    worker_id: str
    driver_id: str
    device_index: int
    task_id: str
    vram_reserved_gb: float
    exclusive: bool = True
    acquired_at: float = 0.0
    released_at: float | None = None

    @property
    def is_active(self) -> bool:
        return self.released_at is None

    def to_dict(self) -> dict[str, Any]:
        return {
            "lease_id": self.lease_id,
            "worker_id": self.worker_id,
            "driver_id": self.driver_id,
            "device_index": self.device_index,
            "task_id": self.task_id,
            "vram_reserved_gb": self.vram_reserved_gb,
            "exclusive": self.exclusive,
            "acquired_at": self.acquired_at,
            "released_at": self.released_at,
        }


@dataclass(frozen=True)
class ResourceReservation:
    """Active resource reservation held by one executing task on one worker."""

    reservation_id: str
    worker_id: str
    driver_id: str
    task_id: str
    cpu: int
    ram_gb: float
    scratch_gb: float
    transfer_slots: int
    device_leases: tuple[DeviceLease, ...] = ()
    quota_claims: tuple[tuple[str, int], ...] = ()
    budget_reserved_usd: float = 0.0
    acquired_at: float = 0.0

    @property
    def device_indices(self) -> tuple[int, ...]:
        return tuple(lease.device_index for lease in self.device_leases)

    @property
    def lease_ids(self) -> tuple[str, ...]:
        return tuple(lease.lease_id for lease in self.device_leases)


@dataclass(frozen=True)
class WorkerTelemetry:
    """Point-in-time resource telemetry scoped to a single worker.

    Note: ``gpu_util_pct`` is recorded for observability only and MUST NEVER be
    interpreted as GPU availability or an implicit device lease release.
    """

    worker_id: str
    observed_at: float
    ram_used_gb: float | None = None
    ram_available_gb: float | None = None
    scratch_free_gb: float | None = None
    gpu_vram_used_gb: Mapping[int, float] = field(default_factory=dict)
    gpu_vram_free_gb: Mapping[int, float] = field(default_factory=dict)
    gpu_util_pct: Mapping[int, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.worker_id, str) or not self.worker_id:
            raise ValueError("WorkerTelemetry requires a non-empty worker_id")
        _validate_nonnegative_number(self.observed_at, "observed_at")
        if self.ram_used_gb is not None:
            _validate_nonnegative_number(self.ram_used_gb, "ram_used_gb")
        if self.ram_available_gb is not None:
            _validate_nonnegative_number(self.ram_available_gb, "ram_available_gb")
        if self.scratch_free_gb is not None:
            _validate_nonnegative_number(self.scratch_free_gb, "scratch_free_gb")


@dataclass(frozen=True)
class AdmissionDecision:
    """Structured audit record explaining why each task started, backfilled, waited, or ended."""

    timestamp: float
    task_id: str
    stage_id: str
    phase: PhaseKind
    action: str
    reason: str
    worker_id: str | None = None
    driver_id: str = "default"
    device_indices: tuple[int, ...] = ()
    lease_ids: tuple[str, ...] = ()
    telemetry_status: TelemetryStatus = "missing"
    admission_mode: Literal["dynamic", "conservative_static"] = "conservative_static"
    critical_path_score: float = 0.0
    bypasses: int = 0
    details: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.reason not in DECISION_REASONS:
            raise ValueError(f"Unknown decision reason {self.reason!r}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "timestamp": round(self.timestamp, 6),
            "task_id": self.task_id,
            "stage_id": self.stage_id,
            "phase": self.phase,
            "action": self.action,
            "reason": self.reason,
            "worker_id": self.worker_id,
            "driver_id": self.driver_id,
            "device_indices": list(self.device_indices),
            "lease_ids": list(self.lease_ids),
            "telemetry_status": self.telemetry_status,
            "admission_mode": self.admission_mode,
            "critical_path_score": round(self.critical_path_score, 3),
            "bypasses": self.bypasses,
            "details": dict(self.details),
        }


@dataclass(frozen=True)
class AdmissionPolicy:
    """Policy governing critical-path priority, backfill anti-starvation, and telemetry conservatism."""

    use_critical_path_priority: bool = True
    allow_backfill: bool = True
    allow_backfill_on_stale_telemetry: bool = False
    max_backfill_bypasses: int = 3
    max_wait_before_drain_s: float | None = None

    def __post_init__(self) -> None:
        if type(self.max_backfill_bypasses) is not int or self.max_backfill_bypasses < 0:
            raise ValueError("max_backfill_bypasses must be a non-negative int")
        if self.max_wait_before_drain_s is not None:
            _validate_nonnegative_number(self.max_wait_before_drain_s, "max_wait_before_drain_s")


class WorkerCapacityLedger:
    """Per-worker resource reservation, explicit GPU lease, headroom and peak-watermark ledger.

    Invariants enforced:
    - Host RAM, VRAM, scratch, CPU, and transfer slots are tracked independently.
    - Explicit headroom is reserved and never allocated.
    - GPU reuse requires explicit lease release (never inferred from 0% GPU util).
    - Missing or stale telemetry reverts cleanly to conservative static admission
      while preserving active measured peak watermarks so late spikes never vanish.
    - Telemetry from another ``worker_id`` is strictly rejected.
    - Reservations and leases are scoped by ``driver_id`` so one driver cannot
      release or steal another driver's capacity.
    """

    def __init__(
        self,
        worker_id: str,
        *,
        host_cpu: int,
        host_ram_gb: float,
        scratch_gb: float,
        transfer_slots: int,
        devices: Mapping[int, float] | None = None,
        host_id: str | None = None,
        locality: LocalityKind = "local",
        driver_id: str = "default",
        gpu_type: str = "",
        zone: str = "",
        ram_headroom_gb: float = 0.0,
        vram_headroom_gb: float = 0.0,
        scratch_headroom_gb: float = 0.0,
        max_telemetry_age_s: float = 30.0,
        stale_telemetry_ram_reserve_ratio: float = 0.10,
        hourly_cost_usd: float = 0.0,
    ) -> None:
        if not isinstance(worker_id, str) or not worker_id.strip():
            raise ValueError("worker_id must be a non-empty string")
        if locality not in ("local", "remote"):
            raise ValueError(f"locality must be 'local' or 'remote', got {locality!r}")
        if type(host_cpu) is not int or host_cpu < 1:
            raise ValueError(f"host_cpu must be >= 1, got {host_cpu!r}")
        _validate_nonnegative_number(host_ram_gb, "host_ram_gb")
        if host_ram_gb <= 0:
            raise ValueError("host_ram_gb must be > 0")
        _validate_nonnegative_number(scratch_gb, "scratch_gb")
        if type(transfer_slots) is not int or transfer_slots < 0:
            raise ValueError("transfer_slots must be a non-negative int")
        _validate_nonnegative_number(ram_headroom_gb, "ram_headroom_gb")
        _validate_nonnegative_number(vram_headroom_gb, "vram_headroom_gb")
        _validate_nonnegative_number(scratch_headroom_gb, "scratch_headroom_gb")
        _validate_nonnegative_number(max_telemetry_age_s, "max_telemetry_age_s")
        _validate_nonnegative_number(stale_telemetry_ram_reserve_ratio, "stale_telemetry_ram_reserve_ratio")
        if stale_telemetry_ram_reserve_ratio >= 1.0:
            raise ValueError("stale_telemetry_ram_reserve_ratio must be < 1.0")
        _validate_nonnegative_number(hourly_cost_usd, "hourly_cost_usd")

        parsed_devices: dict[int, float] = {}
        for idx, vram in (devices or {}).items():
            if type(idx) is not int or idx < 0:
                raise ValueError(f"Invalid GPU device index {idx!r}")
            _validate_nonnegative_number(vram, f"devices[{idx}]")
            if vram <= vram_headroom_gb and vram > 0:
                raise ValueError(f"Device {idx} VRAM ({vram} GiB) must exceed vram_headroom_gb ({vram_headroom_gb} GiB)")
            parsed_devices[idx] = float(vram)

        if ram_headroom_gb >= host_ram_gb:
            raise ValueError("ram_headroom_gb must be strictly less than host_ram_gb")
        if scratch_gb > 0 and scratch_headroom_gb >= scratch_gb:
            raise ValueError("scratch_headroom_gb must be strictly less than scratch_gb")

        self.worker_id = worker_id
        self.host_id = host_id or worker_id
        self.locality: LocalityKind = locality
        self.driver_id = driver_id
        self.host_cpu = host_cpu
        self.host_ram_gb = float(host_ram_gb)
        self.scratch_gb = float(scratch_gb)
        self.transfer_slots = transfer_slots
        self.devices: dict[int, float] = parsed_devices
        self.gpu_type = gpu_type
        self.zone = zone
        self.ram_headroom_gb = float(ram_headroom_gb)
        self.vram_headroom_gb = float(vram_headroom_gb)
        self.scratch_headroom_gb = float(scratch_headroom_gb)
        self.max_telemetry_age_s = float(max_telemetry_age_s)
        self.stale_telemetry_ram_reserve_ratio = float(stale_telemetry_ram_reserve_ratio)
        self.hourly_cost_usd = float(hourly_cost_usd)

        self._lock = threading.RLock()
        self._seq = 0
        self._reservations: dict[str, ResourceReservation] = {}
        self._device_leases: dict[int, list[DeviceLease]] = {idx: [] for idx in self.devices}
        self._released_leases: list[DeviceLease] = []
        self._telemetry: WorkerTelemetry | None = None

        # Active observed watermarks stay latched while active tasks exist so a
        # late memory spike cannot vanish if telemetry subsequently goes stale.
        self._active_observed_ram_watermark_gb: float = 0.0
        self._active_observed_scratch_watermark_gb: float = 0.0
        self._active_observed_vram_watermark_gb: dict[int, float] = {idx: 0.0 for idx in self.devices}

        # Historical peaks across the lifetime of this ledger.
        self.peak_cpu_reserved: int = 0
        self.peak_ram_reserved_gb: float = 0.0
        self.peak_ram_observed_gb: float = 0.0
        self.peak_scratch_reserved_gb: float = 0.0
        self.peak_scratch_observed_gb: float = 0.0
        self.peak_transfers_reserved: int = 0
        self.peak_vram_reserved_gb: dict[int, float] = {idx: 0.0 for idx in self.devices}
        self.peak_vram_observed_gb: dict[int, float] = {idx: 0.0 for idx in self.devices}

    @property
    def usable_ram_static_gb(self) -> float:
        return max(0.0, self.host_ram_gb - self.ram_headroom_gb)

    @property
    def conservative_ram_static_gb(self) -> float:
        extra_reserve = self.host_ram_gb * self.stale_telemetry_ram_reserve_ratio
        return max(0.0, self.host_ram_gb - self.ram_headroom_gb - extra_reserve)

    @property
    def usable_scratch_static_gb(self) -> float:
        return max(0.0, self.scratch_gb - self.scratch_headroom_gb)

    def usable_device_vram_static_gb(self, device_index: int) -> float:
        return max(0.0, self.devices[device_index] - self.vram_headroom_gb)

    def record_telemetry(self, telemetry: WorkerTelemetry) -> None:
        """Record a telemetry snapshot strictly scoped to this worker."""
        if telemetry.worker_id != self.worker_id:
            raise ValueError(
                f"Cross-worker telemetry rejected: ledger is for {self.worker_id!r}, "
                f"received telemetry for {telemetry.worker_id!r}"
            )
        with self._lock:
            self._telemetry = telemetry
            obs_ram_used = self._observed_ram_used_gb(telemetry)
            if obs_ram_used is not None:
                self.peak_ram_observed_gb = max(self.peak_ram_observed_gb, obs_ram_used)
                if self._reservations:
                    self._active_observed_ram_watermark_gb = max(self._active_observed_ram_watermark_gb, obs_ram_used)
            if telemetry.scratch_free_gb is not None:
                obs_scratch_used = max(0.0, self.scratch_gb - telemetry.scratch_free_gb)
                self.peak_scratch_observed_gb = max(self.peak_scratch_observed_gb, obs_scratch_used)
                if self._reservations:
                    self._active_observed_scratch_watermark_gb = max(
                        self._active_observed_scratch_watermark_gb, obs_scratch_used
                    )
            for idx in self.devices:
                obs_vram = self._observed_vram_used_gb(telemetry, idx)
                if obs_vram is not None:
                    self.peak_vram_observed_gb[idx] = max(self.peak_vram_observed_gb[idx], obs_vram)
                    if self._device_leases[idx]:
                        self._active_observed_vram_watermark_gb[idx] = max(
                            self._active_observed_vram_watermark_gb[idx], obs_vram
                        )

    def _observed_ram_used_gb(self, telemetry: WorkerTelemetry) -> float | None:
        used_candidates: list[float] = []
        if telemetry.ram_used_gb is not None:
            used_candidates.append(float(telemetry.ram_used_gb))
        if telemetry.ram_available_gb is not None:
            used_candidates.append(max(0.0, self.host_ram_gb - float(telemetry.ram_available_gb)))
        return max(used_candidates) if used_candidates else None

    def _observed_vram_used_gb(self, telemetry: WorkerTelemetry, idx: int) -> float | None:
        used_candidates: list[float] = []
        if idx in telemetry.gpu_vram_used_gb:
            used_candidates.append(float(telemetry.gpu_vram_used_gb[idx]))
        if idx in telemetry.gpu_vram_free_gb:
            used_candidates.append(max(0.0, self.devices[idx] - float(telemetry.gpu_vram_free_gb[idx])))
        return max(used_candidates) if used_candidates else None

    def telemetry_status(self, now: float) -> TelemetryStatus:
        with self._lock:
            if self._telemetry is None:
                return "missing"
            age = now - self._telemetry.observed_at
            if age < 0 or age > self.max_telemetry_age_s:
                return "stale"
            return "fresh"

    def reserved_totals(self) -> dict[str, Any]:
        with self._lock:
            cpu_used = sum(r.cpu for r in self._reservations.values())
            ram_used = sum(r.ram_gb for r in self._reservations.values())
            scratch_used = sum(r.scratch_gb for r in self._reservations.values())
            transfers_used = sum(r.transfer_slots for r in self._reservations.values())
            vram_by_device = {
                idx: sum(lease.vram_reserved_gb for lease in leases)
                for idx, leases in self._device_leases.items()
            }
            return {
                "cpu": cpu_used,
                "ram_gb": ram_used,
                "scratch_gb": scratch_used,
                "transfer_slots": transfers_used,
                "device_vram_gb": vram_by_device,
            }

    def available_resources(self, now: float) -> dict[str, Any]:
        """Compute current available capacity respecting static headroom, telemetry, and GPU leases.

        Static capacity minus headroom is ALWAYS a hard upper bound, even during
        task warmup. Fresh telemetry can only tighten availability (e.g. during
        a late memory spike), never loosen it. Stale or missing telemetry reverts
        to conservative static admission while retaining active peak watermarks.
        """
        with self._lock:
            status = self.telemetry_status(now)
            reserved = self.reserved_totals()

            cpu_free = max(0, self.host_cpu - reserved["cpu"])
            transfers_free = max(0, self.transfer_slots - reserved["transfer_slots"])

            # RAM: always bounded by static headroom, active watermark, and fresh telemetry.
            effective_ram_used = max(reserved["ram_gb"], self._active_observed_ram_watermark_gb)
            ram_free_dynamic = max(0.0, self.usable_ram_static_gb - effective_ram_used)
            if status == "fresh" and self._telemetry is not None:
                obs_ram_used = self._observed_ram_used_gb(self._telemetry)
                if obs_ram_used is not None:
                    ram_free_dynamic = min(ram_free_dynamic, max(0.0, self.usable_ram_static_gb - obs_ram_used))
                if self._telemetry.ram_available_gb is not None:
                    ram_free_dynamic = min(
                        ram_free_dynamic, max(0.0, self._telemetry.ram_available_gb - self.ram_headroom_gb)
                    )
                ram_free_effective = ram_free_dynamic
            else:
                ram_free_conservative = max(0.0, self.conservative_ram_static_gb - effective_ram_used)
                ram_free_effective = min(ram_free_dynamic, ram_free_conservative)

            # Scratch: separate limit from RAM and VRAM.
            effective_scratch_used = max(reserved["scratch_gb"], self._active_observed_scratch_watermark_gb)
            scratch_free = max(0.0, self.usable_scratch_static_gb - effective_scratch_used)
            if status == "fresh" and self._telemetry is not None and self._telemetry.scratch_free_gb is not None:
                scratch_free = min(scratch_free, max(0.0, self._telemetry.scratch_free_gb - self.scratch_headroom_gb))

            # Per-device VRAM and explicit lease status.
            # CRITICAL: gpu_util_pct is NEVER inspected to determine availability!
            device_vram_free: dict[int, float] = {}
            exclusive_free_devices: list[int] = []
            shareable_devices: list[int] = []
            for idx in sorted(self.devices):
                leases = self._device_leases[idx]
                static_cap = self.usable_device_vram_static_gb(idx)
                vram_reserved = reserved["device_vram_gb"][idx]
                effective_vram_used = max(vram_reserved, self._active_observed_vram_watermark_gb[idx])
                vram_free = max(0.0, static_cap - effective_vram_used)
                if status == "fresh" and self._telemetry is not None:
                    obs_vram = self._observed_vram_used_gb(self._telemetry, idx)
                    if obs_vram is not None:
                        vram_free = min(vram_free, max(0.0, static_cap - obs_vram))
                    if idx in self._telemetry.gpu_vram_free_gb:
                        vram_free = min(
                            vram_free, max(0.0, self._telemetry.gpu_vram_free_gb[idx] - self.vram_headroom_gb)
                        )
                if not leases:
                    exclusive_free_devices.append(idx)
                    shareable_devices.append(idx)
                    device_vram_free[idx] = vram_free
                elif all(not lease.exclusive for lease in leases):
                    shareable_devices.append(idx)
                    device_vram_free[idx] = vram_free
                else:
                    # Exclusively leased: zero available VRAM for any other process
                    # until the current owner explicitly releases its DeviceLease!
                    device_vram_free[idx] = 0.0

            return {
                "telemetry_status": status,
                "admission_mode": "dynamic" if status == "fresh" else "conservative_static",
                "cpu_free": cpu_free,
                "ram_free_gb": ram_free_effective,
                "ram_free_without_stale_penalty_gb": ram_free_dynamic,
                "scratch_free_gb": scratch_free,
                "transfers_free": transfers_free,
                "device_vram_free_gb": device_vram_free,
                "exclusive_free_devices": tuple(exclusive_free_devices),
                "shareable_devices": tuple(shareable_devices),
                "reserved": reserved,
            }

    def can_ever_fit(self, task: PhaseTask) -> bool:
        """Return True if the task fits within this worker's static usable limits when idle."""
        if task.cpu > self.host_cpu:
            return False
        if task.ram_gb > self.usable_ram_static_gb + _EPS:
            return False
        if task.scratch_gb > self.usable_scratch_static_gb + _EPS:
            return False
        if task.transfer_slots > self.transfer_slots:
            return False
        needed_gpus = task.required_gpus
        if needed_gpus > 0:
            eligible = [
                idx
                for idx in self.devices
                if self.usable_device_vram_static_gb(idx) + _EPS >= task.vram_gb
            ]
            if len(eligible) < needed_gpus:
                return False
        return True

    def check_fit(
        self,
        task: PhaseTask,
        now: float,
        *,
        is_backfill: bool = False,
        allow_backfill_on_stale: bool = False,
    ) -> tuple[bool, str | None, tuple[int, ...], dict[str, Any]]:
        """Evaluate whether ``task`` can safely be admitted on this worker at ``now``."""
        avail = self.available_resources(now)
        status: TelemetryStatus = avail["telemetry_status"]
        details: dict[str, Any] = {
            "worker_id": self.worker_id,
            "telemetry_status": status,
            "cpu_free": avail["cpu_free"],
            "ram_free_gb": round(avail["ram_free_gb"], 3),
            "scratch_free_gb": round(avail["scratch_free_gb"], 3),
            "transfers_free": avail["transfers_free"],
        }

        if is_backfill and status != "fresh" and not allow_backfill_on_stale:
            return False, "waiting_stale_telemetry_conservative", (), details

        if task.cpu > avail["cpu_free"]:
            return False, "waiting_cpu", (), details

        if task.ram_gb > avail["ram_free_gb"] + _EPS:
            if status != "fresh" and task.ram_gb <= avail["ram_free_without_stale_penalty_gb"] + _EPS:
                details["ram_free_dynamic_gb"] = round(avail["ram_free_without_stale_penalty_gb"], 3)
                return False, "waiting_stale_telemetry_conservative", (), details
            return False, "waiting_ram", (), details

        if task.scratch_gb > avail["scratch_free_gb"] + _EPS:
            return False, "waiting_scratch", (), details

        if task.transfer_slots > avail["transfers_free"]:
            return False, "waiting_transfer", (), details

        needed_gpus = task.required_gpus
        if needed_gpus > 0:
            candidate_pool = (
                list(avail["shareable_devices"]) if task.shared_gpu else list(avail["exclusive_free_devices"])
            )
            details["candidate_devices"] = candidate_pool
            details["device_vram_free_gb"] = {
                idx: round(v, 3) for idx, v in avail["device_vram_free_gb"].items()
            }
            if len(candidate_pool) < needed_gpus:
                return False, "waiting_device_lease", (), details
            fitting = [
                idx
                for idx in candidate_pool
                if avail["device_vram_free_gb"][idx] + _EPS >= task.vram_gb
            ]
            # Prefer devices with least excess VRAM (best-fit) to leave larger cards free.
            fitting.sort(key=lambda idx: (avail["device_vram_free_gb"][idx], idx))
            if len(fitting) < needed_gpus:
                return False, "waiting_vram", (), details
            return True, None, tuple(fitting[:needed_gpus]), details

        return True, None, (), details

    def reserve(
        self,
        task: PhaseTask,
        now: float,
        *,
        driver_id: str | None = None,
        device_indices: tuple[int, ...] | None = None,
        quota_claims: tuple[tuple[str, int], ...] = (),
        budget_reserved_usd: float = 0.0,
        is_backfill: bool = False,
        allow_backfill_on_stale: bool = False,
    ) -> ResourceReservation:
        """Atomically reserve host resources and explicit GPU device leases."""
        owner_driver = driver_id or self.driver_id
        with self._lock:
            fits, reason, auto_devices, _ = self.check_fit(
                task,
                now,
                is_backfill=is_backfill,
                allow_backfill_on_stale=allow_backfill_on_stale,
            )
            if not fits:
                raise RuntimeError(
                    f"Cannot reserve {task.task_id!r} on {self.worker_id!r}: blocked by {reason}"
                )
            chosen_devices = device_indices if device_indices is not None else auto_devices
            if len(chosen_devices) != task.required_gpus:
                raise ValueError(
                    f"{task.task_id}: expected {task.required_gpus} GPU devices, got {len(chosen_devices)}"
                )
            if len(set(chosen_devices)) != len(chosen_devices):
                raise ValueError(f"{task.task_id}: duplicate GPU device indices {chosen_devices}")

            leases: list[DeviceLease] = []
            avail = self.available_resources(now)
            for dev in chosen_devices:
                if dev not in self.devices:
                    raise ValueError(f"Unknown GPU device {dev} on worker {self.worker_id!r}")
                existing = self._device_leases[dev]
                if existing and (not task.shared_gpu or any(lease.exclusive for lease in existing)):
                    raise RuntimeError(
                        f"GPU device {dev} on worker {self.worker_id!r} still has an active lease"
                    )
                if avail["device_vram_free_gb"][dev] + _EPS < task.vram_gb:
                    raise RuntimeError(
                        f"GPU device {dev} on worker {self.worker_id!r} lacks VRAM headroom for {task.task_id!r}"
                    )
                self._seq += 1
                leases.append(
                    DeviceLease(
                        lease_id=f"lease:{self.worker_id}:gpu{dev}:{self._seq}",
                        worker_id=self.worker_id,
                        driver_id=owner_driver,
                        device_index=dev,
                        task_id=task.task_id,
                        vram_reserved_gb=task.vram_gb,
                        exclusive=not task.shared_gpu,
                        acquired_at=now,
                    )
                )

            self._seq += 1
            res = ResourceReservation(
                reservation_id=f"res:{self.worker_id}:{self._seq}",
                worker_id=self.worker_id,
                driver_id=owner_driver,
                task_id=task.task_id,
                cpu=task.cpu,
                ram_gb=task.ram_gb,
                scratch_gb=task.scratch_gb,
                transfer_slots=task.transfer_slots,
                device_leases=tuple(leases),
                quota_claims=quota_claims,
                budget_reserved_usd=budget_reserved_usd,
                acquired_at=now,
            )
            self._reservations[res.reservation_id] = res
            for lease in leases:
                self._device_leases[lease.device_index].append(lease)

            totals = self.reserved_totals()
            self.peak_cpu_reserved = max(self.peak_cpu_reserved, totals["cpu"])
            self.peak_ram_reserved_gb = max(self.peak_ram_reserved_gb, totals["ram_gb"])
            self.peak_scratch_reserved_gb = max(self.peak_scratch_reserved_gb, totals["scratch_gb"])
            self.peak_transfers_reserved = max(self.peak_transfers_reserved, totals["transfer_slots"])
            for idx, vram_used in totals["device_vram_gb"].items():
                self.peak_vram_reserved_gb[idx] = max(self.peak_vram_reserved_gb[idx], vram_used)
            return res

    def release(
        self,
        reservation_id: str,
        now: float,
        *,
        driver_id: str | None = None,
    ) -> ResourceReservation:
        """Explicitly release a reservation and all GPU device leases it holds."""
        with self._lock:
            if reservation_id not in self._reservations:
                raise KeyError(f"Unknown reservation_id {reservation_id!r} on worker {self.worker_id!r}")
            res = self._reservations[reservation_id]
            if driver_id is not None and res.driver_id != driver_id:
                raise PermissionError(
                    f"Driver {driver_id!r} cannot release reservation {reservation_id!r} owned by {res.driver_id!r}"
                )
            del self._reservations[reservation_id]

            released_leases: list[DeviceLease] = []
            for lease in res.device_leases:
                active_list = self._device_leases[lease.device_index]
                self._device_leases[lease.device_index] = [
                    item for item in active_list if item.lease_id != lease.lease_id
                ]
                closed = DeviceLease(
                    lease_id=lease.lease_id,
                    worker_id=lease.worker_id,
                    driver_id=lease.driver_id,
                    device_index=lease.device_index,
                    task_id=lease.task_id,
                    vram_reserved_gb=lease.vram_reserved_gb,
                    exclusive=lease.exclusive,
                    acquired_at=lease.acquired_at,
                    released_at=now,
                )
                self._released_leases.append(closed)
                released_leases.append(closed)
                if not self._device_leases[lease.device_index]:
                    self._active_observed_vram_watermark_gb[lease.device_index] = 0.0
                else:
                    rem_vram = sum(item.vram_reserved_gb for item in self._device_leases[lease.device_index])
                    self._active_observed_vram_watermark_gb[lease.device_index] = max(
                        rem_vram,
                        self._active_observed_vram_watermark_gb[lease.device_index] - lease.vram_reserved_gb,
                    )

            if not self._reservations:
                self._active_observed_ram_watermark_gb = 0.0
                self._active_observed_scratch_watermark_gb = 0.0
            else:
                totals = self.reserved_totals()
                # Release only the exiting task's declared share while retaining any
                # unexplained spike excess attributable to still-running tasks.
                self._active_observed_ram_watermark_gb = max(
                    totals["ram_gb"],
                    self._active_observed_ram_watermark_gb - res.ram_gb,
                )
                self._active_observed_scratch_watermark_gb = max(
                    totals["scratch_gb"],
                    self._active_observed_scratch_watermark_gb - res.scratch_gb,
                )
                if self.telemetry_status(now) == "fresh" and self._telemetry is not None:
                    obs_ram = self._observed_ram_used_gb(self._telemetry)
                    if obs_ram is not None:
                        self._active_observed_ram_watermark_gb = max(
                            totals["ram_gb"],
                            min(self._active_observed_ram_watermark_gb, obs_ram),
                        )
                    if self._telemetry.scratch_free_gb is not None:
                        obs_scratch = max(0.0, self.scratch_gb - self._telemetry.scratch_free_gb)
                        self._active_observed_scratch_watermark_gb = max(
                            totals["scratch_gb"],
                            min(self._active_observed_scratch_watermark_gb, obs_scratch),
                        )

            return ResourceReservation(
                reservation_id=res.reservation_id,
                worker_id=res.worker_id,
                driver_id=res.driver_id,
                task_id=res.task_id,
                cpu=res.cpu,
                ram_gb=res.ram_gb,
                scratch_gb=res.scratch_gb,
                transfer_slots=res.transfer_slots,
                device_leases=tuple(released_leases),
                quota_claims=res.quota_claims,
                budget_reserved_usd=res.budget_reserved_usd,
                acquired_at=res.acquired_at,
            )

    def active_reservations(self) -> tuple[ResourceReservation, ...]:
        with self._lock:
            return tuple(self._reservations.values())

    def active_device_leases(self) -> tuple[DeviceLease, ...]:
        with self._lock:
            return tuple(lease for leases in self._device_leases.values() for lease in leases)

    def released_device_leases(self) -> tuple[DeviceLease, ...]:
        with self._lock:
            return tuple(self._released_leases)

    def summary(self) -> dict[str, Any]:
        with self._lock:
            return {
                "worker_id": self.worker_id,
                "host_id": self.host_id,
                "locality": self.locality,
                "driver_id": self.driver_id,
                "host_cpu": self.host_cpu,
                "host_ram_gb": self.host_ram_gb,
                "ram_headroom_gb": self.ram_headroom_gb,
                "scratch_gb": self.scratch_gb,
                "transfer_slots": self.transfer_slots,
                "devices": dict(self.devices),
                "vram_headroom_gb": self.vram_headroom_gb,
                "active_reservations": len(self._reservations),
                "active_device_leases": sum(len(v) for v in self._device_leases.values()),
                "peak_cpu_reserved": self.peak_cpu_reserved,
                "peak_ram_reserved_gb": round(self.peak_ram_reserved_gb, 3),
                "peak_ram_observed_gb": round(self.peak_ram_observed_gb, 3),
                "peak_ram_gb": round(max(self.peak_ram_reserved_gb, self.peak_ram_observed_gb), 3),
                "peak_scratch_reserved_gb": round(self.peak_scratch_reserved_gb, 3),
                "peak_transfers_reserved": self.peak_transfers_reserved,
                "peak_vram_reserved_gb": {k: round(v, 3) for k, v in self.peak_vram_reserved_gb.items()},
                "peak_vram_observed_gb": {k: round(v, 3) for k, v in self.peak_vram_observed_gb.items()},
            }


class HostAllocationRegistry:
    """Prevents double-counting a physical host's capacity or GPU devices across drivers."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._host_totals: dict[str, dict[str, Any]] = {}
        self._claims: dict[str, list[WorkerCapacityLedger]] = {}

    def declare_physical_host(
        self,
        host_id: str,
        *,
        host_cpu: int,
        host_ram_gb: float,
        scratch_gb: float,
        transfer_slots: int,
        devices: Mapping[int, float] | None = None,
    ) -> None:
        with self._lock:
            self._host_totals[host_id] = {
                "host_cpu": host_cpu,
                "host_ram_gb": float(host_ram_gb),
                "scratch_gb": float(scratch_gb),
                "transfer_slots": transfer_slots,
                "devices": {int(k): float(v) for k, v in (devices or {}).items()},
            }

    def register_ledger(self, ledger: WorkerCapacityLedger) -> None:
        with self._lock:
            host_id = ledger.host_id
            existing = self._claims.setdefault(host_id, [])
            for other in existing:
                if other is ledger:
                    return
                if other.worker_id == ledger.worker_id:
                    raise ValueError(
                        f"Capacity double-count detected: worker {ledger.worker_id!r} on host {host_id!r} "
                        f"is already registered by driver {other.driver_id!r}"
                    )
                overlap_devs = set(other.devices) & set(ledger.devices)
                if overlap_devs:
                    raise ValueError(
                        f"Capacity double-count detected: GPU device(s) {sorted(overlap_devs)} on host {host_id!r} "
                        f"already claimed by worker {other.worker_id!r} (driver {other.driver_id!r})"
                    )
            if host_id in self._host_totals:
                totals = self._host_totals[host_id]
                new_cpu = sum(w.host_cpu for w in existing) + ledger.host_cpu
                new_ram = sum(w.host_ram_gb for w in existing) + ledger.host_ram_gb
                new_scratch = sum(w.scratch_gb for w in existing) + ledger.scratch_gb
                new_transfers = sum(w.transfer_slots for w in existing) + ledger.transfer_slots
                if new_cpu > totals["host_cpu"]:
                    raise ValueError(
                        f"Capacity double-count detected on host {host_id!r}: "
                        f"claimed CPU {new_cpu} exceeds physical {totals['host_cpu']}"
                    )
                if new_ram > totals["host_ram_gb"] + _EPS:
                    raise ValueError(
                        f"Capacity double-count detected on host {host_id!r}: "
                        f"claimed RAM {new_ram:.1f} GiB exceeds physical {totals['host_ram_gb']:.1f} GiB"
                    )
                if new_scratch > totals["scratch_gb"] + _EPS:
                    raise ValueError(
                        f"Capacity double-count detected on host {host_id!r}: "
                        f"claimed scratch {new_scratch:.1f} GiB exceeds physical {totals['scratch_gb']:.1f} GiB"
                    )
                if new_transfers > totals["transfer_slots"]:
                    raise ValueError(
                        f"Capacity double-count detected on host {host_id!r}: "
                        f"claimed transfer slots {new_transfers} exceeds physical {totals['transfer_slots']}"
                    )
                for dev, vram in ledger.devices.items():
                    if dev not in totals["devices"] or vram > totals["devices"][dev] + _EPS:
                        raise ValueError(
                            f"Capacity double-count detected on host {host_id!r}: "
                            f"device {dev} ({vram} GiB) exceeds physical host devices {totals['devices']}"
                        )
            elif existing:
                # Without explicit physical host partition limits, multiple independent
                # ledgers claiming the same host_id risk silent double-counting.
                raise ValueError(
                    f"Capacity double-count detected: host {host_id!r} already owned by "
                    f"{existing[0].worker_id!r}; declare physical host totals to partition safely"
                )
            existing.append(ledger)


class ClusterCapacityPool:
    """Collection of isolated per-worker ledgers keeping local and remote capacity strictly separate."""

    def __init__(self, registry: HostAllocationRegistry | None = None) -> None:
        self._workers: dict[str, WorkerCapacityLedger] = {}
        self.registry = registry or HostAllocationRegistry()

    def register_worker(self, ledger: WorkerCapacityLedger) -> None:
        if ledger.worker_id in self._workers:
            raise ValueError(f"Worker {ledger.worker_id!r} already registered in pool")
        self.registry.register_ledger(ledger)
        self._workers[ledger.worker_id] = ledger

    def get_worker(self, worker_id: str) -> WorkerCapacityLedger:
        return self._workers[worker_id]

    def workers(self, *, locality: LocalityKind | None = None) -> tuple[WorkerCapacityLedger, ...]:
        if locality is None:
            return tuple(self._workers.values())
        return tuple(w for w in self._workers.values() if w.locality == locality)

    def local_capacity_summary(self) -> dict[str, Any]:
        """Summarize ONLY local worker capacity; remote workers are NEVER included."""
        locals_only = self.workers(locality="local")
        return {
            "worker_ids": [w.worker_id for w in locals_only],
            "cpu": sum(w.host_cpu for w in locals_only),
            "ram_gb": sum(w.host_ram_gb for w in locals_only),
            "usable_ram_gb": sum(w.usable_ram_static_gb for w in locals_only),
            "scratch_gb": sum(w.scratch_gb for w in locals_only),
            "transfer_slots": sum(w.transfer_slots for w in locals_only),
            "gpu_count": sum(len(w.devices) for w in locals_only),
        }

    def remote_capacity_summary(self) -> dict[str, Any]:
        """Summarize remote worker capacity separately from local capacity."""
        remotes_only = self.workers(locality="remote")
        return {
            "worker_ids": [w.worker_id for w in remotes_only],
            "cpu": sum(w.host_cpu for w in remotes_only),
            "ram_gb": sum(w.host_ram_gb for w in remotes_only),
            "usable_ram_gb": sum(w.usable_ram_static_gb for w in remotes_only),
            "scratch_gb": sum(w.scratch_gb for w in remotes_only),
            "transfer_slots": sum(w.transfer_slots for w in remotes_only),
            "gpu_count": sum(len(w.devices) for w in remotes_only),
        }

    def total_active_reservations(self) -> int:
        return sum(len(w.active_reservations()) for w in self._workers.values())

    def total_active_device_leases(self) -> int:
        return sum(len(w.active_device_leases()) for w in self._workers.values())


class QuotaPool:
    """Driver-scoped quota reservation ledger (e.g. regional GPU or vCPU quotas)."""

    def __init__(self, limits: Mapping[str, int] | None = None) -> None:
        self._lock = threading.RLock()
        self.limits: dict[str, int] = {}
        for key, value in (limits or {}).items():
            if type(value) is not int or value < 0:
                raise ValueError(f"Quota limit for {key!r} must be a non-negative int, got {value!r}")
            self.limits[key] = value
        self._claims: dict[tuple[str, str], tuple[tuple[str, int], ...]] = {}

    def used(self, key: str) -> int:
        with self._lock:
            return sum(amount for reqs in self._claims.values() for k, amount in reqs if k == key)

    def available(self, key: str) -> int | None:
        with self._lock:
            if key not in self.limits:
                return None
            return max(0, self.limits[key] - self.used(key))

    def can_claim(self, requirements: Sequence[tuple[str, int]]) -> tuple[bool, str | None, dict[str, Any]]:
        with self._lock:
            for key, amount in requirements:
                if amount <= 0:
                    continue
                if key not in self.limits:
                    continue
                free = self.limits[key] - self.used(key)
                if amount > free:
                    return False, key, {"quota_key": key, "needed": amount, "available": free, "limit": self.limits[key]}
            return True, None, {}

    def claim(self, driver_id: str, task_id: str, requirements: Sequence[tuple[str, int]]) -> tuple[tuple[str, int], ...]:
        with self._lock:
            ok, blocked_key, details = self.can_claim(requirements)
            if not ok:
                raise RuntimeError(f"Quota exhausted for {blocked_key!r}: {details}")
            normalized = tuple((k, v) for k, v in requirements if v > 0)
            if normalized:
                self._claims[(driver_id, task_id)] = normalized
            return normalized

    def release(self, driver_id: str, task_id: str) -> None:
        with self._lock:
            self._claims.pop((driver_id, task_id), None)

    def active_claim_count(self) -> int:
        with self._lock:
            return len(self._claims)


class BudgetGuard:
    """Explicit spend cap preventing admission when estimated + reserved spend exceeds budget."""

    def __init__(self, max_budget_usd: float | None = None) -> None:
        if max_budget_usd is not None:
            _validate_nonnegative_number(max_budget_usd, "max_budget_usd")
        self._lock = threading.RLock()
        self.max_budget_usd = float(max_budget_usd) if max_budget_usd is not None else None
        self.spent_usd: float = 0.0
        self._reserved: dict[str, float] = {}

    @property
    def reserved_usd(self) -> float:
        with self._lock:
            return sum(self._reserved.values())

    @property
    def remaining_usd(self) -> float | None:
        if self.max_budget_usd is None:
            return None
        with self._lock:
            return max(0.0, self.max_budget_usd - self.spent_usd - self.reserved_usd)

    def can_reserve(self, amount_usd: float) -> bool:
        if self.max_budget_usd is None or amount_usd <= 0:
            return True
        with self._lock:
            return self.spent_usd + self.reserved_usd + amount_usd <= self.max_budget_usd + _EPS

    def reserve(self, task_id: str, amount_usd: float) -> float:
        _validate_nonnegative_number(amount_usd, "amount_usd")
        with self._lock:
            if not self.can_reserve(amount_usd):
                raise RuntimeError(
                    f"Budget exceeded reserving ${amount_usd:.2f} for {task_id!r} "
                    f"(spent=${self.spent_usd:.2f}, reserved=${self.reserved_usd:.2f}, cap=${self.max_budget_usd})"
                )
            if amount_usd > 0:
                self._reserved[task_id] = float(amount_usd)
            return float(amount_usd)

    def commit(self, task_id: str, actual_cost_usd: float | None = None) -> float:
        with self._lock:
            reserved = self._reserved.pop(task_id, 0.0)
            charged = reserved if actual_cost_usd is None else float(actual_cost_usd)
            self.spent_usd += charged
            return charged

    def release(self, task_id: str) -> float:
        with self._lock:
            return self._reserved.pop(task_id, 0.0)

    def active_reservation_count(self) -> int:
        with self._lock:
            return len(self._reserved)


def compute_critical_path_scores(tasks: Mapping[str, PhaseTask]) -> dict[str, tuple[float, int]]:
    """Compute reverse-topological critical-path (work_weight, chain_depth) for each task.

    Validates that all declared dependencies exist and that the DAG is acyclic.
    """
    children: dict[str, list[str]] = {tid: [] for tid in tasks}
    in_degree: dict[str, int] = {tid: 0 for tid in tasks}
    for tid, task in tasks.items():
        for dep in task.depends_on:
            if dep not in tasks:
                raise ValueError(f"Task {tid!r} depends on unknown task {dep!r}")
            children[dep].append(tid)
            in_degree[tid] += 1

    # Kahn topological ordering to detect cycles.
    queue = deque(tid for tid, deg in in_degree.items() if deg == 0)
    topo: list[str] = []
    while queue:
        node = queue.popleft()
        topo.append(node)
        for child in children[node]:
            in_degree[child] -= 1
            if in_degree[child] == 0:
                queue.append(child)
    if len(topo) != len(tasks):
        raise ValueError("Task dependency graph contains a cycle")

    scores: dict[str, tuple[float, int]] = {}
    for tid in reversed(topo):
        task = tasks[tid]
        own_work = (
            task.critical_path_weight
            if task.critical_path_weight > 0
            else (task.estimated_duration_s if task.estimated_duration_s > 0 else 1.0)
        )
        if not children[tid]:
            scores[tid] = (own_work, 1)
        else:
            max_child_work = max(scores[c][0] for c in children[tid])
            max_child_depth = max(scores[c][1] for c in children[tid])
            scores[tid] = (own_work + max_child_work, 1 + max_child_depth)
    return scores


def split_stage_into_phases(
    stage_id: str,
    *,
    tool: str,
    cpu: int,
    ram_gb: float,
    vram_gb: float = 0.0,
    gpus: int = 0,
    scratch_gb: float = 0.0,
    transfer_slots: int = 1,
    depends_on: Sequence[str] = (),
    stage_cpu_duration_s: float = 0.0,
    compute_duration_s: float = 0.0,
    verify_duration_s: float = 0.0,
    stage_cpu: int | None = None,
    stage_ram_gb: float | None = None,
    verify_cpu: int | None = None,
    verify_ram_gb: float | None = None,
    priority: int = 0,
    required_gpu_type: str | None = None,
    required_zone: str | None = None,
    quota_requirements: Sequence[tuple[str, int]] = (),
    gpu_cost_usd: float = 0.0,
    cpu_stage_cost_usd: float = 0.0,
    verify_cost_usd: float = 0.0,
    supports_phase_split: bool | None = None,
) -> tuple[PhaseTask, ...]:
    """Automatically decompose a stage into schedulable CPU staging, GPU compute, and verification steps.

    Splitting happens automatically when the tool's declared execution contract supports
    verifiable phase boundaries (or when explicitly authorized via ``supports_phase_split=True``).
    Unknown/custom tools stay conservatively monolithic unless explicitly opted in.
    """
    policy = tool_policy(tool)
    known_tool = tool in ACCESS_BY_TOOL and policy["profile"] != "custom"
    uses_gpu = gpus > 0 or vram_gb > 0
    if supports_phase_split is None:
        can_split = (tool in PHASE_SPLITTABLE_GPU_TOOLS) if uses_gpu else known_tool
    else:
        can_split = supports_phase_split

    deps_tuple = tuple(depends_on)
    quota_tuple = tuple(quota_requirements)

    if not can_split:
        total_dur = stage_cpu_duration_s + compute_duration_s + verify_duration_s
        return (
            PhaseTask(
                task_id=stage_id,
                stage_id=stage_id,
                phase="compute_gpu" if uses_gpu else "stage_cpu",
                cpu=cpu,
                ram_gb=ram_gb,
                vram_gb=vram_gb,
                gpus=gpus,
                scratch_gb=scratch_gb,
                transfer_slots=transfer_slots,
                depends_on=deps_tuple,
                estimated_duration_s=total_dur,
                priority=priority,
                required_gpu_type=required_gpu_type if uses_gpu else None,
                required_zone=required_zone,
                quota_requirements=quota_tuple,
                estimated_cost_usd=cpu_stage_cost_usd + gpu_cost_usd + verify_cost_usd,
            ),
        )

    phases: list[PhaseTask] = []
    prev_deps = deps_tuple

    if stage_cpu_duration_s > 0 or uses_gpu:
        s_cpu = max(1, stage_cpu if stage_cpu is not None else min(cpu, max(2, cpu // 4)))
        s_ram = stage_ram_gb if stage_ram_gb is not None else max(4.0, min(ram_gb, max(8.0, ram_gb * 0.25)))
        stage_task = PhaseTask(
            task_id=f"{stage_id}:stage_cpu",
            stage_id=stage_id,
            phase="stage_cpu",
            cpu=s_cpu,
            ram_gb=s_ram,
            vram_gb=0.0,
            gpus=0,
            scratch_gb=scratch_gb,
            transfer_slots=max(1, transfer_slots),
            depends_on=prev_deps,
            estimated_duration_s=stage_cpu_duration_s,
            priority=priority,
            required_zone=required_zone,
            estimated_cost_usd=cpu_stage_cost_usd,
        )
        phases.append(stage_task)
        prev_deps = (stage_task.task_id,)

    if uses_gpu or compute_duration_s > 0:
        compute_task = PhaseTask(
            task_id=f"{stage_id}:compute_gpu" if uses_gpu else f"{stage_id}:compute_cpu",
            stage_id=stage_id,
            phase="compute_gpu" if uses_gpu else "stage_cpu",
            cpu=cpu,
            ram_gb=ram_gb,
            vram_gb=vram_gb if uses_gpu else 0.0,
            gpus=gpus if uses_gpu else 0,
            scratch_gb=scratch_gb,
            transfer_slots=0 if uses_gpu and phases else transfer_slots,
            depends_on=prev_deps,
            estimated_duration_s=compute_duration_s,
            priority=priority,
            required_gpu_type=required_gpu_type if uses_gpu else None,
            required_zone=required_zone,
            quota_requirements=quota_tuple,
            estimated_cost_usd=gpu_cost_usd,
        )
        phases.append(compute_task)
        prev_deps = (compute_task.task_id,)

    if verify_duration_s > 0 or uses_gpu or not phases:
        v_cpu = max(1, verify_cpu if verify_cpu is not None else min(cpu, 4))
        v_ram = verify_ram_gb if verify_ram_gb is not None else max(2.0, min(ram_gb, 16.0))
        verify_task = PhaseTask(
            task_id=f"{stage_id}:verify_publish",
            stage_id=stage_id,
            phase="verify_publish",
            cpu=v_cpu,
            ram_gb=v_ram,
            vram_gb=0.0,
            gpus=0,
            scratch_gb=min(scratch_gb, max(4.0, scratch_gb * 0.25)) if scratch_gb > 0 else 0.0,
            transfer_slots=max(1, transfer_slots),
            depends_on=prev_deps,
            estimated_duration_s=verify_duration_s,
            priority=priority,
            required_zone=required_zone,
            estimated_cost_usd=verify_cost_usd,
        )
        phases.append(verify_task)

    return tuple(phases)


class DynamicAdmissionController:
    """Deterministic admission & anti-starvation scheduler shared by live execution and offline replay."""

    def __init__(
        self,
        tasks: Mapping[str, PhaseTask] | Sequence[PhaseTask],
        pool: ClusterCapacityPool,
        *,
        quota_pool: QuotaPool | None = None,
        budget_guard: BudgetGuard | None = None,
        policy: AdmissionPolicy | None = None,
        driver_id: str = "default",
    ) -> None:
        if isinstance(tasks, Mapping):
            self.tasks: dict[str, PhaseTask] = dict(tasks)
        else:
            self.tasks = {t.task_id: t for t in tasks}
            if len(self.tasks) != len(tasks):
                raise ValueError("Duplicate task_id in tasks")
        self.pool = pool
        self.quota_pool = quota_pool or QuotaPool()
        self.budget_guard = budget_guard or BudgetGuard()
        self.policy = policy or AdmissionPolicy()
        self.driver_id = driver_id

        self.cp_scores = compute_critical_path_scores(self.tasks)
        self._insertion_order = {tid: idx for idx, tid in enumerate(self.tasks)}
        self._children: dict[str, list[str]] = {tid: [] for tid in self.tasks}
        for tid, task in self.tasks.items():
            for dep in task.depends_on:
                self._children[dep].append(tid)

        self.pending: set[str] = set(self.tasks)
        self.ready_since: dict[str, float] = {}
        self.active: dict[str, tuple[str, ResourceReservation]] = {}
        self.completed: set[str] = set()
        self.verified_at: dict[str, float] = {}
        self.failed: set[str] = set()
        self.failed_upstream: set[str] = set()
        self.bypasses: dict[str, int] = {}

        self.decisions: list[AdmissionDecision] = []
        self._last_wait_sig: dict[str, tuple[Any, ...]] = {}
        self._init_waiting_dependencies_emitted = False

    def _emit_decision(self, decision: AdmissionDecision) -> None:
        if decision.action == "waiting":
            sig = (
                decision.reason,
                decision.worker_id,
                decision.telemetry_status,
                decision.details.get("quota_key"),
                decision.details.get("blocked_for"),
            )
            if self._last_wait_sig.get(decision.task_id) == sig:
                return
            self._last_wait_sig[decision.task_id] = sig
        else:
            self._last_wait_sig.pop(decision.task_id, None)
        self.decisions.append(decision)

    def _refresh_ready_set(self, now: float) -> list[str]:
        if not self._init_waiting_dependencies_emitted:
            self._init_waiting_dependencies_emitted = True
            for tid in sorted(self.pending, key=lambda k: self._insertion_order[k]):
                task = self.tasks[tid]
                if task.depends_on:
                    self._emit_decision(
                        AdmissionDecision(
                            timestamp=now,
                            task_id=tid,
                            stage_id=task.stage_id,
                            phase=task.phase,
                            action="waiting",
                            reason="waiting_dependency",
                            driver_id=self.driver_id,
                            critical_path_score=self.cp_scores[tid][0],
                            details={"depends_on": list(task.depends_on)},
                        )
                    )
        ready_list: list[str] = []
        for tid in self.pending:
            task = self.tasks[tid]
            if all(dep in self.verified_at for dep in task.depends_on):
                if tid not in self.ready_since:
                    self.ready_since[tid] = now
                ready_list.append(tid)
        return ready_list

    def _eligible_workers(self, task: PhaseTask) -> tuple[list[WorkerCapacityLedger], str | None]:
        all_workers = list(self.pool.workers())
        if task.worker_id is not None:
            all_workers = [w for w in all_workers if w.worker_id == task.worker_id]
            if not all_workers:
                return [], "waiting_placement"

        if task.required_locality is not None:
            all_workers = [w for w in all_workers if w.locality == task.required_locality]
            if not all_workers:
                return [], "waiting_worker_scope"

        if task.required_zone is not None:
            all_workers = [w for w in all_workers if w.zone == task.required_zone]
            if not all_workers:
                return [], "waiting_placement"

        if task.required_gpu_type is not None:
            all_workers = [w for w in all_workers if w.gpu_type == task.required_gpu_type]
            if not all_workers:
                return [], "waiting_placement"

        if task.required_gpus > 0:
            all_workers = [w for w in all_workers if len(w.devices) >= task.required_gpus]
            if not all_workers:
                return [], "waiting_placement"

        if task.required_gpus == 0:
            # Automatically prefer CPU-only workers when available so GPU workers stay free.
            all_workers.sort(
                key=lambda w: (
                    1 if w.devices else 0,
                    w.hourly_cost_usd,
                    0 if w.active_reservations() else 1,
                    w.worker_id,
                )
            )
        else:
            # Best-fit GPU count first, then lower hourly cost, then deterministic ID.
            all_workers.sort(
                key=lambda w: (
                    len(w.devices) - task.required_gpus,
                    w.hourly_cost_usd,
                    w.worker_id,
                )
            )
        return all_workers, None

    def _priority_key(self, tid: str, now: float) -> tuple[Any, ...]:
        task = self.tasks[tid]
        wait_s = now - self.ready_since.get(tid, now)
        bypasses = self.bypasses.get(tid, 0)
        starving = bypasses >= self.policy.max_backfill_bypasses or (
            self.policy.max_wait_before_drain_s is not None and wait_s >= self.policy.max_wait_before_drain_s
        )
        if not self.policy.use_critical_path_priority:
            return (
                starving,
                bypasses if starving else 0,
                task.priority,
                -self._insertion_order[tid],
            )
        cp_work, cp_depth = self.cp_scores[tid]
        own_work = (
            task.critical_path_weight
            if task.critical_path_weight > 0
            else (task.estimated_duration_s if task.estimated_duration_s > 0 else 1.0)
        )
        # Downstream gating tail (Jackson's rule): prefer tasks that unblock the
        # longest remaining downstream chain so downstream CPU/IO work overlaps
        # with long bottleneck GPU stages, breaking ties by total critical path.
        tail_work = max(0.0, cp_work - own_work)
        return (
            starving,
            bypasses if starving else 0,
            task.priority,
            tail_work,
            cp_work,
            cp_depth,
            task.required_gpus > 0,
            -self._insertion_order[tid],
        )

    def _shadow_start_time(
        self,
        blocked_task: PhaseTask,
        worker: WorkerCapacityLedger,
        now: float,
        active_end_estimates: Mapping[str, float] | None,
    ) -> float | None:
        """Estimate earliest time when running tasks on ``worker`` free enough room for ``blocked_task``."""
        if not active_end_estimates:
            return None
        active_on_w = [
            (active_end_estimates.get(tid), res)
            for tid, (wid, res) in self.active.items()
            if wid == worker.worker_id
        ]
        if not active_on_w or any(end is None for end, _ in active_on_w):
            return None
        sorted_active = sorted(
            ((float(end), res) for end, res in active_on_w if end is not None),
            key=lambda item: item[0],
        )
        avail = worker.available_resources(now)
        cpu_free = avail["cpu_free"]
        ram_free = avail["ram_free_gb"]
        scratch_free = avail["scratch_free_gb"]
        transfers_free = avail["transfers_free"]
        free_devs = set(avail["shareable_devices"] if blocked_task.shared_gpu else avail["exclusive_free_devices"])
        vram_free = dict(avail["device_vram_free_gb"])

        def fits_now() -> bool:
            if (
                blocked_task.cpu > cpu_free
                or blocked_task.ram_gb > ram_free + _EPS
                or blocked_task.scratch_gb > scratch_free + _EPS
                or blocked_task.transfer_slots > transfers_free
            ):
                return False
            if blocked_task.required_gpus > 0:
                eligible = [d for d in free_devs if vram_free.get(d, 0.0) + _EPS >= blocked_task.vram_gb]
                return len(eligible) >= blocked_task.required_gpus
            return True

        if fits_now():
            return now
        for end_t, res in sorted_active:
            cpu_free += res.cpu
            ram_free = min(worker.usable_ram_static_gb, ram_free + res.ram_gb)
            scratch_free = min(worker.usable_scratch_static_gb, scratch_free + res.scratch_gb)
            transfers_free += res.transfer_slots
            for lease in res.device_leases:
                free_devs.add(lease.device_index)
                vram_free[lease.device_index] = min(
                    worker.usable_device_vram_static_gb(lease.device_index),
                    vram_free.get(lease.device_index, 0.0) + lease.vram_reserved_gb,
                )
                if lease.exclusive:
                    vram_free[lease.device_index] = worker.usable_device_vram_static_gb(lease.device_index)
            if fits_now():
                return max(now, end_t)
        return None

    def _would_delay_at_shadow(
        self,
        candidate: PhaseTask,
        blocked: PhaseTask,
        worker: WorkerCapacityLedger,
        now: float,
        shadow_t: float | None,
        est_ends: Mapping[str, float],
    ) -> bool:
        """Return True if ``candidate`` would remain active past ``shadow_t`` and delay ``blocked``."""
        if (
            shadow_t is not None
            and candidate.estimated_duration_s > 0
            and now + candidate.estimated_duration_s <= shadow_t + _EPS
        ):
            return False

        status = worker.telemetry_status(now)
        ram_cap = worker.usable_ram_static_gb if status == "fresh" else worker.conservative_ram_static_gb
        cont_cpu = 0
        cont_ram = 0.0
        cont_scratch = 0.0
        cont_transfers = 0
        cont_gpus = 0
        if shadow_t is not None:
            for active_tid, (wid, res) in self.active.items():
                if wid != worker.worker_id:
                    continue
                if est_ends.get(active_tid, float("inf")) > shadow_t + _EPS:
                    cont_cpu += res.cpu
                    cont_ram += res.ram_gb
                    cont_scratch += res.scratch_gb
                    cont_transfers += res.transfer_slots
                    cont_gpus += len(res.device_leases)

        if cont_cpu + candidate.cpu + blocked.cpu > worker.host_cpu:
            return True
        if cont_ram + candidate.ram_gb + blocked.ram_gb > ram_cap + _EPS:
            return True
        if cont_scratch + candidate.scratch_gb + blocked.scratch_gb > worker.usable_scratch_static_gb + _EPS:
            return True
        if cont_transfers + candidate.transfer_slots + blocked.transfer_slots > worker.transfer_slots:
            return True
        return (
            candidate.required_gpus > 0
            and blocked.required_gpus > 0
            and cont_gpus + candidate.required_gpus + blocked.required_gpus > len(worker.devices)
        )

    def _contends_with_blocked(
        self,
        candidate: PhaseTask,
        blocked: PhaseTask,
        worker: WorkerCapacityLedger,
        now: float,
    ) -> bool:
        """Return True if ``candidate`` consumes a resource that ``blocked`` currently lacks on ``worker``."""
        avail = worker.available_resources(now)
        if candidate.cpu > 0 and avail["cpu_free"] - candidate.cpu < blocked.cpu:
            return True
        if candidate.ram_gb > 0 and avail["ram_free_gb"] - candidate.ram_gb < blocked.ram_gb - _EPS:
            return True
        if candidate.scratch_gb > 0 and avail["scratch_free_gb"] - candidate.scratch_gb < blocked.scratch_gb - _EPS:
            return True
        if candidate.transfer_slots > 0 and avail["transfers_free"] - candidate.transfer_slots < blocked.transfer_slots:
            return True
        return candidate.required_gpus > 0 and blocked.required_gpus > 0

    def evaluate_ready(
        self,
        now: float,
        *,
        active_end_estimates: Mapping[str, float] | None = None,
    ) -> list[tuple[PhaseTask, str, ResourceReservation, AdmissionDecision]]:
        """Evaluate ready tasks in priority order, returning newly admitted tasks and recording all decisions."""
        ready_ids = self._refresh_ready_set(now)
        if not ready_ids:
            return []

        ordered = sorted(ready_ids, key=lambda tid: self._priority_key(tid, now), reverse=True)
        admitted_batch: list[tuple[PhaseTask, str, ResourceReservation, AdmissionDecision]] = []
        est_ends: dict[str, float] = dict(active_end_estimates or {})

        # Blocked higher-priority tasks reserving specific workers or quota keys.
        reserved_by_worker: dict[str, list[PhaseTask]] = {}
        reserved_by_quota: dict[str, list[PhaseTask]] = {}

        for tid in ordered:
            task = self.tasks[tid]
            cp_score = self.cp_scores[tid][0]

            # 1. Placement / worker scope check.
            eligible_workers, placement_block = self._eligible_workers(task)
            if placement_block is not None:
                self._emit_decision(
                    AdmissionDecision(
                        timestamp=now,
                        task_id=tid,
                        stage_id=task.stage_id,
                        phase=task.phase,
                        action="waiting",
                        reason=placement_block,
                        driver_id=self.driver_id,
                        critical_path_score=cp_score,
                        bypasses=self.bypasses.get(tid, 0),
                        details={
                            "worker_id": task.worker_id,
                            "required_locality": task.required_locality,
                            "required_gpu_type": task.required_gpu_type,
                            "required_zone": task.required_zone,
                            "required_gpus": task.required_gpus,
                        },
                    )
                )
                continue

            # 2. Budget check.
            if not self.budget_guard.can_reserve(task.estimated_cost_usd):
                self._emit_decision(
                    AdmissionDecision(
                        timestamp=now,
                        task_id=tid,
                        stage_id=task.stage_id,
                        phase=task.phase,
                        action="waiting",
                        reason="waiting_budget",
                        driver_id=self.driver_id,
                        critical_path_score=cp_score,
                        bypasses=self.bypasses.get(tid, 0),
                        details={
                            "estimated_cost_usd": round(task.estimated_cost_usd, 4),
                            "remaining_budget_usd": (
                                round(self.budget_guard.remaining_usd, 4)
                                if self.budget_guard.remaining_usd is not None
                                else None
                            ),
                            "max_budget_usd": self.budget_guard.max_budget_usd,
                        },
                    )
                )
                continue

            # 3. Quota check (plus quota anti-starvation if a higher-priority task is waiting on same quota).
            quota_blocked_for: PhaseTask | None = None
            for q_key, q_amt in task.quota_requirements:
                if q_amt <= 0:
                    continue
                for higher in reserved_by_quota.get(q_key, ()):
                    wait_s = now - self.ready_since.get(higher.task_id, now)
                    if (
                        not self.policy.allow_backfill
                        or not task.allow_backfill
                        or self.bypasses.get(higher.task_id, 0) >= self.policy.max_backfill_bypasses
                        or (
                            self.policy.max_wait_before_drain_s is not None
                            and wait_s >= self.policy.max_wait_before_drain_s
                        )
                    ):
                        quota_blocked_for = higher
                        break
                if quota_blocked_for is not None:
                    break
            if quota_blocked_for is not None:
                self._emit_decision(
                    AdmissionDecision(
                        timestamp=now,
                        task_id=tid,
                        stage_id=task.stage_id,
                        phase=task.phase,
                        action="waiting",
                        reason="waiting_anti_starvation",
                        driver_id=self.driver_id,
                        critical_path_score=cp_score,
                        bypasses=self.bypasses.get(tid, 0),
                        details={"blocked_for": quota_blocked_for.task_id, "scope": "quota"},
                    )
                )
                continue

            quota_ok, quota_key, quota_details = self.quota_pool.can_claim(task.quota_requirements)
            if not quota_ok:
                if quota_key is not None:
                    reserved_by_quota.setdefault(quota_key, []).append(task)
                self._emit_decision(
                    AdmissionDecision(
                        timestamp=now,
                        task_id=tid,
                        stage_id=task.stage_id,
                        phase=task.phase,
                        action="waiting",
                        reason="waiting_quota",
                        driver_id=self.driver_id,
                        critical_path_score=cp_score,
                        bypasses=self.bypasses.get(tid, 0),
                        details=quota_details,
                    )
                )
                continue

            # 4. Find an eligible worker, enforcing anti-starvation reservation and telemetry conservatism.
            chosen_worker: WorkerCapacityLedger | None = None
            chosen_devices: tuple[int, ...] = ()
            chosen_is_backfill = False
            chosen_contended_higher: list[PhaseTask] = []
            chosen_details: dict[str, Any] = {}
            best_wait_reason: str | None = None
            best_wait_worker: WorkerCapacityLedger | None = None
            best_wait_details: dict[str, Any] = {}

            for worker in eligible_workers:
                higher_blocked = reserved_by_worker.get(worker.worker_id, [])
                is_backfill = bool(higher_blocked)

                # Anti-starvation check if higher-priority jobs are waiting for this worker.
                starvation_blocker: PhaseTask | None = None
                contended_on_worker: list[PhaseTask] = []
                if is_backfill:
                    for higher in higher_blocked:
                        contends = self._contends_with_blocked(task, higher, worker, now)
                        shadow_t = self._shadow_start_time(higher, worker, now, est_ends)
                        would_delay = self._would_delay_at_shadow(task, higher, worker, now, shadow_t, est_ends)
                        if not contends and not would_delay:
                            continue
                        contended_on_worker.append(higher)
                        if not self.policy.allow_backfill or not task.allow_backfill:
                            starvation_blocker = higher
                            break
                        if would_delay and shadow_t is not None:
                            starvation_blocker = higher
                            break
                        wait_s = now - self.ready_since.get(higher.task_id, now)
                        if self.bypasses.get(higher.task_id, 0) >= self.policy.max_backfill_bypasses or (
                            self.policy.max_wait_before_drain_s is not None
                            and wait_s >= self.policy.max_wait_before_drain_s
                        ):
                            starvation_blocker = higher
                            break

                if starvation_blocker is not None:
                    if best_wait_reason is None:
                        best_wait_reason = "waiting_anti_starvation"
                        best_wait_worker = worker
                        best_wait_details = {
                            "worker_id": worker.worker_id,
                            "blocked_for": starvation_blocker.task_id,
                            "higher_bypasses": self.bypasses.get(starvation_blocker.task_id, 0),
                        }
                    continue

                fits, reason, devices, fit_details = worker.check_fit(
                    task,
                    now,
                    is_backfill=is_backfill,
                    allow_backfill_on_stale=self.policy.allow_backfill_on_stale_telemetry,
                )
                if fits:
                    chosen_worker = worker
                    chosen_devices = devices
                    chosen_is_backfill = is_backfill
                    chosen_contended_higher = contended_on_worker
                    chosen_details = fit_details
                    break
                if best_wait_reason is None and reason is not None:
                    best_wait_reason = reason
                    best_wait_worker = worker
                    best_wait_details = fit_details

            if chosen_worker is None:
                # Reserve preferred statically-capable worker(s) so lower-priority jobs
                # do not starve this blocked task.
                capable_workers = [w for w in eligible_workers if w.can_ever_fit(task)]
                if capable_workers:
                    reserved_by_worker.setdefault(capable_workers[0].worker_id, []).append(task)
                tel_status: TelemetryStatus = (
                    best_wait_worker.telemetry_status(now) if best_wait_worker is not None else "missing"
                )
                self._emit_decision(
                    AdmissionDecision(
                        timestamp=now,
                        task_id=tid,
                        stage_id=task.stage_id,
                        phase=task.phase,
                        action="waiting",
                        reason=best_wait_reason or "waiting_placement",
                        worker_id=best_wait_worker.worker_id if best_wait_worker is not None else None,
                        driver_id=self.driver_id,
                        telemetry_status=tel_status,
                        admission_mode="dynamic" if tel_status == "fresh" else "conservative_static",
                        critical_path_score=cp_score,
                        bypasses=self.bypasses.get(tid, 0),
                        details=best_wait_details,
                    )
                )
                continue

            # 5. Atomically claim quota, budget, and worker resources + GPU device leases.
            quota_claims = self.quota_pool.claim(self.driver_id, tid, task.quota_requirements)
            try:
                budget_reserved = self.budget_guard.reserve(tid, task.estimated_cost_usd)
            except BaseException:
                self.quota_pool.release(self.driver_id, tid)
                raise
            try:
                reservation = chosen_worker.reserve(
                    task,
                    now,
                    driver_id=self.driver_id,
                    device_indices=chosen_devices,
                    quota_claims=quota_claims,
                    budget_reserved_usd=budget_reserved,
                    is_backfill=chosen_is_backfill,
                    allow_backfill_on_stale=self.policy.allow_backfill_on_stale_telemetry,
                )
            except BaseException:
                self.budget_guard.release(tid)
                self.quota_pool.release(self.driver_id, tid)
                raise

            self.pending.remove(tid)
            self.active[tid] = (chosen_worker.worker_id, reservation)
            if task.estimated_duration_s > 0:
                est_ends[tid] = now + task.estimated_duration_s
            if chosen_is_backfill:
                for higher in chosen_contended_higher:
                    self.bypasses[higher.task_id] = self.bypasses.get(higher.task_id, 0) + 1
            self.bypasses.pop(tid, None)

            tel_status = chosen_worker.telemetry_status(now)
            decision = AdmissionDecision(
                timestamp=now,
                task_id=tid,
                stage_id=task.stage_id,
                phase=task.phase,
                action="backfilled" if chosen_is_backfill else "admitted",
                reason="backfilled" if chosen_is_backfill else "admitted",
                worker_id=chosen_worker.worker_id,
                driver_id=self.driver_id,
                device_indices=reservation.device_indices,
                lease_ids=reservation.lease_ids,
                telemetry_status=tel_status,
                admission_mode="dynamic" if tel_status == "fresh" else "conservative_static",
                critical_path_score=cp_score,
                bypasses=0,
                details={
                    **chosen_details,
                    "cpu": task.cpu,
                    "ram_gb": task.ram_gb,
                    "vram_gb": task.vram_gb,
                    "scratch_gb": task.scratch_gb,
                    "transfer_slots": task.transfer_slots,
                },
            )
            self._emit_decision(decision)
            admitted_batch.append((task, chosen_worker.worker_id, reservation, decision))

        return admitted_batch

    def complete_task(
        self,
        task_id: str,
        now: float,
        *,
        verified: bool = True,
        actual_cost_usd: float | None = None,
    ) -> AdmissionDecision:
        """Explicitly release a completed task's resources/GPU leases and commit verified outputs."""
        worker_id, res = self.active.pop(task_id)
        worker = self.pool.get_worker(worker_id)
        released = worker.release(res.reservation_id, now, driver_id=self.driver_id)
        self.quota_pool.release(self.driver_id, task_id)
        charged = self.budget_guard.commit(task_id, actual_cost_usd=actual_cost_usd)
        self.completed.add(task_id)
        if verified:
            self.verified_at[task_id] = now

        task = self.tasks[task_id]
        tel_status = worker.telemetry_status(now)
        decision = AdmissionDecision(
            timestamp=now,
            task_id=task_id,
            stage_id=task.stage_id,
            phase=task.phase,
            action="released",
            reason="released",
            worker_id=worker_id,
            driver_id=self.driver_id,
            device_indices=released.device_indices,
            lease_ids=released.lease_ids,
            telemetry_status=tel_status,
            admission_mode="dynamic" if tel_status == "fresh" else "conservative_static",
            critical_path_score=self.cp_scores[task_id][0],
            details={"verified": verified, "cost_usd": round(charged, 4)},
        )
        self._emit_decision(decision)
        return decision

    def fail_task(
        self,
        task_id: str,
        now: float,
        *,
        error: str = "",
        actual_cost_usd: float | None = None,
    ) -> list[AdmissionDecision]:
        """Release all reservations/leases for a failed task and propagate failure downstream."""
        emitted: list[AdmissionDecision] = []
        worker_id: str | None = None
        released: ResourceReservation | None = None
        if task_id in self.active:
            worker_id, res = self.active.pop(task_id)
            worker = self.pool.get_worker(worker_id)
            released = worker.release(res.reservation_id, now, driver_id=self.driver_id)
            self.quota_pool.release(self.driver_id, task_id)
            if actual_cost_usd is not None:
                self.budget_guard.commit(task_id, actual_cost_usd=actual_cost_usd)
            else:
                self.budget_guard.release(task_id)
        self.pending.discard(task_id)
        self.failed.add(task_id)

        task = self.tasks[task_id]
        fail_decision = AdmissionDecision(
            timestamp=now,
            task_id=task_id,
            stage_id=task.stage_id,
            phase=task.phase,
            action="failed",
            reason="failed",
            worker_id=worker_id,
            driver_id=self.driver_id,
            device_indices=released.device_indices if released is not None else (),
            lease_ids=released.lease_ids if released is not None else (),
            critical_path_score=self.cp_scores[task_id][0],
            details={"error": error} if error else {},
        )
        self._emit_decision(fail_decision)
        emitted.append(fail_decision)

        # Propagate upstream failure transitively so downstream consumers never start.
        queue = deque(self._children[task_id])
        seen: set[str] = set()
        while queue:
            child_id = queue.popleft()
            if child_id in seen or child_id in self.completed or child_id in self.failed_upstream:
                continue
            seen.add(child_id)
            if child_id in self.pending:
                self.pending.remove(child_id)
                self.failed_upstream.add(child_id)
                child = self.tasks[child_id]
                up_decision = AdmissionDecision(
                    timestamp=now,
                    task_id=child_id,
                    stage_id=child.stage_id,
                    phase=child.phase,
                    action="cancelled",
                    reason="failed_upstream",
                    driver_id=self.driver_id,
                    critical_path_score=self.cp_scores[child_id][0],
                    details={"failed_producer": task_id},
                )
                self._emit_decision(up_decision)
                emitted.append(up_decision)
            queue.extend(self._children[child_id])
        return emitted

    def is_finished(self) -> bool:
        return not self.pending and not self.active


def schedule_phases(
    tasks: Mapping[str, PhaseTask] | Sequence[PhaseTask],
    *,
    pool: ClusterCapacityPool,
    quota_pool: QuotaPool | None = None,
    budget_guard: BudgetGuard | None = None,
    policy: AdmissionPolicy | None = None,
    sample_telemetry: Callable[[WorkerCapacityLedger], WorkerTelemetry | None] | None = None,
    log: TextIO | None = None,
    timeout: float = 300.0,
    driver_id: str = "default",
    poll_interval_s: float = 0.05,
) -> tuple[dict[str, Any], tuple[AdmissionDecision, ...]]:
    """Execute a DAG of ``PhaseTask`` callables with dynamic CPU/GPU admission and lease tracking.

    Preserves final validation, failure propagation, sibling draining, and guaranteed
    release of all resource reservations, GPU leases, and quota claims on exit.
    """
    controller = DynamicAdmissionController(
        tasks,
        pool,
        quota_pool=quota_pool,
        budget_guard=budget_guard,
        policy=policy,
        driver_id=driver_id,
    )
    for tid, task in controller.tasks.items():
        if task.run is None:
            raise ValueError(f"PhaseTask {tid!r} requires a callable 'run' for live execution")

    logged_count = 0

    def flush_log() -> None:
        nonlocal logged_count
        if log is None:
            return
        while logged_count < len(controller.decisions):
            print(json.dumps(controller.decisions[logged_count].to_dict()), file=log, flush=True)
            logged_count += 1

    futures: dict[Future[Any], str] = {}
    results: dict[str, Any] = {}
    first_error: BaseException | None = None
    stalled_since: float | None = None

    with ThreadPoolExecutor(max_workers=max(1, len(controller.tasks))) as executor:
        try:
            while not controller.is_finished():
                now = time.monotonic()
                if sample_telemetry is not None:
                    for worker in pool.workers():
                        tel = sample_telemetry(worker)
                        if tel is not None:
                            worker.record_telemetry(tel)

                # Collect completed tasks first to free leases immediately.
                for fut in [f for f in list(futures) if f.done()]:
                    tid = futures.pop(fut)
                    exc = fut.exception()
                    if exc is not None:
                        controller.fail_task(tid, now, error=str(exc))
                        flush_log()
                        if first_error is None:
                            first_error = exc
                    else:
                        results[tid] = fut.result()
                        controller.complete_task(tid, now, verified=True)
                        flush_log()

                # Do not start new tasks after a failure; drain active tasks cleanly.
                if first_error is None and controller.pending:
                    admitted = controller.evaluate_ready(now)
                    flush_log()
                    for task, _worker_id, reservation, _decision in admitted:
                        assert task.run is not None
                        futures[executor.submit(task.run, reservation)] = task.task_id

                if futures:
                    stalled_since = None
                    wait(futures, timeout=poll_interval_s, return_when=FIRST_COMPLETED)
                elif first_error is not None:
                    break
                elif controller.pending:
                    if stalled_since is None:
                        stalled_since = now
                    if now - stalled_since >= timeout:
                        raise TimeoutError(
                            f"Dynamic admission blocked pending tasks {sorted(controller.pending)} for {timeout}s"
                        )
                    time.sleep(min(poll_interval_s, max(0.0, timeout - (now - stalled_since))))
        finally:
            # Drain any active futures and guarantee zero leaked reservations or GPU leases.
            while futures:
                done_set, _ = wait(futures, return_when=FIRST_COMPLETED)
                now = time.monotonic()
                for fut in done_set:
                    tid = futures.pop(fut)
                    exc = fut.exception()
                    if exc is not None:
                        controller.fail_task(tid, now, error=str(exc))
                        if first_error is None:
                            first_error = exc
                    else:
                        results[tid] = fut.result()
                        controller.complete_task(tid, now, verified=True)
                flush_log()

    if first_error is not None:
        raise first_error
    return results, tuple(controller.decisions)


__all__ = [
    "DECISION_REASONS",
    "GIB",
    "PHASE_KINDS",
    "PHASE_SPLITTABLE_GPU_TOOLS",
    "AdmissionDecision",
    "AdmissionPolicy",
    "BudgetGuard",
    "ClusterCapacityPool",
    "DeviceLease",
    "DynamicAdmissionController",
    "HostAllocationRegistry",
    "LocalityKind",
    "PhaseKind",
    "PhaseTask",
    "QuotaPool",
    "ResourceReservation",
    "Task",
    "TelemetryStatus",
    "WorkerCapacityLedger",
    "WorkerTelemetry",
    "compute_critical_path_scores",
    "schedule",
    "schedule_phases",
    "snapshot",
    "split_stage_into_phases",
]
