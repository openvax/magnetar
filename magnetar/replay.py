"""Deterministic offline timeline replay, invariant verification, and COLO829 benchmarks.

Replays same-host and multi-host DAG timelines with zero cloud spend using the
exact same :class:`~magnetar.admission.DynamicAdmissionController` and
:class:`~magnetar.admission.WorkerCapacityLedger` used by live execution.
"""

from __future__ import annotations

import heapq
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

from .admission import (
    AdmissionDecision,
    AdmissionPolicy,
    BudgetGuard,
    ClusterCapacityPool,
    DynamicAdmissionController,
    HostAllocationRegistry,
    LocalityKind,
    PhaseKind,
    PhaseTask,
    QuotaPool,
    WorkerCapacityLedger,
    WorkerTelemetry,
    split_stage_into_phases,
)

_EPS = 1e-6


@dataclass(frozen=True)
class MemorySpikeEvent:
    """Observed resource usage change at an offset after a task starts."""

    at_offset_s: float
    ram_used_gb: float
    vram_used_gb: float = 0.0
    scratch_used_gb: float = 0.0
    gpu_util_pct: float | None = None
    duration_s: float | None = None


@dataclass(frozen=True)
class TelemetryFault:
    """Simulated missing or stale telemetry interval on a single worker."""

    worker_id: str
    start_s: float
    end_s: float
    kind: Literal["missing", "stale"] = "stale"


@dataclass(frozen=True)
class TaskProfile:
    """Execution profile for one schedulable ``PhaseTask`` in an offline replay."""

    task: PhaseTask
    duration_s: float
    cpu_active_ratio: float = 0.85
    gpu_active_ratio: float | None = None
    gpu_prep_idle_s: float = 0.0
    spikes: tuple[MemorySpikeEvent, ...] = ()
    fail_at_s: float | None = None
    fail_reason: str = "injected_failure"
    outputs: tuple[str, ...] = ()
    intermediate_outputs: tuple[str, ...] = ()
    consumes: tuple[str, ...] = ()

    @property
    def effective_gpu_active_ratio(self) -> float:
        if self.gpu_active_ratio is not None:
            return max(0.0, min(1.0, self.gpu_active_ratio))
        return 1.0 if self.task.required_gpus > 0 else 0.0


@dataclass(frozen=True)
class WorkerSpec:
    """Static worker definition for offline replay."""

    worker_id: str
    host_cpu: int
    host_ram_gb: float
    scratch_gb: float
    transfer_slots: int
    devices: Mapping[int, float] = field(default_factory=dict)
    host_id: str | None = None
    locality: LocalityKind = "local"
    driver_id: str = "default"
    gpu_type: str = ""
    zone: str = "us-east1-d"
    ram_headroom_gb: float = 0.0
    vram_headroom_gb: float = 0.0
    scratch_headroom_gb: float = 0.0
    max_telemetry_age_s: float = 30.0
    stale_telemetry_ram_reserve_ratio: float = 0.10
    hourly_cost_usd: float = 0.0
    billing_mode: Literal["always_on", "active_span", "per_task"] = "per_task"

    def to_ledger(self) -> WorkerCapacityLedger:
        return WorkerCapacityLedger(
            self.worker_id,
            host_cpu=self.host_cpu,
            host_ram_gb=self.host_ram_gb,
            scratch_gb=self.scratch_gb,
            transfer_slots=self.transfer_slots,
            devices=self.devices,
            host_id=self.host_id,
            locality=self.locality,
            driver_id=self.driver_id,
            gpu_type=self.gpu_type,
            zone=self.zone,
            ram_headroom_gb=self.ram_headroom_gb,
            vram_headroom_gb=self.vram_headroom_gb,
            scratch_headroom_gb=self.scratch_headroom_gb,
            max_telemetry_age_s=self.max_telemetry_age_s,
            stale_telemetry_ram_reserve_ratio=self.stale_telemetry_ram_reserve_ratio,
            hourly_cost_usd=self.hourly_cost_usd,
        )


@dataclass(frozen=True)
class ReplayScenario:
    """Complete deterministic scenario for offline scheduler replay."""

    name: str
    topology: Literal["same_host", "multi_host"]
    workers: tuple[WorkerSpec, ...]
    tasks: tuple[TaskProfile, ...]
    quotas: Mapping[str, int] = field(default_factory=dict)
    max_budget_usd: float | None = None
    telemetry_faults: tuple[TelemetryFault, ...] = ()
    max_backfill_bypasses: int = 3
    max_wait_before_drain_s: float | None = None
    allow_backfill: bool = True
    allow_backfill_on_stale_telemetry: bool = False
    use_critical_path_priority: bool = True
    stop_on_failure: bool = True
    physical_hosts: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    driver_id: str = "default"


@dataclass(frozen=True)
class TaskExecutionRecord:
    """Recorded execution window and resource footprint for one replayed task."""

    task_id: str
    stage_id: str
    phase: PhaseKind
    status: Literal["completed", "failed", "failed_upstream", "blocked"]
    worker_id: str | None = None
    driver_id: str = "default"
    ready_at: float | None = None
    started_at: float | None = None
    ended_at: float | None = None
    outputs_verified_at: float | None = None
    device_indices: tuple[int, ...] = ()
    lease_ids: tuple[str, ...] = ()
    cpu: int = 0
    ram_reserved_gb: float = 0.0
    peak_ram_observed_gb: float = 0.0
    vram_reserved_gb: float = 0.0
    scratch_gb: float = 0.0
    transfer_slots: int = 0
    active_cpu_s: float = 0.0
    leased_gpu_s: float = 0.0
    active_gpu_s: float = 0.0
    idle_gpu_s: float = 0.0
    admitted_via_backfill: bool = False


@dataclass(frozen=True)
class ResourceTimelineSample:
    """Snapshot of per-worker reservations, peaks, and device leases at one simulation event."""

    timestamp: float
    worker_id: str
    host_id: str
    driver_id: str
    active_task_ids: tuple[str, ...]
    cpu_reserved: int
    cpu_limit: int
    ram_reserved_gb: float
    ram_observed_gb: float
    ram_limit_gb: float
    ram_headroom_gb: float
    scratch_reserved_gb: float
    scratch_limit_gb: float
    scratch_headroom_gb: float
    transfers_reserved: int
    transfers_limit: int
    device_vram_reserved: Mapping[int, float]
    device_vram_limit: Mapping[int, float]
    vram_headroom_gb: float
    device_leases_active: Mapping[int, tuple[str, ...]]
    telemetry_status: str


@dataclass(frozen=True)
class InvariantReport:
    """Verification summary proving safety properties across a replayed execution."""

    ok: bool
    no_oversubscription: bool
    no_premature_consumption: bool
    no_leaked_reservations: bool
    no_gpu_lease_theft: bool
    no_double_counting: bool
    quota_and_budget_respected: bool
    failure_propagation_clean: bool
    violations: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "no_oversubscription": self.no_oversubscription,
            "no_premature_consumption": self.no_premature_consumption,
            "no_leaked_reservations": self.no_leaked_reservations,
            "no_gpu_lease_theft": self.no_gpu_lease_theft,
            "no_double_counting": self.no_double_counting,
            "quota_and_budget_respected": self.quota_and_budget_respected,
            "failure_propagation_clean": self.failure_propagation_clean,
            "violations": list(self.violations),
        }


@dataclass(frozen=True)
class ReplayResult:
    """Aggregate metrics, per-task records, decision audit trace, and invariant check results."""

    scenario_name: str
    topology: str
    status: Literal["completed", "failed", "stalled"]
    elapsed_s: float
    cpu_occupancy: float
    gpu_occupancy: float
    billed_gpu_s: float
    active_gpu_s: float
    billed_gpu_idle_s: float
    peak_ram_gb: float
    peak_ram_by_worker_gb: Mapping[str, float]
    peak_vram_by_worker_device_gb: Mapping[str, Mapping[int, float]]
    total_cost_usd: float
    cost_by_worker_usd: Mapping[str, float]
    completed_outputs: frozenset[str]
    task_records: Mapping[str, TaskExecutionRecord]
    decisions: tuple[AdmissionDecision, ...]
    timeline: tuple[ResourceTimelineSample, ...]
    remaining_reservations: int
    remaining_device_leases: int
    remaining_quota_claims: int
    remaining_budget_reservations: int
    invariant_report: InvariantReport

    def to_dict(self) -> dict[str, Any]:
        return {
            "scenario_name": self.scenario_name,
            "topology": self.topology,
            "status": self.status,
            "elapsed_s": round(self.elapsed_s, 3),
            "cpu_occupancy": round(self.cpu_occupancy, 4),
            "gpu_occupancy": round(self.gpu_occupancy, 4),
            "billed_gpu_s": round(self.billed_gpu_s, 3),
            "active_gpu_s": round(self.active_gpu_s, 3),
            "billed_gpu_idle_s": round(self.billed_gpu_idle_s, 3),
            "peak_ram_gb": round(self.peak_ram_gb, 3),
            "peak_ram_by_worker_gb": {k: round(v, 3) for k, v in self.peak_ram_by_worker_gb.items()},
            "total_cost_usd": round(self.total_cost_usd, 4),
            "cost_by_worker_usd": {k: round(v, 4) for k, v in self.cost_by_worker_usd.items()},
            "completed_outputs": sorted(self.completed_outputs),
            "remaining_reservations": self.remaining_reservations,
            "remaining_device_leases": self.remaining_device_leases,
            "remaining_quota_claims": self.remaining_quota_claims,
            "remaining_budget_reservations": self.remaining_budget_reservations,
            "invariants": self.invariant_report.to_dict(),
            "decision_count": len(self.decisions),
        }


@dataclass(frozen=True)
class ReplayComparison:
    """Side-by-side before/after comparison of two replay results."""

    baseline_name: str
    optimized_name: str
    topology: str
    elapsed_before_s: float
    elapsed_after_s: float
    elapsed_saved_s: float
    speedup_ratio: float
    cpu_occupancy_before: float
    cpu_occupancy_after: float
    gpu_occupancy_before: float
    gpu_occupancy_after: float
    billed_gpu_idle_before_s: float
    billed_gpu_idle_after_s: float
    billed_gpu_idle_saved_s: float
    billed_gpu_idle_reduction_pct: float
    peak_ram_before_gb: float
    peak_ram_after_gb: float
    total_cost_before_usd: float
    total_cost_after_usd: float
    cost_saved_usd: float
    cost_savings_pct: float
    outputs_match: bool
    both_invariants_ok: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "baseline_name": self.baseline_name,
            "optimized_name": self.optimized_name,
            "topology": self.topology,
            "elapsed_before_s": round(self.elapsed_before_s, 3),
            "elapsed_after_s": round(self.elapsed_after_s, 3),
            "elapsed_saved_s": round(self.elapsed_saved_s, 3),
            "speedup_ratio": round(self.speedup_ratio, 4),
            "cpu_occupancy_before": round(self.cpu_occupancy_before, 4),
            "cpu_occupancy_after": round(self.cpu_occupancy_after, 4),
            "gpu_occupancy_before": round(self.gpu_occupancy_before, 4),
            "gpu_occupancy_after": round(self.gpu_occupancy_after, 4),
            "billed_gpu_idle_before_s": round(self.billed_gpu_idle_before_s, 3),
            "billed_gpu_idle_after_s": round(self.billed_gpu_idle_after_s, 3),
            "billed_gpu_idle_saved_s": round(self.billed_gpu_idle_saved_s, 3),
            "billed_gpu_idle_reduction_pct": round(self.billed_gpu_idle_reduction_pct, 2),
            "peak_ram_before_gb": round(self.peak_ram_before_gb, 3),
            "peak_ram_after_gb": round(self.peak_ram_after_gb, 3),
            "total_cost_before_usd": round(self.total_cost_before_usd, 4),
            "total_cost_after_usd": round(self.total_cost_after_usd, 4),
            "cost_saved_usd": round(self.cost_saved_usd, 4),
            "cost_savings_pct": round(self.cost_savings_pct, 2),
            "outputs_match": self.outputs_match,
            "both_invariants_ok": self.both_invariants_ok,
        }

    def render_summary(self) -> str:
        lines = [
            f"Replay Comparison ({self.topology}): {self.baseline_name} -> {self.optimized_name}",
            (
                f"  Elapsed time:       {self.elapsed_before_s:8.1f}s -> {self.elapsed_after_s:8.1f}s "
                f"(saved {self.elapsed_saved_s:.1f}s, {self.speedup_ratio:.2f}x)"
            ),
            f"  CPU occupancy:      {self.cpu_occupancy_before * 100:7.1f}% -> {self.cpu_occupancy_after * 100:7.1f}%",
            f"  GPU occupancy:      {self.gpu_occupancy_before * 100:7.1f}% -> {self.gpu_occupancy_after * 100:7.1f}%",
            (
                f"  Billed GPU idle:    {self.billed_gpu_idle_before_s:8.1f}s -> {self.billed_gpu_idle_after_s:8.1f}s "
                f"(-{self.billed_gpu_idle_reduction_pct:.1f}%)"
            ),
            f"  Peak RAM:           {self.peak_ram_before_gb:7.1f} GiB -> {self.peak_ram_after_gb:7.1f} GiB",
            (
                f"  Total cost:         ${self.total_cost_before_usd:7.2f} -> ${self.total_cost_after_usd:7.2f} "
                f"(saved ${self.cost_saved_usd:.2f}, {self.cost_savings_pct:.1f}%)"
            ),
            f"  Outputs identical:  {self.outputs_match} | All invariants OK: {self.both_invariants_ok}",
        ]
        return "\n".join(lines)


def _union_interval_duration(intervals: list[tuple[float, float]]) -> float:
    if not intervals:
        return 0.0
    ordered = sorted(intervals)
    total = 0.0
    cur_start, cur_end = ordered[0]
    for start, end in ordered[1:]:
        if start <= cur_end:
            cur_end = max(cur_end, end)
        else:
            total += max(0.0, cur_end - cur_start)
            cur_start, cur_end = start, end
    total += max(0.0, cur_end - cur_start)
    return total


def _active_spike(profile: TaskProfile, offset_s: float) -> MemorySpikeEvent | None:
    matched: MemorySpikeEvent | None = None
    for spike in sorted(profile.spikes, key=lambda s: s.at_offset_s):
        if spike.at_offset_s <= offset_s + _EPS and (
            spike.duration_s is None or offset_s < spike.at_offset_s + spike.duration_s - _EPS
        ):
            matched = spike
    return matched


def verify_replay_invariants(result: ReplayResult, scenario: ReplayScenario) -> InvariantReport:
    """Verify safety invariants across the entire replayed execution trace."""
    violations: list[str] = []
    profiles = {p.task.task_id: p for p in scenario.tasks}
    workers = {w.worker_id: w for w in scenario.workers}

    # 1. Zero oversubscription across every worker and every timeline sample.
    no_oversub = True
    for sample in result.timeline:
        if sample.cpu_reserved > sample.cpu_limit:
            no_oversub = False
            violations.append(
                f"CPU oversubscription on {sample.worker_id} at t={sample.timestamp}: "
                f"{sample.cpu_reserved} > {sample.cpu_limit}"
            )
        ram_cap = sample.ram_limit_gb - sample.ram_headroom_gb
        if sample.ram_reserved_gb > ram_cap + _EPS:
            no_oversub = False
            violations.append(
                f"RAM oversubscription on {sample.worker_id} at t={sample.timestamp}: "
                f"{sample.ram_reserved_gb:.2f} > {ram_cap:.2f}"
            )
        scratch_cap = sample.scratch_limit_gb - sample.scratch_headroom_gb
        if sample.scratch_reserved_gb > scratch_cap + _EPS:
            no_oversub = False
            violations.append(
                f"Scratch oversubscription on {sample.worker_id} at t={sample.timestamp}: "
                f"{sample.scratch_reserved_gb:.2f} > {scratch_cap:.2f}"
            )
        if sample.transfers_reserved > sample.transfers_limit:
            no_oversub = False
            violations.append(
                f"Transfer oversubscription on {sample.worker_id} at t={sample.timestamp}: "
                f"{sample.transfers_reserved} > {sample.transfers_limit}"
            )
        for dev, vram_res in sample.device_vram_reserved.items():
            vram_cap = sample.device_vram_limit[dev] - sample.vram_headroom_gb
            if vram_res > vram_cap + _EPS:
                no_oversub = False
                violations.append(
                    f"VRAM oversubscription on {sample.worker_id}:gpu{dev} at t={sample.timestamp}: "
                    f"{vram_res:.2f} > {vram_cap:.2f}"
                )

    # 2. Exclusive GPU leases never stolen / overlapped before explicit release.
    no_lease_theft = True
    gpu_intervals: dict[tuple[str, int], list[tuple[float, float, str, bool]]] = {}
    for tid, rec in result.task_records.items():
        if rec.started_at is None or rec.ended_at is None or rec.worker_id is None:
            continue
        is_exclusive = not profiles[tid].task.shared_gpu
        for dev in rec.device_indices:
            gpu_intervals.setdefault((rec.worker_id, dev), []).append(
                (rec.started_at, rec.ended_at, tid, is_exclusive)
            )
    for (wid, dev), spans in gpu_intervals.items():
        spans.sort()
        for i in range(len(spans)):
            s1, e1, t1, ex1 = spans[i]
            for j in range(i + 1, len(spans)):
                s2, _e2, t2, ex2 = spans[j]
                if s2 >= e1 - _EPS:
                    break
                if ex1 or ex2:
                    no_lease_theft = False
                    violations.append(
                        f"Exclusive GPU lease overlap on {wid}:gpu{dev}: "
                        f"{t1} [{s1:.2f}, {e1:.2f}] overlaps {t2} starting at {s2:.2f}"
                    )

    # 3. Zero premature consumption of unverified producer outputs.
    no_premature = True
    output_verified: dict[str, float] = {}
    for tid, rec in result.task_records.items():
        if rec.status == "completed" and rec.outputs_verified_at is not None:
            for out_name in (*profiles[tid].outputs, *profiles[tid].intermediate_outputs):
                output_verified[out_name] = rec.outputs_verified_at

    for tid, rec in result.task_records.items():
        if rec.started_at is None:
            continue
        prof = profiles[tid]
        for dep in prof.task.depends_on:
            dep_rec = result.task_records[dep]
            if (
                dep_rec.status != "completed"
                or dep_rec.outputs_verified_at is None
                or dep_rec.outputs_verified_at > rec.started_at + _EPS
            ):
                no_premature = False
                violations.append(
                    f"Premature start of {tid} at t={rec.started_at}: dependency {dep} "
                    f"status={dep_rec.status}, verified_at={dep_rec.outputs_verified_at}"
                )
        for art in prof.consumes:
            if art not in output_verified or output_verified[art] > rec.started_at + _EPS:
                no_premature = False
                violations.append(
                    f"Premature artifact consumption by {tid} at t={rec.started_at}: "
                    f"artifact {art!r} verified_at={output_verified.get(art)}"
                )

    # 4. Zero leaked reservations, device leases, quota claims, or budget holds on exit.
    no_leaks = (
        result.remaining_reservations == 0
        and result.remaining_device_leases == 0
        and result.remaining_quota_claims == 0
        and result.remaining_budget_reservations == 0
    )
    if not no_leaks:
        violations.append(
            f"Leaked resources at exit: reservations={result.remaining_reservations}, "
            f"device_leases={result.remaining_device_leases}, "
            f"quota_claims={result.remaining_quota_claims}, "
            f"budget_reservations={result.remaining_budget_reservations}"
        )

    # 5. Remote isolation & zero cross-driver double counting on shared physical hosts.
    no_double_counting = True
    for tid, rec in result.task_records.items():
        if rec.started_at is None or rec.worker_id is None:
            continue
        req_loc = profiles[tid].task.required_locality
        if req_loc is not None and workers[rec.worker_id].locality != req_loc:
            no_double_counting = False
            violations.append(
                f"Locality violation: {tid} required {req_loc!r} but ran on "
                f"{rec.worker_id!r} ({workers[rec.worker_id].locality!r})"
            )

    if scenario.physical_hosts:
        by_ts_host: dict[tuple[float, str], list[ResourceTimelineSample]] = {}
        for sample in result.timeline:
            if sample.host_id in scenario.physical_hosts:
                by_ts_host.setdefault((sample.timestamp, sample.host_id), []).append(sample)
        for (ts, host_id), group in by_ts_host.items():
            limits = scenario.physical_hosts[host_id]
            cpu_sum = sum(s.cpu_reserved for s in group)
            ram_sum = sum(s.ram_reserved_gb for s in group)
            if cpu_sum > limits["host_cpu"]:
                no_double_counting = False
                violations.append(
                    f"Cross-driver CPU double-count on host {host_id} at t={ts}: {cpu_sum} > {limits['host_cpu']}"
                )
            if ram_sum > limits["host_ram_gb"] + _EPS:
                no_double_counting = False
                violations.append(
                    f"Cross-driver RAM double-count on host {host_id} at t={ts}: {ram_sum} > {limits['host_ram_gb']}"
                )

    # 6. Quota & budget compliance across execution intervals.
    quota_budget_ok = True
    started_recs = [r for r in result.task_records.values() if r.started_at is not None and r.ended_at is not None]
    if scenario.quotas:
        check_points = sorted({r.started_at for r in started_recs if r.started_at is not None})
        for t in check_points:
            for q_key, q_limit in scenario.quotas.items():
                used = 0
                for r in started_recs:
                    assert r.started_at is not None and r.ended_at is not None
                    if r.started_at <= t + _EPS < r.ended_at:
                        for k, amt in profiles[r.task_id].task.quota_requirements:
                            if k == q_key:
                                used += amt
                if used > q_limit:
                    quota_budget_ok = False
                    violations.append(f"Quota {q_key!r} exceeded at t={t}: {used} > {q_limit}")
    if scenario.max_budget_usd is not None:
        admitted_cost = sum(
            profiles[r.task_id].task.estimated_cost_usd
            for r in started_recs
            if r.status == "completed"
        )
        if admitted_cost > scenario.max_budget_usd + _EPS:
            quota_budget_ok = False
            violations.append(
                f"Budget exceeded: committed ${admitted_cost:.2f} > cap ${scenario.max_budget_usd:.2f}"
            )

    # 7. Clean upstream failure propagation.
    failure_clean = True
    children: dict[str, list[str]] = {tid: [] for tid in profiles}
    for tid, prof in profiles.items():
        for dep in prof.task.depends_on:
            children[dep].append(tid)
    for tid, rec in result.task_records.items():
        if rec.status != "failed":
            continue
        q = deque(children[tid])
        seen: set[str] = set()
        while q:
            child = q.popleft()
            if child in seen:
                continue
            seen.add(child)
            child_rec = result.task_records[child]
            if child_rec.started_at is not None:
                failure_clean = False
                violations.append(
                    f"Failure propagation violation: downstream {child} started despite failed producer {tid}"
                )
            q.extend(children[child])

    ok = (
        no_oversub
        and no_lease_theft
        and no_premature
        and no_leaks
        and no_double_counting
        and quota_budget_ok
        and failure_clean
    )
    return InvariantReport(
        ok=ok,
        no_oversubscription=no_oversub,
        no_premature_consumption=no_premature,
        no_leaked_reservations=no_leaks,
        no_gpu_lease_theft=no_lease_theft,
        no_double_counting=no_double_counting,
        quota_and_budget_respected=quota_budget_ok,
        failure_propagation_clean=failure_clean,
        violations=tuple(violations),
    )


class TimelineReplaySimulator:
    """Discrete-event offline simulator for same-host and multi-host workflow timelines."""

    def __init__(self, scenario: ReplayScenario) -> None:
        self.scenario = scenario

    def run(self) -> ReplayResult:
        registry = HostAllocationRegistry()
        for host_id, limits in self.scenario.physical_hosts.items():
            registry.declare_physical_host(
                host_id,
                host_cpu=limits["host_cpu"],
                host_ram_gb=limits["host_ram_gb"],
                scratch_gb=limits["scratch_gb"],
                transfer_slots=limits["transfer_slots"],
                devices=limits.get("devices", {}),
            )

        pool = ClusterCapacityPool(registry=registry)
        worker_specs: dict[str, WorkerSpec] = {}
        for spec in self.scenario.workers:
            worker_specs[spec.worker_id] = spec
            pool.register_worker(spec.to_ledger())

        profiles = {p.task.task_id: p for p in self.scenario.tasks}
        if len(profiles) != len(self.scenario.tasks):
            raise ValueError("Duplicate task_id in ReplayScenario.tasks")

        quota_pool = QuotaPool(self.scenario.quotas)
        budget_guard = BudgetGuard(self.scenario.max_budget_usd)
        policy = AdmissionPolicy(
            use_critical_path_priority=self.scenario.use_critical_path_priority,
            allow_backfill=self.scenario.allow_backfill,
            allow_backfill_on_stale_telemetry=self.scenario.allow_backfill_on_stale_telemetry,
            max_backfill_bypasses=self.scenario.max_backfill_bypasses,
            max_wait_before_drain_s=self.scenario.max_wait_before_drain_s,
        )
        controller = DynamicAdmissionController(
            {tid: p.task for tid, p in profiles.items()},
            pool,
            quota_pool=quota_pool,
            budget_guard=budget_guard,
            policy=policy,
            driver_id=self.scenario.driver_id,
        )

        # Mutable tracking state for execution records.
        started_at: dict[str, float] = {}
        ended_at: dict[str, float] = {}
        worker_of: dict[str, str] = {}
        devices_of: dict[str, tuple[int, ...]] = {}
        leases_of: dict[str, tuple[str, ...]] = {}
        backfilled_flag: dict[str, bool] = {}
        peak_ram_of: dict[str, float] = {tid: 0.0 for tid in profiles}
        active_end_estimates: dict[str, float] = {}
        last_telemetry_at: dict[str, float] = {}
        completed_outputs: set[str] = set()
        timeline: list[ResourceTimelineSample] = []

        # Min-heap: (timestamp, priority_order, seq, event_kind, payload)
        # priority_order: 0=task_end, 1=spike, 2=telemetry_boundary
        heap: list[tuple[float, int, int, str, Any]] = []
        seq = 0

        def push_event(at_s: float, prio: int, kind: str, payload: Any) -> None:
            nonlocal seq
            seq += 1
            heapq.heappush(heap, (at_s, prio, seq, kind, payload))

        faults_by_worker: dict[str, list[TelemetryFault]] = {}
        for fault in self.scenario.telemetry_faults:
            faults_by_worker.setdefault(fault.worker_id, []).append(fault)
            if fault.start_s > 0:
                push_event(fault.start_s, 2, "telemetry_boundary", fault.worker_id)
            if fault.end_s > 0:
                push_event(fault.end_s, 2, "telemetry_boundary", fault.worker_id)

        scheduled_stale_check: set[tuple[str, float]] = set()

        def active_fault(wid: str, now: float) -> TelemetryFault | None:
            for fault in faults_by_worker.get(wid, ()):
                if fault.start_s <= now + _EPS and now < fault.end_s - _EPS:
                    return fault
            return None

        def refresh_telemetry(now: float) -> dict[str, float]:
            observed_ram_by_worker: dict[str, float] = {}
            for worker in pool.workers():
                wid = worker.worker_id
                fault = active_fault(wid, now)
                ram_used = 0.0
                scratch_used = 0.0
                vram_used: dict[int, float] = {d: 0.0 for d in worker.devices}
                gpu_util: dict[int, float] = {d: 0.0 for d in worker.devices}

                for tid, (active_wid, res) in controller.active.items():
                    if active_wid != wid:
                        continue
                    prof = profiles[tid]
                    offset = max(0.0, now - started_at[tid])
                    spike = _active_spike(prof, offset)
                    if spike is not None:
                        t_ram = spike.ram_used_gb
                        t_vram = spike.vram_used_gb
                        t_scratch = spike.scratch_used_gb
                        t_util = spike.gpu_util_pct
                    else:
                        t_ram = prof.task.ram_gb
                        t_scratch = prof.task.scratch_gb
                        if prof.task.required_gpus > 0 and offset < prof.gpu_prep_idle_s - _EPS:
                            t_vram = 0.0
                            t_util = 0.0
                        else:
                            t_vram = prof.task.vram_gb
                            t_util = 100.0 * prof.effective_gpu_active_ratio
                    ram_used += t_ram
                    scratch_used += t_scratch
                    peak_ram_of[tid] = max(peak_ram_of[tid], t_ram, prof.task.ram_gb)
                    for lease in res.device_leases:
                        vram_used[lease.device_index] += t_vram
                        gpu_util[lease.device_index] = max(
                            gpu_util[lease.device_index], 0.0 if t_util is None else t_util
                        )

                observed_ram_by_worker[wid] = ram_used

                if fault is not None:
                    # Do not update telemetry during fault; schedule exact staleness trigger if needed.
                    if fault.kind == "stale" and wid in last_telemetry_at:
                        stale_at = last_telemetry_at[wid] + worker.max_telemetry_age_s + 1e-3
                        if now < stale_at < fault.end_s:
                            key = (wid, round(stale_at, 4))
                            if key not in scheduled_stale_check:
                                scheduled_stale_check.add(key)
                                push_event(stale_at, 2, "telemetry_boundary", wid)
                    continue

                telemetry = WorkerTelemetry(
                    worker_id=wid,
                    observed_at=now,
                    ram_used_gb=ram_used,
                    ram_available_gb=max(0.0, worker.host_ram_gb - ram_used),
                    scratch_free_gb=max(0.0, worker.scratch_gb - scratch_used),
                    gpu_vram_used_gb=vram_used,
                    gpu_vram_free_gb={d: max(0.0, worker.devices[d] - vram_used[d]) for d in worker.devices},
                    gpu_util_pct=gpu_util,
                )
                worker.record_telemetry(telemetry)
                last_telemetry_at[wid] = now
            return observed_ram_by_worker

        def snapshot_timeline(now: float, observed_ram: Mapping[str, float]) -> None:
            for worker in pool.workers():
                totals = worker.reserved_totals()
                active_ids = tuple(
                    sorted(tid for tid, (wid, _) in controller.active.items() if wid == worker.worker_id)
                )
                leases_map = {
                    dev: tuple(lease.lease_id for lease in worker.active_device_leases() if lease.device_index == dev)
                    for dev in sorted(worker.devices)
                }
                timeline.append(
                    ResourceTimelineSample(
                        timestamp=now,
                        worker_id=worker.worker_id,
                        host_id=worker.host_id,
                        driver_id=worker.driver_id,
                        active_task_ids=active_ids,
                        cpu_reserved=totals["cpu"],
                        cpu_limit=worker.host_cpu,
                        ram_reserved_gb=totals["ram_gb"],
                        ram_observed_gb=observed_ram.get(worker.worker_id, totals["ram_gb"]),
                        ram_limit_gb=worker.host_ram_gb,
                        ram_headroom_gb=worker.ram_headroom_gb,
                        scratch_reserved_gb=totals["scratch_gb"],
                        scratch_limit_gb=worker.scratch_gb,
                        scratch_headroom_gb=worker.scratch_headroom_gb,
                        transfers_reserved=totals["transfer_slots"],
                        transfers_limit=worker.transfer_slots,
                        device_vram_reserved=dict(totals["device_vram_gb"]),
                        device_vram_limit=dict(worker.devices),
                        vram_headroom_gb=worker.vram_headroom_gb,
                        device_leases_active=leases_map,
                        telemetry_status=worker.telemetry_status(now),
                    )
                )

        now = 0.0
        max_steps = 100_000
        steps = 0

        while steps < max_steps:
            steps += 1
            # 1. Process all events scheduled at `now`.
            while heap and heap[0][0] <= now + _EPS:
                _ev_t, _prio, _seq, kind, payload = heapq.heappop(heap)
                if kind == "task_end":
                    tid, is_fail = payload
                    if tid not in controller.active:
                        continue
                    active_end_estimates.pop(tid, None)
                    ended_at[tid] = now
                    if is_fail:
                        controller.fail_task(tid, now, error=profiles[tid].fail_reason)
                    else:
                        controller.complete_task(tid, now, verified=True)
                        completed_outputs.update(profiles[tid].outputs)

            # 2. Refresh worker telemetry at `now`.
            observed_ram = refresh_telemetry(now)

            # 3. Admit ready tasks unless halted by failure.
            halted_by_failure = self.scenario.stop_on_failure and bool(controller.failed)
            admitted_any = False
            if not halted_by_failure and controller.pending:
                admitted = controller.evaluate_ready(now, active_end_estimates=active_end_estimates)
                if admitted:
                    admitted_any = True
                for task, wid, res, decision in admitted:
                    tid = task.task_id
                    prof = profiles[tid]
                    started_at[tid] = now
                    worker_of[tid] = wid
                    devices_of[tid] = res.device_indices
                    leases_of[tid] = res.lease_ids
                    backfilled_flag[tid] = decision.reason == "backfilled"
                    peak_ram_of[tid] = max(peak_ram_of[tid], task.ram_gb)

                    if prof.fail_at_s is not None:
                        actual_end = now + prof.fail_at_s
                        push_event(actual_end, 0, "task_end", (tid, True))
                    else:
                        actual_end = now + prof.duration_s
                        push_event(actual_end, 0, "task_end", (tid, False))

                    est_dur = task.estimated_duration_s if task.estimated_duration_s > 0 else prof.duration_s
                    active_end_estimates[tid] = now + est_dur

                    if prof.gpu_prep_idle_s > 0 and now + prof.gpu_prep_idle_s < actual_end - _EPS:
                        push_event(now + prof.gpu_prep_idle_s, 1, "spike", tid)
                    for spike in prof.spikes:
                        spike_t = now + spike.at_offset_s
                        if spike_t < actual_end - _EPS:
                            push_event(spike_t, 1, "spike", tid)
                        if spike.duration_s is not None:
                            spike_end = spike_t + spike.duration_s
                            if spike_end < actual_end - _EPS:
                                push_event(spike_end, 1, "spike", tid)

                if admitted_any:
                    observed_ram = refresh_telemetry(now)

            # 4. Record resource timeline sample at `now`.
            snapshot_timeline(now, observed_ram)

            # 5. Check completion / stall / next event advance.
            if controller.is_finished():
                break
            if not controller.active:
                if halted_by_failure:
                    break
                # Advance only if a future telemetry boundary could unblock pending tasks.
                next_boundary = None
                while heap:
                    if heap[0][3] == "telemetry_boundary" and heap[0][0] > now + _EPS:
                        next_boundary = heap[0][0]
                        break
                    heapq.heappop(heap)
                if next_boundary is None:
                    break
                now = next_boundary
            elif heap:
                now = max(now, heap[0][0])
            else:
                break

        # Build per-task execution records and compute occupancy & cost metrics.
        elapsed_s = max(ended_at.values(), default=now)
        task_records: dict[str, TaskExecutionRecord] = {}
        intervals_by_worker: dict[str, list[tuple[float, float]]] = {w.worker_id: [] for w in self.scenario.workers}
        active_cpu_by_worker: dict[str, float] = {w.worker_id: 0.0 for w in self.scenario.workers}
        active_gpu_by_worker: dict[str, float] = {w.worker_id: 0.0 for w in self.scenario.workers}

        for tid, prof in profiles.items():
            if tid in controller.completed:
                status: Literal["completed", "failed", "failed_upstream", "blocked"] = "completed"
            elif tid in controller.failed:
                status = "failed"
            elif tid in controller.failed_upstream:
                status = "failed_upstream"
            else:
                status = "blocked"

            t_start = started_at.get(tid)
            t_end = ended_at.get(tid)
            wid = worker_of.get(tid)
            devs = devices_of.get(tid, ())
            dur = (t_end - t_start) if (t_start is not None and t_end is not None) else 0.0

            active_cpu_s = dur * prof.task.cpu * prof.cpu_active_ratio if dur > 0 else 0.0
            leased_gpu_s = dur * len(devs) if dur > 0 and devs else 0.0
            prep_idle = min(dur, prof.gpu_prep_idle_s) if dur > 0 and devs else 0.0
            compute_window = max(0.0, dur - prep_idle)
            active_gpu_s = compute_window * len(devs) * prof.effective_gpu_active_ratio if devs else 0.0
            idle_gpu_s = max(0.0, leased_gpu_s - active_gpu_s)

            if wid is not None and t_start is not None and t_end is not None:
                intervals_by_worker[wid].append((t_start, t_end))
                active_cpu_by_worker[wid] += active_cpu_s
                active_gpu_by_worker[wid] += active_gpu_s

            task_records[tid] = TaskExecutionRecord(
                task_id=tid,
                stage_id=prof.task.stage_id,
                phase=prof.task.phase,
                status=status,
                worker_id=wid,
                driver_id=self.scenario.driver_id,
                ready_at=controller.ready_since.get(tid),
                started_at=t_start,
                ended_at=t_end,
                outputs_verified_at=controller.verified_at.get(tid),
                device_indices=devs,
                lease_ids=leases_of.get(tid, ()),
                cpu=prof.task.cpu if t_start is not None else 0,
                ram_reserved_gb=prof.task.ram_gb if t_start is not None else 0.0,
                peak_ram_observed_gb=peak_ram_of[tid],
                vram_reserved_gb=prof.task.vram_gb if t_start is not None else 0.0,
                scratch_gb=prof.task.scratch_gb if t_start is not None else 0.0,
                transfer_slots=prof.task.transfer_slots if t_start is not None else 0,
                active_cpu_s=active_cpu_s,
                leased_gpu_s=leased_gpu_s,
                active_gpu_s=active_gpu_s,
                idle_gpu_s=idle_gpu_s,
                admitted_via_backfill=backfilled_flag.get(tid, False),
            )

        total_billed_cpu_s = 0.0
        total_active_cpu_s = 0.0
        total_billed_gpu_s = 0.0
        total_active_gpu_s = 0.0
        total_billed_gpu_idle_s = 0.0
        cost_by_worker: dict[str, float] = {}
        peak_ram_by_worker: dict[str, float] = {}
        peak_vram_by_worker_dev: dict[str, dict[int, float]] = {}

        for spec in self.scenario.workers:
            wid = spec.worker_id
            ledger = pool.get_worker(wid)
            spans = intervals_by_worker[wid]
            if spec.billing_mode == "always_on":
                billed_s = elapsed_s
            elif spec.billing_mode == "active_span":
                billed_s = (max(e for _, e in spans) - min(s for s, _ in spans)) if spans else 0.0
            else:
                billed_s = _union_interval_duration(spans)

            w_billed_cpu = billed_s * spec.host_cpu
            w_billed_gpu = billed_s * len(spec.devices)
            w_active_cpu = active_cpu_by_worker[wid]
            w_active_gpu = active_gpu_by_worker[wid]
            w_idle_gpu = max(0.0, w_billed_gpu - w_active_gpu)

            total_billed_cpu_s += w_billed_cpu
            total_active_cpu_s += w_active_cpu
            total_billed_gpu_s += w_billed_gpu
            total_active_gpu_s += w_active_gpu
            total_billed_gpu_idle_s += w_idle_gpu
            cost_by_worker[wid] = (billed_s / 3600.0) * spec.hourly_cost_usd
            peak_ram_by_worker[wid] = max(ledger.peak_ram_reserved_gb, ledger.peak_ram_observed_gb)
            peak_vram_by_worker_dev[wid] = {
                dev: max(ledger.peak_vram_reserved_gb[dev], ledger.peak_vram_observed_gb[dev])
                for dev in sorted(ledger.devices)
            }

        if controller.failed:
            run_status: Literal["completed", "failed", "stalled"] = "failed"
        elif len(controller.completed) == len(profiles):
            run_status = "completed"
        else:
            run_status = "stalled"

        preliminary = ReplayResult(
            scenario_name=self.scenario.name,
            topology=self.scenario.topology,
            status=run_status,
            elapsed_s=elapsed_s,
            cpu_occupancy=(total_active_cpu_s / total_billed_cpu_s) if total_billed_cpu_s > 0 else 0.0,
            gpu_occupancy=(total_active_gpu_s / total_billed_gpu_s) if total_billed_gpu_s > 0 else 0.0,
            billed_gpu_s=total_billed_gpu_s,
            active_gpu_s=total_active_gpu_s,
            billed_gpu_idle_s=total_billed_gpu_idle_s,
            peak_ram_gb=max(peak_ram_by_worker.values(), default=0.0),
            peak_ram_by_worker_gb=peak_ram_by_worker,
            peak_vram_by_worker_device_gb=peak_vram_by_worker_dev,
            total_cost_usd=sum(cost_by_worker.values()),
            cost_by_worker_usd=cost_by_worker,
            completed_outputs=frozenset(completed_outputs),
            task_records=task_records,
            decisions=tuple(controller.decisions),
            timeline=tuple(timeline),
            remaining_reservations=pool.total_active_reservations(),
            remaining_device_leases=pool.total_active_device_leases(),
            remaining_quota_claims=quota_pool.active_claim_count(),
            remaining_budget_reservations=budget_guard.active_reservation_count(),
            invariant_report=InvariantReport(True, True, True, True, True, True, True, True),
        )
        inv = verify_replay_invariants(preliminary, self.scenario)
        return ReplayResult(
            scenario_name=preliminary.scenario_name,
            topology=preliminary.topology,
            status=preliminary.status,
            elapsed_s=preliminary.elapsed_s,
            cpu_occupancy=preliminary.cpu_occupancy,
            gpu_occupancy=preliminary.gpu_occupancy,
            billed_gpu_s=preliminary.billed_gpu_s,
            active_gpu_s=preliminary.active_gpu_s,
            billed_gpu_idle_s=preliminary.billed_gpu_idle_s,
            peak_ram_gb=preliminary.peak_ram_gb,
            peak_ram_by_worker_gb=preliminary.peak_ram_by_worker_gb,
            peak_vram_by_worker_device_gb=preliminary.peak_vram_by_worker_device_gb,
            total_cost_usd=preliminary.total_cost_usd,
            cost_by_worker_usd=preliminary.cost_by_worker_usd,
            completed_outputs=preliminary.completed_outputs,
            task_records=preliminary.task_records,
            decisions=preliminary.decisions,
            timeline=preliminary.timeline,
            remaining_reservations=preliminary.remaining_reservations,
            remaining_device_leases=preliminary.remaining_device_leases,
            remaining_quota_claims=preliminary.remaining_quota_claims,
            remaining_budget_reservations=preliminary.remaining_budget_reservations,
            invariant_report=inv,
        )


def compare_replays(baseline: ReplayResult, optimized: ReplayResult) -> ReplayComparison:
    """Compare before/after replay results across elapsed time, occupancy, GPU idle, peak RAM and cost."""
    elapsed_saved = baseline.elapsed_s - optimized.elapsed_s
    speedup = (baseline.elapsed_s / optimized.elapsed_s) if optimized.elapsed_s > 0 else 1.0
    gpu_idle_saved = baseline.billed_gpu_idle_s - optimized.billed_gpu_idle_s
    gpu_idle_pct = (gpu_idle_saved / baseline.billed_gpu_idle_s * 100.0) if baseline.billed_gpu_idle_s > 0 else 0.0
    cost_saved = baseline.total_cost_usd - optimized.total_cost_usd
    cost_pct = (cost_saved / baseline.total_cost_usd * 100.0) if baseline.total_cost_usd > 0 else 0.0
    return ReplayComparison(
        baseline_name=baseline.scenario_name,
        optimized_name=optimized.scenario_name,
        topology=optimized.topology,
        elapsed_before_s=baseline.elapsed_s,
        elapsed_after_s=optimized.elapsed_s,
        elapsed_saved_s=elapsed_saved,
        speedup_ratio=speedup,
        cpu_occupancy_before=baseline.cpu_occupancy,
        cpu_occupancy_after=optimized.cpu_occupancy,
        gpu_occupancy_before=baseline.gpu_occupancy,
        gpu_occupancy_after=optimized.gpu_occupancy,
        billed_gpu_idle_before_s=baseline.billed_gpu_idle_s,
        billed_gpu_idle_after_s=optimized.billed_gpu_idle_s,
        billed_gpu_idle_saved_s=gpu_idle_saved,
        billed_gpu_idle_reduction_pct=gpu_idle_pct,
        peak_ram_before_gb=baseline.peak_ram_gb,
        peak_ram_after_gb=optimized.peak_ram_gb,
        total_cost_before_usd=baseline.total_cost_usd,
        total_cost_after_usd=optimized.total_cost_usd,
        cost_saved_usd=cost_saved,
        cost_savings_pct=cost_pct,
        outputs_match=baseline.completed_outputs == optimized.completed_outputs,
        both_invariants_ok=baseline.invariant_report.ok and optimized.invariant_report.ok,
    )


def colo829_reference_scenario(
    *,
    topology: Literal["same_host", "multi_host"] = "multi_host",
    mode: Literal["baseline", "dynamic"] = "baseline",
) -> ReplayScenario:
    """Build a Dec 19 COLO829 reference replay scenario grounded in observed benchmark timings.

    See ``docs/colo829-rerun.md`` ("Second run", 4 h 37 min 58 s = 16,678 s):
    - Normal WGS alignment + QC: 51m 09s elapsed (34m 25s work) on c3-standard-176
    - Tumor WGS alignment + QC: 48m 40s elapsed (32m 04s work) on c3-standard-176
    - Kinnex RNA + expression + fusions: 1h 29m 53s elapsed on n2-standard-64
    - DeepVariant: 43m 41s elapsed (32m 46s caller, 651s staging, 318.93 GiB peak RAM, 44.3% mean GPU)
    - DeepSomatic: 2h 38m 28s elapsed (2h 19m 32s caller, 1016s staging, 236.13 GiB peak RAM, 27.9% mean GPU)
    - HiPhase + Severus: 48m 27s elapsed (25m 15s HiPhase + 12m 24s Severus + staging) on c3-standard-176
    - Both rankings + audit: 1h 03m 00s elapsed (1025s setup, 1020s Isovar CPU, 1135s GPU scoring, 600s reports)
    """
    if topology not in ("same_host", "multi_host"):
        raise ValueError(f"Unknown topology {topology!r}")
    if mode not in ("baseline", "dynamic"):
        raise ValueError(f"Unknown mode {mode!r}")

    if topology == "multi_host":
        workers = (
            WorkerSpec(
                worker_id="cpu-align-1",
                host_cpu=176,
                host_ram_gb=704.0,
                scratch_gb=1000.0,
                transfer_slots=8,
                locality="remote",
                zone="us-east1-d",
                ram_headroom_gb=64.0,
                hourly_cost_usd=7.80,
                billing_mode="per_task",
            ),
            WorkerSpec(
                worker_id="cpu-align-2",
                host_cpu=176,
                host_ram_gb=704.0,
                scratch_gb=1000.0,
                transfer_slots=8,
                locality="remote",
                zone="us-east1-d",
                ram_headroom_gb=64.0,
                hourly_cost_usd=7.80,
                billing_mode="per_task",
            ),
            WorkerSpec(
                worker_id="cpu-rna-prep",
                host_cpu=64,
                host_ram_gb=256.0,
                scratch_gb=1000.0,
                transfer_slots=8,
                locality="remote",
                zone="us-east1-d",
                ram_headroom_gb=32.0,
                hourly_cost_usd=3.15,
                billing_mode="per_task",
            ),
            WorkerSpec(
                worker_id="cpu-aux",
                host_cpu=32,
                host_ram_gb=128.0,
                scratch_gb=1000.0,
                transfer_slots=8,
                locality="remote",
                zone="us-east1-d",
                ram_headroom_gb=16.0,
                hourly_cost_usd=1.58,
                billing_mode="per_task",
            ),
            WorkerSpec(
                worker_id="gpu-dv-4t4",
                host_cpu=96,
                host_ram_gb=624.0,
                scratch_gb=1000.0,
                transfer_slots=8,
                devices={0: 16.0, 1: 16.0, 2: 16.0, 3: 16.0},
                locality="remote",
                gpu_type="T4",
                zone="us-east1-d",
                ram_headroom_gb=64.0,
                vram_headroom_gb=2.0,
                hourly_cost_usd=7.30,
                billing_mode="per_task",
            ),
            WorkerSpec(
                worker_id="gpu-ds-4t4",
                host_cpu=64,
                host_ram_gb=416.0,
                scratch_gb=1000.0,
                transfer_slots=8,
                devices={0: 16.0, 1: 16.0, 2: 16.0, 3: 16.0},
                locality="remote",
                gpu_type="T4",
                zone="us-east1-d",
                ram_headroom_gb=48.0,
                vram_headroom_gb=2.0,
                hourly_cost_usd=5.35,
                billing_mode="per_task",
            ),
            WorkerSpec(
                worker_id="gpu-rank-2t4",
                host_cpu=32,
                host_ram_gb=208.0,
                scratch_gb=1000.0,
                transfer_slots=6,
                devices={0: 16.0, 1: 16.0},
                locality="remote",
                gpu_type="T4",
                zone="us-east1-d",
                ram_headroom_gb=32.0,
                vram_headroom_gb=2.0,
                hourly_cost_usd=2.85,
                billing_mode="per_task",
            ),
        )
        if mode == "baseline":
            # Dec 19 monolithic stages: GPU workers stay allocated through CPU setup,
            # Isovar extraction, and final publication/verification.
            tasks = (
                TaskProfile(
                    task=PhaseTask(
                        task_id="normal_align",
                        stage_id="normal_align",
                        phase="stage_cpu",
                        cpu=160,
                        ram_gb=220.0,
                        scratch_gb=220.0,
                        transfer_slots=2,
                        estimated_duration_s=3069.0,
                        worker_id="cpu-align-1",
                    ),
                    duration_s=3069.0,
                    cpu_active_ratio=0.72,
                    outputs=("normal.bam", "normal.bam.bai", "normal.qc.txt"),
                ),
                TaskProfile(
                    task=PhaseTask(
                        task_id="tumor_align",
                        stage_id="tumor_align",
                        phase="stage_cpu",
                        cpu=160,
                        ram_gb=220.0,
                        scratch_gb=220.0,
                        transfer_slots=2,
                        estimated_duration_s=2920.0,
                        worker_id="cpu-align-2",
                    ),
                    duration_s=2920.0,
                    cpu_active_ratio=0.70,
                    outputs=("tumor.bam", "tumor.bam.bai", "tumor.qc.txt"),
                ),
                TaskProfile(
                    task=PhaseTask(
                        task_id="rna_kinnex",
                        stage_id="rna_kinnex",
                        phase="stage_cpu",
                        cpu=60,
                        ram_gb=160.0,
                        scratch_gb=200.0,
                        transfer_slots=2,
                        estimated_duration_s=5393.0,
                        worker_id="cpu-rna-prep",
                    ),
                    duration_s=5393.0,
                    cpu_active_ratio=0.78,
                    outputs=("rna.bam", "expression.tsv", "pbfusion.bed"),
                ),
                TaskProfile(
                    task=PhaseTask(
                        task_id="deepvariant",
                        stage_id="deepvariant",
                        phase="compute_gpu",
                        cpu=88,
                        ram_gb=330.0,
                        vram_gb=4.0,
                        gpus=4,
                        scratch_gb=300.0,
                        transfer_slots=2,
                        depends_on=("normal_align",),
                        estimated_duration_s=2621.0,
                        worker_id="gpu-dv-4t4",
                        required_gpu_type="T4",
                        quota_requirements=(("T4", 4),),
                    ),
                    duration_s=2621.0,
                    cpu_active_ratio=0.75,
                    gpu_active_ratio=0.443,
                    gpu_prep_idle_s=655.0,
                    spikes=(MemorySpikeEvent(at_offset_s=1500.0, ram_used_gb=318.93, vram_used_gb=2.64),),
                    consumes=("normal.bam", "normal.bam.bai"),
                    outputs=("germline.vcf.gz",),
                ),
                TaskProfile(
                    task=PhaseTask(
                        task_id="deepsomatic",
                        stage_id="deepsomatic",
                        phase="compute_gpu",
                        cpu=60,
                        ram_gb=256.0,
                        vram_gb=4.0,
                        gpus=4,
                        scratch_gb=450.0,
                        transfer_slots=2,
                        depends_on=("normal_align", "tumor_align"),
                        estimated_duration_s=9829.0,  # 9508s + 321s Dec 19 placement/startup overhead
                        worker_id="gpu-ds-4t4",
                        required_gpu_type="T4",
                        quota_requirements=(("T4", 4),),
                    ),
                    duration_s=9829.0,
                    cpu_active_ratio=0.82,
                    gpu_active_ratio=0.279,
                    gpu_prep_idle_s=1457.0,
                    spikes=(MemorySpikeEvent(at_offset_s=4200.0, ram_used_gb=236.13, vram_used_gb=2.98),),
                    consumes=("normal.bam", "tumor.bam"),
                    outputs=("somatic.vcf.gz",),
                ),
                TaskProfile(
                    task=PhaseTask(
                        task_id="hiphase_severus",
                        stage_id="hiphase_severus",
                        phase="stage_cpu",
                        cpu=160,
                        ram_gb=240.0,
                        scratch_gb=350.0,
                        transfer_slots=2,
                        depends_on=("normal_align", "tumor_align", "deepvariant"),
                        estimated_duration_s=2907.0,
                        worker_id="cpu-align-1",
                    ),
                    duration_s=2907.0,
                    cpu_active_ratio=0.76,
                    consumes=("normal.bam", "tumor.bam", "germline.vcf.gz"),
                    outputs=("phased.vcf.gz", "sv.vcf.gz"),
                ),
                TaskProfile(
                    task=PhaseTask(
                        task_id="ranking_audit",
                        stage_id="ranking_audit",
                        phase="compute_gpu",
                        cpu=28,
                        ram_gb=140.0,
                        vram_gb=4.0,
                        gpus=2,
                        scratch_gb=200.0,
                        transfer_slots=2,
                        depends_on=("rna_kinnex", "deepsomatic", "hiphase_severus"),
                        estimated_duration_s=3780.0,
                        worker_id="gpu-rank-2t4",
                        required_gpu_type="T4",
                        quota_requirements=(("T4", 2),),
                    ),
                    duration_s=3780.0,
                    cpu_active_ratio=0.65,
                    gpu_active_ratio=0.05,
                    gpu_prep_idle_s=2645.0,  # setup + Isovar CPU extraction + report/publish while holding 2 T4s
                    consumes=("rna.bam", "expression.tsv", "somatic.vcf.gz", "phased.vcf.gz", "sv.vcf.gz"),
                    outputs=("all_five_ranked.csv", "unc_loh_ranked.csv", "audit.json"),
                ),
            )
            return ReplayScenario(
                name="colo829-dec19-multihost-baseline",
                topology="multi_host",
                workers=workers,
                tasks=tasks,
                quotas={"T4": 10},
                allow_backfill=False,
                use_critical_path_priority=False,
            )

        # Dynamic multi-host phase-split:
        # - GPU callers split via split_stage_into_phases into stage_cpu -> compute_gpu -> verify_publish
        #   so GPUs are ONLY leased and billed during compute_gpu.
        # - Ranking model/reference preparation runs in parallel on cheap CPU while DeepSomatic executes.
        # - Shared single Isovar CPU extraction runs on CPU before acquiring 2 T4s for scoring only,
        #   and final dossiers/audit/publication run on CPU after releasing the 2 T4s.
        dv_stage, dv_gpu, dv_verify = split_stage_into_phases(
            "deepvariant",
            tool="deepvariant",
            cpu=88,
            ram_gb=330.0,
            vram_gb=4.0,
            gpus=4,
            scratch_gb=300.0,
            depends_on=("normal_align",),
            stage_cpu_duration_s=651.0,
            compute_duration_s=1966.0,
            verify_duration_s=120.0,
            stage_cpu=16,
            stage_ram_gb=48.0,
            verify_cpu=8,
            verify_ram_gb=16.0,
            required_gpu_type="T4",
            quota_requirements=(("T4", 4),),
        )
        ds_stage, ds_gpu, ds_verify = split_stage_into_phases(
            "deepsomatic",
            tool="deepsomatic",
            cpu=60,
            ram_gb=256.0,
            vram_gb=4.0,
            gpus=4,
            scratch_gb=450.0,
            depends_on=("normal_align", "tumor_align"),
            stage_cpu_duration_s=1016.0,
            compute_duration_s=8372.0,
            verify_duration_s=120.0,
            stage_cpu=16,
            stage_ram_gb=48.0,
            verify_cpu=8,
            verify_ram_gb=16.0,
            required_gpu_type="T4",
            quota_requirements=(("T4", 4),),
        )
        rank_stage, rank_gpu, rank_verify = split_stage_into_phases(
            "ranking_audit",
            tool="vaxrank+isovar+topiary",
            cpu=28,
            ram_gb=140.0,
            vram_gb=4.0,
            gpus=2,
            scratch_gb=200.0,
            depends_on=("rna_kinnex", ds_verify.task_id, "hiphase_severus", "ranking_ref_prep"),
            stage_cpu_duration_s=1020.0,  # CPU Isovar extraction (no GPU leased!)
            compute_duration_s=1135.0,  # GPU MHCflurry/Topiary scoring only!
            verify_duration_s=600.0,  # reports, PDFs, audit & upload (no GPU leased!)
            stage_cpu=24,
            stage_ram_gb=64.0,
            verify_cpu=8,
            verify_ram_gb=24.0,
            required_gpu_type="T4",
            quota_requirements=(("T4", 2),),
        )
        tasks = (
            TaskProfile(
                task=PhaseTask(
                    task_id="normal_align",
                    stage_id="normal_align",
                    phase="stage_cpu",
                    cpu=160,
                    ram_gb=220.0,
                    scratch_gb=220.0,
                    transfer_slots=2,
                    estimated_duration_s=3069.0,
                ),
                duration_s=3069.0,
                cpu_active_ratio=0.72,
                outputs=("normal.bam", "normal.bam.bai", "normal.qc.txt"),
            ),
            TaskProfile(
                task=PhaseTask(
                    task_id="tumor_align",
                    stage_id="tumor_align",
                    phase="stage_cpu",
                    cpu=160,
                    ram_gb=220.0,
                    scratch_gb=220.0,
                    transfer_slots=2,
                    estimated_duration_s=2920.0,
                ),
                duration_s=2920.0,
                cpu_active_ratio=0.70,
                outputs=("tumor.bam", "tumor.bam.bai", "tumor.qc.txt"),
            ),
            TaskProfile(
                task=PhaseTask(
                    task_id="rna_kinnex",
                    stage_id="rna_kinnex",
                    phase="stage_cpu",
                    cpu=60,
                    ram_gb=160.0,
                    scratch_gb=200.0,
                    transfer_slots=2,
                    estimated_duration_s=5393.0,
                ),
                duration_s=5393.0,
                cpu_active_ratio=0.78,
                outputs=("rna.bam", "expression.tsv", "pbfusion.bed"),
            ),
            # Pre-stage reference & MHCflurry models on cheap CPU while upstream runs!
            TaskProfile(
                task=PhaseTask(
                    task_id="ranking_ref_prep",
                    stage_id="ranking_audit",
                    phase="stage_cpu",
                    cpu=8,
                    ram_gb=32.0,
                    scratch_gb=80.0,
                    transfer_slots=2,
                    estimated_duration_s=720.0,
                ),
                duration_s=720.0,
                cpu_active_ratio=0.65,
                intermediate_outputs=("models.ready",),
            ),
            TaskProfile(
                task=dv_stage,
                duration_s=651.0,
                cpu_active_ratio=0.60,
                consumes=("normal.bam", "normal.bam.bai"),
                intermediate_outputs=("dv.staged",),
            ),
            TaskProfile(
                task=dv_gpu,
                duration_s=1966.0,
                cpu_active_ratio=0.82,
                gpu_active_ratio=0.443,
                spikes=(MemorySpikeEvent(at_offset_s=1200.0, ram_used_gb=318.93, vram_used_gb=2.64),),
                consumes=("dv.staged",),
                intermediate_outputs=("dv.raw.vcf.gz",),
            ),
            TaskProfile(
                task=dv_verify,
                duration_s=120.0,
                cpu_active_ratio=0.75,
                consumes=("dv.raw.vcf.gz",),
                outputs=("germline.vcf.gz",),
            ),
            TaskProfile(
                task=ds_stage,
                duration_s=1016.0,
                cpu_active_ratio=0.60,
                consumes=("normal.bam", "tumor.bam"),
                intermediate_outputs=("ds.staged",),
            ),
            TaskProfile(
                task=ds_gpu,
                duration_s=8372.0,
                cpu_active_ratio=0.88,
                gpu_active_ratio=0.279,
                spikes=(MemorySpikeEvent(at_offset_s=3600.0, ram_used_gb=236.13, vram_used_gb=2.98),),
                consumes=("ds.staged",),
                intermediate_outputs=("ds.raw.vcf.gz",),
            ),
            TaskProfile(
                task=ds_verify,
                duration_s=120.0,
                cpu_active_ratio=0.75,
                consumes=("ds.raw.vcf.gz",),
                outputs=("somatic.vcf.gz",),
            ),
            TaskProfile(
                task=PhaseTask(
                    task_id="hiphase_severus",
                    stage_id="hiphase_severus",
                    phase="stage_cpu",
                    cpu=160,
                    ram_gb=240.0,
                    scratch_gb=350.0,
                    transfer_slots=2,
                    depends_on=("normal_align", "tumor_align", dv_verify.task_id),
                    estimated_duration_s=2907.0,
                ),
                duration_s=2907.0,
                cpu_active_ratio=0.76,
                consumes=("normal.bam", "tumor.bam", "germline.vcf.gz"),
                outputs=("phased.vcf.gz", "sv.vcf.gz"),
            ),
            TaskProfile(
                task=rank_stage,
                duration_s=1020.0,
                cpu_active_ratio=0.85,
                consumes=("rna.bam", "expression.tsv", "somatic.vcf.gz", "phased.vcf.gz", "sv.vcf.gz", "models.ready"),
                intermediate_outputs=("isovar.pkl",),
            ),
            TaskProfile(
                task=rank_gpu,
                duration_s=1135.0,
                cpu_active_ratio=0.72,
                gpu_active_ratio=0.05,
                consumes=("isovar.pkl",),
                intermediate_outputs=("scores.raw",),
            ),
            TaskProfile(
                task=rank_verify,
                duration_s=600.0,
                cpu_active_ratio=0.80,
                consumes=("scores.raw",),
                outputs=("all_five_ranked.csv", "unc_loh_ranked.csv", "audit.json"),
            ),
        )
        return ReplayScenario(
            name="colo829-dec19-multihost-dynamic",
            topology="multi_host",
            workers=workers,
            tasks=tasks,
            quotas={"T4": 10},
            allow_backfill=True,
            use_critical_path_priority=True,
        )

    # Same-host shared multi-GPU node (96 vCPU, 512 GiB RAM w/ 64 GiB headroom, 4x 16 GiB T4)
    same_host_workers = (
        WorkerSpec(
            worker_id="local-gpu-host",
            host_id="local-gpu-host",
            locality="local",
            host_cpu=96,
            host_ram_gb=512.0,
            scratch_gb=2400.0,
            transfer_slots=8,
            devices={0: 16.0, 1: 16.0, 2: 16.0, 3: 16.0},
            gpu_type="T4",
            zone="local",
            ram_headroom_gb=64.0,
            vram_headroom_gb=2.0,
            scratch_headroom_gb=100.0,
            hourly_cost_usd=10.50,
            billing_mode="always_on",
        ),
    )

    if mode == "baseline":
        # Monolithic stages, non-critical RNA submitted ahead of WGS, no backfill, GPUs held through CPU prep.
        tasks = (
            TaskProfile(
                task=PhaseTask(
                    task_id="rna_kinnex",
                    stage_id="rna_kinnex",
                    phase="stage_cpu",
                    cpu=48,
                    ram_gb=140.0,
                    scratch_gb=200.0,
                    transfer_slots=2,
                    estimated_duration_s=5393.0,
                ),
                duration_s=5393.0,
                cpu_active_ratio=0.78,
                outputs=("rna.bam", "expression.tsv", "pbfusion.bed"),
            ),
            TaskProfile(
                task=PhaseTask(
                    task_id="normal_align",
                    stage_id="normal_align",
                    phase="stage_cpu",
                    cpu=48,
                    ram_gb=180.0,
                    scratch_gb=220.0,
                    transfer_slots=2,
                    estimated_duration_s=3600.0,
                ),
                duration_s=3600.0,
                cpu_active_ratio=0.80,
                outputs=("normal.bam", "normal.bam.bai"),
            ),
            TaskProfile(
                task=PhaseTask(
                    task_id="tumor_align",
                    stage_id="tumor_align",
                    phase="stage_cpu",
                    cpu=48,
                    ram_gb=180.0,
                    scratch_gb=220.0,
                    transfer_slots=2,
                    estimated_duration_s=3400.0,
                ),
                duration_s=3400.0,
                cpu_active_ratio=0.80,
                outputs=("tumor.bam", "tumor.bam.bai"),
            ),
            TaskProfile(
                task=PhaseTask(
                    task_id="deepvariant",
                    stage_id="deepvariant",
                    phase="compute_gpu",
                    cpu=48,
                    ram_gb=240.0,
                    vram_gb=4.0,
                    gpus=4,
                    scratch_gb=300.0,
                    transfer_slots=2,
                    depends_on=("normal_align",),
                    estimated_duration_s=2621.0,
                ),
                duration_s=2621.0,
                cpu_active_ratio=0.75,
                gpu_active_ratio=0.443,
                gpu_prep_idle_s=655.0,
                consumes=("normal.bam", "normal.bam.bai"),
                outputs=("germline.vcf.gz",),
            ),
            TaskProfile(
                task=PhaseTask(
                    task_id="deepsomatic",
                    stage_id="deepsomatic",
                    phase="compute_gpu",
                    cpu=48,
                    ram_gb=240.0,
                    vram_gb=4.0,
                    gpus=4,
                    scratch_gb=400.0,
                    transfer_slots=2,
                    depends_on=("normal_align", "tumor_align"),
                    estimated_duration_s=9508.0,
                ),
                duration_s=9508.0,
                cpu_active_ratio=0.82,
                gpu_active_ratio=0.279,
                gpu_prep_idle_s=1136.0,
                consumes=("normal.bam", "tumor.bam"),
                outputs=("somatic.vcf.gz",),
            ),
            TaskProfile(
                task=PhaseTask(
                    task_id="hiphase_severus",
                    stage_id="hiphase_severus",
                    phase="stage_cpu",
                    cpu=48,
                    ram_gb=200.0,
                    scratch_gb=300.0,
                    transfer_slots=2,
                    depends_on=("normal_align", "tumor_align", "deepvariant"),
                    estimated_duration_s=2907.0,
                ),
                duration_s=2907.0,
                cpu_active_ratio=0.78,
                consumes=("normal.bam", "tumor.bam", "germline.vcf.gz"),
                outputs=("phased.vcf.gz", "sv.vcf.gz"),
            ),
            TaskProfile(
                task=PhaseTask(
                    task_id="ranking_audit",
                    stage_id="ranking_audit",
                    phase="compute_gpu",
                    cpu=24,
                    ram_gb=120.0,
                    vram_gb=4.0,
                    gpus=2,
                    scratch_gb=180.0,
                    transfer_slots=2,
                    depends_on=("rna_kinnex", "deepsomatic", "hiphase_severus"),
                    estimated_duration_s=3780.0,
                ),
                duration_s=3780.0,
                cpu_active_ratio=0.65,
                gpu_active_ratio=0.05,
                gpu_prep_idle_s=2645.0,
                consumes=("rna.bam", "expression.tsv", "somatic.vcf.gz", "phased.vcf.gz", "sv.vcf.gz"),
                outputs=("all_five_ranked.csv", "unc_loh_ranked.csv", "audit.json"),
            ),
        )
        return ReplayScenario(
            name="colo829-dec19-samehost-baseline",
            topology="same_host",
            workers=same_host_workers,
            tasks=tasks,
            allow_backfill=False,
            use_critical_path_priority=False,
        )

    # Dynamic same-host phase-split: critical-path prioritizes WGS + DeepSomatic ahead of RNA,
    # phase-splits GPU callers so CPU prep & verification overlap with other GPU/CPU phases
    # within the 448 GiB usable RAM ceiling (512 - 64 headroom), and backfills safely!
    dv_stage, dv_gpu, dv_verify = split_stage_into_phases(
        "deepvariant",
        tool="deepvariant",
        cpu=48,
        ram_gb=240.0,
        vram_gb=4.0,
        gpus=4,
        scratch_gb=300.0,
        depends_on=("normal_align",),
        stage_cpu_duration_s=651.0,
        compute_duration_s=1966.0,
        verify_duration_s=120.0,
        stage_cpu=12,
        stage_ram_gb=32.0,
        verify_cpu=8,
        verify_ram_gb=16.0,
    )
    ds_stage, ds_gpu, ds_verify = split_stage_into_phases(
        "deepsomatic",
        tool="deepsomatic",
        cpu=48,
        ram_gb=240.0,
        vram_gb=4.0,
        gpus=4,
        scratch_gb=400.0,
        depends_on=("normal_align", "tumor_align"),
        stage_cpu_duration_s=1016.0,
        compute_duration_s=8372.0,
        verify_duration_s=120.0,
        stage_cpu=12,
        stage_ram_gb=32.0,
        verify_cpu=8,
        verify_ram_gb=16.0,
    )
    rank_stage, rank_gpu, rank_verify = split_stage_into_phases(
        "ranking_audit",
        tool="vaxrank+isovar+topiary",
        cpu=24,
        ram_gb=120.0,
        vram_gb=4.0,
        gpus=2,
        scratch_gb=180.0,
        depends_on=("rna_kinnex", ds_verify.task_id, "hiphase_severus", "ranking_ref_prep"),
        stage_cpu_duration_s=1020.0,
        compute_duration_s=1135.0,
        verify_duration_s=600.0,
        stage_cpu=24,
        stage_ram_gb=64.0,
        verify_cpu=8,
        verify_ram_gb=24.0,
    )
    tasks = (
        # Submitted in same order as baseline (RNA first) to prove critical-path priority wins!
        TaskProfile(
            task=PhaseTask(
                task_id="rna_kinnex",
                stage_id="rna_kinnex",
                phase="stage_cpu",
                cpu=48,
                ram_gb=140.0,
                scratch_gb=200.0,
                transfer_slots=2,
                estimated_duration_s=5393.0,
            ),
            duration_s=5393.0,
            cpu_active_ratio=0.78,
            outputs=("rna.bam", "expression.tsv", "pbfusion.bed"),
        ),
        TaskProfile(
            task=PhaseTask(
                task_id="normal_align",
                stage_id="normal_align",
                phase="stage_cpu",
                cpu=48,
                ram_gb=180.0,
                scratch_gb=220.0,
                transfer_slots=2,
                estimated_duration_s=3600.0,
            ),
            duration_s=3600.0,
            cpu_active_ratio=0.80,
            outputs=("normal.bam", "normal.bam.bai"),
        ),
        TaskProfile(
            task=PhaseTask(
                task_id="tumor_align",
                stage_id="tumor_align",
                phase="stage_cpu",
                cpu=48,
                ram_gb=180.0,
                scratch_gb=220.0,
                transfer_slots=2,
                estimated_duration_s=3400.0,
            ),
            duration_s=3400.0,
            cpu_active_ratio=0.80,
            outputs=("tumor.bam", "tumor.bam.bai"),
        ),
        TaskProfile(
            task=PhaseTask(
                task_id="ranking_ref_prep",
                stage_id="ranking_audit",
                phase="stage_cpu",
                cpu=8,
                ram_gb=24.0,
                scratch_gb=80.0,
                transfer_slots=2,
                estimated_duration_s=720.0,
            ),
            duration_s=720.0,
            cpu_active_ratio=0.65,
            intermediate_outputs=("models.ready",),
        ),
        TaskProfile(
            task=dv_stage,
            duration_s=651.0,
            cpu_active_ratio=0.65,
            consumes=("normal.bam", "normal.bam.bai"),
            intermediate_outputs=("dv.staged",),
        ),
        TaskProfile(
            task=dv_gpu,
            duration_s=1966.0,
            cpu_active_ratio=0.82,
            gpu_active_ratio=0.443,
            consumes=("dv.staged",),
            intermediate_outputs=("dv.raw.vcf.gz",),
        ),
        TaskProfile(
            task=dv_verify,
            duration_s=120.0,
            cpu_active_ratio=0.75,
            consumes=("dv.raw.vcf.gz",),
            outputs=("germline.vcf.gz",),
        ),
        TaskProfile(
            task=ds_stage,
            duration_s=1016.0,
            cpu_active_ratio=0.65,
            consumes=("normal.bam", "tumor.bam"),
            intermediate_outputs=("ds.staged",),
        ),
        TaskProfile(
            task=ds_gpu,
            duration_s=8372.0,
            cpu_active_ratio=0.88,
            gpu_active_ratio=0.279,
            consumes=("ds.staged",),
            intermediate_outputs=("ds.raw.vcf.gz",),
        ),
        TaskProfile(
            task=ds_verify,
            duration_s=120.0,
            cpu_active_ratio=0.75,
            consumes=("ds.raw.vcf.gz",),
            outputs=("somatic.vcf.gz",),
        ),
        TaskProfile(
            task=PhaseTask(
                task_id="hiphase_severus",
                stage_id="hiphase_severus",
                phase="stage_cpu",
                cpu=48,
                ram_gb=180.0,
                scratch_gb=300.0,
                transfer_slots=2,
                depends_on=("normal_align", "tumor_align", dv_verify.task_id),
                estimated_duration_s=2907.0,
            ),
            duration_s=2907.0,
            cpu_active_ratio=0.78,
            consumes=("normal.bam", "tumor.bam", "germline.vcf.gz"),
            outputs=("phased.vcf.gz", "sv.vcf.gz"),
        ),
        TaskProfile(
            task=rank_stage,
            duration_s=1020.0,
            cpu_active_ratio=0.85,
            consumes=("rna.bam", "expression.tsv", "somatic.vcf.gz", "phased.vcf.gz", "sv.vcf.gz", "models.ready"),
            intermediate_outputs=("isovar.pkl",),
        ),
        TaskProfile(
            task=rank_gpu,
            duration_s=1135.0,
            cpu_active_ratio=0.72,
            gpu_active_ratio=0.05,
            consumes=("isovar.pkl",),
            intermediate_outputs=("scores.raw",),
        ),
        TaskProfile(
            task=rank_verify,
            duration_s=600.0,
            cpu_active_ratio=0.80,
            consumes=("scores.raw",),
            outputs=("all_five_ranked.csv", "unc_loh_ranked.csv", "audit.json"),
        ),
    )
    return ReplayScenario(
        name="colo829-dec19-samehost-dynamic",
        topology="same_host",
        workers=same_host_workers,
        tasks=tasks,
        allow_backfill=True,
        use_critical_path_priority=True,
    )


__all__ = [
    "InvariantReport",
    "MemorySpikeEvent",
    "ReplayComparison",
    "ReplayResult",
    "ReplayScenario",
    "ResourceTimelineSample",
    "TaskExecutionRecord",
    "TaskProfile",
    "TelemetryFault",
    "TimelineReplaySimulator",
    "WorkerSpec",
    "colo829_reference_scenario",
    "compare_replays",
    "verify_replay_invariants",
]
