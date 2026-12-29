"""Comprehensive offline tests for dynamic CPU/GPU scheduling, leases, and COLO829 replay."""

from __future__ import annotations

import importlib.util
import json
from io import StringIO
from pathlib import Path
from threading import Event

import pytest

from magnetar import (
    AdmissionPolicy,
    ClusterCapacityPool,
    HostAllocationRegistry,
    MemorySpikeEvent,
    PhaseTask,
    ReplayScenario,
    TaskProfile,
    TelemetryFault,
    TimelineReplaySimulator,
    WorkerCapacityLedger,
    WorkerSpec,
    WorkerTelemetry,
    compare_replays,
    compute_critical_path_scores,
    schedule_phases,
    split_stage_into_phases,
)


def _load_replay_fixture():
    path = Path(__file__).resolve().parent / "fixtures" / "replay_scenarios.py"
    spec = importlib.util.spec_from_file_location("magnetar_replay_fixtures", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.colo829_reference_scenario


colo829_reference_scenario = _load_replay_fixture()


def test_split_stage_into_phases_automatic_and_conservative_custom():
    phases = split_stage_into_phases(
        "deepsomatic",
        tool="deepsomatic",
        cpu=64,
        ram_gb=256.0,
        vram_gb=8.0,
        gpus=4,
        scratch_gb=400.0,
        depends_on=("normal_align", "tumor_align"),
        stage_cpu_duration_s=900.0,
        compute_duration_s=7200.0,
        verify_duration_s=120.0,
    )
    assert [p.phase for p in phases] == ["stage_cpu", "compute_gpu", "verify_publish"]
    assert phases[0].required_gpus == 0 and phases[0].depends_on == ("normal_align", "tumor_align")
    assert phases[1].required_gpus == 4 and phases[1].depends_on == (phases[0].task_id,)
    assert phases[2].required_gpus == 0 and phases[2].depends_on == (phases[1].task_id,)

    # Unknown custom tools stay conservatively monolithic unless explicitly opted in.
    custom = split_stage_into_phases(
        "custom_gpu_step",
        tool="unregistered-custom-tool",
        cpu=16,
        ram_gb=64.0,
        vram_gb=8.0,
        gpus=1,
        stage_cpu_duration_s=120.0,
        compute_duration_s=600.0,
        verify_duration_s=60.0,
    )
    assert len(custom) == 1
    assert custom[0].phase == "compute_gpu"
    assert custom[0].estimated_duration_s == 780.0


def test_critical_path_scores_detects_cycles_and_orders_chains():
    tasks = {
        "a": PhaseTask("a", "a", "stage_cpu", cpu=2, ram_gb=4.0, estimated_duration_s=100.0),
        "b": PhaseTask("b", "b", "compute_gpu", cpu=4, ram_gb=16.0, gpus=1, vram_gb=4.0, depends_on=("a",), estimated_duration_s=500.0),
        "c": PhaseTask("c", "c", "stage_cpu", cpu=2, ram_gb=4.0, estimated_duration_s=120.0),
    }
    scores = compute_critical_path_scores(tasks)
    assert scores["a"] == (600.0, 2)
    assert scores["b"] == (500.0, 1)
    assert scores["c"] == (120.0, 1)

    cyclic = {
        "x": PhaseTask("x", "x", "stage_cpu", cpu=1, ram_gb=2.0, depends_on=("y",)),
        "y": PhaseTask("y", "y", "stage_cpu", cpu=1, ram_gb=2.0, depends_on=("x",)),
    }
    with pytest.raises(ValueError, match="cycle"):
        compute_critical_path_scores(cyclic)


def test_gpu_idle_during_cpu_prep_never_steals_lease_and_phase_split_improves_occupancy():
    worker = WorkerSpec(
        worker_id="gpu-node",
        host_cpu=32,
        host_ram_gb=128.0,
        scratch_gb=500.0,
        transfer_slots=4,
        devices={0: 16.0},
        ram_headroom_gb=16.0,
        vram_headroom_gb=2.0,
        hourly_cost_usd=4.0,
        billing_mode="always_on",
    )

    # Baseline: two monolithic GPU tasks; each has 300s of CPU prep where GPU util=0% and VRAM=0 GiB.
    # Sampling an idle GPU must NEVER allow task B to steal GPU 0 before task A explicitly releases it!
    baseline_scenario = ReplayScenario(
        name="gpu-idle-prep-monolithic",
        topology="same_host",
        workers=(worker,),
        tasks=(
            TaskProfile(
                task=PhaseTask("job_a", "job_a", "compute_gpu", cpu=8, ram_gb=32.0, vram_gb=8.0, gpus=1, estimated_duration_s=600.0),
                duration_s=600.0,
                gpu_active_ratio=0.90,
                gpu_prep_idle_s=300.0,
                outputs=("a.vcf.gz",),
            ),
            TaskProfile(
                task=PhaseTask("job_b", "job_b", "compute_gpu", cpu=8, ram_gb=32.0, vram_gb=8.0, gpus=1, estimated_duration_s=600.0),
                duration_s=600.0,
                gpu_active_ratio=0.90,
                gpu_prep_idle_s=300.0,
                outputs=("b.vcf.gz",),
            ),
        ),
    )
    baseline = TimelineReplaySimulator(baseline_scenario).run()
    assert baseline.status == "completed"
    assert baseline.invariant_report.ok
    assert baseline.invariant_report.no_gpu_lease_theft
    rec_a = baseline.task_records["job_a"]
    rec_b = baseline.task_records["job_b"]
    assert rec_a.ended_at is not None and rec_b.started_at is not None
    # Job B MUST wait until Job A finishes and explicitly releases its DeviceLease!
    assert rec_b.started_at >= rec_a.ended_at
    assert any(d.task_id == "job_b" and d.reason == "waiting_device_lease" for d in baseline.decisions)

    # Dynamic phase-split: stage_cpu (240s) -> compute_gpu (300s) -> verify_publish (60s).
    a_stage, a_gpu, a_verify = split_stage_into_phases(
        "job_a", tool="deepvariant", cpu=8, ram_gb=32.0, vram_gb=8.0, gpus=1,
        stage_cpu_duration_s=240.0, compute_duration_s=300.0, verify_duration_s=60.0,
    )
    b_stage, b_gpu, b_verify = split_stage_into_phases(
        "job_b", tool="deepvariant", cpu=8, ram_gb=32.0, vram_gb=8.0, gpus=1,
        stage_cpu_duration_s=240.0, compute_duration_s=300.0, verify_duration_s=60.0,
    )
    split_scenario = ReplayScenario(
        name="gpu-idle-prep-phase-split",
        topology="same_host",
        workers=(worker,),
        tasks=(
            TaskProfile(a_stage, duration_s=240.0, intermediate_outputs=("a.staged",)),
            TaskProfile(a_gpu, duration_s=300.0, gpu_active_ratio=0.90, consumes=("a.staged",), intermediate_outputs=("a.raw",)),
            TaskProfile(a_verify, duration_s=60.0, consumes=("a.raw",), outputs=("a.vcf.gz",)),
            TaskProfile(b_stage, duration_s=240.0, intermediate_outputs=("b.staged",)),
            TaskProfile(b_gpu, duration_s=300.0, gpu_active_ratio=0.90, consumes=("b.staged",), intermediate_outputs=("b.raw",)),
            TaskProfile(b_verify, duration_s=60.0, consumes=("b.raw",), outputs=("b.vcf.gz",)),
        ),
    )
    optimized = TimelineReplaySimulator(split_scenario).run()
    comp = compare_replays(baseline, optimized)
    assert comp.both_invariants_ok
    assert comp.outputs_match
    assert comp.elapsed_after_s < comp.elapsed_before_s
    assert comp.billed_gpu_idle_after_s < comp.billed_gpu_idle_before_s
    assert comp.gpu_occupancy_after > comp.gpu_occupancy_before
    # Both stage_cpu phases ran concurrently at t=0 without acquiring any GPU lease!
    assert optimized.task_records[a_stage.task_id].started_at == 0.0
    assert optimized.task_records[b_stage.task_id].started_at == 0.0
    assert optimized.task_records[a_stage.task_id].device_indices == ()
    assert optimized.task_records[b_stage.task_id].device_indices == ()
    # Job B's GPU phase starts immediately once Job A's GPU phase releases its lease (before Job A verify finishes!).
    assert optimized.task_records[b_gpu.task_id].started_at == optimized.task_records[a_gpu.task_id].ended_at


def test_late_memory_spike_blocks_overcommit_even_if_telemetry_later_goes_stale():
    worker = WorkerSpec(
        worker_id="mem-host",
        host_cpu=32,
        host_ram_gb=256.0,
        scratch_gb=500.0,
        transfer_slots=4,
        ram_headroom_gb=32.0,  # Usable static RAM = 224 GiB
        max_telemetry_age_s=15.0,
    )
    # Task A declares 64 GiB, spikes to 180 GiB at t=20 (leaving only 44 GiB under headroom!).
    # At t=25 telemetry ALSO goes stale until t=80 while Task A is still running until t=100.
    # Task B (needs 64 GiB) becomes ready at t=30 after `trigger` finishes.
    # Static accounting alone would think 224 - 64 = 160 GiB is free and OOM; instead Task B MUST wait until t=100!
    scenario = ReplayScenario(
        name="late-memory-spike-and-stale",
        topology="same_host",
        workers=(worker,),
        telemetry_faults=(TelemetryFault(worker_id="mem-host", start_s=25.0, end_s=80.0, kind="stale"),),
        tasks=(
            TaskProfile(
                task=PhaseTask("spiker", "spiker", "stage_cpu", cpu=8, ram_gb=64.0, estimated_duration_s=100.0),
                duration_s=100.0,
                spikes=(MemorySpikeEvent(at_offset_s=20.0, ram_used_gb=180.0),),
                outputs=("spiker.out",),
            ),
            TaskProfile(
                task=PhaseTask("trigger", "trigger", "stage_cpu", cpu=2, ram_gb=4.0, estimated_duration_s=30.0),
                duration_s=30.0,
                outputs=("trigger.out",),
            ),
            TaskProfile(
                task=PhaseTask("follower", "follower", "stage_cpu", cpu=8, ram_gb=64.0, depends_on=("trigger",), estimated_duration_s=40.0),
                duration_s=40.0,
                consumes=("trigger.out",),
                outputs=("follower.out",),
            ),
        ),
    )
    result = TimelineReplaySimulator(scenario).run()
    assert result.status == "completed"
    assert result.invariant_report.ok
    assert result.peak_ram_gb >= 180.0
    assert result.task_records["follower"].started_at is not None
    assert result.task_records["spiker"].ended_at is not None
    # Follower could NOT be admitted during the spike OR while telemetry went stale!
    assert result.task_records["follower"].started_at >= result.task_records["spiker"].ended_at
    assert any(d.task_id == "follower" and d.reason == "waiting_ram" for d in result.decisions)


def test_missing_and_stale_telemetry_reverts_to_conservative_static_admission():
    worker = WorkerSpec(
        worker_id="tel-host",
        host_cpu=16,
        host_ram_gb=100.0,
        scratch_gb=200.0,
        transfer_slots=4,
        ram_headroom_gb=10.0,  # Dynamic usable = 90 GiB
        stale_telemetry_ram_reserve_ratio=0.20,  # Conservative usable = 70 GiB
        max_telemetry_age_s=10.0,
    )

    # Case 1: Missing telemetry for the first 50s, then fresh at t=50.
    # Task 1 (60 GiB) fits within conservative static limit (70 GiB) and runs immediately at t=0.
    # Task 2 (80 GiB) exceeds conservative limit (70 GiB) while telemetry is missing, emits
    # `waiting_stale_telemetry_conservative`, and starts as soon as fresh telemetry arrives at t=50!
    scenario = ReplayScenario(
        name="missing-telemetry-conservative",
        topology="same_host",
        workers=(worker,),
        telemetry_faults=(TelemetryFault(worker_id="tel-host", start_s=0.0, end_s=50.0, kind="missing"),),
        tasks=(
            TaskProfile(
                task=PhaseTask("safe_static", "safe_static", "stage_cpu", cpu=4, ram_gb=60.0, estimated_duration_s=30.0),
                duration_s=30.0,
            ),
            TaskProfile(
                task=PhaseTask("needs_fresh_margin", "needs_fresh_margin", "stage_cpu", cpu=4, ram_gb=80.0, estimated_duration_s=20.0),
                duration_s=20.0,
            ),
        ),
    )
    result = TimelineReplaySimulator(scenario).run()
    assert result.status == "completed"
    assert result.invariant_report.ok
    assert result.task_records["safe_static"].started_at == 0.0
    assert result.task_records["needs_fresh_margin"].started_at == 50.0
    assert any(
        d.task_id == "safe_static" and d.action == "admitted" and d.admission_mode == "conservative_static"
        and d.telemetry_status == "missing"
        for d in result.decisions
    )
    assert any(
        d.task_id == "needs_fresh_margin" and d.reason == "waiting_stale_telemetry_conservative"
        for d in result.decisions
    )

    # Case 2: Stale telemetry mid-run blocks dynamic backfill until telemetry recovers.
    stale_scenario = ReplayScenario(
        name="stale-telemetry-blocks-backfill",
        topology="same_host",
        workers=(worker,),
        telemetry_faults=(TelemetryFault(worker_id="tel-host", start_s=5.0, end_s=60.0, kind="stale"),),
        allow_backfill=True,
        allow_backfill_on_stale_telemetry=False,
        tasks=(
            TaskProfile(
                task=PhaseTask("init_job", "init_job", "stage_cpu", cpu=8, ram_gb=40.0, estimated_duration_s=100.0),
                duration_s=100.0,
            ),
            TaskProfile(
                task=PhaseTask("trigger", "trigger", "stage_cpu", cpu=2, ram_gb=4.0, estimated_duration_s=25.0),
                duration_s=25.0,
            ),
            # At t=25 telemetry is stale (last observed t=0, age 25 > 10s).
            # big_job (60 GiB) is blocked on RAM; tiny_backfill (10 GiB) is blocked on stale telemetry until t=60!
            TaskProfile(
                task=PhaseTask("big_job", "big_job", "stage_cpu", cpu=8, ram_gb=60.0, depends_on=("trigger",), priority=2, estimated_duration_s=40.0),
                duration_s=40.0,
            ),
            TaskProfile(
                task=PhaseTask("tiny_backfill", "tiny_backfill", "stage_cpu", cpu=2, ram_gb=10.0, depends_on=("trigger",), estimated_duration_s=15.0),
                duration_s=15.0,
            ),
        ),
    )
    stale_res = TimelineReplaySimulator(stale_scenario).run()
    assert stale_res.status == "completed"
    assert stale_res.invariant_report.ok
    assert any(
        d.task_id == "tiny_backfill"
        and d.reason == "waiting_stale_telemetry_conservative"
        and d.telemetry_status == "stale"
        for d in stale_res.decisions
    )
    # Once telemetry recovers at t=60, tiny_backfill fits inside big_job's shadow window (60+15 <= 100) and backfills!
    assert stale_res.task_records["tiny_backfill"].started_at == 60.0
    assert stale_res.task_records["tiny_backfill"].admitted_via_backfill


def test_quota_exhaustion_budget_cap_and_placement_constraints():
    workers = (
        WorkerSpec("gpu-w1", host_cpu=32, host_ram_gb=256.0, scratch_gb=500.0, transfer_slots=4, devices={0: 16.0, 1: 16.0}, gpu_type="T4", zone="us-east1-b", hourly_cost_usd=3.0),
        WorkerSpec("gpu-w2", host_cpu=32, host_ram_gb=256.0, scratch_gb=500.0, transfer_slots=4, devices={0: 16.0, 1: 16.0}, gpu_type="T4", zone="us-east1-b", hourly_cost_usd=3.0),
        WorkerSpec("cpu-w1", host_cpu=16, host_ram_gb=64.0, scratch_gb=200.0, transfer_slots=4, zone="us-east1-b", hourly_cost_usd=1.0),
    )

    # Quota allows only 2 T4s globally across the two GPU workers.
    # Critical-path job `ds` (duration 200) runs first; `dv` (duration 80) waits with `waiting_quota`;
    # CPU task `qc` runs concurrently without waiting for GPU quota.
    quota_scenario = ReplayScenario(
        name="quota-exhaustion",
        topology="multi_host",
        workers=workers,
        quotas={"T4": 2},
        tasks=(
            TaskProfile(
                PhaseTask("dv", "dv", "compute_gpu", cpu=8, ram_gb=64.0, vram_gb=8.0, gpus=2, required_gpu_type="T4", quota_requirements=(("T4", 2),), estimated_duration_s=80.0),
                duration_s=80.0,
            ),
            TaskProfile(
                PhaseTask("ds", "ds", "compute_gpu", cpu=8, ram_gb=64.0, vram_gb=8.0, gpus=2, required_gpu_type="T4", quota_requirements=(("T4", 2),), estimated_duration_s=200.0),
                duration_s=200.0,
            ),
            TaskProfile(
                PhaseTask("qc", "qc", "stage_cpu", cpu=4, ram_gb=8.0, estimated_duration_s=50.0),
                duration_s=50.0,
            ),
        ),
    )
    q_res = TimelineReplaySimulator(quota_scenario).run()
    assert q_res.status == "completed"
    assert q_res.invariant_report.ok
    assert q_res.remaining_quota_claims == 0
    assert q_res.task_records["ds"].started_at == 0.0
    assert q_res.task_records["qc"].started_at == 0.0
    assert q_res.task_records["qc"].worker_id == "cpu-w1"
    assert q_res.task_records["dv"].started_at == 200.0
    assert any(d.task_id == "dv" and d.reason == "waiting_quota" for d in q_res.decisions)

    # Budget cap + placement constraint:
    budget_place_scenario = ReplayScenario(
        name="budget-and-placement",
        topology="multi_host",
        workers=workers,
        max_budget_usd=10.0,
        tasks=(
            TaskProfile(PhaseTask("affordable_1", "a1", "stage_cpu", cpu=4, ram_gb=8.0, estimated_cost_usd=7.0, estimated_duration_s=10.0), duration_s=10.0),
            TaskProfile(PhaseTask("over_budget", "ob", "stage_cpu", cpu=4, ram_gb=8.0, estimated_cost_usd=6.0, estimated_duration_s=10.0), duration_s=10.0),
            TaskProfile(PhaseTask("affordable_2", "a2", "stage_cpu", cpu=4, ram_gb=8.0, estimated_cost_usd=2.5, estimated_duration_s=10.0), duration_s=10.0),
            TaskProfile(PhaseTask("needs_h100", "h100", "compute_gpu", cpu=8, ram_gb=32.0, vram_gb=8.0, gpus=1, required_gpu_type="H100", estimated_duration_s=10.0), duration_s=10.0),
        ),
    )
    bp_res = TimelineReplaySimulator(budget_place_scenario).run()
    assert bp_res.status == "stalled"
    assert bp_res.invariant_report.ok
    assert bp_res.task_records["affordable_1"].status == "completed"
    assert bp_res.task_records["affordable_2"].status == "completed"
    assert bp_res.task_records["over_budget"].status == "blocked"
    assert bp_res.task_records["needs_h100"].status == "blocked"
    assert any(d.task_id == "over_budget" and d.reason == "waiting_budget" for d in bp_res.decisions)
    assert any(d.task_id == "needs_h100" and d.reason == "waiting_placement" for d in bp_res.decisions)


def test_failed_producer_propagates_cleanly_with_zero_leaked_leases_or_reservations():
    worker = WorkerSpec(
        worker_id="gpu-node",
        host_cpu=32,
        host_ram_gb=256.0,
        scratch_gb=500.0,
        transfer_slots=4,
        devices={0: 16.0, 1: 16.0},
        gpu_type="T4",
        ram_headroom_gb=32.0,
        vram_headroom_gb=2.0,
    )
    scenario = ReplayScenario(
        name="failed-producer",
        topology="same_host",
        workers=(worker,),
        quotas={"T4": 2},
        max_budget_usd=50.0,
        tasks=(
            TaskProfile(
                task=PhaseTask(
                    "producer_gpu", "producer", "compute_gpu",
                    cpu=16, ram_gb=128.0, vram_gb=10.0, gpus=2, scratch_gb=200.0, transfer_slots=2,
                    quota_requirements=(("T4", 2),), estimated_cost_usd=12.0, estimated_duration_s=100.0,
                ),
                duration_s=100.0,
                fail_at_s=40.0,
                fail_reason="caller_crash",
                outputs=("somatic.vcf.gz",),
            ),
            TaskProfile(
                task=PhaseTask("sibling_cpu", "sibling", "stage_cpu", cpu=8, ram_gb=32.0, scratch_gb=50.0, estimated_cost_usd=2.0, estimated_duration_s=60.0),
                duration_s=60.0,
                outputs=("rna.bam",),
            ),
            TaskProfile(
                task=PhaseTask("downstream_1", "rank", "stage_cpu", cpu=4, ram_gb=16.0, depends_on=("producer_gpu",), estimated_duration_s=20.0),
                duration_s=20.0,
                consumes=("somatic.vcf.gz",),
                outputs=("isovar.pkl",),
            ),
            TaskProfile(
                task=PhaseTask("downstream_2", "audit", "verify_publish", cpu=4, ram_gb=16.0, depends_on=("downstream_1", "sibling_cpu"), estimated_duration_s=10.0),
                duration_s=10.0,
                consumes=("isovar.pkl", "rna.bam"),
                outputs=("audit.json",),
            ),
        ),
    )
    result = TimelineReplaySimulator(scenario).run()
    assert result.status == "failed"
    assert result.invariant_report.ok
    assert result.invariant_report.no_leaked_reservations
    assert result.invariant_report.no_premature_consumption
    assert result.invariant_report.failure_propagation_clean
    assert result.remaining_reservations == 0
    assert result.remaining_device_leases == 0
    assert result.remaining_quota_claims == 0
    assert result.remaining_budget_reservations == 0
    assert result.task_records["producer_gpu"].status == "failed"
    assert result.task_records["sibling_cpu"].status == "completed"
    assert result.task_records["downstream_1"].status == "failed_upstream"
    assert result.task_records["downstream_1"].started_at is None
    assert result.task_records["downstream_2"].status == "failed_upstream"
    assert result.task_records["downstream_2"].started_at is None
    assert any(d.task_id == "downstream_1" and d.reason == "failed_upstream" for d in result.decisions)
    assert any(d.task_id == "downstream_2" and d.reason == "failed_upstream" for d in result.decisions)


def test_blocked_large_job_allows_safe_backfill_without_starvation():
    worker = WorkerSpec(
        worker_id="shared-node",
        host_cpu=64,
        host_ram_gb=256.0,
        scratch_gb=500.0,
        transfer_slots=8,
        ram_headroom_gb=32.0,  # Usable = 224 GiB
    )
    # `init_blocker` runs [0, 100] holding 16 CPU & 64 GiB RAM.
    # At t=10 `trigger` completes, making `large_job` (48 CPU, 200 GiB RAM) ready along with
    # short backfill jobs (30s) and a long job (150s that would delay `large_job` past t=100
    # since 200 + 32 = 232 GiB > 224 GiB usable).
    tasks = [
        TaskProfile(PhaseTask("init_blocker", "init", "stage_cpu", cpu=16, ram_gb=64.0, estimated_duration_s=100.0), duration_s=100.0),
        TaskProfile(PhaseTask("trigger", "trig", "stage_cpu", cpu=2, ram_gb=4.0, estimated_duration_s=10.0), duration_s=10.0),
        TaskProfile(
            PhaseTask("large_job", "large", "stage_cpu", cpu=48, ram_gb=200.0, depends_on=("trigger",), priority=5, estimated_duration_s=120.0),
            duration_s=120.0,
        ),
        TaskProfile(
            PhaseTask("small_short_1", "s1", "stage_cpu", cpu=8, ram_gb=32.0, depends_on=("trigger",), estimated_duration_s=30.0),
            duration_s=30.0,
        ),
        TaskProfile(
            PhaseTask("small_short_2", "s2", "stage_cpu", cpu=8, ram_gb=32.0, depends_on=("trigger",), estimated_duration_s=30.0),
            duration_s=30.0,
        ),
        TaskProfile(
            PhaseTask("small_short_3", "s3", "stage_cpu", cpu=8, ram_gb=32.0, depends_on=("trigger",), estimated_duration_s=30.0),
            duration_s=30.0,
        ),
        TaskProfile(
            PhaseTask("small_long_1", "l1", "stage_cpu", cpu=8, ram_gb=32.0, depends_on=("trigger",), estimated_duration_s=150.0),
            duration_s=150.0,
        ),
    ]
    scenario = ReplayScenario(
        name="anti-starvation-backfill",
        topology="same_host",
        workers=(worker,),
        tasks=tuple(tasks),
        allow_backfill=True,
        max_backfill_bypasses=2,
    )
    result = TimelineReplaySimulator(scenario).run()
    assert result.status == "completed"
    assert result.invariant_report.ok

    # Exactly 2 short jobs safely backfilled at t=10 inside the [10, 100] window!
    backfilled_ids = [tid for tid, rec in result.task_records.items() if rec.admitted_via_backfill]
    assert set(backfilled_ids) == {"small_short_1", "small_short_2"}
    assert result.task_records["small_short_1"].started_at == 10.0
    assert result.task_records["small_short_2"].started_at == 10.0

    # `small_short_3` (bypass cap reached) and `small_long_1` (would exceed shadow reservation at t=100)
    # MUST both be held with `waiting_anti_starvation`!
    assert any(d.task_id == "small_short_3" and d.reason == "waiting_anti_starvation" for d in result.decisions)
    assert any(d.task_id == "small_long_1" and d.reason == "waiting_anti_starvation" for d in result.decisions)

    # `large_job` starts IMMEDIATELY at t=100.0 with ZERO starvation delay!
    assert result.task_records["large_job"].started_at == 100.0
    assert result.task_records["small_long_1"].started_at == 220.0


def test_separate_scratch_transfer_vram_and_cpu_limits():
    worker = WorkerSpec(
        worker_id="strict-limits",
        host_cpu=8,
        host_ram_gb=64.0,
        scratch_gb=100.0,
        transfer_slots=1,
        devices={0: 16.0},
        ram_headroom_gb=8.0,
        vram_headroom_gb=4.0,  # Usable VRAM on GPU 0 = 12 GiB
        scratch_headroom_gb=10.0,  # Usable scratch = 90 GiB
    )
    scenario = ReplayScenario(
        name="separate-limits",
        topology="same_host",
        workers=(worker,),
        tasks=(
            TaskProfile(PhaseTask("holder", "h", "stage_cpu", cpu=4, ram_gb=16.0, scratch_gb=60.0, transfer_slots=1, estimated_duration_s=50.0), duration_s=50.0),
            TaskProfile(PhaseTask("needs_scratch", "sc", "stage_cpu", cpu=1, ram_gb=4.0, scratch_gb=40.0, transfer_slots=0, estimated_duration_s=10.0), duration_s=10.0),
            TaskProfile(PhaseTask("needs_transfer", "tr", "stage_cpu", cpu=1, ram_gb=4.0, scratch_gb=0.0, transfer_slots=1, estimated_duration_s=10.0), duration_s=10.0),
            TaskProfile(PhaseTask("needs_vram_exceeds_headroom", "vr", "compute_gpu", cpu=1, ram_gb=4.0, vram_gb=14.0, gpus=1, estimated_duration_s=10.0), duration_s=10.0),
        ),
    )
    result = TimelineReplaySimulator(scenario).run()
    assert result.status == "stalled"  # `needs_vram_exceeds_headroom` > 12 GiB usable VRAM
    assert result.invariant_report.ok
    assert any(d.task_id == "needs_scratch" and d.reason == "waiting_scratch" for d in result.decisions)
    assert any(d.task_id == "needs_transfer" and d.reason == "waiting_transfer" for d in result.decisions)
    assert any(d.task_id == "needs_vram_exceeds_headroom" and d.reason == "waiting_vram" for d in result.decisions)
    assert result.task_records["needs_scratch"].started_at == 50.0
    assert result.task_records["needs_transfer"].started_at == 50.0
    assert result.task_records["needs_vram_exceeds_headroom"].started_at is None


def test_remote_worker_isolation_and_no_cross_driver_double_counting():
    # 1. Remote capacity is NEVER counted as local, and remote telemetry is rejected by local ledger.
    local_ledger = WorkerCapacityLedger(
        "local-1", host_cpu=8, host_ram_gb=32.0, scratch_gb=100.0, transfer_slots=2, locality="local",
    )
    remote_ledger = WorkerCapacityLedger(
        "remote-1", host_cpu=128, host_ram_gb=512.0, scratch_gb=2000.0, transfer_slots=8,
        devices={0: 80.0, 1: 80.0}, locality="remote",
    )
    pool = ClusterCapacityPool()
    pool.register_worker(local_ledger)
    pool.register_worker(remote_ledger)

    local_summary = pool.local_capacity_summary()
    remote_summary = pool.remote_capacity_summary()
    assert local_summary["cpu"] == 8 and local_summary["ram_gb"] == 32.0 and local_summary["gpu_count"] == 0
    assert remote_summary["cpu"] == 128 and remote_summary["ram_gb"] == 512.0 and remote_summary["gpu_count"] == 2

    with pytest.raises(ValueError, match="Cross-worker telemetry rejected"):
        local_ledger.record_telemetry(WorkerTelemetry(worker_id="remote-1", observed_at=1.0, ram_available_gb=500.0))

    # Local-only task needing 16 CPU must NOT run on remote-1 even though remote-1 has 128 CPUs free.
    local_only_scenario = ReplayScenario(
        name="remote-isolation",
        topology="multi_host",
        workers=(
            WorkerSpec("local-1", host_cpu=8, host_ram_gb=32.0, scratch_gb=100.0, transfer_slots=2, locality="local"),
            WorkerSpec("remote-1", host_cpu=128, host_ram_gb=512.0, scratch_gb=2000.0, transfer_slots=8, devices={0: 80.0}, locality="remote"),
        ),
        tasks=(
            TaskProfile(
                PhaseTask("must_stay_local", "loc", "stage_cpu", cpu=16, ram_gb=16.0, required_locality="local", estimated_duration_s=10.0),
                duration_s=10.0,
            ),
            TaskProfile(
                PhaseTask("can_run_remote", "rem", "stage_cpu", cpu=32, ram_gb=64.0, required_locality="remote", estimated_duration_s=10.0),
                duration_s=10.0,
            ),
        ),
    )
    iso_res = TimelineReplaySimulator(local_only_scenario).run()
    assert iso_res.invariant_report.ok
    assert iso_res.task_records["must_stay_local"].started_at is None
    assert iso_res.task_records["can_run_remote"].worker_id == "remote-1"
    assert iso_res.task_records["can_run_remote"].status == "completed"

    # 2. Cross-driver double-counting on the same physical host is rejected.
    registry = HostAllocationRegistry()
    registry.declare_physical_host(
        "phys-node-1", host_cpu=64, host_ram_gb=256.0, scratch_gb=1000.0, transfer_slots=8, devices={0: 16.0, 1: 16.0},
    )
    slice_a = WorkerCapacityLedger(
        "slice-a", host_id="phys-node-1", driver_id="driver-a",
        host_cpu=32, host_ram_gb=128.0, scratch_gb=500.0, transfer_slots=4, devices={0: 16.0},
    )
    slice_b = WorkerCapacityLedger(
        "slice-b", host_id="phys-node-1", driver_id="driver-b",
        host_cpu=32, host_ram_gb=128.0, scratch_gb=500.0, transfer_slots=4, devices={1: 16.0},
    )
    registry.register_ledger(slice_a)
    registry.register_ledger(slice_b)

    # A third driver trying to claim overlapping CPU/RAM or GPU 0 on phys-node-1 is rejected!
    overlap_gpu = WorkerCapacityLedger(
        "slice-c", host_id="phys-node-1", driver_id="driver-c",
        host_cpu=8, host_ram_gb=16.0, scratch_gb=50.0, transfer_slots=1, devices={0: 16.0},
    )
    with pytest.raises(ValueError, match="Capacity double-count detected"):
        registry.register_ledger(overlap_gpu)

    overlap_cpu = WorkerCapacityLedger(
        "slice-d", host_id="phys-node-1", driver_id="driver-d",
        host_cpu=1, host_ram_gb=1.0, scratch_gb=0.0, transfer_slots=0,
    )
    with pytest.raises(ValueError, match="Capacity double-count detected"):
        registry.register_ledger(overlap_cpu)

    # 3. Two drivers sharing one ledger cannot double-lease a GPU or release each other's reservation.
    shared = WorkerCapacityLedger(
        "shared-1", host_cpu=32, host_ram_gb=128.0, scratch_gb=200.0, transfer_slots=4, devices={0: 16.0},
    )
    t_gpu_a = PhaseTask("ga", "ga", "compute_gpu", cpu=8, ram_gb=32.0, vram_gb=8.0, gpus=1)
    t_gpu_b = PhaseTask("gb", "gb", "compute_gpu", cpu=8, ram_gb=32.0, vram_gb=8.0, gpus=1)
    res_a = shared.reserve(t_gpu_a, now=0.0, driver_id="driver-a")
    fits_b, reason_b, _, _ = shared.check_fit(t_gpu_b, now=1.0)
    assert not fits_b and reason_b == "waiting_device_lease"
    with pytest.raises(PermissionError):
        shared.release(res_a.reservation_id, now=2.0, driver_id="driver-b")
    shared.release(res_a.reservation_id, now=3.0, driver_id="driver-a")
    fits_b_after, _, devs_b, _ = shared.check_fit(t_gpu_b, now=3.0)
    assert fits_b_after and devs_b == (0,)


def test_live_schedule_phases_executes_dag_and_releases_leases_on_failure():
    gpu_released = Event()
    log = StringIO()
    ledger = WorkerCapacityLedger(
        "live-worker", host_cpu=8, host_ram_gb=32.0, scratch_gb=100.0, transfer_slots=2,
        devices={0: 16.0}, ram_headroom_gb=4.0, vram_headroom_gb=2.0,
    )
    pool = ClusterCapacityPool()
    pool.register_worker(ledger)

    def stage_fn(res):
        assert res.device_indices == ()
        return "staged"

    def gpu_fn(res):
        assert res.device_indices == (0,)
        assert len(res.lease_ids) == 1
        return "called"

    def verify_fn(res):
        assert res.device_indices == ()
        gpu_released.set()
        return "verified"

    def backfill_fn(res):
        assert res.device_indices == ()
        return "qc-ok"

    tasks = [
        PhaseTask("s:stage", "s", "stage_cpu", cpu=2, ram_gb=4.0, run=stage_fn),
        PhaseTask("s:gpu", "s", "compute_gpu", cpu=4, ram_gb=8.0, vram_gb=6.0, gpus=1, depends_on=("s:stage",), run=gpu_fn),
        PhaseTask("s:verify", "s", "verify_publish", cpu=2, ram_gb=4.0, depends_on=("s:gpu",), run=verify_fn),
        PhaseTask("qc", "qc", "stage_cpu", cpu=2, ram_gb=4.0, run=backfill_fn),
    ]
    results, decisions = schedule_phases(
        tasks,
        pool=pool,
        sample_telemetry=lambda w: WorkerTelemetry(w.worker_id, observed_at=0.0, ram_used_gb=4.0),
        log=log,
        policy=AdmissionPolicy(allow_backfill_on_stale_telemetry=True),
        poll_interval_s=0.01,
    )
    assert results == {"s:stage": "staged", "s:gpu": "called", "s:verify": "verified", "qc": "qc-ok"}
    assert gpu_released.is_set()
    assert pool.total_active_reservations() == 0
    assert pool.total_active_device_leases() == 0
    logged = [json.loads(line) for line in log.getvalue().splitlines()]
    assert len(logged) == len(decisions)

    # Failure propagation in live schedule_phases releases all GPU leases cleanly.
    pool2 = ClusterCapacityPool()
    pool2.register_worker(
        WorkerCapacityLedger("live-fail", host_cpu=8, host_ram_gb=32.0, scratch_gb=100.0, transfer_slots=2, devices={0: 16.0})
    )
    downstream_ran = Event()

    def boom(_res):
        raise RuntimeError("gpu failure")

    fail_tasks = [
        PhaseTask("bad_gpu", "bad", "compute_gpu", cpu=4, ram_gb=8.0, vram_gb=4.0, gpus=1, run=boom),
        PhaseTask("never_runs", "child", "verify_publish", cpu=2, ram_gb=4.0, depends_on=("bad_gpu",), run=lambda _: downstream_ran.set()),
    ]
    with pytest.raises(RuntimeError, match="gpu failure"):
        schedule_phases(fail_tasks, pool=pool2, poll_interval_s=0.01)
    assert not downstream_ran.is_set()
    assert pool2.total_active_reservations() == 0
    assert pool2.total_active_device_leases() == 0


@pytest.mark.parametrize("topology", ["multi_host", "same_host"])
def test_colo829_offline_timeline_replay_before_after_comparison(topology):
    baseline_scenario = colo829_reference_scenario(topology=topology, mode="baseline")
    dynamic_scenario = colo829_reference_scenario(topology=topology, mode="dynamic")

    baseline = TimelineReplaySimulator(baseline_scenario).run()
    dynamic = TimelineReplaySimulator(dynamic_scenario).run()
    comparison = compare_replays(baseline, dynamic)

    assert baseline.status == "completed"
    assert dynamic.status == "completed"
    assert comparison.both_invariants_ok, (
        f"Baseline violations: {baseline.invariant_report.violations}; "
        f"Dynamic violations: {dynamic.invariant_report.violations}"
    )
    assert comparison.outputs_match
    assert baseline.remaining_reservations == 0 and dynamic.remaining_reservations == 0
    assert baseline.remaining_device_leases == 0 and dynamic.remaining_device_leases == 0
    assert baseline.remaining_quota_claims == 0 and dynamic.remaining_quota_claims == 0

    # Dynamic phase-split + critical-path priority + backfill strictly improves all key metrics.
    assert comparison.elapsed_after_s < comparison.elapsed_before_s
    assert comparison.billed_gpu_idle_after_s < comparison.billed_gpu_idle_before_s
    assert comparison.gpu_occupancy_after > comparison.gpu_occupancy_before
    assert comparison.total_cost_after_usd < comparison.total_cost_before_usd

    if topology == "multi_host":
        # Grounded in the December 19 COLO829 4 h 37 min 58 s (16,678 s) baseline.
        assert baseline.elapsed_s == pytest.approx(16678.0, abs=1.0)
        assert baseline.peak_ram_gb >= 318.9
        assert comparison.billed_gpu_idle_saved_s > 10_000.0
    else:
        assert comparison.cpu_occupancy_after > comparison.cpu_occupancy_before
        assert comparison.elapsed_saved_s > 2_000.0

    summary = comparison.render_summary()
    assert "Elapsed time:" in summary
    assert "Billed GPU idle:" in summary
    assert "Outputs identical:  True | All invariants OK: True" in summary


def test_wait_time_aging_drains_backfill_and_worker_scope_and_shared_vram():
    # 1. Wait-time aging (`max_wait_before_drain_s`) stops backfill even before bypass cap.
    worker = WorkerSpec(
        "age-host", host_cpu=16, host_ram_gb=64.0, scratch_gb=200.0, transfer_slots=4, ram_headroom_gb=8.0,
    )
    aging_scenario = ReplayScenario(
        name="wait-time-aging",
        topology="same_host",
        workers=(worker,),
        allow_backfill=True,
        max_backfill_bypasses=10,
        max_wait_before_drain_s=15.0,
        tasks=(
            TaskProfile(PhaseTask("blocker", "b", "stage_cpu", cpu=8, ram_gb=24.0, estimated_duration_s=100.0), duration_s=100.0),
            TaskProfile(PhaseTask("trigger", "tr", "stage_cpu", cpu=1, ram_gb=2.0, estimated_duration_s=10.0), duration_s=10.0),
            # At t=10 big_waiter becomes ready while blocker is running; wait=0 < 15 -> short_1 backfills [10, 30]!
            TaskProfile(PhaseTask("big_waiter", "bw", "stage_cpu", cpu=16, ram_gb=48.0, depends_on=("trigger",), priority=5, estimated_duration_s=50.0), duration_s=50.0),
            TaskProfile(PhaseTask("short_1", "s1", "stage_cpu", cpu=4, ram_gb=12.0, depends_on=("trigger",), estimated_duration_s=20.0), duration_s=20.0),
            # At t=30 short_1 ends -> short_2 becomes ready when big_waiter wait=20 >= 15 -> drained!
            TaskProfile(PhaseTask("short_2", "s2", "stage_cpu", cpu=4, ram_gb=12.0, depends_on=("short_1",), estimated_duration_s=20.0), duration_s=20.0),
        ),
    )
    age_res = TimelineReplaySimulator(aging_scenario).run()
    assert age_res.status == "completed"
    assert age_res.invariant_report.ok
    assert age_res.task_records["short_1"].admitted_via_backfill
    assert age_res.task_records["short_1"].started_at == 10.0
    assert age_res.task_records["big_waiter"].started_at == 100.0
    assert age_res.task_records["short_2"].started_at == 150.0
    assert any(d.task_id == "short_2" and d.reason == "waiting_anti_starvation" for d in age_res.decisions)

    # 2. Explicit `waiting_worker_scope` when only remote workers exist for a local-only task.
    remote_only = ReplayScenario(
        name="worker-scope-wait",
        topology="multi_host",
        workers=(WorkerSpec("rem-1", host_cpu=64, host_ram_gb=256.0, scratch_gb=500.0, transfer_slots=4, locality="remote"),),
        tasks=(
            TaskProfile(
                PhaseTask("local_only_task", "loc", "stage_cpu", cpu=2, ram_gb=4.0, required_locality="local", estimated_duration_s=10.0),
                duration_s=10.0,
            ),
        ),
    )
    scope_res = TimelineReplaySimulator(remote_only).run()
    assert scope_res.status == "stalled"
    assert scope_res.invariant_report.ok
    assert any(d.task_id == "local_only_task" and d.reason == "waiting_worker_scope" for d in scope_res.decisions)

    # 3. Shared GPU tracks per-device VRAM headroom and measured peak VRAM spike independently from RAM.
    vram_worker = WorkerSpec(
        "shared-gpu", host_cpu=16, host_ram_gb=128.0, scratch_gb=200.0, transfer_slots=4,
        devices={0: 24.0}, ram_headroom_gb=16.0, vram_headroom_gb=4.0,  # Usable VRAM = 20 GiB
    )
    vram_scenario = ReplayScenario(
        name="shared-gpu-vram-spike",
        topology="same_host",
        workers=(vram_worker,),
        tasks=(
            TaskProfile(
                PhaseTask("gpu_s1", "s1", "compute_gpu", cpu=4, ram_gb=16.0, vram_gb=8.0, gpus=1, shared_gpu=True, estimated_duration_s=80.0),
                duration_s=80.0,
                spikes=(MemorySpikeEvent(at_offset_s=10.0, ram_used_gb=16.0, vram_used_gb=16.0),),
            ),
            TaskProfile(PhaseTask("trig", "tr", "stage_cpu", cpu=1, ram_gb=2.0, estimated_duration_s=20.0), duration_s=20.0),
            # At t=20 gpu_s1 spiked VRAM to 16 GiB (only 4 GiB usable left under 4 GiB headroom),
            # so gpu_s2 (8 GiB VRAM) MUST wait until t=80!
            TaskProfile(
                PhaseTask("gpu_s2", "s2", "compute_gpu", cpu=4, ram_gb=16.0, vram_gb=8.0, gpus=1, shared_gpu=True, depends_on=("trig",), estimated_duration_s=30.0),
                duration_s=30.0,
            ),
        ),
    )
    vram_res = TimelineReplaySimulator(vram_scenario).run()
    assert vram_res.status == "completed"
    assert vram_res.invariant_report.ok
    assert vram_res.peak_vram_by_worker_device_gb["shared-gpu"][0] >= 16.0
    assert vram_res.task_records["gpu_s2"].started_at == 80.0
    assert any(d.task_id == "gpu_s2" and d.reason == "waiting_vram" for d in vram_res.decisions)


def test_colo829_multihost_under_quota_exhaustion_and_producer_failure():
    # 1. COLO829 dynamic multi-host under tight T4 quota (only 4 T4s total across the project):
    #    DeepVariant (4 T4) and DeepSomatic (4 T4) must serialize cleanly via quota reservation
    #    without oversubscription or leaked claims.
    base_dynamic = colo829_reference_scenario(topology="multi_host", mode="dynamic")
    tight_quota = ReplayScenario(
        name="colo829-multihost-tight-quota",
        topology=base_dynamic.topology,
        workers=base_dynamic.workers,
        tasks=base_dynamic.tasks,
        quotas={"T4": 4},
        allow_backfill=True,
        use_critical_path_priority=True,
    )
    q_res = TimelineReplaySimulator(tight_quota).run()
    assert q_res.status == "completed"
    assert q_res.invariant_report.ok
    assert q_res.remaining_quota_claims == 0
    assert any(d.reason == "waiting_quota" for d in q_res.decisions)

    # 2. COLO829 dynamic multi-host where `deepsomatic:compute_gpu` fails mid-run:
    #    `deepsomatic:verify_publish` and all `ranking_audit:*` tasks become `failed_upstream`,
    #    zero GPU leases or T4 quota claims leak!
    failing_tasks = tuple(
        TaskProfile(
            task=p.task,
            duration_s=p.duration_s,
            cpu_active_ratio=p.cpu_active_ratio,
            gpu_active_ratio=p.gpu_active_ratio,
            gpu_prep_idle_s=p.gpu_prep_idle_s,
            spikes=p.spikes,
            fail_at_s=1200.0 if p.task.task_id == "deepsomatic:compute_gpu" else None,
            fail_reason="parabricks_exit_137",
            outputs=p.outputs,
            intermediate_outputs=p.intermediate_outputs,
            consumes=p.consumes,
        )
        for p in base_dynamic.tasks
    )
    fail_scenario = ReplayScenario(
        name="colo829-multihost-deepsomatic-failure",
        topology=base_dynamic.topology,
        workers=base_dynamic.workers,
        tasks=failing_tasks,
        quotas=base_dynamic.quotas,
    )
    f_res = TimelineReplaySimulator(fail_scenario).run()
    assert f_res.status == "failed"
    assert f_res.invariant_report.ok
    assert f_res.remaining_reservations == 0
    assert f_res.remaining_device_leases == 0
    assert f_res.remaining_quota_claims == 0
    assert f_res.task_records["deepsomatic:compute_gpu"].status == "failed"
    assert f_res.task_records["deepsomatic:verify_publish"].status == "failed_upstream"
    assert f_res.task_records["ranking_audit:stage_cpu"].status == "failed_upstream"
    assert f_res.task_records["ranking_audit:compute_gpu"].status == "failed_upstream"
    assert f_res.task_records["ranking_audit:verify_publish"].status == "failed_upstream"


def test_invariant_verifier_catches_injected_violations():
    from dataclasses import replace

    from magnetar import verify_replay_invariants

    worker = WorkerSpec("w1", host_cpu=8, host_ram_gb=32.0, scratch_gb=100.0, transfer_slots=2, devices={0: 16.0})
    scenario = ReplayScenario(
        name="verifier-teeth",
        topology="same_host",
        workers=(worker,),
        tasks=(
            TaskProfile(PhaseTask("p1", "p1", "compute_gpu", cpu=4, ram_gb=16.0, vram_gb=8.0, gpus=1), duration_s=50.0, outputs=("out.vcf",)),
            TaskProfile(PhaseTask("p2", "p2", "compute_gpu", cpu=4, ram_gb=16.0, vram_gb=8.0, gpus=1, depends_on=("p1",)), duration_s=50.0, consumes=("out.vcf",)),
        ),
    )
    clean = TimelineReplaySimulator(scenario).run()
    assert clean.invariant_report.ok

    # Inject a leaked lease, premature consumer start, exclusive GPU overlap, and CPU oversubscription.
    bad_records = dict(clean.task_records)
    bad_records["p2"] = replace(bad_records["p2"], started_at=10.0, ended_at=60.0)
    bad_timeline = (replace(clean.timeline[0], cpu_reserved=16), *clean.timeline[1:])
    corrupted = replace(
        clean,
        task_records=bad_records,
        timeline=bad_timeline,
        remaining_device_leases=1,
    )
    report = verify_replay_invariants(corrupted, scenario)
    assert not report.ok
    assert not report.no_oversubscription
    assert not report.no_gpu_lease_theft
    assert not report.no_premature_consumption
    assert not report.no_leaked_reservations
    assert len(report.violations) >= 4
