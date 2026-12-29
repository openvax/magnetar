"""Tests for quota-aware per-family GPU reservations, spillover/backpressure, PrewarmController, calibrated ETA, and I/O attribution."""

from __future__ import annotations

import json
import threading
import time
from concurrent.futures import Future
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import pytest
from runplz import quota

from magnetar.cloud import DEFAULT_FLEX_START_WAIT_SECONDS
from magnetar.cloud_pipeline import runner as benchmark
from magnetar.dispatch import dispatch_ready, observe_run
from magnetar.operations import estimate_dag_eta_with_source, resolve_stage_estimated_duration, submission_status
from magnetar.placement import (
    PlacementPool,
    PrewarmController,
    QuotaBackpressureError,
    build_prewarm_triggers,
)
from magnetar.report import (
    build_run_report,
    render_run_report_markdown,
    summarize_bandwidth_and_stalls,
    summarize_quota_events,
)
from magnetar.workflow import (
    BackendRuntimeConfig,
    ResourceProfile,
    StageSpec,
    WorkflowSpec,
    save_workflow_spec,
)


def _plan(
    *,
    machine: str,
    gpu: str | None,
    gpu_count: int,
    vcpus: int = 96,
    memory_gb: int = 360,
    region: str = "us-east1",
    provisioning: str = "on_demand",
    boot_type: str = "pd-ssd",
) -> dict:
    return {
        "ok": True,
        "worker": {
            "detached": False,
            "on_finish": "delete",
            "reuse": False,
            "lifetime": {
                "termination_action": "DELETE",
                "worker_lifetime_seconds": 2700,
                "survives_launcher_loss": True,
            },
        },
        "candidates": [
            {
                "provider": "gcp",
                "project": "demo-proj",
                "region": region,
                "zone": f"{region}-b",
                "machine": machine,
                "gpu": gpu,
                "gpu_count": gpu_count,
                "gpu_bundled": True,
                "vcpus": vcpus,
                "memory_gb": memory_gb,
                "boot_type": boot_type,
                "boot_gb": 1000,
                "local_ssd_gb": 0,
                "provisioning": provisioning,
                "worker_lifetime_seconds": 2700,
            }
        ],
    }


def _make_pool_pair(
    tmp_path: Path,
    name: str,
    plans: list[dict],
    futures: dict[str, Future],
    *,
    reservations=None,
) -> PlacementPool:
    choices = []
    for idx, pl in enumerate(plans):
        label = f"{name}:{idx}:{pl['candidates'][0]['machine']}"

        def _spawn(*args, _label=label, retries=0):
            return futures[_label]

        choices.append((SimpleNamespace(spawn=_spawn, label=label), pl))
    return PlacementPool(choices, tmp_path / f"{name}.placements.jsonl", reservations=reservations)


def test_actual_selected_gpu_accounting_allows_concurrent_2gpu_shards_with_8gpu_fallback(tmp_path: Path, monkeypatch):
    """6 x 2-GPU G4 shards must admit concurrently under max_gpus=16 even when 8-GPU L4 is a fallback."""
    plan_g4 = _plan(machine="g4-standard-96", gpu="G4", gpu_count=2, vcpus=96, memory_gb=360, provisioning="flex_start", boot_type="hyperdisk-balanced")
    plan_l4 = _plan(machine="g2-standard-96", gpu="L4", gpu_count=8, vcpus=96, memory_gb=384, provisioning="on_demand")

    monkeypatch.setattr(quota, "snapshot", lambda cand, **kw: {"regional_quotas": {"CPUS": {"limit": 5000, "usage": 0}}})
    monkeypatch.setattr(quota, "assess", lambda cand, snap, **kw: {"status": "fits", "checks": []})

    reservations = quota.Reservations()
    # Even if static stage dict holds worst-case 8 GPUs, PlacementPool.planned_resources()/selected_resources()
    # report the actual 2-GPU primary/selected candidate so all 6 shards admit concurrently (12 <= 16).
    stages = {}
    functions = {}
    futures: dict[str, Future] = {}
    concurrent_peak = 0
    active_now = 0
    lock = threading.Lock()
    gate = threading.Event()

    for i in range(6):
        sid = f"shard_{i:02d}"
        stages[sid] = {"stage_id": sid, "depends_on": (), "resources": {"min_cpu": 96, "min_memory_gb": 384, "gpu": "L4", "min_gpus": 8}}
        f: Future = Future()
        label = f"{sid}:0:g4-standard-96"
        futures[label] = f

        def _spawn_with_gate(*args, _f=f, retries=0):
            nonlocal active_now, concurrent_peak
            with lock:
                active_now += 1
                concurrent_peak = max(concurrent_peak, active_now)
                if concurrent_peak == 6:
                    gate.set()
            return _f

        pool = PlacementPool(
            [(SimpleNamespace(spawn=_spawn_with_gate), plan_g4), (SimpleNamespace(spawn=lambda *a, **kw: Future()), plan_l4)],
            tmp_path / f"{sid}.jsonl",
            reservations=reservations,
        )
        assert pool.planned_resources() == (96, 2, 360)
        functions[sid] = pool

    def _release_all():
        gate.wait(timeout=3.0)
        for f in futures.values():
            f.set_result({"ok": True})

    t = threading.Thread(target=_release_all, daemon=True)
    t.start()
    dispatch_ready(stages, functions, None, max_workers=6, limits=(None, 16, None))
    t.join(timeout=3.0)
    assert concurrent_peak == 6
    assert reservations.pending() == {}


def test_quota_backpressure_waits_for_sibling_release_and_logs_spillover(tmp_path: Path, monkeypatch):
    """When family A fills, shard 2 spills to family B; when both fill, shard 3 pauses in quota_wait until release."""
    plan_a100 = _plan(machine="a2-highgpu-4g", gpu="A100", gpu_count=4, vcpus=48, memory_gb=340)
    plan_l4 = _plan(machine="g2-standard-96", gpu="L4", gpu_count=8, vcpus=96, memory_gb=384)
    reservations = quota.Reservations()

    # Project quota: 4 A100s + 8 L4s (fits exactly 2 concurrent shards across both families).
    def _fake_assess(cand, data, *, pending=(), max_age=300):
        used_a100 = sum(c["gpu_count"] for c in pending if c.get("gpu") == "A100")
        used_l4 = sum(c["gpu_count"] for c in pending if c.get("gpu") == "L4")
        if cand["gpu"] == "A100":
            fits = used_a100 + cand["gpu_count"] <= 4
            return {"status": "fits" if fits else "exhausted", "checks": [{"metric": "NVIDIA_A100_GPUS", "headroom": 4 - used_a100, "requested": 4}]}
        fits = used_l4 + cand["gpu_count"] <= 8
        return {"status": "fits" if fits else "exhausted", "checks": [{"metric": "NVIDIA_L4_GPUS", "headroom": 8 - used_l4, "requested": 8}]}

    monkeypatch.setattr(quota, "snapshot", lambda cand, **kw: {"regional_quotas": {"CPUS": {"limit": 5000, "usage": 0}}})
    monkeypatch.setattr(quota, "assess", _fake_assess)

    f1: Future = Future()
    f2: Future = Future()
    f3: Future = Future()
    spawned: list[tuple[str, str]] = []

    def _make_pool(sid: str, fut: Future) -> PlacementPool:
        def _spawn_a(*a, retries=0):
            spawned.append((sid, "A100"))
            return fut

        def _spawn_l(*a, retries=0):
            spawned.append((sid, "L4"))
            return fut

        return PlacementPool(
            [(SimpleNamespace(spawn=_spawn_a), plan_a100), (SimpleNamespace(spawn=_spawn_l), plan_l4)],
            tmp_path / f"{sid}.jsonl",
            reservations=reservations,
        )

    stages = {
        f"s{i}": {"stage_id": f"s{i}", "depends_on": (), "resources": {"min_cpu": 48, "min_memory_gb": 340, "gpu": "A100", "min_gpus": 4}}
        for i in (1, 2, 3)
    }
    functions = {"s1": _make_pool("s1", f1), "s2": _make_pool("s2", f2), "s3": _make_pool("s3", f3)}

    def _complete_wave():
        deadline = time.monotonic() + 3.0
        while len(spawned) < 2 and time.monotonic() < deadline:
            time.sleep(0.02)
        time.sleep(0.1)  # let s3 hit QuotaBackpressureError and enter quota_wait
        f1.set_result({"elapsed_s": 5.0})
        deadline2 = time.monotonic() + 3.0
        while len(spawned) < 3 and time.monotonic() < deadline2:
            time.sleep(0.02)
        f2.set_result({"elapsed_s": 6.0})
        f3.set_result({"elapsed_s": 4.0})

    t = threading.Thread(target=_complete_wave, daemon=True)
    t.start()
    observe_run(dispatch_ready, stages, functions, None, 3, tmp_path, "quota-demo")
    t.join(timeout=3.0)

    assert spawned == [("s1", "A100"), ("s2", "L4"), ("s3", "A100")]
    assert reservations.pending() == {}

    events_text = (tmp_path / "events.jsonl").read_text(encoding="utf-8")
    assert '"state": "quota_wait"' in events_text

    decisions = [json.loads(line) for line in (tmp_path / "decisions.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    qe = summarize_quota_events(decisions)
    assert qe["reservations"] == 3
    assert qe["backpressure_waits"] >= 1
    assert len(qe["spillovers"]) == 1
    assert qe["spillovers"][0]["stage"] == "s2"
    assert qe["spillovers"][0]["from_gpu"] == "A100"
    assert qe["spillovers"][0]["to_gpu"] == "L4"


def test_placement_pool_raises_quota_backpressure_preserving_remaining(tmp_path: Path, monkeypatch):
    plan_a100 = _plan(machine="a2-highgpu-4g", gpu="A100", gpu_count=4, vcpus=48, memory_gb=340)
    reservations = quota.Reservations()

    def _fake_assess(cand, data, *, pending=(), max_age=300):
        used = sum(c["gpu_count"] for c in pending if c.get("gpu") == "A100")
        return {"status": "fits" if used + cand["gpu_count"] <= 4 else "exhausted", "checks": []}

    monkeypatch.setattr(quota, "snapshot", lambda cand, **kw: {"regional_quotas": {"CPUS": {"limit": 5000, "usage": 0}}})
    monkeypatch.setattr(quota, "assess", _fake_assess)

    p1 = PlacementPool([(SimpleNamespace(spawn=lambda *a, **kw: Future()), plan_a100)], tmp_path / "p1.jsonl", reservations=reservations)
    p2 = PlacementPool([(SimpleNamespace(spawn=lambda *a, **kw: Future()), plan_a100)], tmp_path / "p2.jsonl", reservations=reservations)
    p1.spawn()
    with pytest.raises(QuotaBackpressureError) as exc:
        p2.spawn()
    assert len(exc.value.blocked_candidates) == 1
    assert len(p2.remaining) == 1  # preserved for retry!
    p1.release_reservation()
    p2.spawn()
    assert p2.selected_resources() == (48, 4, 340)


def test_prewarm_controller_wired_end_to_end_via_observe_run(tmp_path: Path):
    warmed: list[str] = []

    class _FakePool:
        def warm(self, fn):
            warmed.append(fn.name)
            return f"warm:{fn.name}"

    wave1_fn = SimpleNamespace(name="align_fn")
    wave2_fn = SimpleNamespace(name="call_fn")

    class _ObservableFuture:
        def __init__(self, *, emit_pub: bool):
            self._emit_pub = emit_pub
            self._polls = 0
            self._done = False

        def done(self):
            return self._done

        def observations(self, cursor):
            self._polls += 1
            if self._emit_pub and cursor == 0:
                self._done = True
                return {
                    "status": "active",
                    "cursor": 1,
                    "events": [{
                        "kind": "publication",
                        "observed_at": time.time(),
                        "uploaded_bytes": 512 << 20,
                        "upload_seconds": 4.0,
                        "retries": 0,
                    }],
                }
            self._done = True
            return {"status": "finished", "cursor": cursor, "events": []}

        def result(self):
            return {"ok": True}

    stages = {
        "align": {"stage_id": "align", "depends_on": ()},
        "call": {"stage_id": "call", "depends_on": ("align",)},
    }
    functions = {
        "align": SimpleNamespace(name="align_fn", spawn=lambda *a: _ObservableFuture(emit_pub=True)),
        "call": SimpleNamespace(name="call_fn", spawn=lambda *a: _ObservableFuture(emit_pub=False)),
    }
    triggers = build_prewarm_triggers(stages, functions)
    assert "align" in triggers and triggers["align"][0][0] == "call"
    ctrl = PrewarmController(_FakePool(), triggers)
    observe_run(dispatch_ready, stages, functions, None, 2, tmp_path, "prewarm-run", on_publication=ctrl.on_publication)
    assert warmed == ["call_fn"]
    assert wave1_fn.name == "align_fn" and wave2_fn.name == "call_fn"


def test_calibrated_dag_eta_prefers_schedule_plan_over_timeout_ceiling(tmp_path: Path):
    spec = WorkflowSpec(
        name="colo829-ultra",
        patient_id="COLO829",
        runtime=BackendRuntimeConfig(backend="gcp", gcp_project="p", gcp_zone="us-east1-b"),
        stages=(
            StageSpec("normal", tool="minimap2", container_image="ubuntu:24.04", resources=ResourceProfile(min_cpu=176, min_memory_gb=704, timeout_seconds=5400)),
            StageSpec("call_shard_00", tool="call_phase_shard", container_image="ubuntu:24.04", depends_on=("normal",), resources=ResourceProfile(min_cpu=96, min_memory_gb=360, gpu="G4", min_gpus=2, timeout_seconds=5400)),
            StageSpec("rank_unified", tool="vaxrank", container_image="ubuntu:24.04", depends_on=("call_shard_00",), resources=ResourceProfile(min_cpu=24, min_memory_gb=96, gpu="L4", min_gpus=1, timeout_seconds=5400)),
        ),
        metadata={"run_id": "eta-run"},
    )
    save_workflow_spec(spec, tmp_path / "workflow_spec.json")
    now = datetime.now(UTC).isoformat()
    (tmp_path / "events.jsonl").write_text(
        json.dumps({"run_id": "eta-run", "stage": None, "state": "started", "at": now, "elapsed_s": 0.0}) + "\n"
        + json.dumps({"run_id": "eta-run", "stage": "normal", "state": "submitted", "at": now, "elapsed_s": 10.0}) + "\n",
        encoding="utf-8",
    )
    # Without schedule_plan.json, falls back to 3 x 5400s timeout ceiling.
    uncalibrated = submission_status(spec, tmp_path)
    assert uncalibrated["summary"]["eta_source"] == "timeout_ceiling"
    assert uncalibrated["summary"]["eta_s"] > 10000.0

    # With calibrated schedule_plan.json (12m + 18m + 6m = 36m = 2160s), ETA drops from ~4.5h to ~36m!
    (tmp_path / "schedule_plan.json").write_text(
        json.dumps({
            "stage_decisions": [
                {"stage_id": "normal", "estimated_duration_s": 720.0},
                {"stage_id": "call_shard_00", "estimated_duration_s": 1080.0},
                {"stage_id": "rank_unified", "estimated_duration_s": 360.0},
            ]
        }),
        encoding="utf-8",
    )
    calibrated = submission_status(spec, tmp_path)
    assert calibrated["summary"]["eta_source"] == "scheduled_estimate"
    assert 1800.0 <= calibrated["summary"]["eta_s"] <= 2200.0

    # Also verify direct API resolution priority.
    dur, src = resolve_stage_estimated_duration(
        spec.stages[0],
        scheduled_durations={"normal": 720.0},
        empirical_durations={"normal": 640.0},
    )
    assert dur == 640.0 and src == "empirical"
    eta_s, src2 = estimate_dag_eta_with_source(spec, calibrated, empirical_durations={"normal": 640.0, "call_shard_00": 900.0, "rank_unified": 300.0})
    assert src2 == "empirical" and eta_s is not None and eta_s <= 1850.0


def test_run_report_includes_quota_events_and_bandwidth_stall_attribution(tmp_path: Path):
    spec = WorkflowSpec(
        name="colo829-report",
        patient_id="COLO829",
        runtime=BackendRuntimeConfig(backend="gcp", gcp_project="p", gcp_zone="us-east1-b"),
        stages=(
            StageSpec("align", tool="minimap2", container_image="ubuntu:24.04", resources=ResourceProfile(min_cpu=176, min_memory_gb=704)),
            StageSpec("call", tool="deepsomatic", container_image="ubuntu:24.04", depends_on=("align",), resources=ResourceProfile(min_cpu=96, min_memory_gb=360, gpu="L4", min_gpus=8)),
        ),
        metadata={"run_id": "rep-1"},
    )
    save_workflow_spec(spec, tmp_path / "workflow_spec.json")
    now = datetime.now(UTC).isoformat()
    (tmp_path / "events.jsonl").write_text(
        "\n".join([
            json.dumps({"run_id": "rep-1", "stage": None, "state": "started", "at": now, "elapsed_s": 0.0}),
            json.dumps({"run_id": "rep-1", "stage": "align", "state": "submitted", "at": now, "elapsed_s": 0.0}),
            json.dumps({"run_id": "rep-1", "stage": "align", "state": "completed", "at": now, "elapsed_s": 100.0}),
            json.dumps({"run_id": "rep-1", "stage": "call", "state": "submitted", "at": now, "elapsed_s": 100.0}),
            json.dumps({"run_id": "rep-1", "stage": "call", "state": "completed", "at": now, "elapsed_s": 300.0}),
            json.dumps({"run_id": "rep-1", "stage": None, "state": "completed", "at": now, "elapsed_s": 300.0}),
        ]) + "\n",
        encoding="utf-8",
    )
    (tmp_path / "decisions.jsonl").write_text(
        "\n".join([
            json.dumps({"run_id": "rep-1", "decision": "start", "at": now}),
            json.dumps({"run_id": "rep-1", "stage": "align", "decision": "publication", "reason": "live upload progress", "at": now, "uploaded_bytes": 1024 << 20, "elapsed_s": 50.0}),
            json.dumps({"run_id": "rep-1", "stage": "call", "decision": "placement", "reason": "quota reserved", "at": now, "machine": "g2-standard-96", "gpu": "L4", "gpus": 8, "region": "us-east1"}),
            json.dumps({
                "run_id": "rep-1", "stage": "call", "decision": "placement", "reason": "quota spillover", "at": now,
                "from_machine": "a2-highgpu-4g", "from_gpu": "A100", "from_region": "us-east1",
                "to_machine": "g2-standard-96", "to_gpu": "L4", "to_region": "us-east1", "gpus": 8,
            }),
            json.dumps({"run_id": "rep-1", "stage": "call", "decision": "verified", "reason": "worker inputs verified", "at": now, "verified_bytes": 2048 << 20, "elapsed_s": 10.0}),
            json.dumps({"run_id": "rep-1", "stage": "call", "decision": "telemetry", "reason": "deepsomatic", "at": now, "cpu_percent": 96.0, "gpu_percent": 20.0}),
        ]) + "\n",
        encoding="utf-8",
    )
    rep = build_run_report(tmp_path)
    assert rep["summary"]["quota_spillovers"] == 1
    assert rep["quota_events"]["reservations"] == 1
    io_by_stage = {r["stage_id"]: r for r in rep["io_attribution"]["stages"]}
    assert io_by_stage["align"]["dominant_tier"] == "gcs_network"
    assert io_by_stage["align"]["gcs_write_mib_s"] == pytest.approx(20.5, abs=0.2)
    assert io_by_stage["call"]["dominant_tier"] == "cpu_feeding_gpu"
    assert io_by_stage["call"]["gcs_read_mib_s"] == pytest.approx(204.8, abs=0.2)

    md = render_run_report_markdown(rep)
    assert "## Quota Admissions & GPU-Family Spillovers" in md
    assert "## Bandwidth & Bottleneck Tier Attribution" in md
    assert "A100" in md and "L4" in md
    assert summarize_bandwidth_and_stalls(rep["stages"], [])["aggregate_gcs_read_mib_s"] is None


def test_default_flex_start_wait_is_180_seconds_and_prewarm_helper_validates_pool():
    assert DEFAULT_FLEX_START_WAIT_SECONDS == 180
    assert benchmark.build_cloud_prewarm_controller(None, {}, {}) is None


def test_spillover_stockout_preserves_quota_blocked_candidates_and_waits_for_sibling_release(tmp_path: Path, monkeypatch):
    """Regression for COLO829 r12 shard_00/05 failure: spillover stockout must never drop sibling-blocked shapes."""
    from runplz import CapacityExhausted

    plan_a100 = _plan(machine="a2-highgpu-4g", gpu="A100", gpu_count=4, vcpus=48, memory_gb=340)
    plan_g4 = _plan(
        machine="g4-standard-96", gpu="G4", gpu_count=2, vcpus=96, memory_gb=360,
        provisioning="flex_start", boot_type="hyperdisk-balanced",
    )
    reservations = quota.Reservations()

    def _fake_assess(cand, data, *, pending=(), max_age=300):
        if cand["gpu"] == "G4":
            return {"status": "unknown", "checks": [{"metric": "PREEMPTIBLE_NVIDIA_RTX_PRO_6000_GPUS", "headroom": None, "requested": 2}]}
        used_a100 = sum(c["gpu_count"] for c in pending if c.get("gpu") == "A100")
        fits = used_a100 + cand["gpu_count"] <= 4
        return {"status": "fits" if fits else "exhausted", "checks": [{"metric": "NVIDIA_A100_GPUS", "headroom": 4 - used_a100, "requested": 4}]}

    monkeypatch.setattr(quota, "snapshot", lambda cand, **kw: {"regional_quotas": {"CPUS": {"limit": 5000, "usage": 0}}})
    monkeypatch.setattr(quota, "assess", _fake_assess)

    f1: Future = Future()
    f2_a100: Future = Future()
    launched: list[tuple[str, str]] = []

    def _spawn_s1_a100(*a, retries=0):
        launched.append(("s1", "A100"))
        return f1

    def _spawn_s2_g4_stockout(*a, retries=0):
        launched.append(("s2", "G4"))
        bad: Future = Future()
        bad.set_exception(CapacityExhausted("G4 Flex-Start stocked out", attempts=1, waited_seconds=87))
        return bad

    def _spawn_s2_a100(*a, retries=0):
        launched.append(("s2", "A100"))
        return f2_a100

    p1 = PlacementPool([(SimpleNamespace(spawn=_spawn_s1_a100), plan_a100)], tmp_path / "s1.jsonl", reservations=reservations)
    p2 = PlacementPool(
        [(SimpleNamespace(spawn=_spawn_s2_a100), plan_a100), (SimpleNamespace(spawn=_spawn_s2_g4_stockout), plan_g4)],
        tmp_path / "s2.jsonl",
        reservations=reservations,
    )
    stages = {
        "s1": {"stage_id": "s1", "depends_on": (), "resources": {"min_cpu": 48, "min_memory_gb": 340, "gpu": "A100", "min_gpus": 4}},
        "s2": {"stage_id": "s2", "depends_on": (), "resources": {"min_cpu": 48, "min_memory_gb": 340, "gpu": "A100", "min_gpus": 4}},
    }

    def _finish():
        deadline = time.monotonic() + 3.0
        while ("s2", "G4") not in launched and time.monotonic() < deadline:
            time.sleep(0.02)
        time.sleep(0.15)  # allow s2 to requeue after G4 stockout and hit QuotaBackpressureError on A100
        f1.set_result({"ok": True})
        deadline2 = time.monotonic() + 3.0
        while ("s2", "A100") not in launched and time.monotonic() < deadline2:
            time.sleep(0.02)
        f2_a100.set_result({"ok": True})

    t = threading.Thread(target=_finish, daemon=True)
    t.start()
    observe_run(dispatch_ready, stages, {"s1": p1, "s2": p2}, None, 2, tmp_path, "r12-repro")
    t.join(timeout=3.0)

    assert launched == [("s1", "A100"), ("s2", "G4"), ("s2", "A100")]
    assert reservations.pending() == {}
    events_txt = (tmp_path / "events.jsonl").read_text(encoding="utf-8")
    assert '"state": "quota_wait"' in events_txt
    assert '"state": "failed"' not in events_txt


def test_arrange_trims_catalog_unlisted_zones_preventing_validation_error(tmp_path: Path, monkeypatch):
    """Regression for COLO829 r12 g2-standard-96 us-central1-f validation error: prune unlisted zones."""
    from dataclasses import dataclass

    from magnetar import providers

    @dataclass(frozen=True)
    class _FakeGcpCfg:
        zone: str
        fallback_zones: tuple[str, ...]

    zones = ("us-central1-a", "us-central1-b", "us-central1-f")
    cands = [
        {
            "provider": "gcp", "project": "demo-proj", "region": "us-central1", "zone": z,
            "machine": "g2-standard-96", "gpu": "L4", "gpu_count": 8, "vcpus": 96, "memory_gb": 384,
            "boot_type": "pd-ssd", "boot_gb": 1000, "provisioning": "on_demand", "worker_lifetime_seconds": 3600,
        }
        for z in zones
    ]
    plan = {
        "ok": True,
        "worker": {
            "detached": False, "on_finish": "delete", "reuse": False,
            "lifetime": {"termination_action": "DELETE", "worker_lifetime_seconds": 3600, "survives_launcher_loss": True},
        },
        "candidates": cands,
    }
    app = SimpleNamespace(gcp_config=_FakeGcpCfg(zone="us-central1-a", fallback_zones=("us-central1-b", "us-central1-f")))

    def _plan_fn(backend, worker_lifetime_seconds=None):
        active_zones = (app.gcp_config.zone, *app.gcp_config.fallback_zones)
        return {**plan, "candidates": [c for c in cands if c["zone"] in active_zones]}

    fn = SimpleNamespace(app=app, plan=_plan_fn, spawn=lambda *a, **kw: Future())
    pool = PlacementPool([(fn, plan)], tmp_path / "unlisted.jsonl", discover=True)

    def _fake_order_zones(scope, group, *, locality=None, flows=(), record=None):
        for c in group:
            cov = "unlisted" if c["zone"] == "us-central1-f" else "listed"
            if record:
                record(f"catalog {cov}, no forecast", zone=c["zone"], provisioning=c["provisioning"])
        return list(group)

    monkeypatch.setattr(providers, "order_zones", _fake_order_zones)
    arranged = pool.arrange(fn, plan, ())
    assert [c["zone"] for c in arranged["candidates"]] == ["us-central1-a", "us-central1-b"]
    assert app.gcp_config.fallback_zones == ("us-central1-b",)
    log_txt = (tmp_path / "unlisted.jsonl").read_text(encoding="utf-8")
    assert "trimmed unlisted zone" in log_txt

