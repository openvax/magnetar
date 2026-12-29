"""Regression tests for non-blocking prewarm dispatch and warm-worker stockout precedence (r19)."""

from __future__ import annotations

import threading
import time
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace

import pytest

from magnetar import PlacementPool, PrewarmController, StockoutLedger, WarmInFlightError
from magnetar.dispatch import dispatch_ready


def _make_plan(
    machine: str,
    region: str,
    zone: str,
    *,
    gpu: str = "H100",
    gpu_count: int = 2,
    provisioning: str = "flex_start",
) -> dict:
    return {
        "ok": True,
        "candidates": [
            {
                "provider": "gcp",
                "project": "test-proj",
                "region": region,
                "zone": zone,
                "machine": machine,
                "gpu": gpu,
                "gpu_count": gpu_count,
                "vcpus": 52,
                "memory_gb": 468,
                "boot_type": "pd-ssd",
                "boot_gb": 200,
                "provisioning": provisioning,
            }
        ],
        "worker": {
            "detached": False,
            "reuse": False,
            "on_finish": "delete",
            "lifetime": {"survives_launcher_loss": True, "termination_action": "DELETE"},
        },
    }


class _MockHandle:
    def __init__(self, value: str):
        self._value = value

    def done(self) -> bool:
        return True

    def result(self) -> str:
        return self._value


class _MockFn:
    def __init__(self, label: str, workers: list[object], log: list[str]):
        self.label = label
        self.app = SimpleNamespace(worker_pool=SimpleNamespace(_workers=workers))
        self._log = log

    def spawn(self, *args, **kwargs):
        self._log.append(self.label)
        return _MockHandle(f"ok-{self.label}")


def test_in_flight_prewarm_does_not_block_sibling_shards_in_dispatch_ready(tmp_path: Path):
    """An in-flight warm future on shard_01 must yield immediately so shard_02 runs in parallel."""
    spawned: list[str] = []
    shard01_workers: list[object] = []
    shard02_workers: list[object] = [object()]
    fn1 = _MockFn("shard01-h100", shard01_workers, spawned)
    fn2 = _MockFn("shard02-g4", shard02_workers, spawned)

    pool1 = PlacementPool(
        [(fn1, _make_plan("a3-highgpu-2g", "us-central1", "us-central1-a"))],
        tmp_path / "p1.jsonl",
        allow_flex_start=True,
    )
    pool2 = PlacementPool(
        [(fn2, _make_plan("g4-standard-48", "us-central1", "us-central1-b", gpu="G4", gpu_count=1))],
        tmp_path / "p2.jsonl",
        allow_flex_start=True,
    )

    fut1: Future = Future()
    fut2: Future = Future()
    fut2.set_result("worker-2")
    pool1.register_warm_future(fn1, fut1)
    pool2.register_warm_future(fn2, fut2)

    events: list[tuple[str, str]] = []
    shard2_done = threading.Event()

    def _emit(key, shard, state, receipt):
        events.append((key, state))
        if key == "shard_02" and state == "completed":
            shard2_done.set()

    def _finish_shard1_warm():
        assert shard2_done.wait(timeout=2.0), "shard_02 must complete while shard_01 prewarm is still in flight"
        shard01_workers.append(object())
        fut1.set_result("worker-1")

    stages = {
        "shard_01": {"depends_on": []},
        "shard_02": {"depends_on": []},
    }
    t = threading.Thread(target=_finish_shard1_warm, daemon=True)
    t.start()
    dispatch_ready(
        stages,
        {"shard_01": pool1, "shard_02": pool2},
        cleanup=lambda _k: None,
        max_workers=4,
        emit=_emit,
    )
    t.join(timeout=2.0)

    assert spawned == ["shard02-g4", "shard01-h100"]
    assert ("shard_02", "completed") in events
    assert ("shard_01", "completed") in events
    assert events.index(("shard_02", "completed")) < events.index(("shard_01", "submitted"))


def test_failed_in_flight_warm_advances_to_fallback_without_retrying_failed_shape(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """When a real Future fails with CapacityExhausted, spawn skips the failed shape cleanly."""
    from runplz import quota

    monkeypatch.setattr(quota, "snapshot", lambda cand, **kw: {"regional_quotas": {"NVIDIA_A100_GPUS": 16}})
    monkeypatch.setattr(quota, "assess", lambda cand, snap, **kw: {"status": "fits", "checks": []})

    spawned: list[str] = []
    ledger = StockoutLedger()
    fn_primary = _MockFn("primary-h100", [], spawned)
    fn_fallback = _MockFn("fallback-a100", [], spawned)
    p_primary = _make_plan("a3-highgpu-2g", "us-central1", "us-central1-a", gpu="H100", gpu_count=2)
    p_fallback = _make_plan(
        "a2-highgpu-4g",
        "us-central1",
        "us-central1-b",
        gpu="A100",
        gpu_count=4,
        provisioning="on_demand",
    )

    pool = PlacementPool(
        [(fn_primary, p_primary), (fn_fallback, p_fallback)],
        tmp_path / "failover.jsonl",
        allow_flex_start=True,
        stockout_ledger=ledger,
    )
    fut: Future = Future()
    pool.register_warm_future(fn_primary, fut)

    # While in flight, spawn yields immediately without blocking.
    with pytest.raises(WarmInFlightError) as exc_info:
        pool.spawn()
    assert exc_info.value.future is fut
    assert spawned == []

    # Simulate real Future failing with stockout.
    fut.set_exception(RuntimeError("ZONE_RESOURCE_POOL_EXHAUSTED: no H100 capacity"))

    handle = pool.spawn()
    assert handle.result() == "ok-fallback-a100"
    assert spawned == ["fallback-a100"]
    assert ledger.is_stocked_out(p_primary["candidates"][0]) is True


def test_active_warm_worker_not_deferred_by_sibling_stockout_ledger(tmp_path: Path):
    """A stage's own already-warmed worker must be reused even if a sibling marked that family stocked out."""
    spawned: list[str] = []
    ledger = StockoutLedger()
    p_warm = _make_plan("g2-standard-96", "us-central1", "us-central1-b", gpu="L4", gpu_count=8, provisioning="on_demand")
    p_other = _make_plan("a2-highgpu-4g", "us-central1", "us-central1-a", gpu="A100", gpu_count=4, provisioning="on_demand")

    # Sibling marks g2-standard-96 stocked out after shard_03 already prewarmed it.
    ledger.mark_stockout(p_warm["candidates"][0])
    assert ledger.is_stocked_out(p_warm["candidates"][0]) is True

    fn_warm = _MockFn("warm-l4", [object()], spawned)
    fn_other = _MockFn("cold-a100", [], spawned)
    pool = PlacementPool(
        [(fn_warm, p_warm), (fn_other, p_other)],
        tmp_path / "warm_precedence.jsonl",
        stockout_ledger=ledger,
    )
    fut: Future = Future()
    fut.set_result("worker-l4")
    pool.register_warm_future(fn_warm, fut)

    handle = pool.spawn()
    assert handle.result() == "ok-warm-l4"
    assert spawned == ["warm-l4"]
    # Successful reuse also marks the GPU family proven-available in the shared ledger.
    assert ledger.is_stocked_out(p_warm["candidates"][0]) is False
    assert ledger.is_proven_available(p_warm["candidates"][0]) is True


def test_prewarm_controller_stops_fallback_chains_once_stage_released_and_marks_available(tmp_path: Path):
    """PrewarmController must mark available on warm success and never launch fallbacks after release."""
    ledger = StockoutLedger()
    p_g4 = _make_plan("g4-standard-48", "us-central1", "us-central1-b", gpu="G4", gpu_count=1)
    p_l4 = _make_plan("g2-standard-96", "us-central1", "us-central1-b", gpu="L4", gpu_count=8, provisioning="on_demand")
    ledger.mark_stockout(p_g4["candidates"][0])

    warm_calls: list[str] = []
    futs: dict[str, Future] = {}

    class _FakePool:
        def __init__(self, name: str):
            self.name = name
            self._workers: list[object] = []

        def warm(self, fn):
            warm_calls.append(self.name)
            fut: Future = Future()
            futs[self.name] = fut
            return fut

    pool_g4 = _FakePool("g4")
    pool_l4 = _FakePool("l4")
    fn_g4 = SimpleNamespace(app=SimpleNamespace(worker_pool=pool_g4))
    fn_l4 = SimpleNamespace(app=SimpleNamespace(worker_pool=pool_l4))

    placement_pool = PlacementPool(
        [(fn_g4, p_g4), (fn_l4, p_l4)],
        tmp_path / "ctrl.jsonl",
        allow_flex_start=True,
        stockout_ledger=ledger,
    )
    ctrl = PrewarmController(
        pool=None,
        triggers={"normal": [("shard_01", fn_g4)]},
        stockout_ledger=ledger,
        placement_pools={"shard_01": placement_pool},
        max_fallback_attempts=4,
    )

    # First verify mark_available on warm success clears a stale stockout.
    ledger.mark_stockout(p_l4["candidates"][0])
    ok_fut: Future = Future()
    ctrl._attach_warm_callback("shard_02", fn_l4, p_l4["candidates"][0], ok_fut)
    ok_fut.set_result("worker-l4")
    assert ledger.is_stocked_out(p_l4["candidates"][0]) is False
    assert ledger.is_proven_available(p_l4["candidates"][0]) is True

    # Clear stockout on g4, trigger prewarm for shard_01, then simulate release via spawn() start.
    ledger.mark_available(p_g4["candidates"][0])
    ctrl.on_publication("normal")
    assert warm_calls == ["g4"]
    with pytest.raises(WarmInFlightError):
        placement_pool.spawn()

    # Now fail the g4 prewarm: because shard_01 is already released for spawn, NO fallback prewarm may launch.
    futs["g4"].set_exception(RuntimeError("ZONE_RESOURCE_POOL_EXHAUSTED: no G4"))
    time.sleep(0.05)
    assert warm_calls == ["g4"]


def test_resolve_warm_state_uses_short_cooldown_for_quota_rejection(tmp_path: Path):
    """Quota insert rejection during prewarm should expire after 60s instead of 30m."""
    ledger = StockoutLedger(ttl_seconds=1800.0)
    p_a100 = _make_plan("a2-highgpu-4g", "us-central1", "us-central1-a", gpu="A100", gpu_count=4, provisioning="on_demand")
    fn = _MockFn("a100", [], [])
    pool = PlacementPool([(fn, p_a100)], tmp_path / "qttl.jsonl", stockout_ledger=ledger)

    fut: Future = Future()
    fut.set_exception(RuntimeError("Quota 'NVIDIA_A100_GPUS' exceeded. Limit: 16.0 in region us-central1."))
    pool.register_warm_future(fn, fut)

    state, _ = pool.resolve_warm_state(fn, p_a100["candidates"][0])
    assert state == "failed"
    t_now = time.monotonic()
    assert ledger.is_stocked_out(p_a100["candidates"][0], now=t_now + 30.0) is True
    assert ledger.is_stocked_out(p_a100["candidates"][0], now=t_now + 65.0) is False


def test_stockout_of_2gpu_preserves_proven_availability_for_1gpu_same_family(tmp_path: Path):
    """Stocking out 2x H100 after proving H100 keeps 1x H100 proven-available ahead of unverified A100/L4."""
    ledger = StockoutLedger()
    h100_2 = _make_plan("a3-highgpu-2g", "us-central1", "us-central1-a", gpu="H100", gpu_count=2)["candidates"][0]
    h100_1 = _make_plan("a3-highgpu-1g", "us-central1", "us-central1-b", gpu="H100", gpu_count=1)["candidates"][0]
    a100_4 = _make_plan("a2-highgpu-4g", "us-central1", "us-central1-a", gpu="A100", gpu_count=4, provisioning="on_demand")["candidates"][0]

    ledger.mark_available(h100_2, now=100.0)
    assert ledger.is_proven_available(h100_2, now=110.0) is True
    assert ledger.is_proven_available(h100_1, now=110.0) is True

    # Sibling shard hits capacity on 2x H100 -> 2x H100 is stocked out, but 1x H100 remains proven-available.
    ledger.mark_stockout(h100_2, now=120.0)
    assert ledger.is_stocked_out(h100_2, now=130.0) is True
    assert ledger.is_proven_available(h100_2, now=130.0) is False
    assert ledger.is_stocked_out(h100_1, now=130.0) is False
    assert ledger.is_proven_available(h100_1, now=130.0) is True
    assert ledger.is_proven_available(a100_4, now=130.0) is False

    # Stocking out 1x H100 clears remaining proven-available state cleanly.
    ledger.mark_stockout(h100_1, now=140.0)
    assert ledger.is_proven_available(h100_1, now=150.0) is False


def test_ultra_call_phase_shard_is_gpu_bound_and_ranks_1x_h100_ahead_of_l4():
    """Ultra call_phase_shard uses gpu_bound ranking so a3-highgpu-1g outranks legacy L4 shapes."""
    from magnetar.cloud import GcpSite, resolve_gcp_candidates
    from magnetar.cloud_pipeline.runner import fast_stage_profile, stage_max_per_family

    prof = fast_stage_profile("call_phase_shard_00", preferred_gpu="G4", pipeline_profile="ultra")
    assert prof.bottleneck == "gpu_bound"
    home = GcpSite(
        project="p",
        region="us-east1",
        zones=("us-east1-b", "us-east1-c", "us-east1-d"),
        subnet="s",
        is_home=True,
        provisioning_by_gpu={"G4": "flex_start", "H100": "flex_start"},
    )
    remote = GcpSite(
        project="p",
        region="us-central1",
        zones=("us-central1-a", "us-central1-b", "us-central1-c", "us-central1-f"),
        subnet="s",
        is_home=False,
        provisioning_by_gpu={"G4": "flex_start", "H100": "flex_start"},
    )
    cands, _ = resolve_gcp_candidates(
        prof, [home, remote], max_per_family=stage_max_per_family("call_phase_shard_00", "ultra")
    )
    names = [c.offering.name for c in cands]
    assert names.index("a3-highgpu-2g") < names.index("a3-highgpu-1g")
    assert names.index("a3-highgpu-1g") < names.index("g2-standard-96")
    assert names.index("a3-highgpu-1g") < names.index("g2-standard-48")


def test_concurrent_prewarm_arrange_does_not_trip_already_submitted_in_spawn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Background PrewarmController.arrange() must never mutate pool.selected and crash spawn() (r20)."""
    from runplz import quota

    from magnetar import providers

    monkeypatch.setattr(quota, "snapshot", lambda cand, **kw: {"regional_quotas": {"NVIDIA_H100_GPUS": 16}})
    monkeypatch.setattr(quota, "assess", lambda cand, snap, **kw: {"status": "fits", "checks": []})

    in_arrange = threading.Event()
    release_arrange = threading.Event()
    recorded_machines: list[str | None] = []

    def _slow_order_zones(scope, group, *, locality=None, flows=(), record=None):
        in_arrange.set()
        release_arrange.wait(timeout=2.0)
        if record:
            record("catalog listed, Flex-start within 30 min", zone=group[0]["zone"], provisioning="flex_start")
        return list(group)

    monkeypatch.setattr(providers, "order_zones", _slow_order_zones)

    spawned: list[str] = []
    fn = _MockFn("shard05-h100", [], spawned)
    fn.app.worker_pool = SimpleNamespace(_workers=[], warm=lambda _f: Future())
    plan = _make_plan("a3-highgpu-2g", "us-central1", "us-central1-c", gpu="H100", gpu_count=2)
    pool = PlacementPool(
        [(fn, plan)],
        tmp_path / "race.jsonl",
        allow_flex_start=True,
        discover=True,
        demote_slow_flex_start=True,
    )
    pool.placement_observer = lambda event, machine, **kw: recorded_machines.append(machine)

    ctrl = PrewarmController(
        pool=None,
        triggers={"normal": [("call_phase_shard_05", fn)]},
        placement_pools={"call_phase_shard_05": pool},
    )

    bg_errors: list[BaseException] = []

    def _bg_prewarm():
        try:
            ctrl._resolve_warm_target("call_phase_shard_05", fn)
        except BaseException as exc:  # noqa: BLE001
            bg_errors.append(exc)

    t = threading.Thread(target=_bg_prewarm, daemon=True)
    t.start()
    assert in_arrange.wait(timeout=2.0), "Background prewarm did not enter arrange()"

    # While prewarm is mid-arrange(), main thread calls spawn() — must NOT raise 'Placement already submitted'.
    assert pool.selected is None
    release_arrange.set()
    handle = pool.spawn()
    t.join(timeout=2.0)

    assert not bg_errors
    assert handle.result() == "ok-shard05-h100"
    assert spawned == ["shard05-h100"]
    assert "a3-highgpu-2g" in recorded_machines
    # A real second spawn() on an already-submitted pool still fails loudly.
    with pytest.raises(RuntimeError, match="Placement already submitted"):
        pool.spawn()
