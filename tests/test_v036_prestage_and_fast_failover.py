"""Tests for v0.3.6 prestage ordering, fast Flex-Start failover, zone ledger, and merge lead prewarm."""

from __future__ import annotations

from concurrent.futures import Future
from pathlib import Path

import pytest

from magnetar.cloud import DEFAULT_FLEX_START_WAIT_SECONDS
from magnetar.dispatch import PlacementTrace, dispatch_ready
from magnetar.placement import PlacementPool, PrewarmController, StockoutLedger


def _make_plan(
    *,
    machine: str,
    region: str = "us-central1",
    zones: tuple[str, ...] = ("us-central1-a", "us-central1-b", "us-central1-c"),
    gpu: str = "H100",
    gpu_count: int = 1,
    provisioning: str = "flex_start",
    preferred_match: bool = False,
    meets_desired: bool = True,
) -> dict:
    return {
        "ok": True,
        "worker": {
            "detached": False,
            "reuse": False,
            "on_finish": "delete",
            "lifetime": {"survives_launcher_loss": True, "termination_action": "DELETE"},
        },
        "equivalence": {
            "preferred_match": preferred_match,
            "meets_desired": meets_desired,
            "summary": f"{machine} ({gpu}x{gpu_count})",
        },
        "candidates": [
            {
                "provider": "gcp",
                "project": "proj",
                "region": region,
                "zone": z,
                "machine": machine,
                "gpu": gpu,
                "gpu_count": gpu_count,
                "vcpus": 26 * gpu_count,
                "memory_gb": 200 * gpu_count,
                "provisioning": provisioning,
                "boot_type": "pd-ssd",
                "boot_gb": 1000,
                "worker_lifetime_seconds": 3600,
            }
            for z in zones
        ],
    }


def test_default_flex_start_wait_seconds_is_90():
    assert DEFAULT_FLEX_START_WAIT_SECONDS == 90


def test_dispatch_commits_handoff_before_on_stage_done_so_prestage_runs():
    events: list[str] = []

    class FakeHandle:
        def __init__(self, val):
            self._val = val

        def done(self):
            return True

        def result(self):
            return self._val

    class FakeFn:
        def __init__(self, name):
            self.name = name

        def spawn(self, *args):
            return FakeHandle({"stage": self.name, "args": args})

    class FakeHandoff:
        def __init__(self):
            self.artifacts: dict[str, dict] = {}

        def inputs(self, key, shard):
            return dict(self.artifacts)

        def commit(self, key, shard, handle):
            events.append(f"commit:{key}")
            self.artifacts[f"{key}.cram"] = {
                "uri": f"gs://bucket/{key}.cram",
                "sha256": "sha256:" + "a" * 64,
                "size": 1024,
                "verified": True,
            }

    handoff = FakeHandoff()
    prestaged: list[tuple[str, dict]] = []

    def on_stage_done(key, shard=None, *, ok=True):
        events.append(f"done:{key}:{ok}")
        if ok and f"{key}.cram" in handoff.artifacts:
            prestaged.append((key, dict(handoff.artifacts[f"{key}.cram"])))

    stages = {
        "normal": {"depends_on": [], "outputs": {"aln": "normal.cram"}},
        "call_0": {"depends_on": ["normal"], "outputs": {"vcf": "s0.vcf.gz"}},
    }
    fns = {"normal": FakeFn("normal"), "call_0": FakeFn("call_0")}
    dispatch_ready(stages, fns, None, max_workers=2, handoff=handoff, on_stage_done=on_stage_done)

    assert events.index("commit:normal") < events.index("done:normal:True")
    assert events.index("commit:call_0") < events.index("done:call_0:True")
    assert len(prestaged) == 2
    assert prestaged[0][0] == "normal"
    assert prestaged[0][1]["uri"] == "gs://bucket/normal.cram"


def test_dispatch_notifies_failure_when_handoff_commit_raises():
    events: list[str] = []

    class FakeHandle:
        def done(self):
            return True

        def result(self):
            return {"ok": True}

    class FakeFn:
        def spawn(self, *args):
            return FakeHandle()

    class BrokenHandoff:
        def inputs(self, key, shard):
            return {}

        def commit(self, key, shard, handle):
            events.append(f"commit_fail:{key}")
            raise ValueError("Empty output")

    def on_stage_done(key, shard=None, *, ok=True):
        events.append(f"done:{key}:{ok}")

    stages = {"normal": {"depends_on": [], "outputs": {"aln": "normal.cram"}}}
    with pytest.raises(ValueError, match="Empty output"):
        dispatch_ready(
            stages,
            {"normal": FakeFn()},
            None,
            max_workers=1,
            handoff=BrokenHandoff(),
            on_stage_done=on_stage_done,
        )
    assert events == ["commit_fail:normal", "done:normal:False"]


def test_proven_affinity_demotes_preferred_gpu_stocked_out_in_other_region(tmp_path: Path):
    ledger = StockoutLedger(ttl_seconds=1800.0)
    g4_east = _make_plan(
        machine="g4-standard-96",
        region="us-east1",
        zones=("us-east1-b", "us-east1-d"),
        gpu="RTX PRO 6000",
        gpu_count=2,
        preferred_match=True,
    )
    g4_central = _make_plan(
        machine="g4-standard-96",
        region="us-central1",
        zones=("us-central1-a", "us-central1-b"),
        gpu="RTX PRO 6000",
        gpu_count=2,
        preferred_match=True,
    )
    h100_1_central = _make_plan(
        machine="a3-highgpu-1g",
        region="us-central1",
        gpu="H100",
        gpu_count=1,
        preferred_match=False,
    )
    l4_central = _make_plan(
        machine="g2-standard-24",
        region="us-central1",
        gpu="L4",
        gpu_count=2,
        preferred_match=False,
    )
    pool = PlacementPool(
        [(object(), g4_central), (object(), h100_1_central), (object(), l4_central)],
        tmp_path / "p.jsonl",
        stockout_ledger=ledger,
    )
    # Prove H100 live in us-central1. While G4 has not stocked out anywhere, preferred G4 stays tier 1.
    ledger.mark_available(h100_1_central["candidates"][0])
    assert pool._proven_affinity_tier(g4_central, any_proven=True) == 1
    assert pool._proven_affinity_tier(h100_1_central, any_proven=True) == 2

    # Once G4 stocks out in us-east1, unverified us-central1 G4 drops below proven H100.
    ledger.mark_stockout(g4_east["candidates"][0])
    assert ledger.is_family_stocked_out_anywhere(g4_central["candidates"][0]) is True
    assert pool._proven_affinity_tier(h100_1_central, any_proven=True) == 2
    assert pool._proven_affinity_tier(g4_central, any_proven=True) == 3
    assert pool._proven_affinity_tier(l4_central, any_proven=True) == 4


def test_stockout_ledger_zone_preference_and_rejection_tracking():
    ledger = StockoutLedger(ttl_seconds=1800.0)
    base = {
        "provider": "gcp",
        "region": "us-central1",
        "machine": "a3-highgpu-2g",
        "gpu": "H100",
        "gpu_count": 2,
        "provisioning": "flex_start",
    }
    za = {**base, "zone": "us-central1-a"}
    zb = {**base, "zone": "us-central1-b"}
    zc = {**base, "zone": "us-central1-c"}

    assert [ledger.zone_preference_rank(z, now=100.0) for z in (za, zb, zc)] == [1, 1, 1]

    # Single-zone rejection demotes zone-a without blacklisting region us-central1.
    ledger.mark_zone_stockout(za, now=100.0)
    assert ledger.is_stocked_out(za, now=105.0) is False
    assert ledger.zone_preference_rank(za, now=105.0) == 2

    # Live allocation in zone-b promotes zone-b ahead of neutral zone-c and demoted zone-a.
    ledger.mark_available(zb, now=110.0)
    ordered = sorted([za, zc, zb], key=lambda c: ledger.zone_preference_rank(c, now=115.0))
    assert [c["zone"] for c in ordered] == ["us-central1-b", "us-central1-c", "us-central1-a"]


def test_early_merge_task_event_triggers_prewarm_and_deduplicates_publication():
    warmed_calls: list[object] = []

    class FakePool:
        def warm(self, fn):
            warmed_calls.append(fn)
            fut: Future = Future()
            fut.set_result("worker-1")
            return fut

    target_fn = object()
    ctrl = PrewarmController(
        FakePool(),
        {"normal": [("shard_0", target_fn)], "tumor": [("shard_0", target_fn)]},
        required_parents={"shard_0": ("normal", "tumor")},
        lead_task_triggers={"normal": ("merge_normal",), "tumor": ("merge_tumor",)},
    )

    # First parent entering merge waits for second parent.
    assert ctrl.on_task_event("normal", kind="admit", task="align_normal") == []
    assert ctrl.on_task_event("normal", kind="admit", task="merge_normal") == []
    assert len(warmed_calls) == 0

    # Second parent entering merge triggers Wave 2 prewarming immediately.
    started = ctrl.on_task_event("tumor", kind="admit", task="merge_tumor")
    assert len(started) == 1
    assert len(warmed_calls) == 1

    # Subsequent publication events do not double-warm.
    assert ctrl.on_publication("normal", fields={"uploaded_bytes": 10 << 20}) == []
    assert ctrl.on_publication("tumor", fields={"uploaded_bytes": 10 << 20}) == []
    assert len(warmed_calls) == 1


def test_placement_trace_forwards_task_event_and_capacity_zone_rejection():
    task_events: list[tuple] = []
    alloc_events: list[tuple] = []
    trace = PlacementTrace(
        None,
        {"normal": {}, "shard_0": {}},
        on_allocation=lambda k, s, st, f: alloc_events.append((k, st, f)),
        on_task_event=lambda k, s, kind, task, f: task_events.append((k, kind, task)),
    )
    trace.observation("normal", None, {"kind": "admit", "task": "merge_normal", "observed_at": 1700000000.0})
    assert task_events == [("normal", "admit", "merge_normal")]

    trace.transition(
        "shard_0",
        None,
        {
            "timestamp": 1700000100.0,
            "allocation": "rejected",
            "reason": "expired",
            "machine": "a3-highgpu-2g",
            "region": "us-central1",
            "zone": "us-central1-a",
            "gpu": "H100",
            "gpu_count": 2,
            "provisioning": "flex_start",
        },
        {},
    )
    assert len(alloc_events) == 1
    assert alloc_events[0][0] == "shard_0"
    assert alloc_events[0][1] == "rejected"
    assert alloc_events[0][2]["zone"] == "us-central1-a"
    assert alloc_events[0][2]["reason"] == "expired"
