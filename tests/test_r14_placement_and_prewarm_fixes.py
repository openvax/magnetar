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

"""Regression tests for live COLO829 r14 placement, stockout TTL, and prewarm bugs (#259)."""

from __future__ import annotations

from concurrent.futures import Future
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest
from runplz import CapacityExhausted, quota

from magnetar import providers as mprov
from magnetar.cloud import preflight_gcp_placements
from magnetar.locality import Flow, Locality, Route, Site
from magnetar.placement import (
    PlacementPool,
    PrewarmController,
    QuotaBackpressureError,
    StockoutLedger,
    open_prewarm_scopes,
)


def _make_gcp_plan(
    machine: str,
    region: str,
    zones: tuple[str, ...],
    *,
    provisioning: str = "on_demand",
    gpu: str = "L4",
    gpu_count: int = 8,
    cpus: int = 96,
) -> dict:
    return {
        "ok": True,
        "worker": {
            "detached": False,
            "reuse": False,
            "on_finish": "delete",
            "lifetime": {
                "survives_launcher_loss": True,
                "termination_action": "DELETE",
                "worker_lifetime_seconds": 2700,
            },
        },
        "candidates": [
            {
                "provider": "gcp",
                "project": "demo-proj",
                "region": region,
                "zone": zone,
                "machine": machine,
                "gpu": gpu,
                "gpu_count": gpu_count,
                "cpus": cpus,
                "boot_type": "pd-ssd",
                "boot_gb": 1000,
                "provisioning": provisioning,
                "worker_lifetime_seconds": 2700,
            }
            for zone in zones
        ],
    }


class _FakeApp:
    def __init__(self, machine: str, zone: str, *, warm_log: list[str] | None = None):
        self.machine = machine
        self.gcp_config = SimpleNamespace(zone=zone, fallback_zones=())
        self.reuse_entered = 0
        self.reuse_exited = 0
        self._warm_log = warm_log
        self.worker_pool = self

    def warm(self, fn):
        if self._warm_log is not None:
            self._warm_log.append(self.machine)
        fut: Future = Future()
        return fut

    @contextmanager
    def reuse_workers(self, *, lifetime_seconds: int, idle_seconds: int, max_concurrency: int):
        self.reuse_entered += 1
        try:
            yield self
        finally:
            self.reuse_exited += 1


class _FakeFn:
    def __init__(
        self,
        machine: str,
        zone: str,
        *,
        spawn_result=None,
        warm_log: list[str] | None = None,
    ):
        self.machine = machine
        self.app = _FakeApp(machine, zone, warm_log=warm_log)
        self.spawn_calls: list[tuple] = []
        self._spawn_result = spawn_result

    def spawn(self, *args, retries=0):
        self.spawn_calls.append((self.machine, args, retries))
        if isinstance(self._spawn_result, BaseException):
            raise self._spawn_result
        return self._spawn_result or f"handle:{self.machine}"


def test_quota_backpressure_with_transient_remote_unknown_preserves_fallback_region(tmp_path: Path, monkeypatch):
    """#259: A transient us-central1 quota='unknown' during us-east1 backpressure must not erase us-central1."""
    east_l4_fn = _FakeFn("g2-standard-96", "us-east1-b")
    central_g4_fn = _FakeFn("g4-standard-96", "us-central1-b")
    east_plan = _make_gcp_plan("g2-standard-96", "us-east1", ("us-east1-b", "us-east1-c"), gpu="L4", gpu_count=8)
    central_plan = _make_gcp_plan(
        "g4-standard-96",
        "us-central1",
        ("us-central1-b", "us-central1-c"),
        provisioning="flex_start",
        gpu="G4",
        gpu_count=2,
    )

    locality = Locality(
        workers=(Site("gcp", "us-east1"), Site("gcp", "us-central1")),
        routes=(Route(Site("gcp", "us-east1"), Site("gcp", "us-central1"), 0.02),),
        max_bytes=100 * 1024**3,
        max_usd=10.0,
    )
    flows = lambda _bindings: (Flow(Site("gcp", "us-east1"), 10 * 1024**3, "read"),)

    class _FakeReservations:
        def __init__(self):
            self.has_sibling = True

        def pending(self):
            return {"sibling-1": {"region": "us-east1", "gpu": "L4", "gpu_count": 8}} if self.has_sibling else {}

        def reserve(self, candidate, snapshot, max_age=60):
            return {"status": "fits", "reservation": f"tok-{candidate['machine']}"}

        def release(self, token):
            return None

    reservations = _FakeReservations()
    pool = PlacementPool(
        [(east_l4_fn, east_plan), (central_g4_fn, central_plan)],
        tmp_path / "shard_01.placements.jsonl",
        locality=locality,
        flows=flows,
        reservations=reservations,
    )

    central_api_healthy = {"ok": False}

    def _fake_snapshot(cand):
        return {"region": cand["region"], "regional_quotas": {"CPUS": {"limit": 1000, "usage": 0}}}

    def _fake_assess(cand, snapshot, pending=(), max_age=60):
        if cand["region"] == "us-east1":
            # Blocked solely by sibling reservation when pending is non-empty; fits alone.
            if pending:
                return {"status": "exhausted", "checks": [{"metric": "NVIDIA_L4_GPUS", "headroom": 0, "requested": 8}]}
            return {"status": "fits", "checks": []}
        # us-central1 returns transient unknown on first pass, then fits cleanly on retry.
        if not central_api_healthy["ok"]:
            return {"status": "unknown", "checks": [{"metric": "INSTANCES", "headroom": None, "requested": 1}]}
        return {"status": "fits", "checks": []}

    monkeypatch.setattr(quota, "snapshot", _fake_snapshot)
    monkeypatch.setattr(quota, "assess", _fake_assess)

    # Pass 1: us-east1 is sibling-blocked and us-central1 returns transient "unknown".
    # Pool must raise QuotaBackpressureError while retaining BOTH us-east1 AND us-central1.
    with pytest.raises(QuotaBackpressureError):
        pool.spawn({})

    remaining_regions = [plan["candidates"][0]["region"] for _, plan in pool.remaining]
    assert "us-east1" in remaining_regions
    assert "us-central1" in remaining_regions

    # Pass 2: 30s later us-central1 quota API is healthy again while us-east1 is still sibling-blocked.
    # Pool must spill straight to us-central1 g4-standard-96 instead of failing.
    central_api_healthy["ok"] = True
    handle = pool.spawn({})
    assert handle == "handle:g4-standard-96"
    assert len(central_g4_fn.spawn_calls) == 1


def test_stockout_after_remote_unknown_still_retries_remote_region(tmp_path: Path, monkeypatch):
    """#259: If local spawns while remote quota was transient-unknown and local hits stockout, retry recovers remote."""
    east_l4_fn = _FakeFn("g2-standard-96", "us-east1-b")
    central_g4_fn = _FakeFn("g4-standard-96", "us-central1-b")
    east_plan = _make_gcp_plan("g2-standard-96", "us-east1", ("us-east1-b",), gpu="L4", gpu_count=8)
    central_plan = _make_gcp_plan(
        "g4-standard-96", "us-central1", ("us-central1-b",), provisioning="flex_start", gpu="G4", gpu_count=2
    )
    pool = PlacementPool(
        [(east_l4_fn, east_plan), (central_g4_fn, central_plan)],
        tmp_path / "retry.placements.jsonl",
        locality=Locality(
            workers=(Site("gcp", "us-east1"), Site("gcp", "us-central1")),
            routes=(Route(Site("gcp", "us-east1"), Site("gcp", "us-central1"), 0.02),),
            max_bytes=100 * 1024**3,
            max_usd=10.0,
        ),
        flows=lambda _b: (Flow(Site("gcp", "us-east1"), 1024**3, "read"),),
    )

    pass_num = {"n": 0}
    monkeypatch.setattr(quota, "snapshot", lambda c: {"region": c["region"], "regional_quotas": {"CPUS": {}}})

    def _assess(cand, snap, pending=(), max_age=60):
        if cand["region"] == "us-east1":
            return {"status": "fits", "checks": []}
        if pass_num["n"] == 0:
            return {"status": "unknown", "checks": [{"metric": "INSTANCES", "headroom": None, "requested": 1}]}
        return {"status": "fits", "checks": []}

    monkeypatch.setattr(quota, "assess", _assess)

    # First pass spawns east; central stays in remaining.
    assert pool.spawn({}) == "handle:g2-standard-96"
    err = CapacityExhausted("east L4 dry", attempts=1, waited_seconds=10.0)
    err.worker_created = False
    assert pool.retry_placement(err) is True

    pass_num["n"] = 1
    assert pool.spawn({}) == "handle:g4-standard-96"


def test_stockout_ledger_per_entry_ttl_outlives_wave1_from_preflight():
    """#259: Preflight dry-Flex-Start stockout entries use a 3600s TTL so Wave 1 (~38m) does not expire them."""
    ledger = StockoutLedger()
    assert ledger.ttl_seconds == 1800.0

    east_g4 = {
        "provider": "gcp",
        "region": "us-east1",
        "machine": "g4-standard-96",
        "provisioning": "flex_start",
    }
    east_l4 = {
        "provider": "gcp",
        "region": "us-east1",
        "machine": "g2-standard-96",
        "provisioning": "on_demand",
    }
    ledger.mark_stockout(east_l4, now=100.0)
    ledger.mark_stockout(east_g4, now=100.0, ttl_seconds=3600.0)

    # After 40 minutes (2400s), default 1800s entry expires, while preflight 3600s entry stays active.
    assert ledger.is_stocked_out(east_l4, now=2500.0) is False
    assert ledger.is_stocked_out(east_g4, now=2500.0) is True
    assert ledger.is_stocked_out(east_g4, now=3800.0) is False


def test_preflight_seeds_dry_flex_start_with_one_hour_ttl(tmp_path: Path):
    """#259: preflight_gcp_placements() seeds dry Flex-Start pools with a >=3600s TTL."""
    g4_plan = _make_gcp_plan(
        "g4-standard-96", "us-east1", ("us-east1-b", "us-east1-d"), provisioning="flex_start", gpu="G4", gpu_count=2
    )
    l4_plan = _make_gcp_plan("g2-standard-96", "us-east1", ("us-east1-b",), provisioning="on_demand", gpu="L4", gpu_count=8)
    pool = PlacementPool(
        [(_FakeFn("g4-standard-96", "us-east1-b"), g4_plan), (_FakeFn("g2-standard-96", "us-east1-b"), l4_plan)],
        tmp_path / "pf.placements.jsonl",
    )
    ledger = StockoutLedger(ttl_seconds=600.0)

    def _order_zones(scope, group, *, record=None):
        if record:
            for c in group:
                record("catalog listed, Flex-start over 30 min or unknown", zone=c["zone"])
        return list(group)

    report = preflight_gcp_placements(
        {"call_phase_shard_00": {"depends_on": ["normal", "tumor"]}},
        {"call_phase_shard_00": pool},
        check_forecasts=True,
        stockout_ledger=ledger,
        snapshot_fn=lambda _c: {"regional_quotas": {"NVIDIA_L4_GPUS": {"limit": 16, "usage": 0}}},
        assess_fn=lambda _c, _s, max_age=60: {"status": "fits", "checks": []},
        order_zones_fn=_order_zones,
    )
    assert report["ok"] is True
    assert len(report["seeded_stockouts"]) == 1
    key = StockoutLedger._key(g4_plan["candidates"][0])
    seen_ts, entry_ttl = ledger._entries[key]
    assert entry_ttl >= 3600.0
    assert ledger.is_stocked_out(g4_plan["candidates"][0], now=seen_ts + 2400.0) is True


def test_prewarm_skips_dry_flex_start_when_live_forecast_is_slow(tmp_path: Path, monkeypatch):
    """#259: PrewarmController checks live Flex-Start forecast before calling pool.warm() when demote_slow_flex_start=True."""
    warm_log: list[str] = []
    g4_east_fn = _FakeFn("g4-standard-96", "us-east1-b", warm_log=warm_log)
    g2_east_fn = _FakeFn("g2-standard-96", "us-east1-b", warm_log=warm_log)
    g4_plan = _make_gcp_plan(
        "g4-standard-96", "us-east1", ("us-east1-b", "us-east1-d"), provisioning="flex_start", gpu="G4", gpu_count=2
    )
    g2_plan = _make_gcp_plan("g2-standard-96", "us-east1", ("us-east1-b",), provisioning="on_demand", gpu="L4", gpu_count=8)

    ledger = StockoutLedger()
    pool = PlacementPool(
        [(g4_east_fn, g4_plan), (g2_east_fn, g2_plan)],
        tmp_path / "pw.placements.jsonl",
        discover=True,
        demote_slow_flex_start=True,
        stockout_ledger=ledger,
    )

    def _slow_order_zones(scope, group, *, locality=None, flows=(), record=None):
        if record:
            for c in group:
                record("catalog listed, Flex-start over 30 min or unknown", zone=c["zone"])
        return list(group)

    monkeypatch.setattr(mprov, "order_zones", _slow_order_zones)

    ctrl = PrewarmController(
        None,
        {"normal": (("call_phase_shard_00", g4_east_fn),)},
        stockout_ledger=ledger,
        placement_pools={"call_phase_shard_00": pool},
    )
    started = ctrl.on_publication("normal")
    assert len(started) == 1
    assert warm_log == ["g2-standard-96"]
    assert ledger.is_stocked_out(g4_plan["candidates"][0]) is True
    assert pool.selected is None


def test_open_prewarm_scopes_target_stages_skips_wave1_leaf_parents():
    """#259: Passing target_stages excludes Wave 1 aligners from reuse_workers so they tear down immediately."""
    normal_fn = _FakeFn("n2d-standard-224", "us-east1-b")
    tumor_fn = _FakeFn("n2d-standard-224", "us-east1-b")
    shard_fn = _FakeFn("g4-standard-96", "us-central1-b")
    rank_fn = _FakeFn("g2-standard-24", "us-east1-b")

    functions = {
        "normal": normal_fn,
        "tumor": tumor_fn,
        "call_phase_shard_00": shard_fn,
        "rank_unified": rank_fn,
    }
    stack, statuses = open_prewarm_scopes(
        functions,
        idle_seconds=300,
        target_stages={"call_phase_shard_00", "rank_unified"},
    )
    with stack:
        assert normal_fn.app.reuse_entered == 0
        assert tumor_fn.app.reuse_entered == 0
        assert shard_fn.app.reuse_entered == 1
        assert rank_fn.app.reuse_entered == 1
        assert set(statuses.keys()) == {"call_phase_shard_00", "rank_unified"}
        assert statuses["call_phase_shard_00"] == "active"
        assert statuses["rank_unified"] == "active"
    assert shard_fn.app.reuse_exited == 1
    assert rank_fn.app.reuse_exited == 1
