"""Real runplz planning and coordination, simulated quota reads and workers."""

import json
import runpy
import subprocess
import sys
import time
from concurrent.futures import Future
from dataclasses import replace

import pytest

from magnetar import Pipeline
from magnetar.dispatch import GcpQuota, dispatch_ready, observe_run
from magnetar.operations import estimate, read_status
from magnetar.workflow import BackendRuntimeConfig

quota = pytest.importorskip("runplz.quota")
pytest.importorskip("runplz.prices")


@pytest.fixture
def spec(tmp_path):
    rt = BackendRuntimeConfig(
        backend="gcp",
        gcp_project="demo",
        gcp_zone="us-east1-b",
        gcp_boot_disk_type="pd-ssd",
        gcp_quota_db=str(tmp_path / "pending.sqlite"),
        gcp_quota_wait_seconds=0,
    )
    return (
        Pipeline("demo", runtime=rt, output_uri=str(tmp_path))
        .stage(
            "call",
            tool="minimap2",
            gpu="A100",
            min_gpus=4,
            disk_gb=1000,
            command=("echo", "ok"),
            scatter_by="chr",
            scatter_items=("1", "2"),
        )
        .stage("prep", tool="minimap2", disk_gb=100, command=("echo", "ok"))
        .build()
    )


def snapshot(candidate):
    return {
        "schema_version": 1,
        "provider": "gcp",
        "region": "us-east1",
        "project": "demo",
        "observed_at": time.time(),
        "global_quotas": {},
        "regional_quotas": {
            name: {"limit": limit, "usage": 0}
            for name, limit in (
                ("INSTANCES", 10),
                ("NVIDIA_A100_GPUS", 4),
                ("N2_CPUS", 64),
                ("CPUS", 64),
                ("SSD_TOTAL_GB", 3000),
            )
        },
    }


@pytest.fixture
def driver(tmp_path, spec, monkeypatch):
    def offline(*args):
        pytest.fail("implicit provider call")

    monkeypatch.setattr(quota, "snapshot", offline)
    assert estimate(spec, {"gpu": {"seconds": 120}})["runplz_per_call"]["call"]["machine"] == "a2-highgpu-4g"
    path = tmp_path / "driver.py"
    path.write_text(spec.render_runplz())
    module = runpy.run_path(str(path))
    monkeypatch.setenv("MAGNETAR_RUN_DIR", str(tmp_path))
    monkeypatch.setattr(quota, "snapshot", snapshot)
    return module


def test_quota_backfills_and_releases_each_shard(tmp_path, spec, driver, monkeypatch):
    db = quota.Reservations(spec.runtime.gcp_quota_db)
    order = []

    def submit(*args):
        order.append(args)
        claims = db.pending()
        assert len(claims) == (1 if args else 2)
        future = Future()
        future.set_result({})
        return future

    for name in ("stage_call", "stage_prep"):
        monkeypatch.setattr(driver[name], "spawn", submit)
    driver["main"]()
    assert order == [("1",), (), ("2",)] and not db.pending()
    path = tmp_path / "events.jsonl"
    assert "quota_wait" in path.read_text() and "pending.sqlite" not in path.read_text()
    assert read_status(spec, path)["state"] == "completed"


def test_another_driver_holds_the_last_gpu_slot(tmp_path, spec, driver):
    fn = driver["stage_call"]
    candidate = fn.plan("gcp")["candidates"][0]
    path = spec.runtime.gcp_quota_db
    # The child exits before dispatch. A crash cannot silently free a pending claim.
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import json, sys
from runplz.quota import Reservations
decision = Reservations(sys.argv[1]).reserve(*json.loads(sys.argv[2]))
assert decision["status"] == "fits"
""",
            path,
            json.dumps([candidate, snapshot(candidate)]),
        ],
        check=True,
    )
    stages = {"call": spec.stages[0].to_dict()}
    with pytest.raises(TimeoutError, match="exhausted"):
        observe_run(dispatch_ready, stages, {"call": fn}, None, 2, tmp_path, "test", quota_db=path, quota_wait=0)
    assert len(quota.Reservations(path).pending()) == 1
    assert "quota_wait" in (tmp_path / "events.jsonl").read_text()


def test_unknown_quota_and_ambiguous_placement_block_launch(spec, driver, monkeypatch):
    fn = driver["stage_call"]
    path = spec.runtime.gcp_quota_db
    stages = {"call": {}}
    guard = GcpQuota({"call": fn}, stages, path, 0)
    monkeypatch.setattr(quota, "snapshot", lambda c: {**snapshot(c), "observed_at": 0})
    with pytest.raises(RuntimeError, match="unknown GCE quota"):
        dispatch_ready(stages, {"call": fn}, None, quota=guard)
    assert not guard.ledger.pending()
    with pytest.raises(ValueError, match="no retries"):
        GcpQuota({"call": fn}, {"call": {"retries": 1}}, path, 0)
    plan = fn.plan("gcp")
    plan["candidates"] *= 2
    monkeypatch.setattr(fn, "plan", lambda _: plan)
    with pytest.raises(ValueError, match="fixed"):
        GcpQuota({"call": fn}, stages, path, 0)
    for invalid in ({"backend": "local"}, {"gcp_quota_db": "relative.db"}, {"gcp_quota_wait_seconds": -1}):
        with pytest.raises(ValueError, match="quota"):
            replace(spec.runtime, **invalid)


@pytest.mark.parametrize("after_launch", [True, False])
def test_reconciliation_after_error(spec, driver, monkeypatch, after_launch):
    fn = driver["stage_call"]
    guard = GcpQuota({"call": fn}, {"call": {}}, spec.runtime.gcp_quota_db, 0)

    def fail():
        if after_launch:
            future = Future()
            future.set_exception(RuntimeError("uncertain launch"))
            return future
        raise RuntimeError("rejected launch")

    monkeypatch.setattr(fn, "spawn", fail)
    with pytest.raises(RuntimeError, match="launch"):
        dispatch_ready({"call": {}}, {"call": fn}, None, quota=guard)
    assert len(guard.ledger.pending()) == int(after_launch)
