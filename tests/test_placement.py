"""Use real placement plans and simulated workers. Never contact a cloud in CI."""

import json
from argparse import Namespace
from concurrent.futures import Future
from types import SimpleNamespace

import pytest

from magnetar.dispatch import dispatch_ready, observe_run
from magnetar.operations import read_status
from magnetar.placement import PlacementPool

rp = pytest.importorskip("runplz", minversion="5.10.0")
quota = pytest.importorskip("runplz.quota")


def recipe(tmp_path, *, remote=None):
    from magnetar.cloud_pipeline import runner as b

    roles = (*b.ALIGN, "germline", "somatic", "phase", "evidence", "rank")
    args = Namespace(
        mode="plan", project="project", subnet="private", storage="gs://example/test",
        zone="us-east1-c", accelerator="auto", remote_subnet=remote,
    )
    spec = b.build(tmp_path, roles, args, {"run_id": "demo"})
    stages = {s.stage_id: s.to_dict() for s in spec.stages}
    plans = b.handoffs(stages, spec, args)
    data = {k: {"uri": "gs://example/data", "version": "123", "size": 19} for k in (*b.ALIGN, "ref", "gtf")}
    tmp_path.mkdir(exist_ok=True)
    b.prepare_code(tmp_path / "code")
    jobs = {
        s.stage_id: b.bind_stage(tmp_path / "code", spec, s, args, data, plans, stages)
        for s in spec.stages if s.stage_id in b.PROFILES
    }
    return stages, jobs


def test_hardware_plan_and_budget(tmp_path):
    from magnetar.cloud_pipeline import runner as b

    stages, jobs = recipe(tmp_path)
    caps = b.budget(stages, "auto", 0, 200)
    for role, job in jobs.items():
        for (fn, plan), gpu in zip(job.remaining, b.PROFILES[role], strict=True):
            shape, minutes = b.allocations(gpu)[role]
            for c in plan["candidates"]:
                assert c["machine"] == shape and c["region"] == "us-east1"
                assert c["gpu_count"] <= stages[role]["resources"]["min_gpus"]
                assert c["memory_gb"] <= stages[role]["resources"]["min_memory_gb"]
                assert c["vcpus"] <= stages[role]["resources"]["min_cpu"]
                if gpu == "A100":
                    assert c["zone"] == "us-east1-b"
            assert plan["worker"]["lifetime"]["worker_lifetime_seconds"] == minutes * 60
            assert plan["worker"]["capacity_wait_seconds"] == 0
            assert caps["workers_usd"][role] >= b.budget([role], gpu, 0, 200)["workers_usd"][role]
            assert (tmp_path / f"{role}_{gpu}.plan.json").is_file()
            if role == "somatic":
                assert plan["caller"]["gpu_model"] == gpu
                assert plan["caller"]["gpus_per_partition"] == plan["candidates"][0]["gpu_count"]
    with pytest.raises(ValueError, match="exceeds"):
        b.budget(stages, "auto", 100, 200)


def stockout():
    return rp.CapacityExhausted("no worker", attempts=1, waited_seconds=0)


def simulate(tmp_path, monkeypatch, outcomes, statuses):
    _, jobs = recipe(tmp_path)
    launched = []
    monkeypatch.setattr(quota, "snapshot", lambda candidate: {})
    monkeypatch.setattr(quota, "assess", lambda *args, **kwargs: {"status": next(statuses)})
    pool = jobs["somatic"]

    def start(gpu, bindings, *, retries):
        assert retries == 0 and bindings == {"pinned": "data"}
        launched.append(gpu)
        f = Future()
        value = next(outcomes)
        if isinstance(value, Exception):
            f.set_exception(value)
        else:
            f.set_result(value)
        return f

    for i, (_, plan) in enumerate(pool.remaining):
        model = plan["caller"]["gpu_model"]
        pool.remaining[i] = (SimpleNamespace(spawn=lambda *a, m=model, **kw: start(m, *a, **kw)), plan)
    return pool, launched


def test_verified_stockout_requeues_and_skips_exhausted_quota(tmp_path, monkeypatch):
    pool, launched = simulate(tmp_path, monkeypatch, iter([stockout(), {"ok": 1}]), iter(["fits", "exhausted", "fits"]))
    delivered = []
    handoff = SimpleNamespace(inputs=lambda *_: {"pinned": "data"}, commit=lambda k, _, f: delivered.append(f.result()))
    stages = {"somatic": {"stage_id": "somatic"}}
    observe_run(dispatch_ready, stages, {"somatic": pool}, None, 1, tmp_path, "demo", handoff)
    assert launched == ["A100", "T4"]
    assert delivered == [{"ok": 1}]
    assert [json.loads(line)["event"] for line in pool.log.read_text().splitlines()] == [
        "fits", "stockout", "exhausted", "fits",
    ]
    assert "placement_wait" in (tmp_path / "events.jsonl").read_text()
    spec = SimpleNamespace(metadata={"run_id": "demo"}, stages=[SimpleNamespace(stage_id="somatic", is_scattered=False)])
    assert read_status(spec, tmp_path / "events.jsonl")["state"] == "completed"


@pytest.mark.parametrize("error", [TimeoutError(), RuntimeError("stockout"), OSError()])
def test_ambiguous_or_started_failure_never_replays(error, tmp_path, monkeypatch):
    pool, launched = simulate(tmp_path, monkeypatch, iter([error]), iter(["fits"]))
    handoff = SimpleNamespace(inputs=lambda *_: {"pinned": "data"})
    with pytest.raises(type(error)):
        dispatch_ready({"job": {}}, {"job": pool}, None, handoff=handoff)
    assert launched == ["A100"]


def test_no_known_quota_and_cross_region_fail_closed(tmp_path, monkeypatch):
    pool, launched = simulate(tmp_path, monkeypatch, iter([]), iter(["unknown"] * 3))
    with pytest.raises(RuntimeError, match="headroom"):
        pool.spawn()
    assert not launched
    _, jobs = recipe(tmp_path / "other")
    choices = jobs["somatic"].remaining
    choices[-1][1]["candidates"][0]["region"] = "us-west1"
    with pytest.raises(ValueError, match="one project and region"):
        PlacementPool(choices, pool.log)


def test_delivery_failure_cannot_trigger_new_placement(tmp_path, monkeypatch):
    pool, launched = simulate(tmp_path, monkeypatch, iter([{}]), iter(["fits"]))

    def failed(*args):
        raise stockout()

    handoff = SimpleNamespace(inputs=lambda *_: {"pinned": "data"}, commit=failed)
    with pytest.raises(rp.CapacityExhausted):
        dispatch_ready({"job": {}}, {"job": pool}, None, handoff=handoff)
    assert launched == ["A100"]


def test_no_relocation_when_draining_after_a_sibling_failure(tmp_path, monkeypatch):
    pool, launched = simulate(tmp_path, monkeypatch, iter([stockout()]), iter(["fits"]))
    failed = Future()
    failed.set_exception(ValueError("sibling"))
    jobs = {"other": SimpleNamespace(spawn=lambda *_: failed), "job": pool}
    handoff = SimpleNamespace(inputs=lambda *_: {"pinned": "data"})
    with pytest.raises(ValueError, match="sibling"):
        dispatch_ready({"other": {}, "job": {}}, jobs, None, handoff=handoff)
    assert launched == ["A100"]
    assert pool.selected == "a2-highgpu-4g"


@pytest.mark.parametrize("model", ("flex_start", "spot"))
def test_remote_caller_only_and_offline_transfer_plan(tmp_path, model):
    from magnetar.cloud_pipeline import runner as b

    args = Namespace(
        mode="plan", project="example", subnet="home", storage="gs://example/results",
        zone="us-east1-c", accelerator="H100",
    )
    roles = (*b.ALIGN, "germline", "somatic", "phase", "evidence", "rank")
    with pytest.raises(ValueError, match="approved"):
        b.build(tmp_path, roles, args, {"run_id": "sample"})
    args.remote_subnet = "remote"
    args.h100_provisioning = model
    spec = b.build(tmp_path, roles, args, {"run_id": "sample"})
    stages = {s.stage_id: s.to_dict() for s in spec.stages}
    plans = b.handoffs(stages, spec, args)
    b.prepare_code(tmp_path / "code")
    inputs = {k: {"uri": "gs://example/input", "version": "1", "size": 19} for k in (*b.ALIGN, "ref", "gtf")}
    for stage in spec.stages:
        fn = b.bind_stage(tmp_path / "code", spec, stage, args, inputs, plans, stages)
        cfg = fn.app.gcp_config
        plan = json.loads((tmp_path / (stage.stage_id + ".plan.json")).read_text())
        assert cfg.no_address and cfg.iap_tunnel and plan["worker"]["lifetime"]["termination_action"] == "DELETE"
        if stage.stage_id != "somatic":
            assert cfg.subnet == "home" and not cfg.spot
            assert {c["region"] for c in plan["candidates"]} == {"us-east1"}
            assert "regional_transfer" not in plan
            continue
        assert cfg.subnet == "remote" and cfg.provisioning == model
        if model == "flex_start":
            assert cfg.flex_start == rp.FlexStart(660, stage.resources.timeout_seconds)
        assert {c["provisioning"] for c in plan["candidates"]} == {model}
        assert {c["region"] for c in plan["candidates"]} == {"us-central1"}
        assert all(c["gpu_count"] == 2 and c["gpu"] == "H100" for c in plan["candidates"])
        assert plan["caller"]["producer_threads"] == 40
        assert set(plan["regional_transfer"]["files"]) == {
            "normal.bam", "normal.bam.bai", "tumor.bam", "tumor.bam.bai", "ref",
        }


def test_remote_transfer_requires_complete_pinned_inputs_within_budget(tmp_path):
    from magnetar.cloud_pipeline import runner as b

    item = {"uri": "gs://bucket/data", "size": 7, "version": "13", "verified": True, "sha256": "sha256:" + "f" * 64}
    files = dict.fromkeys(b.READS["normal"] + b.READS["tumor"], item)
    assert b.remote_bytes(files, item) == 35
    for bad in ({"verified": False}, {"sha256": ""}, {"size": 0}, {"version": None}, {"size": b.MAX_CROSS_REGION_STAGE_BYTES}):
        with pytest.raises(ValueError):
            b.remote_bytes({**files, "tumor.bam": {**item, **bad}}, item)
    with pytest.raises(ValueError):
        b.remote_bytes({**files, "rna.bam": item}, item)
    with pytest.raises(ValueError):
        b.remote_bytes(files, {**item, "version": None})


def test_auto_only_uses_approved_remote_after_local_options(tmp_path, monkeypatch):
    from magnetar.cloud_pipeline import runner as b

    stages, jobs = recipe(tmp_path, remote="temporary")
    limits = b.budget(stages, "auto", 0, 200, allow_remote=True)
    assert limits["workers_usd"]["somatic"] >= b.budget(["somatic"], "H100", 0, 200)["workers_usd"]["somatic"]
    pool = jobs["somatic"]
    assert all(job.locality is None for role, job in jobs.items() if role != "somatic")
    # Ensure ordering comes from actual locality even if the remote job was compiled first.
    pool.remaining.insert(0, pool.remaining.pop())
    visits = []
    launches = []
    details = []
    pool.placement_observer = lambda event, machine, **kw: details.append((event, machine, kw))

    def snapshot(c):
        visits.append(c["region"])
        return c["region"]

    def assess(c, data, **kw):
        assert data == c["region"]
        return {"status": "fits" if data == "us-central1" else "exhausted"}

    monkeypatch.setattr(quota, "snapshot", snapshot)
    monkeypatch.setattr(quota, "assess", assess)
    for i, (_, plan) in enumerate(pool.remaining):
        gpu = plan["caller"]["gpu_model"]
        pool.remaining[i] = (SimpleNamespace(spawn=lambda a, retries, name=gpu: launches.append(name)), plan)
    item = {"uri": "gs://x/file", "version": "123", "verified": True, "size": 1 << 30, "sha256": "sha256:" + "a" * 64}
    files = dict.fromkeys(b.READS["tumor"] + b.READS["normal"], item)
    pool.spawn(files)
    assert visits == ["us-east1", "us-central1"]
    assert launches == ["H100"]
    transfer = json.loads((tmp_path / "regional-transfer.json").read_text())
    assert transfer["input_bytes"] == (4 << 30) + 19
    assert any(d[0] == "approved paid transfer" and d[2]["output_bytes"] == 10 << 30 for d in details)


def test_auto_refuses_oversize_remote_before_quota_or_allocating(tmp_path, monkeypatch):
    _, jobs = recipe(tmp_path, remote="temporary")
    pool = jobs["somatic"]
    visits = []
    monkeypatch.setattr(quota, "snapshot", lambda c: visits.append(c["region"]))
    monkeypatch.setattr(quota, "assess", lambda *a, **kw: {"status": "exhausted"})
    with pytest.raises(RuntimeError, match="headroom"):
        pool.spawn({"too-large": {"size": 256 << 30}})
    assert visits == ["us-east1"]
    assert "transfer byte limit" in pool.log.read_text()
    assert not (tmp_path / "regional-transfer.json").exists()


def test_zone_order_applies_to_the_actual_job(tmp_path, monkeypatch):
    from runplz import inventory

    _, jobs = recipe(tmp_path, remote="approved")
    pool = jobs["somatic"]
    fn, plan = pool.remaining[-1]
    candidate = plan["candidates"][0]
    assert candidate["gpu"] == "H100"
    pool.selected = candidate["machine"]
    original = plan["candidates"]

    def snapshot(scope, machines):
        return {**scope.observation("catalog", 300), "status": "observed", "offerings": original}

    def forecast(scope, c):
        return {**scope.observation("GCE", 60), "status": "observed",
                "wait_category": "within_30_minutes" if c["zone"].endswith("b") else "over_30_minutes_or_unknown"}

    monkeypatch.setattr(inventory, "snapshot", snapshot)
    monkeypatch.setattr(inventory, "forecast", forecast)
    actual = pool.arrange(fn, plan, ({},))
    expected = [original[1], original[0], original[2]]
    assert actual["candidates"] == expected
    assert fn.app.gcp_config.zone == "us-central1-b"
    assert fn.plan("gcp", worker_lifetime_seconds=candidate["worker_lifetime_seconds"])["candidates"] == expected
    assert "Flex-start within 30 min" in pool.log.read_text()


def test_unknown_local_quota_never_escalates_to_paid_data_transfer(tmp_path, monkeypatch):
    _, jobs = recipe(tmp_path, remote="approved")
    pool = jobs["somatic"]
    visits = []
    monkeypatch.setattr(quota, "snapshot", lambda c: visits.append(c["region"]))
    monkeypatch.setattr(quota, "assess", lambda *a, **kw: {
        "status": "unknown", "checks": [{"metric": "CPUS", "headroom": None, "requested": 96}],
    })
    with pytest.raises(RuntimeError, match="headroom"):
        pool.spawn({})
    assert visits == ["us-east1"]
    assert "quota CPUS, unknown headroom" in pool.log.read_text()
    assert "cheaper placement quota unknown" in pool.log.read_text()
