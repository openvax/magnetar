"""Exercise the offline workflow views without any backend or credentials."""

import json
from dataclasses import replace

import pytest

from magnetar import Pipeline, save_workflow_spec
from magnetar.cli import main
from magnetar.dispatch import observe_run
from magnetar.operations import estimate, read_status


@pytest.fixture
def spec(tmp_path):
    wf = (
        Pipeline("demo", output_uri=str(tmp_path))
        .stage("first", tool="minimap2", command=("echo", "secret"))
        .stage("second", tool="minimap2", command=("echo", "ok"))
        .stage("join", tool="minimap2", after=("first", "second"), command=("echo", "ok"))
        .build()
    )
    wf.metadata["run_id"] = "example<script>"
    save_workflow_spec(wf, tmp_path / "workflow_spec.json")
    return wf


def test_replay(tmp_path, spec, capsys):
    events = tmp_path / "events.jsonl"
    assert read_status(spec, events)["state"] == "planned"

    def fail(*args):
        emit = args[-1]
        emit("first", "secret", "completed", {"cached": True, "command": "secret"})
        emit("second", None, "failed", None)
        raise RuntimeError("secret")

    with pytest.raises(RuntimeError):
        observe_run(fail, {}, {}, None, 1, tmp_path, spec.metadata["run_id"])
    assert "secret" not in events.read_text()
    with events.open("ab") as f:
        f.write(b'{"state":')
    assert main(["status", str(tmp_path), "--json", "--html"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["state"] == "failed"
    assert [r["state"] for r in data["stages"]] == ["cached", "failed", "blocked"]
    html = (tmp_path / "status.html").read_text()
    assert "&lt;script&gt;" in html and "<script>" not in html and "secret" not in html

    def succeed(*args):
        for key in spec.stage_map():
            args[-1](key, None, "completed", {"peak_rss_mb": 12})

    observe_run(succeed, {}, {}, None, 1, tmp_path, spec.metadata["run_id"])
    assert read_status(spec, events)["state"] == "completed"
    assert read_status(spec, events)["stages"][0]["done"] == 1


def test_price(spec, tmp_path, capsys):
    rates = {"cpu": {"seconds": 1200, "hourly_usd": 6}, "storage_usd": 0, "transfer_usd": 0}
    assert estimate(spec, rates)["total_usd"] == [6, 6]
    serial = replace(spec, runtime=replace(spec.runtime, max_workers=1))
    result = estimate(serial, rates)
    assert result["seconds"] == [3600, 3600]
    assert result["critical_path_seconds"] == [2400, 2400]
    rates["cpu"]["allocation"] = "shared"
    assert estimate(spec, rates)["total_usd"] == [4, 4]
    rates["cpu"]["seconds"] = [600, 1200]
    path = tmp_path / "rates.json"
    path.write_text(json.dumps(rates))
    assert main(["estimate", str(tmp_path), "--rates", str(path), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["total_usd"] == [2, 4]
    assert estimate(spec, {})["total_usd"] is None
    del rates["transfer_usd"]
    assert estimate(spec, rates)["unknown"] == ["transfer_usd"]
    rates["cpu"]["seconds"] = [-1, 0]
    with pytest.raises(ValueError):
        estimate(spec, rates)


def test_scatter(spec):
    scattered = replace(spec.stages[0], scatter_by="chrom", scatter_items=("a", "b", "c"))
    wf = replace(spec, stages=(scattered, *spec.stages[1:]), runtime=replace(spec.runtime, max_workers=2))
    result = estimate(wf, {"cpu": {"seconds": 60, "hourly_usd": 12}})
    assert result["seconds"] == [180, 180]
    assert result["compute_usd"] == [1, 1]


def test_simulation_never_claims_success(tmp_path, spec):
    def simulate(*args):
        for key in spec.stage_map():
            args[-1](key, None, "completed", {"dry_run": True})

    observe_run(simulate, {}, {}, None, 1, tmp_path, spec.metadata["run_id"])
    assert read_status(spec, tmp_path / "events.jsonl")["state"] == "simulated"


@pytest.mark.parametrize(("gpu", "count", "machine", "usd"), [
    ("A100", 4, "a2-highgpu-4g", 5.97),
    ("L4", 8, "g2-standard-96", 3.29),
])
def test_gcp_estimate_with_only_timings(spec, gpu, count, machine, usd, tmp_path, capsys):
    prices = pytest.importorskip("runplz.prices")
    rt = replace(spec.runtime, backend="gcp", gcp_project="demo",
                 gcp_zone="us-east1-b", gcp_boot_disk_type="pd-ssd")
    resources = replace(spec.stages[0].resources, gpu=gpu, min_gpus=count, min_disk_gb=1000)
    stage = replace(spec.stages[0], resources=resources, scatter_by="chrom", scatter_items=("a", "b"))
    wf = replace(spec, stages=(stage,), runtime=rt)
    save_workflow_spec(wf, tmp_path / "workflow_spec.json")
    assert "boot_disk_type='pd-ssd'" in wf.render_runplz()
    timings = {"gpu": {"seconds": [25, 1440]}, "storage_usd": 1, "transfer_usd": 0}
    path = tmp_path / "timings.json"
    path.write_text(json.dumps(timings))
    assert main(["estimate", str(tmp_path), "--rates", str(path), "--json"]) == 0
    result = json.loads(capsys.readouterr().out)
    q = result["runplz_per_call"]["first"]
    assert q["machine"] == machine and q["as_of"] == prices.AS_OF
    assert q["source"] == "bundled" and q["rate_urls"] == list(prices.SOURCES)
    assert q["billable_seconds"] == [60, 1440]
    assert result["total_usd"] == pytest.approx([2 * v + 1 for v in q["allocation_usd"]])
    if prices.AS_OF == "2026-12-18":
        assert round(q["allocation_usd"][1], 2) == usd
    assert estimate(wf, {})["unknown"] == ["first.seconds", "storage_usd", "transfer_usd"]
    unpriced_zone = replace(wf, runtime=replace(rt, gcp_zone="us-east4-a"))
    assert estimate(unpriced_zone, timings)["compute_usd"] is None
    # runplz >= 5.17 resolves boot_disk_type=None to a family-compatible priced disk (e.g. pd-balanced).
    default_boot = replace(wf, runtime=replace(rt, gcp_boot_disk_type=None))
    default_est = estimate(default_boot, timings)
    assert default_est["compute_usd"] is None or default_est["runplz_per_call"]["first"]["hourly_usd"]["boot"] > 0
    timings["gpu"]["hourly_usd"] = 10
    overridden = estimate(wf, timings)
    assert "runplz_per_call" not in overridden and overridden["compute_usd"][1] == 8


def test_decision_trace_replay_and_html_safety(tmp_path, spec):
    from magnetar.operations import render_status, submission_status

    root = tmp_path
    item = {
        "at": "2026-12-20T10:50:03+00:00", "stage": "first", "run_id": spec.metadata["run_id"],
        "decision": "request", "reason": "fits<script>", "zone": "us-central1-a", "machine": "a3-highgpu-2g",
        "provisioning": "flex_start", "input_bytes": 4 << 30, "transfer_usd": 0.08,
        "command": "secret", "uri": "gs://secret", "api_key": "secret",
    }
    path = root / "decisions.jsonl"
    items = [
        {**item, "at": "invalid"}, {**item, "stage": "other"}, {**item, "run_id": "other"},
        {**item, "decision": "old"}, {**item, "decision": "start"}, item,
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in items) + '{"partial":1}')
    report = submission_status(spec, root)
    assert len(report["decisions"]) == 1
    assert "secret" not in json.dumps(report)
    text = render_status(report)
    assert "a3-highgpu-2g us-central1-a flex_start" in text
    assert "4.00 GiB read" in text and "$0.08" in text
    html = render_status(report, dashboard=True, refresh=True)
    assert "Scheduling decisions" in html and "fits&lt;script&gt;" in html
    assert "<script>" not in html and "refresh" in html


def test_actual_scheduler_trace_explains_packing_and_waits(tmp_path, spec):
    from concurrent.futures import Future
    from types import SimpleNamespace

    from magnetar.dispatch import dispatch_ready
    from magnetar.operations import submission_status

    stages = {
        "first": {"resources": {"min_cpu": 2}},
        "second": {"resources": {"min_cpu": 2}},
        "join": {"resources": {"min_cpu": 1}},
    }
    handles = {k: Future() for k in stages}

    def start(key):
        if key == "join":
            # Inspect while the first job is still active.
            try:
                active = submission_status(spec, tmp_path)
                assert active["state"] == "running"
                assert any(d["reason"] == "insufficient CPU" and d["cpu_free"] == 1 for d in active["decisions"])
            finally:
                handles["first"].set_result({})
        if key != "first":
            handles[key].set_result({})
        return handles[key]

    funcs = {k: SimpleNamespace(spawn=lambda k=k: start(k)) for k in stages}
    observe_run(dispatch_ready, stages, funcs, None, 2, tmp_path, spec.metadata["run_id"], limits=(3, None, None))
    data = submission_status(spec, tmp_path)
    assert data["state"] == "completed"
    assert any(r["reason"] == "backfilled available resources" and r["stage"] == "join" for r in data["decisions"])
    assert any(r["reason"] == "worker limit" for r in data["decisions"])


def test_worker_history_and_stage_focus(tmp_path, spec, capsys):
    from magnetar.operations import worker_decision

    run_id = spec.metadata["run_id"]
    record = {
        "task": "unc-loh", "event": "start", "request": {"cpu": 8, "ram": 32, "transfers": 1},
        "observed": {"ram": 90, "devices": {0: 16}}, "device": 0, "vram": 8, "at": 100,
        "arguments": ["secret"],
    }
    row = worker_decision(run_id, "first", record)
    wait = worker_decision(run_id, "first", dict(record, event="wait", at=95, blocked=["gpu", "secret"]))
    other = worker_decision(run_id, "second", dict(record, at=96, task="other-job"))
    bad = dict(record, task="gs://secret")
    with pytest.raises(ValueError):
        worker_decision(run_id, "first", bad)
    trace = tmp_path / "decisions.jsonl"
    trace.write_text("".join(json.dumps(r) + "\n" for r in [row, other, wait]))
    assert "secret" not in trace.read_text()
    assert main(["status", str(tmp_path), "--json", "--html", "--stage", "first"]) == 0
    status = json.loads(capsys.readouterr().out)
    assert status["state"] == "planned" and len(status["stages"]) == 1
    assert [d["reason"] for d in status["decisions"]] == ["unc-loh needs gpu", "unc-loh"]
    assert status["decisions"][1]["device"] == 0
    page = (tmp_path / "status.html").read_text()
    assert 'href="#s0"' in page and "other-job" not in page
    assert "8 GiB VRAM" in page and "90 GiB free" in page
    assert main(["status", str(tmp_path), "--stage", "typo"]) != 0


def test_stage_filter_reports_dependency_names(tmp_path, spec, capsys):
    from magnetar.operations import render_status, submission_status

    row = {
        "run_id": spec.metadata["run_id"], "stage": "join", "at": "2026-10-05T12:00:00Z",
        "decision": "waiting", "reason": "dependencies",
    }
    (tmp_path / "decisions.jsonl").write_text(json.dumps(row) + "\n")
    data = submission_status(spec, tmp_path)
    assert "Needs first, second" in render_status(data, dashboard=True)
    assert main(["status", str(tmp_path), "--stage", "join"]) == 0
    assert "Needs first, second" in capsys.readouterr().out


def test_live_provider_events_then_replay(tmp_path, spec):
    from types import SimpleNamespace

    from magnetar.dispatch import dispatch_ready
    from magnetar.operations import submission_status

    seen = []
    start = {"timestamp": 101.0, "placement_started_at": 101, "allocation": "requested",
             "machine": "a3-highgpu-2g", "zone": "us-central1-a", "provisioning": "flex_start",
             "attempt": 1, "capacity_attempts": 1, "gpu_count": 2, "gpu": "H100",
             "request_valid_for_seconds": 660, "worker_id": "secret", "backend": "gcp"}
    events = [start, {**start, "timestamp": 102.0, "allocation": "pending"}]

    def done():
        if not seen:
            seen.extend(submission_status(spec, tmp_path)["decisions"])
        return True

    def finish():
        events.append({**start, "timestamp": 103.0, "allocation": "rejected", "reason": "capacity"})
        retry = {**start, "zone": "us-central1-b", "timestamp": 104, "placement_started_at": 104, "capacity_attempts": 2}
        alloc = {**retry, "timestamp": 107, "allocation": "allocated"}
        events.extend([retry, alloc, {**alloc, "timestamp": 108}, {**alloc, "timestamp": 109, "teardown": "released"}])
        return {}

    handle = SimpleNamespace(done=done, result=finish, events=lambda *, redact: list(events) if redact else [])
    job = SimpleNamespace(spawn=lambda: handle)
    observe_run(dispatch_ready, {"first": {}}, {"first": job}, None, 1, tmp_path, spec.metadata["run_id"])
    assert any(d["decision"] == "pending" for d in seen)
    replay = submission_status(spec, tmp_path)
    records = [d for d in replay["decisions"] if "machine" in d]
    assert [r["decision"] for r in records] == ["request", "pending", "rejected", "request", "allocated", "teardown"]
    assert records[2]["reason"] == "capacity"
    assert records[4]["elapsed_s"] == 3 and records[4]["placement_attempt"] == 2
    assert records[4]["zone"] == "us-central1-b" and records[4]["queue_limit_s"] == 660
    assert "secret" not in (tmp_path / "decisions.jsonl").read_text()


def test_drain_poll_errors_preserve_first_failure(tmp_path):
    from types import SimpleNamespace

    from magnetar.dispatch import dispatch_ready

    def fail():
        raise ValueError("caller failed")

    def broken(**kw):
        raise RuntimeError("unavailable telemetry")

    def sibling(**kw):
        return [{"timestamp": 101, "teardown": "released", "machine": "gs://hidden", "worker_id": "secret"}]

    a = SimpleNamespace(spawn=lambda: SimpleNamespace(done=lambda: True, events=broken, result=fail))
    b = SimpleNamespace(spawn=lambda: SimpleNamespace(done=lambda: True, events=sibling, result=dict))
    with pytest.raises(ValueError, match="caller failed"):
        observe_run(dispatch_ready, {"a": {}, "b": {}}, {"a": a, "b": b}, None, 2, tmp_path, "test")
    data = (tmp_path / "decisions.jsonl").read_text()
    assert "worker teardown released" in data and "secret" not in data and "hidden" not in data


def test_worker_transfer_trace_uses_verified_size_and_one_clock(tmp_path, spec):
    from magnetar.operations import render_status, submission_status

    def dispatch(stages, functions, cleanup, max_workers, emit):
        emit("first", None, "submitted", None)
        emit("first", None, "completed", {"handoff_metrics": {
            "files": 4, "verified_bytes": 2**30, "bytes_transferred": 2**30 + 17,
            "elapsed_s": 8, "at": 999, "uri": "gs://secret", "version": "123",
            "retries": 1, "peak_concurrency": 3,
        }})

    observe_run(dispatch, {"first": {}}, {}, None, 1, tmp_path, spec.metadata["run_id"])
    data = submission_status(spec, tmp_path)
    event, = data["decisions"]
    assert event["at"].startswith("1970-01-01") and event["bytes_transferred"] == 2**30 + 17
    assert event["retries"] == 1 and event["peak_concurrency"] == 3
    assert "secret" not in (tmp_path / "decisions.jsonl").read_text()
    for html in (True, False):
        view = render_status(data, dashboard=html)
        assert "128.0 MiB/s effective" in view and "1.00 GiB verified" in view
        assert "1,073,741,841 bytes transferred" in view


def test_dispatch_replay_at_time(tmp_path, spec, capsys):
    run = spec.metadata["run_id"]

    def write(path, records):
        with (tmp_path / path).open("w") as stream:
            for seconds, fields in records:
                stamp = f"2026-01-01T00:00:{seconds:02d}Z"
                print(json.dumps({"run_id": run, "at": stamp, **fields}), file=stream)

    write("events.jsonl", [
        (0, {"stage": None, "state": "started", "elapsed_s": 0}),
        (1, {"stage": "first", "state": "submitted", "elapsed_s": 1}),
        (8, {"stage": "first", "state": "failed", "elapsed_s": 8}),
        (9, {"stage": None, "state": "failed", "elapsed_s": 9}),
        (12, {"stage": None, "state": "started", "elapsed_s": 0}),
    ])
    write("decisions.jsonl", [
        (0, {"decision": "start"}),
        (1, {"stage": "first", "decision": "admitted", "reason": "ready"}),
        (2, {"stage": "join", "decision": "waiting", "reason": "dependencies"}),
        (8, {"stage": "first", "decision": "rejected", "reason": "capacity"}),
        (3, {"stage": "first", "decision": "allocated", "reason": "delayed worker event"}),
        (12, {"decision": "start"}),
        (2, {"stage": "second", "decision": "eligible", "reason": "buffered on restart"}),
    ])
    (tmp_path / "submission.json").write_text(json.dumps({
        "state": "completed", "ended_at": "2026-01-01T00:01:00Z", "elapsed_seconds": 48,
    }))
    (tmp_path / "status.html").write_text("live")
    cmd = ["status", str(tmp_path), "--json", "--at"]
    assert main([*cmd, "2025-12-31T19:00:03-05:00", "--html"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["as_of"] == "2026-01-01T00:00:03+00:00"
    assert data["state"] == "running" and data["elapsed_s"] == 3
    assert data["stages"][0]["elapsed_s"] == 2
    assert data["stages"][2]["waiting_for"] == ["first", "second"]
    assert [row["decision"] for row in data["decisions"]] == ["admitted", "waiting", "allocated"]
    assert (tmp_path / "status.html").read_text() == "live"
    page = (tmp_path / "status-at.html").read_text()
    assert "Dispatch replay at " + data["as_of"] in page
    assert "delayed worker event" in page and "capacity" not in page and "refresh" not in page
    assert main([*cmd, "2026-01-01T00:00:11Z", "--stage", "first"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["state"] == "failed" and data["elapsed_s"] == 9
    assert [row["decision"] for row in data["decisions"]] == ["admitted", "allocated", "rejected"]
    assert main([*cmd, "2026-01-01T00:00:13Z"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["state"] == "running" and data["elapsed_s"] == 1
    assert [row["decision"] for row in data["decisions"]] == ["eligible"]
    assert main([*cmd, "2025-01-01T00:00:00Z"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["state"] == "planned" and data["decisions"] == []


def test_dispatch_replay_needs_one_explicit_clock(tmp_path, spec, capsys):
    args = ["status", str(tmp_path), "--at"]
    assert main([*args, "2026-01-01T00:00:00"]) == 2
    assert "--at requires" in capsys.readouterr().err
    with pytest.raises(SystemExit, match="2"):
        main([*args, "2026-01-01T00:00:00Z", "--watch"])
