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
