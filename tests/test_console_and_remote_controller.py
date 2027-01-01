"""Tests for the live progress web console, parallel prebake, and remote GCE controller."""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import urlopen

import pytest

from magnetar import (
    PREBAKE_PROGRESS_SCHEMA,
    Pipeline,
    RemoteControllerHandle,
    RemoteControllerSpec,
    build_remote_controller_command,
    build_remote_controller_startup_script,
    launch_remote_controller,
    load_console_status,
    read_prebake_progress,
    render_html,
    save_workflow_spec,
    serve_dashboard,
)
from magnetar.cli import main as magnetar_cli_main
from magnetar.cloud_pipeline import remote as launch_remote
from magnetar.operations import submission_status

REPO_ROOT = Path(__file__).resolve().parent.parent
PREBAKE_SH = REPO_ROOT / "magnetar" / "cloud_pipeline" / "prebake.sh"


def _make_sample_workflow(tmp_path: Path):
    wf = (
        Pipeline("colo829-demo", output_uri=str(tmp_path), backend="gcp", gpu=True)
        .stage("normal", tool="minimap2", cpu=64, ram_gb=256, timeout=1800, command=("echo", "align-n"), params={"shape": "c3-standard-176-lssd"})
        .stage("somatic", tool="deepsomatic", after=("normal",), cpu=96, ram_gb=360, gpu="G4", min_gpus=2, timeout=2700, command=("echo", "call"), params={"shape": "g4-standard-96"})
        .stage("rank", tool="vaxrank", after=("somatic",), cpu=16, ram_gb=64, timeout=1800, command=("echo", "rank"), params={"shape": "g2-standard-24"})
        .build()
    )
    wf.metadata["run_id"] = "colo829-live-run"
    save_workflow_spec(wf, tmp_path / "workflow_spec.json")
    return wf


def _write_jsonl(path: Path, records: list[dict]) -> None:
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")


def test_prebake_progress_json_jsonl_and_html_card(tmp_path: Path, capsys):
    # 1. Structured JSON snapshot with mixed step statuses.
    prebake_doc = {
        "schema": PREBAKE_PROGRESS_SCHEMA,
        "image": "magnetar-colo829-v49<script>",
        "started_at": "2026-12-21T04:00:00+00:00",
        "updated_at": "2026-12-21T04:05:30+00:00",
        "total_steps": 6,
        "steps": [
            {
                "step_index": 1,
                "total_steps": 6,
                "step_id": "system_bootstrap",
                "label": "System packages & uv bootstrap",
                "status": "done",
                "percent": 100.0,
                "started_at": "2026-12-21T04:00:00+00:00",
                "ended_at": "2026-12-21T04:00:35+00:00",
                "elapsed_s": 35.0,
                "detail": "apt + uv ready",
            },
            {
                "step_index": 2,
                "total_steps": 6,
                "step_id": "parallel_envs",
                "label": "Parallel environments",
                "status": "done",
                "percent": 100.0,
                "started_at": "2026-12-21T04:00:35+00:00",
                "ended_at": "2026-12-21T04:04:15+00:00",
                "elapsed_s": 220.0,
                "detail": "micromamba + venv + Parabricks",
            },
            {
                "step_index": 3,
                "total_steps": 6,
                "step_id": "model_caches",
                "label": "Parallel model & reference caches",
                "status": "running",
                "percent": 60.0,
                "started_at": "2026-12-21T04:04:15+00:00",
                "ended_at": None,
                "elapsed_s": 75.0,
                "detail": "Building VXKMER01 index",
            },
            {
                "step_index": 4,
                "total_steps": 6,
                "step_id": "reference_indexes",
                "label": "GRCh38.d1.vd1 + minimap2",
                "status": "pending",
                "percent": 0.0,
                "started_at": None,
                "ended_at": None,
                "elapsed_s": None,
                "detail": "",
            },
            {
                "step_index": 5,
                "total_steps": 6,
                "step_id": "annotation_caches",
                "label": "GENCODE v49 GTF + pbfusion",
                "status": "skipped",
                "percent": 100.0,
                "started_at": "2026-12-21T04:04:15+00:00",
                "ended_at": "2026-12-21T04:04:16+00:00",
                "elapsed_s": 1.0,
                "detail": "GTF not requested",
            },
            {
                "step_index": 6,
                "total_steps": 6,
                "step_id": "finalize_handoff",
                "label": "Permissions & profile handoff",
                "status": "pending",
                "percent": 0.0,
                "started_at": None,
                "ended_at": None,
                "elapsed_s": None,
                "detail": "",
            },
        ],
    }
    (tmp_path / "prebake-progress.json").write_text(json.dumps(prebake_doc), encoding="utf-8")

    parsed = read_prebake_progress(tmp_path)
    assert parsed is not None
    assert parsed["schema"] == PREBAKE_PROGRESS_SCHEMA
    assert parsed["status"] == "running"
    assert parsed["total_steps"] == 6
    assert parsed["completed_steps"] == 3  # 2 done + 1 skipped
    assert parsed["running_steps"] == 1
    assert parsed["percent"] == pytest.approx(60.0)  # (100+100+60+0+100+0)/6
    assert parsed["elapsed_s"] == pytest.approx(330.0)
    assert [s["status"] for s in parsed["steps"]] == ["done", "done", "running", "pending", "skipped", "pending"]

    # Prebake-only CLI status works before workflow_spec.json exists.
    assert magnetar_cli_main(["status", str(tmp_path), "--html", "--json"]) == 0
    cli_payload = json.loads(capsys.readouterr().out)
    assert cli_payload["prebake"]["completed_steps"] == 3
    html = (tmp_path / "status.html").read_text(encoding="utf-8")
    assert "Prebake progress" in html
    assert "System packages &amp; uv bootstrap" in html
    assert "Building VXKMER01 index" in html
    assert "3/6 steps" in html
    assert "60.0%" in html
    assert "0:03:40" in html  # 220s step timing
    assert "&lt;script&gt;" in html
    assert "<script>" not in html  # static HTML stays 100% script-free

    # 2. Append-only JSONL ingestion (ignoring truncated trailing line) + parent-dir lookup.
    jsonl_dir = tmp_path / "jsonl_run"
    child_dir = jsonl_dir / "run_001"
    child_dir.mkdir(parents=True)
    jsonl_file = jsonl_dir / "prebake-progress.jsonl"
    jsonl_lines = [
        {
            "step_index": 1,
            "total_steps": 2,
            "step_id": "s1",
            "label": "Bootstrap",
            "status": "running",
            "percent": 20,
            "started_at": "2026-12-21T04:00:00Z",
        },
        {
            "step_index": 1,
            "total_steps": 2,
            "step_id": "s1",
            "label": "Bootstrap",
            "status": "done",
            "percent": 100,
            "ended_at": "2026-12-21T04:01:00Z",
        },
        {
            "step_index": 2,
            "total_steps": 2,
            "step_id": "s2",
            "label": "Caches",
            "status": "failed",
            "percent": 40,
            "started_at": "2026-12-21T04:01:00Z",
            "ended_at": "2026-12-21T04:01:30Z",
            "detail": "network timeout",
        },
    ]
    jsonl_file.write_text(
        "".join(json.dumps(r) + "\n" for r in jsonl_lines) + '{"step_id": "truncated',
        encoding="utf-8",
    )
    from_parent = read_prebake_progress(child_dir)
    assert from_parent is not None
    assert from_parent["status"] == "failed"
    assert from_parent["failed_steps"] == 1
    assert from_parent["steps"][0]["elapsed_s"] == pytest.approx(60.0)
    assert from_parent["steps"][1]["elapsed_s"] == pytest.approx(30.0)
    assert from_parent["steps"][1]["detail"] == "network timeout"


def test_dag_progress_bars_cost_cap_eta_and_bottleneck_badges(tmp_path: Path):
    spec = _make_sample_workflow(tmp_path)
    run_id = spec.metadata["run_id"]
    (tmp_path / "budget.json").write_text(
        json.dumps({
            "workers_usd": {"normal": 5.0, "somatic": 14.0, "rank": 2.0},
            "prior_usd": 1.5,
            "planned_upper_usd": 47.5,
            "limit_usd": 100.0,
        }),
        encoding="utf-8",
    )
    _write_jsonl(
        tmp_path / "events.jsonl",
        [
            {"run_id": run_id, "stage": None, "shard": None, "state": "started", "at": "2026-12-21T04:00:00+00:00", "elapsed_s": 0.0},
            {"run_id": run_id, "stage": "normal", "shard": None, "state": "submitted", "at": "2026-12-21T04:00:05+00:00", "elapsed_s": 5.0},
            {"run_id": run_id, "stage": "normal", "shard": None, "state": "completed", "at": "2026-12-21T04:10:05+00:00", "elapsed_s": 605.0},
            {"run_id": run_id, "stage": "somatic", "shard": None, "state": "submitted", "at": "2026-12-21T04:10:10+00:00", "elapsed_s": 610.0},
        ],
    )
    _write_jsonl(
        tmp_path / "decisions.jsonl",
        [
            {"run_id": run_id, "decision": "start", "at": "2026-12-21T04:00:00+00:00"},
            {
                "run_id": run_id,
                "stage": "normal",
                "decision": "allocated",
                "reason": "worker allocated",
                "machine": "c3-standard-176-lssd",
                "zone": "us-east1-b",
                "at": "2026-12-21T04:00:06+00:00",
            },
            {
                "run_id": run_id,
                "stage": "somatic",
                "decision": "allocated",
                "reason": "worker allocated",
                "machine": "g4-standard-96",
                "zone": "us-east1-b",
                "at": "2026-12-21T04:10:15+00:00",
            },
            {
                "run_id": run_id,
                "stage": "somatic",
                "decision": "task started",
                "reason": "germline",
                "at": "2026-12-21T04:10:25+00:00",
            },
            {
                "run_id": run_id,
                "stage": "somatic",
                "decision": "task released",
                "reason": "germline",
                "at": "2026-12-21T04:10:39+00:00",
            },
            {
                "run_id": run_id,
                "stage": "somatic",
                "decision": "task started",
                "reason": "deepsomatic",
                "at": "2026-12-21T04:10:40+00:00",
            },
            {
                "run_id": run_id,
                "stage": "somatic",
                "decision": "telemetry",
                "reason": "deepsomatic",
                "cpu_percent": 94.5,
                "gpu_percent": 18.0,
                "ram_gib": 180.0,
                "at": "2026-12-21T04:15:00+00:00",
            },
            {
                "run_id": run_id,
                "stage": "rank",
                "decision": "waiting",
                "reason": "dependencies",
                "at": "2026-12-21T04:00:01+00:00",
            },
        ],
    )
    from datetime import UTC, datetime

    as_of = datetime(2026, 12, 21, 4, 20, 10, tzinfo=UTC)
    data = submission_status(spec, tmp_path, at=as_of)

    stages_by_id = {s["stage"]: s for s in data["stages"]}
    assert stages_by_id["normal"]["phase"] == "done"
    assert stages_by_id["normal"]["progress_pct"] == 100.0
    assert stages_by_id["somatic"]["phase"] == "computing"
    assert 30.0 < stages_by_id["somatic"]["progress_pct"] < 90.0
    assert stages_by_id["somatic"]["telemetry"]["cpu_percent"] == 94.5
    assert stages_by_id["somatic"]["telemetry"]["gpu_percent"] == 18.0
    assert stages_by_id["somatic"]["telemetry"]["ram_percent"] == 50.0
    assert any(a["kind"] == "cpu_saturated_gpu" for a in stages_by_id["somatic"]["alerts"])
    assert stages_by_id["rank"]["phase"] == "waiting"
    assert stages_by_id["rank"]["waiting_for"] == ["somatic"]

    assert data["summary"]["completed_stages"] == 1
    assert data["summary"]["running_stages"] == 1
    assert data["summary"]["waiting_stages"] == 1
    assert 30.0 < data["summary"]["weighted_percent"] < 80.0
    assert data["summary"]["eta_s"] is not None and data["summary"]["eta_s"] > 0
    assert data["budget"] is not None
    assert data["budget"]["limit_usd"] == 100.0
    assert data["budget"]["estimated_usd"] > 1.5

    # Static HTML rendering: rich progress bars, phase pills, cost bar, ETA, telemetry mini-bars, alert badges, ZERO JS.
    html = render_html(data)
    assert "Overall run progress" in html
    assert "Live cost vs budget" in html
    assert "$100.00 budget" in html
    assert "Estimated remaining (ETA)" in html
    assert "CPU-saturated GPU" in html
    assert "94.5%" in html and "18.0%" in html and "180/360G" in html
    for phase in ("provisioning", "staging", "computing", "verifying", "done"):
        assert f">{phase}<" in html
    assert "<script>" not in html

    # Live mode HTML rendering: includes client-side /api/status.json fetch without meta-refresh flicker.
    live_html = render_html(data, live_api="/api/status.json")
    assert '"/api/status.json"' in live_html
    assert "<script>" in live_html
    assert 'http-equiv="refresh"' not in live_html


def test_serve_dashboard_live_endpoints_updates_and_publisher(tmp_path: Path):
    spec = _make_sample_workflow(tmp_path)
    run_id = spec.metadata["run_id"]
    prebake_path = tmp_path / "prebake-progress.json"
    prebake_path.write_text(
        json.dumps({
            "schema": PREBAKE_PROGRESS_SCHEMA,
            "total_steps": 2,
            "steps": [
                {"step_index": 1, "total_steps": 2, "step_id": "s1", "label": "System", "status": "done", "percent": 100},
                {"step_index": 2, "total_steps": 2, "step_id": "s2", "label": "Envs", "status": "running", "percent": 30},
            ],
        }),
        encoding="utf-8",
    )
    _write_jsonl(
        tmp_path / "decisions.jsonl",
        [{"run_id": run_id, "decision": "start", "at": "2026-12-21T04:00:00+00:00"}],
    )
    publish_dir = tmp_path / "published_console"

    srv = serve_dashboard(
        tmp_path,
        host="127.0.0.1",
        port=0,
        publish_uri=publish_dir,
        publish_interval_s=0.1,
        blocking=False,
    )
    assert not isinstance(srv, int)
    try:
        assert srv.port > 0
        # 1. GET /healthz
        with urlopen(f"{srv.url}/healthz", timeout=3) as resp:
            assert resp.status == 200
            assert json.loads(resp.read().decode("utf-8")) == {"ok": True}

        # 2. GET /
        with urlopen(f"{srv.url}/", timeout=3) as resp:
            assert resp.status == 200
            body = resp.read().decode("utf-8")
            assert "Prebake progress" in body
            assert "Overall run progress" in body
            assert '"/api/status.json"' in body

        # 3. GET /api/status.json initial state
        with urlopen(f"{srv.url}/api/status.json", timeout=3) as resp:
            assert resp.status == 200
            snap1 = json.loads(resp.read().decode("utf-8"))
            assert snap1["prebake"]["percent"] == pytest.approx(65.0)
            assert snap1["alerts"] == []

        # 4. Mutate prebake-progress.json and decisions.jsonl on disk -> live updates appear immediately!
        prebake_path.write_text(
            json.dumps({
                "schema": PREBAKE_PROGRESS_SCHEMA,
                "total_steps": 2,
                "steps": [
                    {"step_index": 1, "total_steps": 2, "step_id": "s1", "label": "System", "status": "done", "percent": 100},
                    {"step_index": 2, "total_steps": 2, "step_id": "s2", "label": "Envs", "status": "done", "percent": 100},
                ],
            }),
            encoding="utf-8",
        )
        with (tmp_path / "decisions.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(
                json.dumps({
                    "run_id": run_id,
                    "stage": "somatic",
                    "decision": "telemetry",
                    "reason": "deepsomatic",
                    "cpu_percent": 96.0,
                    "gpu_percent": 10.0,
                    "at": "2026-12-21T04:05:00+00:00",
                })
                + "\n"
            )

        with urlopen(f"{srv.url}/api/status.json", timeout=3) as resp:
            snap2 = json.loads(resp.read().decode("utf-8"))
            assert snap2["prebake"]["status"] == "done"
            assert snap2["prebake"]["percent"] == pytest.approx(100.0)
            assert any(a["kind"] == "cpu_saturated_gpu" for a in snap2["alerts"])
            assert snap2["telemetry"]["somatic"]["cpu_percent"] == 96.0

        # 5. Unknown path -> 404
        with pytest.raises(HTTPError) as err:
            urlopen(f"{srv.url}/unknown-endpoint", timeout=3)
        assert err.value.code == 404

        # 6. Background publisher writes index.html (static) + status.json to publish_dir.
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            if (publish_dir / "index.html").is_file() and (publish_dir / "status.json").is_file():
                break
            time.sleep(0.05)
        assert (publish_dir / "index.html").is_file()
        assert (publish_dir / "status.json").is_file()
        assert "<script>" not in (publish_dir / "index.html").read_text(encoding="utf-8")
        pub_json = json.loads((publish_dir / "status.json").read_text(encoding="utf-8"))
        assert pub_json["run_id"] == run_id
    finally:
        srv.close()


def test_console_discovers_child_run_directory_alongside_parent_prebake(tmp_path: Path):
    (tmp_path / "prebake-progress.json").write_text(
        json.dumps({
            "total_steps": 1,
            "steps": [{"step_index": 1, "total_steps": 1, "step_id": "s1", "label": "Done", "status": "done", "percent": 100}],
        }),
        encoding="utf-8",
    )
    # Before workflow starts: prebake-only snapshot.
    before = load_console_status(tmp_path, allow_empty=True)
    assert before["stages"] == []
    assert before["prebake"]["status"] == "done"

    # Once benchmark creates a dated child run dir, console automatically surfaces BOTH DAG & parent prebake!
    child = tmp_path / "20261221-040000-pacbio-full-colo829"
    child.mkdir()
    _make_sample_workflow(child)
    after = load_console_status(tmp_path, allow_empty=True)
    assert after["run_id"] == "colo829-live-run"
    assert len(after["stages"]) == 3
    assert after["prebake"]["status"] == "done"


def test_remote_controller_spec_command_startup_and_safety_guards(tmp_path: Path):
    spec = RemoteControllerSpec(
        project="openvax-prod",
        zone="us-east1-b",
        subnet="private-us-east1",
        instance_name="magnetar-ctrl-colo829",
        workflow_command="python -m magnetar.cloud_pipeline.runner full --directory \"$MAGNETAR_CONTROLLER_RUN_DIR\"",
        gcs_console_uri="gs://openvax-runs/console/colo829",
        gcs_log_uri="gs://openvax-runs/console/colo829/controller.log",
        env={"PULL_PARABRICKS": "1"},
        labels={"cohort": "colo829"},
    )
    assert spec.machine_type == "e2-standard-4"
    assert spec.scopes == "cloud-platform"
    assert spec.no_address is True
    assert spec.console_port == 8765

    script = build_remote_controller_startup_script(spec)
    assert "set -euo pipefail" in script
    assert 'ssh-keygen -q -t rsa -b 2048 -N "" -f "$HOME/.ssh/google_compute_engine"' in script
    assert "gcloud compute os-login ssh-keys add" in script
    assert "--project=openvax-prod" in script
    assert "--ttl=21600s" in script
    assert script.index("os-login ssh-keys add") < script.index(spec.workflow_command)
    assert "magnetar\" status \"$RUN_DIR\" --serve --host 127.0.0.1 --port \"$CONSOLE_PORT\"" in script
    assert "--publish-uri gs://openvax-runs/console/colo829" in script
    assert "export PULL_PARABRICKS=1" in script
    assert "gcloud compute instances delete" in script
    # Startup script itself must pass bash syntax validation!
    script_file = tmp_path / "startup.sh"
    script_file.write_text(script, encoding="utf-8")
    subprocess.run(["bash", "-n", str(script_file)], check=True)

    cmd = build_remote_controller_command(spec, startup_script_path=script_file)
    assert cmd[:5] == ["gcloud", "compute", "instances", "create", "magnetar-ctrl-colo829"]
    assert "--project=openvax-prod" in cmd
    assert "--zone=us-east1-b" in cmd
    assert "--machine-type=e2-standard-4" in cmd
    assert "--scopes=cloud-platform" in cmd
    assert "--no-address" in cmd
    assert "--max-run-duration=14400s" in cmd
    assert "--instance-termination-action=DELETE" in cmd
    assert "--boot-disk-auto-delete" in cmd
    assert "--subnet=private-us-east1" in cmd
    assert "--labels=cohort=colo829,magnetar-role=controller" in cmd
    assert f"--metadata-from-file=startup-script={script_file}" in cmd

    # Dry-run handle verification (zero gcloud execution).
    handle = launch_remote_controller(spec, dry_run=True, script_dir=tmp_path / "scripts")
    assert isinstance(handle, RemoteControllerHandle)
    assert handle.dry_run is True
    assert handle.instance_name == "magnetar-ctrl-colo829"
    assert handle.zone == "us-east1-b"
    assert handle.project == "openvax-prod"
    assert handle.console_url == "http://127.0.0.1:8765"
    assert handle.ssh_tunnel_command == (
        "gcloud compute ssh magnetar-ctrl-colo829 --project=openvax-prod --zone=us-east1-b "
        "--tunnel-through-iap -- -L 8765:localhost:8765"
    )
    assert "--tunnel-through-iap" in handle.log_command
    assert handle.gcs_console_uri == "gs://openvax-runs/console/colo829"
    assert (tmp_path / "scripts" / "magnetar-ctrl-colo829.startup.sh").is_file()

    # Non-dry-run invokes runner exactly once with gcloud command.
    called: list[list[str]] = []
    live_handle = launch_remote_controller(spec, dry_run=False, runner=lambda argv, **kw: called.append(list(argv)))
    assert live_handle.dry_run is False
    assert len(called) == 1 and called[0][:4] == ["gcloud", "compute", "instances", "create"]

    # Safety guards: invalid machine types (including accidental GPU VMs) and lifetimes fail closed.
    for bad_machine in ("", "E2-STANDARD-4", "bad machine", "a3-highgpu-2g", "g4-standard-192", "g2-standard-96", "a2-highgpu-4g"):
        with pytest.raises(ValueError, match="machine_type"):
            RemoteControllerSpec(project="openvax-prod", workflow_command="echo hi", machine_type=bad_machine)
    for bad_lifetime in (0, -60, 120, 25 * 3600, True):
        with pytest.raises(ValueError, match="max_run_duration_seconds"):
            RemoteControllerSpec(project="openvax-prod", workflow_command="echo hi", max_run_duration_seconds=bad_lifetime)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="console_port"):
        RemoteControllerSpec(project="openvax-prod", workflow_command="echo hi", console_port=80)
    with pytest.raises(ValueError, match="boot_disk_gb"):
        RemoteControllerSpec(project="openvax-prod", workflow_command="echo hi", boot_disk_gb=5)
    with pytest.raises(ValueError, match="gcs_console_uri"):
        RemoteControllerSpec(project="openvax-prod", workflow_command="echo hi", gcs_console_uri="s3://wrong/bucket")
    with pytest.raises(ValueError, match="remote_run_dir"):
        RemoteControllerSpec(project="openvax-prod", workflow_command="echo hi", remote_run_dir="relative/path")


def test_colo829_launch_remote_cli_dry_run(tmp_path: Path, capsys):
    rc = launch_remote.main([
        "--manifest", "benchmarks/colo829-gdc-v49.yaml",
        "--project", "openvax-prod",
        "--subnet", "private-us-east1",
        "--storage", "gs://openvax-colo829/runs",
        "--zone", "us-east1-b",
        "--controller-name", "colo829-ctrl-test",
        "--reuse-rna-reads",
        "--controller-max-hours", "3",
        "--remote-subnet", "private-us-central1",
        "--script-dir", str(tmp_path),
        "--dry-run",
        "--json",
    ])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    handle = payload["handle"]
    cmd = handle["gcloud_create_command"]
    assert handle["instance_name"] == "colo829-ctrl-test"
    assert handle["console_url"] == "http://127.0.0.1:8765"
    assert "--tunnel-through-iap -- -L 8765:localhost:8765" in handle["ssh_tunnel_command"]
    assert handle["gcs_console_uri"] == "gs://openvax-colo829/runs/console/colo829-ctrl-test"
    assert "--scopes=cloud-platform" in cmd
    assert "--no-address" in cmd
    assert "--max-run-duration=10800s" in cmd
    assert "--instance-termination-action=DELETE" in cmd
    assert "--boot-disk-auto-delete" in cmd
    assert any("magnetar-role=controller" in tok and "magnetar-workflow=colo829" in tok for tok in cmd)
    assert "magnetar.cloud_pipeline.runner" in payload["startup_script"]
    assert "--colocate-dna-region" not in payload["startup_script"]
    assert "--g4-provisioning" not in payload["startup_script"]
    assert "--h100-provisioning" not in payload["startup_script"]
    assert "--preferred-gpu" not in payload["startup_script"]
    assert "--provisioning" not in payload["startup_script"]
    assert "--internal-ssh" in payload["startup_script"]
    assert "--reuse-rna-reads" in payload["startup_script"]
    assert "rsync openssh-client" in payload["startup_script"]

    # Verify gcp_sites_for_stage propagates internal_ssh -> iap_tunnel=False on both home and remote sites.
    from types import SimpleNamespace

    from magnetar.cloud_pipeline import runner as colo_benchmark

    sites_internal = colo_benchmark.gcp_sites_for_stage(
        "somatic_shard_00",
        SimpleNamespace(
            project="openvax-prod",
            zone="us-east1-b",
            subnet="private-us-east1",
            remote_subnet="private-us-central1",
            pipeline_profile="fast",
            internal_ssh=True,
        ),
    )
    assert len(sites_internal) == 2
    assert all(site.iap_tunnel is False for site in sites_internal)
    sites_default = colo_benchmark.gcp_sites_for_stage(
        "normal",
        SimpleNamespace(project="openvax-prod", zone="us-east1-b", subnet="private-us-east1"),
    )
    assert all(site.iap_tunnel is True for site in sites_default)
    assert "google-crc32c==1.9.1" in payload["startup_script"]
    assert "--serve --host 127.0.0.1 --port \"$CONSOLE_PORT\"" in payload["startup_script"]
    subprocess.run(["bash", "-n", str(tmp_path / "colo829-ctrl-test.startup.sh")], check=True)

    # Local --baked-env and --fixture-receipt are planned for GCS staging and downloaded inside $RUN_DIR/inputs/.
    local_baked = tmp_path / "baked-env.json"
    local_baked.write_text('{"image_project": "openvax-prod"}\n', encoding="utf-8")
    local_receipt = tmp_path / "submission.json"
    local_receipt.write_text('{"state": "completed"}\n', encoding="utf-8")
    assert launch_remote.main([
        "--manifest", "benchmarks/colo829-gdc-v49.yaml",
        "--project", "openvax-prod",
        "--subnet", "private-us-east1",
        "--storage", "gs://openvax-colo829/runs",
        "--controller-name", "colo829-ctrl-staged",
        "--baked-env", str(local_baked),
        "--fixture-receipt", str(local_receipt),
        "--provisioning", "spot",
        "--dry-run",
        "--json",
    ]) == 0
    staged_payload = json.loads(capsys.readouterr().out)
    staged_script = staged_payload["startup_script"]
    assert 'gcloud storage cp gs://openvax-colo829/runs/console/colo829-ctrl-staged/inputs/baked-env.json "$RUN_DIR/inputs/baked-env.json"' in staged_script
    assert 'gcloud storage cp gs://openvax-colo829/runs/console/colo829-ctrl-staged/inputs/fixture-receipt.json "$RUN_DIR/inputs/fixture-receipt.json"' in staged_script
    assert '--baked-env "$MAGNETAR_CONTROLLER_RUN_DIR/inputs/baked-env.json"' in staged_script
    assert '--fixture-receipt "$MAGNETAR_CONTROLLER_RUN_DIR/inputs/fixture-receipt.json"' in staged_script
    assert "--provisioning spot" in staged_script
    assert "--stream-reads" not in staged_script
    staged_file = tmp_path / "staged.startup.sh"
    staged_file.write_text(staged_script, encoding="utf-8")
    subprocess.run(["bash", "-n", str(staged_file)], check=True)

    # Human summary output also succeeds cleanly (both directly and through `magnetar cloud launch`).
    assert launch_remote.main([
        "--manifest", "benchmarks/colo829-gdc-v49.yaml",
        "--project", "openvax-prod",
        "--subnet", "private-us-east1",
        "--storage", "gs://openvax-colo829/runs",
        "--dry-run",
    ]) == 0
    summary = capsys.readouterr().out
    assert "SSH tunnel (IAP)" in summary and "http://127.0.0.1:8765" in summary
    assert magnetar_cli_main([
        "cloud", "launch",
        "--manifest", "benchmarks/colo829-gdc-v49.yaml",
        "--project", "openvax-prod",
        "--subnet", "private-us-east1",
        "--storage", "gs://openvax-colo829/runs",
        "--dry-run",
    ]) == 0
    assert "SSH tunnel (IAP)" in capsys.readouterr().out

    # Guard against accidental GPU controller or excessive lifetime via CLI.
    with pytest.raises(SystemExit) as bad_gpu:
        launch_remote.main([
            "--manifest", "benchmarks/colo829-gdc-v49.yaml",
            "--project", "openvax-prod",
            "--subnet", "private-us-east1",
            "--storage", "gs://openvax-colo829/runs",
            "--controller-machine-type", "g4-standard-192",
            "--dry-run",
        ])
    assert bad_gpu.value.code == 2

    with pytest.raises(SystemExit) as bad_hours:
        launch_remote.main([
            "--manifest", "benchmarks/colo829-gdc-v49.yaml",
            "--project", "openvax-prod",
            "--subnet", "private-us-east1",
            "--storage", "gs://openvax-colo829/runs",
            "--controller-max-hours", "48",
            "--dry-run",
        ])
    assert bad_hours.value.code == 2


def test_validate_gcp_subnet_preflight_catches_missing_and_mismatched_subnets(monkeypatch):
    from types import SimpleNamespace

    from magnetar import list_gcp_region_subnets, validate_gcp_subnet

    calls: list[list[str]] = []

    def fake_ok(argv, **kwargs):
        calls.append(list(argv))
        return SimpleNamespace(returncode=0, stdout="https://compute.googleapis.com/.../magnetar-ds-b96abc4906\n", stderr="")

    assert (
        validate_gcp_subnet(
            "demo-proj",
            "us-central1",
            "projects/demo-proj/regions/us-central1/subnetworks/magnetar-ds-b96abc4906",
            role="--remote-subnet",
            runner=fake_ok,
        )
        == "magnetar-ds-b96abc4906"
    )
    assert calls[0][:5] == ["gcloud", "compute", "networks", "subnets", "describe"]
    assert "magnetar-ds-b96abc4906" in calls[0]
    assert "--region=us-central1" in calls[0]

    # Explicit regional URI mismatch fails immediately without calling gcloud.
    calls.clear()
    with pytest.raises(ValueError, match="us-central1.*does not match expected region 'us-east1'"):
        validate_gcp_subnet(
            "demo-proj",
            "us-east1",
            "projects/demo-proj/regions/us-central1/subnetworks/magnetar-ds-b96abc4906",
            role="--subnet",
            runner=fake_ok,
        )
    assert calls == []

    # 404 from gcloud fails loudly and includes available subnets in the target region (#337).
    def fake_missing(argv, **kwargs):
        calls.append(list(argv))
        if argv[4] == "describe":
            return SimpleNamespace(
                returncode=1,
                stdout="",
                stderr="ERROR: (gcloud.compute.networks.subnets.describe) Could not fetch resource: The resource was not found",
            )
        return SimpleNamespace(
            returncode=0,
            stdout="parakeet-bench-us-central1\nmagnetar-ds-b96abc4906\n",
            stderr="",
        )

    assert list_gcp_region_subnets("demo-proj", "us-central1", runner=fake_missing) == (
        "magnetar-ds-b96abc4906",
        "parakeet-bench-us-central1",
    )
    with pytest.raises(ValueError, match="magnetar-ds-b96abc4906, parakeet-bench-us-central1"):
        validate_gcp_subnet(
            "demo-proj",
            "us-central1",
            "projects/demo-proj/regions/us-central1/subnetworks/wrong-name",
            role="--remote-subnet",
            runner=fake_missing,
        )

    # Restricted IAM / missing gcloud warns and falls through without blocking restricted SAs.
    def fake_denied(argv, **kwargs):
        return SimpleNamespace(returncode=1, stdout="", stderr="ERROR: PERMISSION_DENIED")

    assert validate_gcp_subnet("demo-proj", "us-east1", "private-us-east1", runner=fake_denied) == "private-us-east1"

    # magnetar cloud launch rejects a nonexistent --remote-subnet BEFORE staging inputs or booting controller VM.
    staged: list[str] = []
    monkeypatch.setattr(launch_remote.subprocess, "run", lambda argv, **kw: staged.append(" ".join(map(str, argv))))
    monkeypatch.setattr(
        launch_remote,
        "validate_gcp_subnet",
        lambda project, region, subnet, *, role="--subnet": (
            (_ for _ in ()).throw(ValueError(f"{role} subnetwork 'wrong' does not exist"))
            if role == "--remote-subnet"
            else "private-us-east1"
        ),
    )
    with pytest.raises(SystemExit) as bad_remote:
        launch_remote.main([
            "--manifest", "gs://openvax-colo829/manifest.yaml",
            "--project", "demo-proj",
            "--subnet", "private-us-east1",
            "--remote-subnet", "projects/demo-proj/regions/us-central1/subnetworks/wrong",
            "--storage", "gs://openvax-colo829/runs",
        ])
    assert bad_remote.value.code == 2
    assert staged == []


def test_prebake_script_syntax_pins_parallelism_and_progress_helper(tmp_path: Path):
    # 1. Valid bash syntax.
    subprocess.run(["bash", "-n", str(PREBAKE_SH)], check=True)

    text = PREBAKE_SH.read_text(encoding="utf-8")
    # 2. Preserves strict mode, system Python 3.12 venv, exact verified package pins, and diagnostic trap.
    assert "set -euo pipefail" in text
    assert '/usr/bin/python3 -m venv "$VENV_DIR"' in text
    assert "BAKE_DIAG_GCS_URI" in text
    assert "PREBAKE_PROGRESS_FILE" in text
    assert "PREBAKE_PROGRESS_GCS_URI" in text
    assert "PYENSEMBL_CACHE_GCS_URI" in text
    from magnetar.cloud_pipeline import pins

    for spec in pins.worker_pip_specs():
        assert spec in text, f"prebake.sh missing pin {spec} from magnetar.cloud_pipeline.pins"
    for marker in (
        "nvcr.io/nvidia/clara/clara-parabricks:4.8.0-1@sha256:44206e2b522e87370c1107c774f52c5859af9b8f3408aa7232de4bbe3c24953c",
        'SPEARFISH_VERSION="0.5.1"',
        'ISOBATH_VERSION="0.5.0"',
        "sa_stream_fix.c",
    ):
        assert marker in text
    # 3. Parallelized steps + uv with pip fallback + split-thread minimap2 indexing + COMBINE-lab Rust tools.
    assert "uv pip install" in text and 'bin/pip" install' in text
    assert "PID_MAMBA=" in text and "PID_VENV=" in text and "PID_PARABRICKS=" in text and "PID_COMBINE_LAB=" in text
    assert "PID_MHCFLURRY=" in text and "PID_PYENSEMBL=" in text
    assert "PID_MMI_HIFI=" in text and "PID_MMI_SPLICE=" in text
    assert "-x map-hifi -d" in text and "-x splice:hq -d" in text

    # 4. Exercise emit_prebake_progress() directly in bash and ingest its JSON with read_prebake_progress()!
    marker = "# Initialize all 6 steps"
    helper_only = text.split(marker, 1)[0]
    harness = tmp_path / "run_helper.sh"
    progress_file = tmp_path / "prebake-progress.json"
    harness.write_text(
        helper_only
        + "\n"
        + "trap - EXIT\n"
        + 'emit_prebake_progress 0 "__init__" "Init" "pending" 0 "init"\n'
        + 'emit_prebake_progress 1 "system_bootstrap" "System packages & uv bootstrap" "done" 100 "uv ready"\n'
        + 'emit_prebake_progress 2 "parallel_envs" "Parallel environments" "running" 50 "venv done"\n',
        encoding="utf-8",
    )
    subprocess.run(
        ["bash", str(harness)],
        env={
            "PATH": "/usr/bin:/bin:/usr/local/bin",
            "PREBAKE_PROGRESS_FILE": str(progress_file),
            "PREBAKE_IMAGE_NAME": "magnetar-test-image",
        },
        check=True,
    )
    parsed = read_prebake_progress(tmp_path)
    assert parsed is not None
    assert parsed["image"] == "magnetar-test-image"
    assert parsed["total_steps"] == 6
    assert parsed["completed_steps"] == 1
    assert parsed["running_steps"] == 1
    assert parsed["status"] == "running"
    assert parsed["percent"] == pytest.approx(25.0)  # (100 + 50 + 0*4) / 6
    assert parsed["steps"][0]["detail"] == "uv ready"
    assert parsed["steps"][1]["status"] == "running"
    html = render_html({"run_id": "prebake-test", "state": "running", "elapsed_s": 5.0, "stages": [], "prebake": parsed})
    assert "magnetar-test-image" in html and "25.0%" in html
