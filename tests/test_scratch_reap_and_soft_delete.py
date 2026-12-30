"""Regression tests for automatic ephemeral scratch reaping and soft-delete warnings (#316)."""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

from magnetar import Pipeline, save_workflow_spec
from magnetar.cloud import RemoteControllerSpec, build_remote_controller_startup_script
from magnetar.cloud_pipeline import remote, runner
from magnetar.dispatch import observe_run
from magnetar.handoff import ReceiptHandoff, plan_handoff


def test_resolve_scratch_storage_uri_precedence_and_validation():
    """CLI --scratch-storage beats MAGNETAR_SCRATCH_STORAGE, which beats --storage fallback."""
    uri, src = runner.resolve_scratch_storage_uri(
        "gs://results-bucket/exp1",
        "gs://cli-scratch/run1",
        env={"MAGNETAR_SCRATCH_STORAGE": "gs://env-scratch/run1"},
    )
    assert (uri, src) == ("gs://cli-scratch/run1", "cli")

    uri, src = runner.resolve_scratch_storage_uri(
        "gs://results-bucket/exp1",
        None,
        env={"MAGNETAR_SCRATCH_STORAGE": "gs://env-scratch/run1"},
    )
    assert (uri, src) == ("gs://env-scratch/run1", "env")

    uri, src = runner.resolve_scratch_storage_uri(
        "gs://results-bucket/exp1",
        None,
        env={},
    )
    assert (uri, src) == ("gs://results-bucket/exp1", "storage_fallback")

    with pytest.raises(ValueError, match="gs://"):
        runner.resolve_scratch_storage_uri("gs://results-bucket/exp1", "/local/scratch", env={})

    with pytest.raises(ValueError, match="MAGNETAR_SCRATCH_STORAGE"):
        runner.resolve_scratch_storage_uri("gs://results-bucket/exp1", None, env={"MAGNETAR_SCRATCH_STORAGE": "s3://bad"})


def test_format_scratch_soft_delete_warning_distinguishes_fallback_and_explicit():
    """0-day and unknown soft-delete emit no warning; positive retention explains exact fix."""
    assert runner.format_scratch_soft_delete_warning("gs://res/r", "gs://scr/r", 0, source="cli") is None
    assert runner.format_scratch_soft_delete_warning("gs://res/r", "gs://scr/r", None, source="storage_fallback") is None

    fb_warn = runner.format_scratch_soft_delete_warning(
        "gs://magnetar-experiments-us-east1/run1",
        "gs://magnetar-experiments-us-east1/run1",
        604800,
        source="storage_fallback",
    )
    assert fb_warn is not None
    assert "--scratch-storage was omitted" in fb_warn
    assert "7-day (604800s)" in fb_warn
    assert "gs://magnetar-experiments-us-east1" in fb_warn
    assert "MAGNETAR_SCRATCH_STORAGE" in fb_warn

    cli_warn = runner.format_scratch_soft_delete_warning(
        "gs://magnetar-experiments-us-east1/run1",
        "gs://custom-scratch/run1",
        86400,
        source="cli",
    )
    assert cli_warn is not None
    assert "gs://custom-scratch" in cli_warn
    assert "--soft-delete-duration=0d" in cli_warn
    assert "1-day (86400s)" in cli_warn


def test_remote_launcher_forwards_magnetar_scratch_storage_env(monkeypatch, tmp_path: Path):
    """magnetar cloud launch forwards MAGNETAR_SCRATCH_STORAGE to the controller command when CLI flag is omitted."""
    manifest = tmp_path / "patient.yaml"
    manifest.write_text("patient_id: P1\nassays: []\n", encoding="utf-8")
    monkeypatch.setenv("MAGNETAR_SCRATCH_STORAGE", "gs://zero-sd-scratch/p1")
    args = remote.build_parser().parse_args(
        [
            "--manifest",
            str(manifest),
            "--project",
            "demo-project",
            "--subnet",
            "regions/us-east1/subnetworks/default",
            "--storage",
            "gs://results-bucket/p1",
        ]
    )
    cmd = remote.build_cloud_workflow_command(args)
    assert "--scratch-storage gs://zero-sd-scratch/p1" in cmd

    spec, _uploads = remote.build_controller_spec(args)
    assert "--scratch-storage gs://zero-sd-scratch/p1" in spec.workflow_command

    startup = build_remote_controller_startup_script(
        RemoteControllerSpec(
            project="demo-project",
            workflow_command="true",
            gcs_log_uri="gs://results-bucket/p1/console/run/controller.log",
        )
    )
    assert "scratch-cleanup.json" in startup


def test_reap_completed_run_scratch_deletes_verified_ephemeral_objects_and_handles_guards(tmp_path: Path, monkeypatch):
    """End-to-end #316 reaping uses runplz RetentionProfile to delete ephemeral handoffs only after verified completion."""
    pytest.importorskip("runplz.storage.retention")
    from runplz import storage
    from runplz.storage import publication

    wf = Pipeline("reap-test", backend="local", output_uri=str(tmp_path))
    wf.stage(
        "align",
        tool="minimap2",
        outputs={"cram": "align.cram"},
        temp_outputs=("align.cram",),
        shell="echo reads > {cram}",
    )
    wf.stage(
        "rank",
        tool="minimap2",
        inputs={"cram": "align.cram"},
        outputs={"report": "report.yaml"},
        after=("align",),
        shell="cat {cram} > {report}",
    )
    spec = wf.build()
    spec = replace(
        spec,
        metadata={"run_id": "reap-run-01"},
        runtime=replace(spec.runtime, handoff_root="gs://scratch/work", handoff_grace_seconds=0),
    )
    save_workflow_spec(spec, tmp_path / "workflow_spec.json")
    states = {s.stage_id: s.to_dict() for s in spec.stages}
    plans = plan_handoff(states, spec.runtime.handoff_root, "reap-run-01")
    prefix = plans["align"]["prefix"] = "memory://scratch-reap-test/runs/reap-run-01/work/align"
    monkeypatch.setattr("magnetar.expiry.plan_handoff", lambda *args: plans)

    policy = storage.RetentionProfile("magnetar", {"default": (prefix, 0)})
    worker_dir = tmp_path / "worker"
    worker_dir.mkdir()
    payload = b"simulated-cram-payload-bytes"
    (worker_dir / "align.cram").write_bytes(payload)
    receipt = storage.publish_outputs(worker_dir, [policy.output("default", include=("align.cram",))])
    publication.write_publication_receipt(worker_dir / publication.PUBLICATION_RECEIPT_RELPATH, receipt)

    binding = ReceiptHandoff(plans, states)
    binding.commit("align", None, SimpleNamespace(outputs_dir=worker_dir))
    nonce = "b" * 32
    binding.save(tmp_path, nonce)

    def complete(*args):
        for key in states:
            args[-1](key, None, "completed", {})

    observe_run(complete, states, {}, None, 2, tmp_path, "reap-run-01")
    sub_path = tmp_path / "submission.json"

    # 1. Local mode and failed runs never delete scratch.
    sub_path.write_text(
        json.dumps({"invocation": nonce, "state": "failed", "elapsed_seconds": 3, "ended_at": datetime.now(UTC).isoformat()}),
        encoding="utf-8",
    )
    skipped_local = runner.reap_completed_run_scratch(tmp_path, "reap-run-01", handoff_grace_seconds=0, local=True)
    assert skipped_local["status"] == "skipped" and skipped_local["reason"] == "local_mode"
    skipped_failed = runner.reap_completed_run_scratch(tmp_path, "reap-run-01", handoff_grace_seconds=0, local=False)
    assert skipped_failed["status"] == "skipped" and skipped_failed["reason"] == "run_not_completed"

    # 2. Completed run with HOLD preserves scratch cleanly.
    sub_path.write_text(
        json.dumps({"invocation": nonce, "state": "completed", "elapsed_seconds": 3, "ended_at": datetime.now(UTC).isoformat()}),
        encoding="utf-8",
    )
    hold = tmp_path / "HOLD"
    hold.touch()
    held = runner.reap_completed_run_scratch(tmp_path, "reap-run-01", handoff_grace_seconds=0, local=False)
    assert held["status"] == "held" and held["deleted_bytes"] == 0
    hold.unlink()

    # 3. Completed run without HOLD reaps all verified ephemeral bytes and writes scratch-cleanup.json.
    cleaned = runner.reap_completed_run_scratch(tmp_path, "reap-run-01", handoff_grace_seconds=0, local=False)
    assert cleaned["status"] == "cleaned"
    assert cleaned["deleted_bytes"] == len(payload)
    assert cleaned["eligible_bytes"] == len(payload)
    saved = json.loads((tmp_path / "scratch-cleanup.json").read_text(encoding="utf-8"))
    assert saved["status"] == "cleaned" and saved["deleted_bytes"] == len(payload)

    # 4. Transient cleanup failure never raises out of reap_completed_run_scratch.
    def _boom(*_args, **_kwargs):
        raise RuntimeError("transient 503")

    errored = runner.reap_completed_run_scratch(
        tmp_path, "reap-run-01", handoff_grace_seconds=0, local=False, expire_fn=_boom
    )
    assert errored["status"] == "error"
    assert "transient 503" in errored["reason"]
