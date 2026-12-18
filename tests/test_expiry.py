import json
import runpy
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest

from magnetar import Pipeline, save_workflow_spec
from magnetar.cli import main
from magnetar.dispatch import observe_run
from magnetar.expiry import expire
from magnetar.handoff import ReceiptHandoff, plan_handoff


def test_release_two_readers(tmp_path, monkeypatch):
    pytest.importorskip("runplz.storage.retention")
    from runplz import storage
    from runplz.storage import publication

    wf = Pipeline("test", backend="local", output_uri=str(tmp_path))
    wf.stage("source", tool="minimap2", outputs={"data": "data.txt"}, temp_outputs=("data.txt",),
             shell="echo content > {data}")
    for key in ("first", "second"):
        wf.stage(key, tool="minimap2", inputs={"data": "data.txt"}, outputs={"report": key + ".txt"},
                 after=("source",), shell="cat {data} > {report}")
    spec = wf.build()
    spec = replace(spec, metadata={"run_id": "trial"},
                   runtime=replace(spec.runtime, handoff_root="gs://test/work", handoff_grace_seconds=0))
    save_workflow_spec(spec, tmp_path / "workflow_spec.json")
    script = tmp_path / "driver.py"
    script.write_text(spec.render_runplz())
    output = runpy.run_path(str(script))["stage_source"].outputs[0]
    assert output.retention == "ephemeral"
    states = {s.stage_id: s.to_dict() for s in spec.stages}
    plans = plan_handoff(states, spec.runtime.handoff_root, "trial")
    prefix = plans["source"]["prefix"] = "memory://test/runs/trial/work/source"
    monkeypatch.setattr("magnetar.expiry.plan_handoff", lambda *args: plans)
    policy = storage.RetentionProfile("magnetar", {"default": (prefix, 0)})
    root = tmp_path / "worker"
    root.mkdir()
    (root / "data.txt").write_bytes(b"content")
    receipt = storage.publish_outputs(root, [policy.output("default", include=("data.txt",))])
    publication.write_publication_receipt(root / publication.PUBLICATION_RECEIPT_RELPATH, receipt)
    binding = ReceiptHandoff(plans, states)
    binding.commit("source", None, SimpleNamespace(outputs_dir=root))
    assert binding.inputs("first", None) == binding.inputs("second", None)
    nonce = "a" * 32
    binding.save(tmp_path, nonce)
    progress = tmp_path / "submission.json"

    def complete(*args):
        for key in states:
            args[-1](key, None, "completed", {})

    observe_run(complete, states, {}, None, 3, tmp_path, "trial")
    data = {"invocation": nonce, "elapsed_seconds": 3, "ended_at": datetime.now(UTC).isoformat()}
    for status in ("failed", "running", "finalizing"):
        progress.write_text(json.dumps(dict(data, state=status)))
        with pytest.raises(ValueError):
            expire(tmp_path, confirm="trial")
    progress.write_text(json.dumps(dict(data, state="completed", invocation="bad")))
    with pytest.raises(ValueError, match="different invocation"):
        expire(tmp_path, confirm="trial")
    progress.write_text(json.dumps(dict(data, state="completed", ended_at=(datetime.now(UTC)+timedelta(days=1)).isoformat())))
    assert expire(tmp_path, confirm="trial")[0]["reason"] == "grace period"
    progress.write_text(json.dumps(dict(data, state="completed")))
    assert main(["cleanup", str(tmp_path), "--confirm", "other"]) == 2
    assert expire(tmp_path)[0]["eligible_bytes"] == 7
    assert expire(tmp_path, holds=["source"], confirm="trial")[0]["reason"] == "held"
    hold = tmp_path / "HOLD"
    hold.touch()
    assert expire(tmp_path, confirm="trial")[0]["deleted_bytes"] == 0
    hold.unlink()
    assert expire(tmp_path, confirm="trial")[0]["deleted_bytes"] == 7
    assert expire(tmp_path, confirm="trial")[0]["status"] == "absent"
