"""Exercise runplz publication, verified reads and scheduling without provisioning GPUs."""

import json
import time
import uuid
from argparse import Namespace
from concurrent.futures import Future
from dataclasses import replace
from datetime import UTC, datetime
from types import SimpleNamespace

import pytest

from magnetar.dispatch import dispatch_ready, observe_run
from magnetar.expiry import expire
from magnetar.handoff import fetch_handoff


@pytest.fixture
def recipe(tmp_path):
    pytest.importorskip("runplz", minversion="5.10.0")
    from magnetar.cloud_pipeline import runner as b

    args = Namespace(
        mode="plan", project="example", subnet="example", storage="gs://example/data",
        zone="us-east1-d", accelerator="T4",
    )
    roles = (*b.ALIGN, "germline", "somatic", "phase", "evidence", "rank")
    spec = b.build(tmp_path, roles, args, {"run_id": "example"})
    stages = {s.stage_id: s.to_dict() for s in spec.stages}
    return b, args, spec, stages


@pytest.mark.parametrize("case", ["SV", "summary", "index only", "scatter", "retry", "other tool", "serial", "local"])
def test_ineligible_edge_uses_only_final_publication(recipe, case):
    b, args, spec, stages = recipe
    rank = stages["evidence"]
    if case == "SV":
        rank["inputs"]["variants"] = "sv.vcf.gz"
    elif case == "summary":
        rank["file_lists"]["stats"] = ["phase.tsv"]
    elif case == "index only":
        del rank["inputs"]["phased.vcf.gz"]
    elif case == "scatter":
        rank.update(scatter_by="sample", scatter_items=["case"])
    elif case == "retry":
        stages["phase"]["retries"] = 1
    elif case == "other tool":
        rank["tool"] = "unknown"
    elif case == "serial":
        spec = replace(spec, runtime=replace(spec.runtime, max_workers=1))
    else:
        spec = replace(spec, runtime=replace(spec.runtime, backend="local"))
    plans = b.handoffs(stages, spec, args)
    assert "checkpoint" not in plans["phase"]
    assert "evidence" in plans["phase"]["files"]


@pytest.fixture
def checkpoint(recipe, tmp_path):
    b, args, spec, stages = recipe
    plans = b.handoffs(stages, spec, args)
    phase = plans["phase"]
    assert phase["files"]["evidence"]["None"] == list(b.worker.PHASE_INPUTS)
    assert phase["checkpoint"]["attempt_id"] != b.handoffs(stages, spec, args)["phase"]["checkpoint"]["attempt_id"]
    assert "sv.vcf.gz" in stages["phase"]["outputs"].values()
    assert "sv.vcf.gz" not in stages["evidence"]["inputs"]
    b.prepare_code(tmp_path / "code")
    data = {"ref": {"uri": "gs://example/ref", "version": "12", "size": 16}}
    b.bind(tmp_path / "code", spec, spec.stage_map()["phase"], args, data, plans)
    assert phase["checkpoint"]["attempt_id"] in (tmp_path / "code/job_phase.py").read_text()
    assert json.loads((tmp_path / "phase.plan.json").read_text())["checkpoint"] == {
        "consumer": "evidence", "files": list(b.worker.PHASE_INPUTS),
    }
    # Use runplz's versioned in-memory provider for all storage calls.
    plans["evidence"]["prefix"] = "memory://example/ranking"
    phase["prefix"] = "memory://example/result/" + uuid.uuid4().hex
    phase["checkpoint"]["prefix"] = "memory://example/scratch"
    root = tmp_path / "worker"
    root.mkdir()
    for name in b.worker.PHASE_INPUTS:
        (root / name).write_text(name)
    (root / "phase.tsv").write_text("summary")
    driver = b.Delivery(tmp_path, plans, stages, False)
    return b, root, phase, driver


def test_unavailable_scratch_keeps_ordinary_phase_delivery(checkpoint, monkeypatch):
    b, root, phase, driver = checkpoint
    failed = SimpleNamespace(delivery_ok=False, to_json=lambda: '{"delivery_ok":false}')
    with monkeypatch.context() as patch:
        patch.setattr(b.publication, "publish_outputs", lambda *args, **kwargs: failed)
        b.worker.publish_phase(root, phase["checkpoint"])
    assert not driver.try_early_handoff("phase", "evidence")
    assert not driver.artifacts
    assert not json.loads((root / "phase-checkpoint.json").read_text())["delivery_ok"]
    for name in ("sv.vcf.gz", "sv.vcf.gz.tbi", "metrics.yaml"):
        (root / name).write_text(name)
    receipt = b.publication.publish_outputs(root, [b.storage.output(phase["prefix"])])
    b.publication.write_publication_receipt(root / b.publication.PUBLICATION_RECEIPT_RELPATH, receipt)
    driver.commit("phase", None, SimpleNamespace(outputs_dir=root, result=lambda: {"count": 1}))
    assert set(driver.artifacts) == set(b.FILES["phase"])


@pytest.mark.parametrize("used", [False, True])
def test_cleanup_protects_permanent_phase_results(checkpoint, recipe, tmp_path, monkeypatch, used):
    b, root, phase, driver = checkpoint
    _, _, spec, stages = recipe
    cp = phase["checkpoint"]
    assert b.checkpoint_prefix(spec.runtime.handoff_root, "phase") == "gs://example/data/scratch/phase"
    monkeypatch.setattr("magnetar.expiry.checkpoint_prefix", lambda base, key: cp["prefix"])
    b.worker.publish_phase(root, cp)
    if used:
        assert driver.try_early_handoff("phase", "evidence")
    for name in ("sv.vcf.gz", "sv.vcf.gz.tbi", "metrics.yaml"):
        (root / name).write_text(name)
    receipt = b.publication.publish_outputs(root, [b.storage.output(phase["prefix"])])
    b.publication.write_publication_receipt(root / b.publication.PUBLICATION_RECEIPT_RELPATH, receipt)
    result = {"count": 1, "checkpoint_receipt": json.loads((root / "phase-checkpoint.json").read_text())}
    driver.commit("phase", None, SimpleNamespace(outputs_dir=root, result=lambda: result))
    assert driver.metrics["phase"] == {"count": 1}
    b.save_workflow_spec(spec, tmp_path / "workflow_spec.json")
    nonce = uuid.uuid4().hex
    driver.save(tmp_path, nonce)

    def complete(*args):
        for key in stages:
            args[-1](key, None, "completed", {})

    observe_run(complete, stages, {}, None, 4, tmp_path, "example")
    progress = {
        "invocation": nonce, "state": "completed", "elapsed_seconds": 1, "ended_at": datetime.now(UTC).isoformat(),
    }
    (tmp_path / "submission.json").write_text(json.dumps(progress))
    size = sum((root / name).stat().st_size for name in b.worker.PHASE_INPUTS)
    assert expire(tmp_path)[0]["eligible_bytes"] == size
    assert expire(tmp_path, holds=["phase"], confirm="example")[0]["reason"] == "held"
    # A substituted retained receipt or mismatched consumer must fail before deleting anything.
    path = tmp_path / "handoffs.json"
    saved = path.read_text()
    for change in ({"receipt": receipt.to_dict()}, {"checkpoint_for": "somatic"}):
        data = json.loads(saved)
        data["publications"][0].update(change)
        path.write_text(json.dumps(data))
        with pytest.raises(ValueError, match="Unexpected checkpoint"):
            expire(tmp_path, confirm="example")
    path.write_text(saved)
    assert expire(tmp_path, confirm="example")[0]["deleted_bytes"] == size
    assert expire(tmp_path, confirm="example")[0]["status"] == "absent"
    fetch_handoff(driver.artifacts, tmp_path, workers=2)
    assert (tmp_path / "phased.vcf.gz").read_bytes() == (root / "phased.vcf.gz").read_bytes()
    assert (tmp_path / "sv.vcf.gz").read_bytes() == (root / "sv.vcf.gz").read_bytes()


def test_early_publication_and_reconciliation(checkpoint, tmp_path):
    b, root, phase, driver = checkpoint
    cp = phase["checkpoint"]
    assert not driver.try_early_handoff("phase", "evidence")
    b.worker.publish_phase(root, cp)
    assert not driver.try_early_handoff("phase", "other")
    assert driver.try_early_handoff("phase", "evidence")
    assert set(driver.artifacts) == set(b.worker.PHASE_INPUTS)
    fetch_handoff(driver.artifacts, tmp_path, workers=2)
    for name in b.worker.PHASE_INPUTS:
        assert (tmp_path / name).read_text() == name
    # A later SV delivery must still be verified, even when ranking has started.
    for name in ("sv.vcf.gz", "sv.vcf.gz.tbi", "metrics.yaml"):
        (root / name).write_text(name)
    output = b.storage.output(phase["prefix"])
    receipt = b.publication.publish_outputs(root, [output])
    b.publication.write_publication_receipt(root / b.publication.PUBLICATION_RECEIPT_RELPATH, receipt)
    driver.commit("phase", None, SimpleNamespace(outputs_dir=root, result=lambda: {"count": 1}))
    assert "sv.vcf.gz" in driver.artifacts
    assert (tmp_path / "phase-early.json").exists()


@pytest.mark.parametrize("corruption", ["attempt", "missing", "uri", "digest", "unverified"])
def test_checkpoint_rejects_partial_or_foreign_results(checkpoint, corruption):
    b, root, phase, driver = checkpoint
    cp = phase["checkpoint"]
    b.worker.publish_phase(root, cp)
    target = b.worker.phase_destination(cp["prefix"]).attempt_root(cp["run_id"], cp["attempt_id"])
    marker = target.join(b.publication.MANIFEST_FILENAME, kind="file")
    with marker.open() as f:
        data = json.load(f)
    if corruption == "attempt":
        data["attempt_id"] = "stale"
    elif corruption == "missing":
        data["files"].pop()
    elif corruption == "uri":
        data["files"][0]["uri"] = "memory://example/other"
    elif corruption == "digest":
        data["files"][0]["sha256"] = "abc"
    else:
        data["files"][0]["verified"] = False
    marker.put(json.dumps(data).encode())
    with pytest.raises(ValueError, match="checkpoint"):
        driver.try_early_handoff("phase", "evidence")
    assert not driver.artifacts


@pytest.mark.parametrize("outcome", ["success", "severus failure", "changed VCF"])
def test_evidence_can_finish_first_but_cannot_hide_late_failure(checkpoint, outcome, tmp_path):
    b, root, phase, driver = checkpoint
    # Simulate already delivered somatic and RNA inputs.
    driver.stages["evidence"]["depends_on"] = ["phase"]
    driver.stages["phase"]["depends_on"] = []
    stages = {key: driver.stages[key] for key in ("phase", "evidence")}
    events = []
    deadline = time.monotonic() + 3

    class Pending(Future):
        def done(self):
            if time.monotonic() > deadline and not super().done():
                self.set_exception(TimeoutError("Early ranking did not start"))
            return super().done()

    pending = Pending()
    pending.outputs_dir = root

    def start_phase(bindings):
        b.worker.publish_phase(root, phase["checkpoint"])
        return pending

    class Ranking(Future):
        def result(self, *args, **kwargs):
            if not pending.done():
                if outcome == "severus failure":
                    pending.set_exception(RuntimeError(outcome))
                else:
                    if outcome == "changed VCF":
                        (root / "phased.vcf.gz").write_text("changed")
                    for name in ("sv.vcf.gz", "sv.vcf.gz.tbi", "metrics.yaml"):
                        (root / name).write_text(name)
                    receipt = b.publication.publish_outputs(root, [b.storage.output(phase["prefix"])])
                    b.publication.write_publication_receipt(root / b.publication.PUBLICATION_RECEIPT_RELPATH, receipt)
                    pending.set_result({"count": 1})
            return super().result(*args, **kwargs)

    def start_rank(bindings):
        assert set(bindings) == set(b.worker.PHASE_INPUTS) and not pending.done()
        ranking = Ranking()
        folder = tmp_path / "ranking"
        folder.mkdir()
        for name in b.FILES["evidence"] + ["metrics.yaml"]:
            path = folder / name
            path.parent.mkdir(exist_ok=True)
            path.write_text("evidence")
        ranking.outputs_dir = folder
        receipt = b.publication.publish_outputs(folder, [b.storage.output("memory://example/ranking")])
        b.publication.write_publication_receipt(folder / b.publication.PUBLICATION_RECEIPT_RELPATH, receipt)
        ranking.set_result({"count": 209})
        return ranking

    def dispatch():
        dispatch_ready(
            stages, {"phase": SimpleNamespace(spawn=start_phase), "evidence": SimpleNamespace(spawn=start_rank)},
            None, max_workers=2, handoff=driver, emit=lambda k, shard, state, result: events.append((k, state)),
        )

    if outcome == "success":
        dispatch()
        assert events[-1] == ("phase", "completed")
    else:
        with pytest.raises((RuntimeError, ValueError), match="severus failure|differs"):
            dispatch()
        assert events[-1] == ("phase", "failed")
    assert events[:3] == [("phase", "submitted"), ("evidence", "submitted"), ("evidence", "completed")]


def test_unavailable_gcloud_marker_is_never_a_success(monkeypatch):
    pytest.importorskip("runplz", minversion="5.10.0")
    from magnetar.cloud_pipeline import runner as b

    marker = SimpleNamespace(uri="gs://example/.runplz-manifest.json")
    calls = []

    def read(args, **kwargs):
        calls.append(args)
        return SimpleNamespace(returncode=1, stdout=b"{}")

    monkeypatch.setattr(b.subprocess, "run", read)
    assert b.read_phase_manifest(marker) is None
    assert calls == [["gcloud", "storage", "cat", marker.uri]]


def test_local_severus_overlaps_checkpoint_without_bam_publication(checkpoint, monkeypatch):
    from threading import Event

    b, root, phase, driver = checkpoint
    started = Event()
    published = Event()
    monkeypatch.chdir(root.parent)

    def fake_severus(out, cpus, phased):
        started.set()
        assert published.wait(timeout=5)
        assert phased == out / "phased.vcf.gz" and cpus == 176
        return 164

    original = b.worker.publish_phase

    def publish(out, cp):
        assert started.wait(timeout=5)
        original(out, cp)
        assert driver.try_early_handoff("phase", "evidence")
        assert set(driver.artifacts) == set(b.worker.PHASE_INPUTS)
        published.set()

    monkeypatch.setattr(b.worker, "severus", fake_severus)
    monkeypatch.setattr(b.worker, "publish_phase", publish)
    monkeypatch.setattr(b.worker, "run", lambda *args: None)
    monkeypatch.setattr(b.worker.subprocess, "check_output", lambda *args: b"100")
    assert b.worker.phase(root, 176, phase["checkpoint"]) == 164


def test_phase_handoff_does_not_override_resource_limit_or_other_inputs(checkpoint, monkeypatch):
    b, root, phase, driver = checkpoint
    b.worker.publish_phase(root, phase["checkpoint"])
    calls = []
    spawned = []
    stages = {
        "phase": {"resources": {"min_cpu": 4}},
        "somatic": {},
        "evidence": {"depends_on": ["phase", "somatic"], "resources": {"min_cpu": 4}},
    }
    # This test exercises only the scheduling hook. The producer is still
    # using four of the five CPUs when the checkpoint arrives.
    class Job:
        def __init__(self, key):
            self.key = key
            self.polls = 0

        def spawn(self, bindings):
            if self.key == "evidence":
                assert "phase" in calls
            spawned.append(self.key)
            return self

        def done(self):
            self.polls += 1
            return self.key != "phase" or self.polls >= 4

        def result(self):
            return {}

    def early(parent, child):
        assert "somatic" in calls
        calls.append("checkpoint")
        return (parent, child) == ("phase", "evidence")

    monkeypatch.setattr(driver, "try_early_handoff", early)
    monkeypatch.setattr(driver, "inputs", lambda *args: {})
    monkeypatch.setattr(driver, "commit", lambda key, *args: calls.append(key))
    jobs = {k: Job(k) for k in stages}
    dispatch_ready(stages, jobs, None, max_workers=3, handoff=driver, limits=(5, None, None))
    assert spawned == ["phase", "somatic", "evidence"]
    assert calls == ["somatic", "checkpoint", "phase", "evidence"]
