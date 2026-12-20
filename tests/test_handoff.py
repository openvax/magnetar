"""Tiny worker-to-worker fixture with real runplz publish and materialize operations."""

import json
import runpy
from concurrent.futures import Future
from dataclasses import replace

import pytest

from magnetar import Pipeline
from magnetar.handoff import plan_handoff


def _plan(tmp_path):
    wf = (
        Pipeline("demo", output_uri=str(tmp_path), backend="local")
        .stage(
            "one",
            tool="minimap2",
            outputs={"data": "example.txt", "kept": "report.txt"},
            shell="printf 'ready' > {data} && printf 'keep' > {kept}",
        )
        .stage(
            "two",
            tool="minimap2",
            inputs={"data": "example.txt"},
            outputs={"out": "copy.txt"},
            shell="cat {data} > {out}",
            after=("one",),
        )
        .build()
    )
    return replace(
        wf, metadata={"run_id": "named-test"}, runtime=replace(wf.runtime, handoff_root=str(tmp_path / "published"))
    )


def test_explicit_edges(tmp_path):
    wf = _plan(tmp_path)
    stages = {s.stage_id: s.to_dict() for s in wf.stages}
    plan = plan_handoff(stages, "gs://bucket", "sample-test")
    assert plan["one"]["prefix"] == "gs://bucket/runs/sample-test/work/one"
    assert "two" not in plan
    with pytest.raises(ValueError):
        plan_handoff(stages, "gs://bucket", None)
    stages["two"]["depends_on"] = []
    with pytest.raises(ValueError, match="dependency"):
        plan_handoff(stages, "gs://bucket", "demo")


@pytest.mark.parametrize("mode", ["ok", "corrupt", "failed", "missing"])
def test_isolated_workers(tmp_path, monkeypatch, mode):
    pytest.importorskip("runplz", minversion="5.0.0")
    from runplz.storage.publication import PUBLICATION_RECEIPT_RELPATH, publish_outputs, write_publication_receipt

    wf = _plan(tmp_path)
    script = tmp_path / "driver.py"
    script.write_text(wf.render_runplz())
    driver = runpy.run_path(str(script))
    seen = []

    def simulated_worker(fn, name):
        def spawn(*args):
            future = Future()
            root = tmp_path / name
            future.outputs_dir = root
            monkeypatch.setenv("RUNPLZ_OUT", str(root))
            seen.append(name)
            receipt = fn.local(*args)
            if fn.outputs and mode != "missing":
                publication = publish_outputs(root, fn.outputs)
                assert publication.delivery_ok
                if mode == "failed":
                    publication = replace(publication, compute_status="failed")
                write_publication_receipt(root / PUBLICATION_RECEIPT_RELPATH, publication)
                if mode == "corrupt":
                    next((tmp_path / "published").rglob("example.txt")).write_text("wrong")
            future.set_result(receipt)
            return future

        return spawn

    for key in ("one", "two"):
        fn = driver["stage_" + key]
        monkeypatch.setattr(fn, "spawn", simulated_worker(fn, key))
    if mode == "ok":
        driver["main"]()
        trace = (tmp_path / "decisions.jsonl").read_text()
        transfers = [d for d in map(json.loads, trace.splitlines()) if d.get("reason") == "worker inputs verified"]
        assert len(transfers) == 1 and transfers[0]["stage"] == "two"
        assert transfers[0]["verified_bytes"] == 5 and transfers[0]["files"] == 1
        assert transfers[0]["elapsed_s"] >= 0 and "example.txt" not in trace
        assert (tmp_path / "two/copy.txt").read_text() == "ready"
        assert not (tmp_path / "two/example.txt").exists()
        assert next((tmp_path / "published").rglob("report.txt")).read_text() == "keep"
        assert not (tmp_path / "two/report.txt").exists()
    else:
        from runplz.storage.errors import StorageError

        with pytest.raises((RuntimeError, ValueError, StorageError, FileNotFoundError)):
            driver["main"]()
        assert not (tmp_path / "two/copy.txt").exists()
        if mode in ("failed", "missing"):
            assert seen == ["one"]


def test_handoff_cache_uses_content_and_sidecars(tmp_path, monkeypatch):
    import hashlib

    pytest.importorskip("runplz.storage")
    wf = _plan(tmp_path)
    reference = tmp_path / "ref.fa"
    reference.write_text("ref")
    first, second = wf.stages
    first = replace(first, outputs={**first.outputs, "index": "example.txt.bai"})
    second = replace(
        second,
        container_image="example/tool@sha256:" + "a" * 64,
        inputs={**second.inputs, "ref": str(reference)},
        shell="cat {data} {data}.bai > {out}",
    )
    wf = replace(
        wf,
        stages=(first, second),
        runtime=replace(wf.runtime, scratch_root=str(tmp_path / "scratch"), shared_cache_stages=("two",)),
    )

    def invoke(run, index):
        script = tmp_path / (run + ".py")
        script.write_text(replace(wf, metadata={"run_id": run}).render_runplz())
        driver = runpy.run_path(str(script))
        out = tmp_path / run
        monkeypatch.setenv("RUNPLZ_OUT", str(out))
        bindings = {}
        for name, value in (("example.txt", b"ready"), ("example.txt.bai", index)):
            src = tmp_path / name
            src.write_bytes(value)
            bindings[name] = {
                "uri": src.as_uri(), "size": len(value), "sha256": "sha256:" + hashlib.sha256(value).hexdigest()
            }
        receipt = driver["stage_two"].local(bindings)
        assert (out / "copy.txt").read_bytes() == b"ready" + index
        assert str(tmp_path) not in receipt["command"][-1]
        return receipt

    original = invoke("original", b"1")
    repeated = invoke("repeated", b"1")
    changed = invoke("changed", b"2")
    assert repeated["cached"] and repeated["source_run_id"] == "original"
    assert not changed["cached"] and original["fingerprint"] != changed["fingerprint"]
