"""Scheduler declarations, actual worker settings and verified file overlap."""

import hashlib
import json
import runpy
import threading
from pathlib import Path

import pytest

from magnetar import Pipeline, save_workflow_spec
from magnetar.cli import main
from magnetar.execution import ACCESS_BY_TOOL, READ_ACCESS, native_environment, thread_budget, tool_policy
from magnetar.handoff import fetch_handoff
from magnetar.registry import STAGE_ONLY_TARGETS, TOOL_TARGETS, TOOLS
from magnetar.stages import ALL_STAGE_CLASSES
from magnetar.workflow import BackendRuntimeConfig


def test_policy_coverage_and_no_implicit_streaming(capsys):
    expected = set(TOOLS) | set(STAGE_ONLY_TARGETS) | set(TOOL_TARGETS) | {s().tool for s in ALL_STAGE_CLASSES}
    assert set(ACCESS_BY_TOOL) == expected
    assert sum(map(len, READ_ACCESS.values())) == len(expected)
    assert main(["tools", "--execution", "--json"]) == 0
    policies = {r["tool"]: r for r in json.loads(capsys.readouterr().out)}
    assert set(policies) == expected
    assert policies["vaxrank+isovar+topiary"]["profile"] == "gpu_optional"
    assert policies["purple"]["read_access"] == "indexed_alignment"
    assert policies["star"]["read_access"] == "tee_first_pass"
    assert policies["minimap2"]["read_access"] == "sequential_reads"
    assert tool_policy("site-specific")["read_access"] == "complete_files"


def test_thread_budget():
    resources = {"min_cpu": 16, "min_memory_gb": 32, "min_gpus": 1}
    pipe = "samtools reset - | samtools fastq - | minimap2 | samtools sort -"
    for cores in (4, 8, 16, 32):
        b = thread_budget(resources, cores, pipe)
        assert int(b["map_threads"]) + 2 + 1 + int(b["sort_extra"]) == min(16, cores)
        assert int(b["extra_threads"]) == min(16, cores) - 1
        assert b["gpus"] == "0"
    b = thread_budget(resources, 1, pipe)
    assert b["map_threads"] == "1" and b["sort_extra"] == "0"
    env = native_environment({"CUDA_VISIBLE_DEVICES": "2,3", "OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "32"}, b)
    assert env["CUDA_VISIBLE_DEVICES"] == "2,3"
    assert env["OMP_NUM_THREADS"] == env["OPENBLAS_NUM_THREADS"] == "1"
    assert native_environment({"OMP_NUM_THREADS": "2"}, {**b, "cpus": "8"})["OMP_NUM_THREADS"] == "2"


def test_report_and_worker_agree(tmp_path, capsys, monkeypatch):
    pytest.importorskip("runplz", minversion="5.7.0")
    plan = (
        Pipeline("demo", output_uri=str(tmp_path))
        .stage(
            "one",
            tool="parabricks",
            cpu=1,
            gpu="A100",
            min_gpus=2,
            ram_gb=4,
            shell='echo "{gpus} $MAGNETAR_GPUS $MAGNETAR_CPUS $MAGNETAR_MEMORY_GB" > {report}',
            outputs={"report": "count.txt"},
        )
        .build()
    )
    path = save_workflow_spec(plan, tmp_path / "workflow.json")
    assert main(["tools", "--execution", "--workflow", str(path), "--json"]) == 0
    (row,) = json.loads(capsys.readouterr().out)
    assert row["requested_gpus"] == 2 and not row["warnings"]
    script = tmp_path / "job.py"
    script.write_text(plan.render_runplz())
    driver = runpy.run_path(str(script))
    monkeypatch.setenv("RUNPLZ_OUT", str(tmp_path / "out"))
    result = driver["stage_one"].local()
    assert result["resource_budget"]["gpus"] == "2"
    assert (tmp_path / "out/count.txt").read_text().strip() == "2 2 1 4"


def test_concurrent_verified_handoffs(monkeypatch, tmp_path):
    pytest.importorskip("runplz", minversion="5.7.0")
    from runplz import storage

    with pytest.raises(ValueError, match="handoff_concurrency"):
        BackendRuntimeConfig(handoff_concurrency=0)
    barrier = threading.Barrier(2, timeout=5)
    data = b"payload"
    digest = "sha256:" + hashlib.sha256(data).hexdigest()

    class Source:
        def materialize(self, path, verify_digest):
            assert verify_digest
            barrier.wait()
            path.write_bytes(data)

    monkeypatch.setattr(storage, "ref", lambda *args, **kwargs: Source())
    bindings = {name: {"uri": "gs://example/" + name, "size": len(data), "sha256": digest} for name in ("a", "b")}
    stats = {}
    paths = fetch_handoff(bindings, tmp_path, workers=2, metrics=stats)
    assert stats["files"] == stats["transfers"] == 2 and stats["verified_bytes"] == 2 * len(data)
    assert "bytes_transferred" not in stats and "retries" not in stats
    assert all(Path(p).read_bytes() == data for p in paths.values())
    bindings["b"]["sha256"] = "sha256:" + "0" * 64
    failed = {}
    with pytest.raises(ValueError, match="checksum"):
        fetch_handoff(bindings, tmp_path / "other", workers=2, metrics=failed)
    assert not failed


def test_transfer_verification_record(monkeypatch, tmp_path):
    from types import SimpleNamespace

    storage = pytest.importorskip("runplz.storage")
    digest = "sha256:" + hashlib.sha256(b"data").hexdigest()
    item = {"uri": "gs://example/f", "sha256": digest, "size": 4}
    result = SimpleNamespace(verified_digest=digest, bytes_transferred=6, retries=1, peak_concurrency=2)

    class Source:
        def materialize(self, path, verify_digest):
            assert verify_digest
            path.write_bytes(b"data")
            return result

    monkeypatch.setattr(storage, "ref", lambda *args, **kwargs: Source())
    monkeypatch.setattr(hashlib, "file_digest", lambda *_: pytest.fail("rehashed verified content"))
    stats = {}
    assert fetch_handoff({"f": item}, tmp_path, metrics=stats) == {"f": str(tmp_path / "f")}
    assert stats["verified_bytes"] == 4 and stats["bytes_transferred"] == 6
    assert (stats["retries"], stats["peak_concurrency"]) == (1, 2)
    for incorrect in (dict(item, size=5), dict(item, sha256="sha256:" + "0" * 64)):
        with pytest.raises(ValueError, match="checksum"):
            fetch_handoff({"f": incorrect}, tmp_path)
