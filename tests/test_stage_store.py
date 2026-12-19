"""Only complete verified entries may cross a run boundary."""

import shutil
from concurrent.futures import ThreadPoolExecutor

import pytest

from magnetar.stage_store import StageStore
from magnetar.workflow import BackendRuntimeConfig


def store(tmp_path, name, image="registry/tool@sha256:" + "a" * 64):
    output = tmp_path / name
    output.mkdir()
    runtime = {"scratch_root": str(tmp_path / "scratch"), "shared_cache_stages": ["call_sv"]}
    meta = {"stage_id": "call_sv", "tool": "tool", "inputs": {"reference": "genome.fa"}, "container_image": image}
    return StageStore(output, runtime, name, meta, "chr1", ["calls.vcf"])


def test_two_readers(tmp_path):
    first = store(tmp_path, "first")
    key = "a" * 64
    (first.output / "calls.vcf").write_text("data")
    assert first.publish(key, first.hashes(first.output))
    assert first.work.parent == tmp_path / "scratch/runs/first/work/call-sv/chr1"
    assert not store(tmp_path, "tag", "registry/tool:1.0").share
    readers = [store(tmp_path, name) for name in ("second", "third")]
    with ThreadPoolExecutor(2) as workers:
        assert list(workers.map(lambda s: s.restore(key), readers)) == ["first", "first"]
    (readers[0].output / "calls.vcf").write_text("changed")
    assert (readers[1].output / "calls.vcf").read_text() == "data"
    (first.entry(key) / "files/calls.vcf").write_text("corrupt")
    assert readers[0].restore(key) is None
    assert (readers[0].output / "calls.vcf").read_text() == "changed"


def test_interrupted_write(tmp_path, monkeypatch):
    first = store(tmp_path, "one")
    (first.output / "calls.vcf").write_text("original")

    def fail(*args):
        raise OSError("no space")

    monkeypatch.setattr(shutil, "copyfile", fail)
    key = "b" * 64
    assert not first.publish(key, first.hashes(first.output))
    assert not first.entry(key).exists()
    assert (first.output / "calls.vcf").read_text() == "original"
    with pytest.raises(ValueError):
        BackendRuntimeConfig(scratch_root="gs://example")
    with pytest.raises(ValueError):
        BackendRuntimeConfig(shared_cache_stages=("test",))
