"""Offline regression tests for strict preflight, scheduling and submission."""

import json
import runpy
import sys
from collections import deque
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from magnetar import AssayInput, PatientManifest, Pipeline
from magnetar.contracts import check_binary
from magnetar.dispatch import next_ready, observe_run
from magnetar.operations import estimate, read_status, submission_status
from magnetar.preflight import parse_sam_header_text, run_preflight_checks
from magnetar.registry import VALID_BACKENDS
from magnetar.submission import submission_command, submit_workflow
from magnetar.workflow import BackendRuntimeConfig, WorkflowSpec


def tiny(tmp_path):
    return Pipeline("demo", output_uri=str(tmp_path), backend="local").stage(
        "call", tool="minimap2", outputs={"dest": "variants/demo.vcf"},
        command=(sys.executable, "-c", "import sys;open(sys.argv[1],'w').write('test')", "{dest}"),
    ).build()


def test_contract_options_and_versions():
    probe = {"version": "2.31", "version_argv": [sys.executable, "-c", "print('v2.31')"],
             "required_options": ["--eqx"], "help_argv": [sys.executable, "-c", "print('[--eqx]')"]}
    assert check_binary("mini", probe) == "2.31"
    with pytest.raises(RuntimeError, match="version"):
        check_binary("mini", dict(probe, version="2.3"))
    with pytest.raises(RuntimeError, match="required option"):
        check_binary("mini", dict(probe, required_options=["--eq"]))
    with pytest.raises(ValueError):
        BackendRuntimeConfig(tool_checks={"mini": dict(probe, flagz=[])})


def test_profile(tmp_path):
    for bad in ({"max_gpu": 1}, {"max_workers": 0}, {"use_gpu": "false"}, {"max_cpus": True},
                {"stage_resources": {"call": {"num-gpu": 2}}}):
        with pytest.raises(ValueError):
            BackendRuntimeConfig.from_dict(bad)
    spec = tiny(tmp_path)
    with pytest.raises(ValueError):
        WorkflowSpec.from_dict(dict(spec.to_dict(), schema_version=500))
    with pytest.raises(ValueError):
        replace(spec.stages[0], scatter_by="chrom", scatter_items=("chr1", "chr1"))
    with pytest.raises(ValueError, match="exceeds max_gpus"):
        replace(spec, runtime=BackendRuntimeConfig(
            stage_resources={"call": {"gpu": "L4", "min_gpus": 4}}, max_gpus=2))
    wf = replace(spec, stages=(replace(spec.stages[0], scatter_by="chrom", scatter_items=("a", "b")),),
                 runtime=replace(spec.runtime, max_cpus=8))
    assert estimate(wf, {"cpu": {"seconds": 90, "hourly_usd": 2}})["seconds"] == [180, 180]
    resources = {"gpu": {"resources": {"gpu": "L4", "min_gpus": 4}}, "cpu": {}}
    queue = deque(["gpu", "cpu"])
    assert next_ready(queue, ["gpu"], resources, (10, 4)) == "cpu"
    assert next_ready(queue, ["gpu"], resources, (10, 4)) is None


def test_remote_preflight():
    manifest = PatientManifest(patient_id="demo", reference_fasta="gs://bucket/ref.fa",
                               assays=(AssayInput("s", "pacbio_hifi", "wgs", "tumor", ubam="gs://bucket/s.bam"),))
    offline = run_preflight_checks(manifest)
    assert offline.skipped_checks >= 2 and offline.remote_files_checked == 0
    missing = run_preflight_checks(manifest, strict=True, remote_size=lambda _: 0, header_reader=lambda _: None)
    assert not missing.ok
    assert {"REMOTE_UNVERIFIED", "HEADER_UNVERIFIED"} <= {f.code for f in missing.errors}
    checked = run_preflight_checks(manifest, strict=True, remote_size=lambda _: 120,
                                   header_reader=lambda _: parse_sam_header_text("@HD\tVN:1.6\tSO:unknown\n"))
    assert checked.ok and checked.remote_files_checked == 2 and checked.headers_checked == 1


def test_duplicate_shards_and_malformed_events(tmp_path):
    spec = tiny(tmp_path)
    step = replace(spec.stages[0], scatter_by="chrom", scatter_items=("a", "b"))
    wf = replace(spec, stages=(step,))

    def duplicates(*args):
        for _ in range(2):
            args[-1]("call", "a", "completed", {})

    observe_run(duplicates, {"call": step.to_dict()}, {}, None, 2, tmp_path, None)
    events = tmp_path / "events.jsonl"
    with events.open("a") as file:
        file.write(json.dumps({"state": "started", "stage": None, "at": "oops", "elapsed_s": "three"}) + "\n")
    status = read_status(wf, events)
    assert status["state"] == "incomplete" and status["stages"][0]["done"] == 1


@pytest.mark.parametrize("backend", VALID_BACKENDS)
def test_bind_and_plan_offline(tmp_path, backend):
    pytest.importorskip("runplz", minversion="5.4.0")
    runtime = BackendRuntimeConfig(backend=backend, aws_region="us-east-1", aws_key_name="example",
                                   gcp_project="demo", gcp_zone="us-east1-b", ssh_host="example")
    spec = replace(tiny(tmp_path), runtime=runtime)
    path = tmp_path / "driver.py"
    path.write_text(spec.render_runplz())
    mod = runpy.run_path(str(path))
    mod["app"].bind(backend, repo_root=tmp_path, host="example" if backend == "ssh" else None)
    assert not mod["stage_call"].worker_plan(backend).get("error")


def test_worker_checks_before_reuse_and_staged_argv(tmp_path, monkeypatch):
    pytest.importorskip("runplz", minversion="5.0.0")
    spec = tiny(tmp_path)
    checks = {"minimap2": {"version": "1.5.2", "version_argv": [sys.executable, "-c", "print('1.5.2')"]}}
    spec = replace(spec, runtime=replace(spec.runtime, tool_checks=checks))
    path = tmp_path / "workflow.py"
    path.write_text(spec.render_runplz())
    driver = runpy.run_path(str(path))
    out = tmp_path / "output space"
    monkeypatch.setenv("RUNPLZ_OUT", str(out))
    receipt = driver["stage_call"].local()
    assert (out / "variants/demo.vcf").read_text() == "test"
    assert receipt["verified_version"] == receipt["target_version"] == "1.5.2"
    driver["WORKFLOW_SPEC"]["runtime"]["tool_checks"]["minimap2"]["version"] = "1.5.3"
    with pytest.raises(RuntimeError, match="version"):
        driver["stage_call"].local()


def test_submission_guards(tmp_path):
    spec = tiny(tmp_path)
    script = tmp_path / "driver.py"
    with pytest.raises(ValueError, match="lifetime"):
        submission_command(spec, script, 900)
    with pytest.raises(ValueError, match="gcp_project"):
        submission_command(replace(spec, runtime=BackendRuntimeConfig(backend="gcp")), script, 900)
    gcp = BackendRuntimeConfig(backend="gcp", gcp_project="test", gcp_zone="us-east1-b")
    assert submission_command(replace(spec, runtime=gcp), script, 900)[-1] == "900"
    for inputs, outputs in (({"read": "gs://bucket/x"}, {"dest": "out"}), ({}, {"missing": "out"})):
        step = replace(spec.stages[0], inputs=inputs, outputs=outputs)
        with pytest.raises(ValueError, match="Cannot submit"):
            submission_command(replace(spec, stages=(step,)), script, None)


@pytest.mark.parametrize("mode", ["failed", "simulated", "missing", "ranked"])
def test_submission_verifies_delivery(tmp_path, monkeypatch, mode):
    spec = tiny(tmp_path)

    def run(cmd, **kwargs):
        assert cmd[:2] == ["runplz", "local"]
        assert kwargs["env"]["MAGNETAR_RUN_DIR"] == str(tmp_path)
        if mode == "failed":
            return SimpleNamespace(returncode=9)
        def finish(*args):
            args[-1]("call", None, "completed", {"dry_run": mode == "simulated"})
        observe_run(finish, {}, {}, None, 1, tmp_path, None)
        (tmp_path / "jobs" / "test.vcf").write_text("test")
        return SimpleNamespace(returncode=0)

    def finalize(root, **kwargs):
        assert submission_status(spec, tmp_path)["state"] == "finalizing"
        assert kwargs["execute_vaxrank"] and not kwargs["reconcile_vcfs"]
        if mode == "ranked":
            for rel in ["vaxrank/demo.ranked_candidates.csv", "isovar/demo.isovar.csv", "topiary/demo.epitopes.tsv"]:
                (root / rel).parent.mkdir()
                (root / rel).write_text("header\nvalue\n")
        return SimpleNamespace(vaxrank_executed=True)

    monkeypatch.setattr("magnetar.submission.subprocess.run", run)
    monkeypatch.setattr("magnetar.submission.run_postprocess_pipeline", finalize)

    def submit():
        return submit_workflow(spec, tmp_path / "driver.py", SimpleNamespace(patient_id="demo"),
                               lifetime=None, rank=True, sample=None, reconcile=False)

    if mode == "ranked":
        result = submit()
        assert result["state"] == "completed" and len(result["outputs"]) == 3
    else:
        with pytest.raises(RuntimeError):
            submit()
    assert submission_status(spec, tmp_path)["state"] == ("completed" if mode == "ranked" else "failed")
    assert json.loads(Path(tmp_path / "submission.json").read_text())["state"] == (
        "completed" if mode == "ranked" else "failed"
    )


def test_bounded_gcs_header(monkeypatch):
    import gzip
    import struct

    from magnetar.preflight import read_alignment_header

    text = b"@HD\tVN:1.6\n@SQ\tSN:chr1\tLN:12345\n"
    def read(cmd, **kwargs):
        assert cmd == ["gcloud", "storage", "cat", "-r", "0-4194303", "gs://bucket/reads.bam"]
        assert kwargs["timeout"] == 20
        return SimpleNamespace(stdout=gzip.compress(b"BAM\x01" + struct.pack("<i", len(text)) + text))
    monkeypatch.setattr("magnetar.preflight.shutil.which", lambda x: x if x == "gcloud" else None)
    monkeypatch.setattr("magnetar.preflight.subprocess.run", read)
    assert read_alignment_header("gs://bucket/reads.bam").contigs == {"chr1": 12345}


def test_reserve_for_gpu_and_memory_retries(tmp_path):
    wf = tiny(tmp_path)
    rt = replace(wf.runtime, max_memory_gb=48, max_cpus=20, max_gpus=1)
    cpu = replace(wf.stages[0], stage_id="cpu", retries=1)
    gpu = replace(wf.stages[0], stage_id="gpu", resources=replace(cpu.resources, gpu="L4", min_memory_gb=32))
    small = replace(wf.stages[0], stage_id="qc")
    spec = replace(wf, runtime=rt, stages=(cpu, gpu, small))
    requests = {s.stage_id: s.to_dict() for s in spec.stages}
    ready = deque(["cpu", "gpu", "qc"])
    limits = (20, 1, 48)
    assert next_ready(ready, [], requests, limits) == "gpu"
    assert next_ready(ready, ["gpu"], requests, limits) == "qc"
    assert next_ready(ready, ["gpu", "qc"], requests, limits) is None
    assert next_ready(ready, ["gpu"], requests, limits) is None
    assert next_ready(ready, [], requests, limits) == "cpu"
    rates = {"cpu": {"seconds": 20}, "gpu": {"seconds": 40}}
    assert estimate(spec, rates)["seconds"] == [60, 60]
    with pytest.raises(ValueError, match="max_memory_gb"):
        replace(wf, runtime=rt, stages=(replace(cpu, retries=2),))
    with pytest.raises(ValueError):
        replace(rt, max_memory_gb=True)


def test_discover_bulk_rna_from_job(tmp_path):
    from magnetar.assemble import discover_outputs

    path = tmp_path / "jobs" / "spawn" / "rna.splice.bam"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"test")
    assert discover_outputs(tmp_path)["rna_bam"] == [path]
