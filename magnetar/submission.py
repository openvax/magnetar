"""Explicit synchronous submission of a reviewed, locally stored workflow."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
import uuid
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

from .handoff import describe_external, external_files, plan_handoff
from .manifest import PatientManifest
from .operations import read_status
from .postprocess import run_postprocess_pipeline
from .workflow import WorkflowSpec


def worker_workflow(spec: WorkflowSpec) -> WorkflowSpec:
    """Assembly and truth evaluation need all delivered files on the driver."""
    workers = tuple(s for s in spec.stages if s.stage_id not in {"assemble_vaxrank", "benchmark_truth"})
    if not workers:
        raise ValueError("No worker stages to submit. Use magnetar finalize on existing outputs.")
    return replace(spec, stages=workers)


def bind_external_inputs(spec: WorkflowSpec) -> WorkflowSpec:
    """Record immutable object identities on the driver before allocating workers.

    Parameters
    ----------
    spec
        Worker workflow, with all lane patterns expanded.

    Returns
    -------
    WorkflowSpec
        A new workflow with identities shared by stages that consume the same files.
    """
    from concurrent.futures import ThreadPoolExecutor

    uris = sorted({uri for stage in spec.stages for _, uri in external_files(stage.to_dict())})
    if not uris:
        return spec
    with ThreadPoolExecutor(max_workers=min(len(uris), spec.runtime.handoff_concurrency)) as pool:
        identities = dict(zip(uris, pool.map(lambda uri: describe_external(uri, spec.runtime.s3_endpoint_url), uris)))
    return replace(spec, metadata={**spec.metadata, "external_inputs": identities})


def submission_command(spec: WorkflowSpec, script: Path, lifetime: int | None) -> list[str]:
    rt = spec.runtime
    required = {"gcp": ("gcp_project", "gcp_zone"), "aws": ("aws_region", "aws_key_name"), "ssh": ("ssh_host",)}
    for field in required.get(rt.backend, ()):
        if not getattr(rt, field):
            raise ValueError(f"{rt.backend} submission requires {field}")
    if lifetime is not None and (rt.backend != "gcp" or lifetime < 1):
        raise ValueError("--worker-lifetime-seconds requires GCP and a positive limit")
    if os.environ.get("MAGNETAR_DRY_RUN", "").strip().lower() in ("1", "true", "yes"):
        raise ValueError("Unset MAGNETAR_DRY_RUN before submitting a real workflow")
    if not rt.handoff_root and plan_handoff(
        {s.stage_id: s.to_dict() for s in spec.stages}, "/check", "check"
    ):
        raise ValueError("Isolated workers need handoff_root and a named run to share stage outputs")
    issues = []
    for stage in spec.stages:
        template = stage.shell or " ".join(stage.command_template)
        if not template or not stage.outputs:
            issues.append(f"{stage.stage_id}: missing command or outputs")
        for key in stage.outputs:
            if "{" + key + "}" not in template:
                issues.append(f"{stage.stage_id}: unbound output {key}")
        for key, value in stage.inputs.items():
            if not value:
                issues.append(f"{stage.stage_id}: empty input {key}")
        for _, uri in external_files(stage.to_dict()):
            if uri not in spec.metadata.get("external_inputs", {}):
                issues.append(f"{stage.stage_id}: unverified external input. Call bind_external_inputs before submission")
    if issues:
        raise ValueError("Cannot submit this plan. " + ". ".join(issues))
    command = ["runplz", rt.backend, str(script), "--outputs-dir", str(script.parent / "jobs")]
    if rt.backend == "ssh":
        command.extend(["--host", str(rt.ssh_host)])
    if rt.backend == "brev" and rt.brev_instance:
        command.extend(["--instance", rt.brev_instance])
    if lifetime is not None:
        command.extend(["--worker-lifetime-seconds", str(lifetime)])
    return command


def _write_progress(root: Path, result: dict) -> None:
    tmp = root / ".submission.tmp"
    tmp.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    tmp.replace(root / "submission.json")


def submit_workflow(
    spec: WorkflowSpec, script: Path, manifest: PatientManifest, *, lifetime: int | None,
    rank: bool, sample: str | None, reconcile: bool,
) -> dict:
    root = script.parent
    jobs = root / "jobs"
    name = sample or manifest.patient_id
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", name):
        raise ValueError("Sample must be a safe filename component")
    command = submission_command(spec, script, lifetime)
    jobs.mkdir(exist_ok=False)
    started = time.monotonic()
    invocation = uuid.uuid4().hex
    result = {"invocation": invocation, "started_at": datetime.now(UTC).isoformat(), "state": "failed", "jobs": str(jobs)}
    try:
        _write_progress(root, {**result, "state": "running"})
        proc = subprocess.run(
            command, env={**os.environ, "MAGNETAR_RUN_DIR": str(root), "MAGNETAR_INVOCATION": invocation}, stdout=sys.stderr, check=False
        )
        if proc.returncode:
            raise RuntimeError(f"runplz exited with code {proc.returncode}")
        if read_status(spec, root / "events.jsonl")["state"] != "completed":
            raise RuntimeError("No complete real driver run recorded. Check events.jsonl.")
        result["driver_seconds"] = round(time.monotonic() - started, 3)
        if rank:
            _write_progress(root, {**result, "state": "finalizing"})
            if not any(p.is_file() and p.name.endswith((".vcf", ".vcf.gz")) for p in jobs.rglob("*")):
                raise RuntimeError("No variant calls delivered to jobs/. Check runplz publication receipts.")
            summary = run_postprocess_pipeline(
                jobs, sample=name, manifest=manifest, reconcile_vcfs=reconcile, execute_vaxrank=True,
                vaxrank_extra_args=("--output-csv", str(jobs / "vaxrank" / f"{name}.ranked_candidates.csv")),
            )
            outputs = {
                "vaxrank": jobs / "vaxrank" / f"{name}.ranked_candidates.csv",
                "isovar": jobs / "isovar" / f"{name}.isovar.csv",
                "topiary": jobs / "topiary" / f"{name}.epitopes.tsv",
            }
            if not summary.vaxrank_executed or not all(p.is_file() and p.stat().st_size for p in outputs.values()):
                raise RuntimeError("Missing Vaxrank, Isovar or Topiary results after finalization")
            result["outputs"] = {key: str(p) for key, p in outputs.items()}
        result["state"] = "completed"
        return result
    finally:
        result["ended_at"] = datetime.now(UTC).isoformat()
        result["elapsed_seconds"] = round(time.monotonic() - started, 3)
        try:
            from .report import write_run_report

            written = write_run_report(root, spec=spec)
            result["report"] = {k: str(v) for k, v in written.items()}
        except (OSError, ValueError, TypeError) as exc:
            result["report_error"] = str(exc)
        _write_progress(root, result)
