"""Explicit synchronous submission of a reviewed, locally stored workflow."""

from __future__ import annotations

import json
import logging
import os
import re
import subprocess
import sys
import time
import uuid
from collections.abc import Sequence
from dataclasses import replace
from datetime import UTC, datetime
from importlib import import_module
from pathlib import Path

from .assemble import requested_design_files, verify_vaxrank_design_outputs
from .handoff import describe_external, external_files, plan_handoff
from .manifest import PatientManifest
from .operations import read_status
from .postprocess import run_postprocess_pipeline
from .workflow import WorkflowSpec

logger = logging.getLogger(__name__)

_RANKING_OUTPUT_KEYS: frozenset[str] = frozenset({
    "somatic_vcf",
    "somatic_vcf_index",
    "sv_vcf",
    "somatic_sv_vcf",
    "germline_vcf",
    "phased_vcf",
    "rna_bam",
    "rna_bam_index",
    "gene_expression",
    "quant",
    "fusions_tsv",
    "fusions",
    "genotype",
    "independent",
    "evidence",
    "lilac_tsv",
    "lilac_qc_tsv",
    "purity_tsv",
    "purity_range_tsv",
    "cnv_somatic",
    "gene_cn",
    "qc",
    "qc_json",
    "purity",
    "report",
    "candidates",
    "full_sequences",
})

_NON_RANKING_TOOLS: frozenset[str] = frozenset({
    "bwa-mem2",
    "minibwa",
    "parabricks",
    "hifiasm",
    "skera",
    "isoseq",
    "starsolo",
    "simpleaf",
    "amber",
    "cobalt",
})


def worker_workflow(spec: WorkflowSpec) -> WorkflowSpec:
    """Assembly and truth evaluation need all delivered files on the driver."""
    workers = tuple(s for s in spec.stages if s.stage_id not in {"assemble_vaxrank", "benchmark_truth"})
    if not workers:
        raise ValueError("No worker stages to submit. Use magnetar finalize on existing outputs.")
    return replace(spec, stages=workers)


def bind_external_inputs(spec: WorkflowSpec) -> WorkflowSpec:
    """Record immutable object identities on the driver before allocating workers.

    Supports automatic ``.csi`` index fallback when a remote ``.vcf.gz`` lacks ``.tbi`` (#228).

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
    endpoint = spec.runtime.s3_endpoint_url

    def _describe_with_vcf_index_fallback(uri: str) -> tuple[str, dict]:
        try:
            return uri, describe_external(uri, endpoint)
        except (OSError, ValueError, RuntimeError):
            if uri.lower().endswith(".vcf.gz.tbi"):
                alt_csi = uri[:-4] + ".csi"
                return alt_csi, describe_external(alt_csi, endpoint)
            raise

    with ThreadPoolExecutor(max_workers=min(len(uris), spec.runtime.handoff_concurrency)) as pool:
        identities = dict(pool.map(_describe_with_vcf_index_fallback, uris))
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
    ext_inputs = spec.metadata.get("external_inputs", {})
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
            has_exact = uri in ext_inputs
            has_csi_fallback = uri.lower().endswith(".vcf.gz.tbi") and (uri[:-4] + ".csi") in ext_inputs
            if not has_exact and not has_csi_fallback:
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


def _ranking_artifact_relpaths(spec: WorkflowSpec) -> set[str]:
    """Identify non-leaf and leaf stage output relative paths required for ranking/postprocessing (#228)."""
    needed: set[str] = set()
    for stage in spec.stages:
        temp_set = set(stage.temp_outputs)
        is_bulk_rna_stage = stage.tool == "star" or stage.stage_id.startswith(("star_", "align_rna_"))
        if stage.tool in _NON_RANKING_TOOLS and not is_bulk_rna_stage:
            continue
        scat_by = stage.scatter_by
        scat_items = stage.scatter_items or (None,)
        for out_key, raw_rel in stage.outputs.items():
            if out_key not in _RANKING_OUTPUT_KEYS:
                continue
            if stage.tool == "minimap2" and not is_bulk_rna_stage and out_key in ("tumor_bam", "normal_bam"):
                continue
            for item in scat_items:
                rel = raw_rel.replace("{" + str(scat_by) + "}", str(item)) if (scat_by and item is not None) else raw_rel
                if rel in temp_set:
                    continue
                needed.add(rel)
                if rel.endswith(".bam"):
                    needed.add(rel + ".bai")
                elif rel.endswith(".cram"):
                    needed.add(rel + ".crai")
                elif rel.endswith(".vcf.gz"):
                    needed.add(rel + ".tbi")
                    needed.add(rel + ".csi")
    return needed


def materialize_handoff_ranking_artifacts(
    spec: WorkflowSpec,
    root: Path,
    jobs: Path,
) -> dict[str, str]:
    """Materialize required non-leaf ranking artifacts from committed stage publications into ``jobs/`` (#228).

    Scans committed ``runplz`` publication receipts under ``jobs/`` and ``root / "handoffs.json"``
    for ranking-relevant outputs (RNA BAM/index, gene expression, somatic/SV/germline VCFs,
    fusions, PURPLE/CN, HLA, alignment QC) and materializes missing verified files locally
    using :func:`magnetar.handoff.fetch_handoff` before ``run_postprocess_pipeline``.
    """
    needed = _ranking_artifact_relpaths(spec)
    if not needed:
        return {}
    publication = import_module("runplz.storage.publication")
    receipt_rel = publication.PUBLICATION_RECEIPT_RELPATH

    receipt_docs: list[dict] = []
    if jobs.is_dir():
        for rec_path in sorted(jobs.rglob(Path(receipt_rel).name)):
            if not rec_path.is_file():
                continue
            try:
                rec_obj = publication.read_publication_receipt(rec_path)
                receipt_docs.append(rec_obj.to_dict())
            except (OSError, ValueError, TypeError, KeyError) as exc:
                logger.debug("Skipping unreadable publication receipt %s: %s", rec_path, exc)
    handoffs_file = root / "handoffs.json"
    if handoffs_file.is_file():
        try:
            hd = json.loads(handoffs_file.read_text(encoding="utf-8"))
            for entry in hd.get("publications") or ():
                if isinstance(entry, dict) and isinstance(entry.get("receipt"), dict):
                    receipt_docs.append(entry["receipt"])
        except (OSError, json.JSONDecodeError):
            pass

    bindings: dict[str, dict] = {}
    for rec in receipt_docs:
        if rec.get("compute_status") != "succeeded" or not rec.get("delivery_ok"):
            continue
        destinations = rec.get("destinations") or []
        dest = next((d for d in destinations if isinstance(d, dict) and d.get("name") == "default"), None)
        if dest is None and destinations and isinstance(destinations[0], dict):
            dest = destinations[0]
        if not isinstance(dest, dict) or dest.get("status") != "published":
            continue
        for item in dest.get("files") or ():
            if not isinstance(item, dict):
                continue
            rel = str(item.get("path") or "")
            if rel not in needed:
                continue
            if not item.get("verified") or not re.fullmatch(r"sha256:[0-9a-f]{64}", str(item.get("sha256") or "")):
                continue
            local_target = jobs / rel
            if (
                local_target.is_file()
                and item.get("size") is not None
                and local_target.stat().st_size == item.get("size")
            ):
                continue
            entry = dict(item)
            entry.setdefault("size", 0)
            bindings[rel] = entry

    if not bindings:
        return {}
    from . import handoff as handoff_mod

    return handoff_mod.fetch_handoff(bindings, jobs, workers=spec.runtime.handoff_concurrency)


def _write_progress(root: Path, result: dict) -> None:
    tmp = root / ".submission.tmp"
    tmp.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    tmp.replace(root / "submission.json")


def submit_workflow(
    spec: WorkflowSpec,
    script: Path,
    manifest: PatientManifest,
    *,
    lifetime: int | None,
    rank: bool,
    sample: str | None,
    reconcile: bool,
    design_vaccine: bool = True,
    vaxrank_extra_args: Sequence[str] = (),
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
    result: dict = {
        "invocation": invocation,
        "started_at": datetime.now(UTC).isoformat(),
        "state": "failed",
        "jobs": str(jobs),
    }
    try:
        _write_progress(root, {**result, "state": "running"})
        proc = subprocess.run(
            command,
            env={**os.environ, "MAGNETAR_RUN_DIR": str(root), "MAGNETAR_INVOCATION": invocation},
            stdout=sys.stderr,
            check=False,
        )
        if proc.returncode:
            raise RuntimeError(f"runplz exited with code {proc.returncode}")
        if read_status(spec, root / "events.jsonl")["state"] != "completed":
            raise RuntimeError("No complete real driver run recorded. Check events.jsonl.")
        result["driver_seconds"] = round(time.monotonic() - started, 3)
        if rank:
            _write_progress(root, {**result, "state": "finalizing"})
            if spec.runtime.handoff_root:
                materialized = materialize_handoff_ranking_artifacts(spec, root, jobs)
                if materialized:
                    result["materialized_handoff_artifacts"] = materialized
            if not any(p.is_file() and p.name.endswith((".vcf", ".vcf.gz")) for p in jobs.rglob("*")):
                raise RuntimeError("No variant calls delivered to jobs/. Check runplz publication receipts.")
            extra_args = (
                "--output-csv",
                str(jobs / "vaxrank" / f"{name}.ranked_candidates.csv"),
                *vaxrank_extra_args,
            )
            effective_design = design_vaccine and "--no-vaccine-design" not in extra_args
            postprocess_kwargs: dict = {
                "sample": name,
                "manifest": manifest,
                "reconcile_vcfs": reconcile,
                "execute_vaxrank": True,
                "vaxrank_extra_args": extra_args,
            }
            if not effective_design:
                postprocess_kwargs["design_vaccine"] = False
            summary = run_postprocess_pipeline(jobs, **postprocess_kwargs)
            outputs = {
                "vaxrank": jobs / "vaxrank" / f"{name}.ranked_candidates.csv",
                "isovar": jobs / "isovar" / f"{name}.isovar.csv",
                "topiary": jobs / "topiary" / f"{name}.epitopes.tsv",
            }
            if not summary.vaxrank_executed or not all(p.is_file() and p.stat().st_size for p in outputs.values()):
                raise RuntimeError("Missing Vaxrank, Isovar or Topiary results after finalization")
            vx_cmd = tuple(getattr(summary, "vaxrank_command", ()) or ())
            if effective_design and vx_cmd:
                expected_designs = requested_design_files(vx_cmd[1:], design_vaccine=True)
                if expected_designs:
                    verified_designs = verify_vaxrank_design_outputs(expected_designs)
                    result["design_outputs"] = [str(p) for p in verified_designs]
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
