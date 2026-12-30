"""Offline workflow monitoring and what-if estimates using only the Python standard library."""

from __future__ import annotations

import heapq
import importlib
import json
import math
import os
import time
from collections import deque
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .cloud import GCP_BOOT_DISK_HOURLY_USD, GCP_HOURLY_USD
from .dashboard import (
    DashboardServer,
    _derive_stage_phase,
    _derive_stage_progress,
    _derive_stage_telemetry,
    _derive_summary,
    format_decision_rows,
    render_html,
    status_page,
)
from .dispatch import next_ready
from .workflow import WorkflowSpec, load_workflow_spec

PREBAKE_PROGRESS_SCHEMA = "magnetar.prebake_progress.v1"
VALID_PREBAKE_STATUSES: tuple[str, ...] = ("pending", "running", "done", "failed", "skipped")


def read_status(spec: WorkflowSpec, log: Path, *, at: datetime | None = None) -> dict[str, Any]:
    """Replay the most recent invocation, ignoring a partial line during writes."""
    run_id = spec.metadata.get("run_id")
    rows: dict[str, dict[str, Any]] = {
        s.stage_id: {
            "stage": s.stage_id,
            "total": len(s.scatter_items) if s.is_scattered else 1,
            "done": 0,
            "cached": 0,
            "state": "waiting",
            "start_s": None,
            "end_s": None,
        }
        for s in spec.stages
    }
    history = []
    if log.is_file():
        for line in log.read_bytes().splitlines(keepends=True):
            if not line.endswith(b"\n") or not line.strip():
                continue
            try:
                event = json.loads(line)
            except (ValueError, UnicodeError):
                continue
            if (
                not isinstance(event, dict)
                or event.get("run_id") != run_id
                or not {"at", "elapsed_s", "state", "stage"} <= event.keys()
            ):
                continue
            try:
                timestamp = datetime.fromisoformat(event["at"])
                elapsed = float(event["elapsed_s"])
            except (ValueError, TypeError, OverflowError):
                continue
            if timestamp.tzinfo is None or not math.isfinite(elapsed) or elapsed < 0:
                continue
            key = event["stage"]
            if at is not None and timestamp > at:
                if key is None and event["state"] == "started":
                    break
                continue
            if key is not None:
                if not isinstance(key, str) or key not in rows:
                    continue
                shard = event.get("shard")
                if shard is not None and (type(shard) is not int or not 1 <= shard <= rows[key]["total"]):
                    continue
                if rows[key]["total"] > 1 and shard is None:
                    continue
                if event["state"] not in ("quota_wait", "placement_wait", "submitted", "failed", "completed", "simulated", "cached"):
                    continue
            elif event["state"] not in ("started", "failed", "completed", "simulated"):
                continue
            if event["stage"] is None and event["state"] == "started":
                history.clear()
            if history or (key is None and event["state"] == "started"):
                history.append(event)
    state = "planned"
    elapsed = 0.0
    finished = set()
    for event in history:
        key = event["stage"]
        elapsed = float(event["elapsed_s"])
        status = event["state"]
        if key is None:
            state = "running" if status == "started" else status
            continue
        row = rows[key]
        if row["start_s"] is None:
            row["start_s"] = elapsed
        if status in ("cached", "completed", "simulated"):
            identity = (key, event.get("shard") or 1)
            if identity in finished:
                continue
            finished.add(identity)
            row["done"] += 1
            row["cached"] += int(status == "cached")
        if type(event.get("worker_peak_rss_mb")) in (float, int):
            row["peak_rss_mb"] = max(row.get("peak_rss_mb", 0), event["worker_peak_rss_mb"])
        if status in ("quota_wait", "placement_wait") and row["state"] != "failed":
            row["state"] = status
        elif status == "failed" or row["state"] == "failed":
            row["state"] = "failed"
            row["end_s"] = elapsed
        elif row["done"] == row["total"]:
            row["state"] = "cached" if row["cached"] == row["total"] else ("simulated" if status == "simulated" else "completed")
            row["end_s"] = elapsed
        elif row["state"] != "failed":
            row["state"] = "submitted"
    if state == "completed" and any(r["state"] not in ("completed", "cached") for r in rows.values()):
        state = "incomplete"
    if state == "running":
        elapsed = max(elapsed, ((at or datetime.now(UTC)) - datetime.fromisoformat(history[0]["at"])).total_seconds())
    for row in rows.values():
        if state == "failed" and row["state"] in ("waiting", "submitted", "quota_wait", "placement_wait"):
            row["state"] = "blocked"
        if row["start_s"] is not None:
            stop = row["end_s"] if row["end_s"] is not None else elapsed
            row["elapsed_s"] = round(stop - row["start_s"], 3)
    return {
        "run_id": run_id,
        "state": state,
        "elapsed_s": round(elapsed, 3),
        "last_event": history[-1]["at"] if history else None,
        "stages": list(rows.values()),
    }


def read_decisions(path, run_id, stages, *, at=None):
    """Read only complete events and the public scheduling fields."""
    records = []
    if not path.is_file():
        return records
    with path.open("rb") as stream:
        for line in stream:
            if not line.endswith(b"\n"):
                continue
            try:
                row = json.loads(line)
                if not isinstance(row, dict) or row.get("run_id") != run_id:
                    continue
                timestamp = datetime.fromisoformat(row["at"])
                if timestamp.tzinfo is None:
                    continue
                if row.get("decision") == "start":
                    # A newer invocation may include older, buffered placement observations.
                    if at is not None and timestamp > at:
                        break
                    records.clear()
                    continue
                if (
                    (at is not None and timestamp > at)
                    or not isinstance(row.get("stage"), str) or row["stage"] not in stages
                    or not all(isinstance(row.get(k), str) for k in ("decision", "reason"))
                ):
                    continue
            except (KeyError, ValueError, TypeError, UnicodeError):
                continue
            visible = {
                k: row[k]
                for k in (
                    "at", "stage", "decision", "reason", "machine", "zone", "provisioning", "gpu", "region", "backend",
                    "from_machine", "from_gpu", "from_region", "to_machine", "to_gpu", "to_region",
                )
                if isinstance(row.get(k), str)
            }
            for k in (
                "gpus", "cpu", "ram_gib", "limit_usd", "transfer_usd", "input_bytes", "output_bytes", "elapsed_s",
                "depth", "active", "alternatives", "bypasses", "parents", "cpu_free", "gpu_free", "ram_free",
                "files", "verified_bytes", "bytes_transferred", "uploaded_bytes", "retries", "peak_concurrency",
                "device", "vram", "scratch", "transfers", "attempt", "placement_attempt", "queue_limit_s", "shard", "preference",
                "cpu_percent", "gpu_percent",
            ):
                v = row.get(k)
                if type(v) in (int, float) and 0 <= v < 1e25:
                    visible[k] = v
            records.append(visible)
    # Worker events can arrive with a verified delivery, after later
    # driver decisions. Keep the original append order for equal times.
    records.sort(key=lambda row: datetime.fromisoformat(row["at"]))
    return records


def worker_decision(run_id, stage, row):
    """Project a worker admission event onto the same public trace as driver decisions."""
    task = row["task"]
    if not isinstance(task, str) or not task or len(task) > 80 or not all(
        c.isascii() and (c.isalnum() or c in "-_.") for c in task
    ):
        raise ValueError("Invalid task name")
    action = {"wait": "waiting", "start": "started", "released": "released", "failed": "failed"}[row["event"]]
    blocked = [key for key in ("cpu", "ram", "scratch", "gpu", "transfers") if key in row.get("blocked", [])]
    request = row.get("request", {})
    free = row.get("available", row.get("observed", {}))
    result = {
        "run_id": run_id, "stage": stage, "decision": "task " + action,
        "at": datetime.fromtimestamp(row["at"], UTC).isoformat(),
        "reason": task + (" needs " + ", ".join(blocked) if blocked else ""),
    }
    for target, value in (
        ("device", row.get("device")), ("vram", row.get("vram")), ("cpu", request.get("cpu")),
        ("ram_gib", request.get("ram")), ("scratch", request.get("scratch")),
        ("transfers", request.get("transfers")), ("cpu_free", free.get("cpu")), ("ram_free", free.get("ram")),
    ):
        if type(value) is int and value >= 0 and (value or target not in ("scratch", "transfers", "vram")):
            result[target] = value
    return result


def decision_rows(data):
    yield from format_decision_rows(data)


def telemetry_alerts(decisions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Derive actionable live/retrospective bottleneck alerts from runplz 5.13 observations."""
    by_stage_kind: dict[tuple[str, str], dict[str, Any]] = {}
    for event in decisions:
        stage = event.get("stage")
        decision = event.get("decision")
        if not isinstance(stage, str):
            continue
        if decision == "telemetry":
            cpu = event.get("cpu_percent")
            gpu = event.get("gpu_percent")
            if (
                isinstance(cpu, (int, float)) and not isinstance(cpu, bool)
                and isinstance(gpu, (int, float)) and not isinstance(gpu, bool)
            ):
                if cpu >= 90.0 and gpu <= 25.0:
                    by_stage_kind[(stage, "cpu_saturated_gpu")] = {
                        "stage": stage,
                        "kind": "cpu_saturated_gpu",
                        "severity": "warning",
                        "at": event["at"],
                        "message": f"CPU-saturated GPU ({cpu:.1f}% CPU, {gpu:.1f}% GPU)",
                    }
                elif gpu <= 5.0 and cpu < 50.0:
                    by_stage_kind[(stage, "gpu_idle")] = {
                        "stage": stage,
                        "kind": "gpu_idle",
                        "severity": "warning",
                        "at": event["at"],
                        "message": f"GPU idle ({gpu:.1f}% GPU, {cpu:.1f}% CPU)",
                    }
        elif decision == "publication":
            uploaded = event.get("uploaded_bytes")
            elapsed = event.get("elapsed_s")
            retries = event.get("retries", 0)
            if (
                isinstance(uploaded, (int, float)) and not isinstance(uploaded, bool)
                and isinstance(elapsed, (int, float)) and not isinstance(elapsed, bool)
                and uploaded >= (256 << 20)
                and elapsed > 0
            ):
                mib_s = (uploaded / (1 << 20)) / elapsed
                if mib_s < 50.0:
                    by_stage_kind[(stage, "slow_upload")] = {
                        "stage": stage,
                        "kind": "slow_upload",
                        "severity": "warning",
                        "at": event["at"],
                        "message": f"Slow upload ({mib_s:.1f} MiB/s over {uploaded / (1 << 30):.2f} GiB)",
                    }
            if isinstance(retries, int) and not isinstance(retries, bool) and retries >= 3:
                by_stage_kind[(stage, "upload_retries")] = {
                    "stage": stage,
                    "kind": "upload_retries",
                    "severity": "warning",
                    "at": event["at"],
                    "message": f"Repeated upload retries ({retries})",
                }
    return sorted(by_stage_kind.values(), key=lambda row: (row["stage"], row["kind"]))


def _parse_iso_dt(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        dt = datetime.fromisoformat(value.strip())
    except ValueError:
        return None
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=UTC)


def _normalize_prebake_step(
    raw: Mapping[str, Any],
    *,
    default_index: int,
    default_total: int,
    now: datetime,
) -> dict[str, Any]:
    raw_idx = raw.get("step_index")
    step_index = int(raw_idx) if type(raw_idx) is int and raw_idx >= 1 else default_index
    raw_tot = raw.get("total_steps")
    total_steps = int(raw_tot) if type(raw_tot) is int and raw_tot >= 1 else default_total
    step_id = str(raw.get("step_id") or f"step_{step_index}")
    label = str(raw.get("label") or step_id)
    raw_status = str(raw.get("status") or "pending").strip().lower()
    status = raw_status if raw_status in VALID_PREBAKE_STATUSES else "pending"

    raw_pct = raw.get("percent")
    if isinstance(raw_pct, (int, float)) and not isinstance(raw_pct, bool) and math.isfinite(raw_pct):
        percent = round(min(100.0, max(0.0, float(raw_pct))), 1)
    elif status in ("done", "skipped"):
        percent = 100.0
    elif status == "running":
        percent = 50.0
    else:
        percent = 0.0

    started_dt = _parse_iso_dt(raw.get("started_at"))
    ended_dt = _parse_iso_dt(raw.get("ended_at"))
    started_at = started_dt.astimezone(UTC).isoformat() if started_dt else None
    ended_at = ended_dt.astimezone(UTC).isoformat() if ended_dt else None

    raw_elapsed = raw.get("elapsed_s")
    elapsed_s: float | None = None
    if isinstance(raw_elapsed, (int, float)) and not isinstance(raw_elapsed, bool) and math.isfinite(raw_elapsed) and raw_elapsed >= 0:
        elapsed_s = round(float(raw_elapsed), 3)
    elif started_dt is not None:
        end_ref = ended_dt if ended_dt is not None else (now if status == "running" else None)
        if end_ref is not None:
            elapsed_s = round(max(0.0, (end_ref - started_dt).total_seconds()), 3)

    detail = str(raw.get("detail") or "")
    return {
        "step_index": step_index,
        "total_steps": max(total_steps, step_index),
        "step_id": step_id,
        "label": label,
        "status": status,
        "percent": percent,
        "started_at": started_at,
        "ended_at": ended_at,
        "elapsed_s": elapsed_s,
        "detail": detail,
    }


def _find_prebake_progress_file(root: Path, explicit: str | Path | None = None) -> Path | None:
    if explicit is not None:
        candidate = Path(explicit)
        return candidate if candidate.is_file() else None
    candidates = (
        root / "prebake-progress.json",
        root / "prebake-progress.jsonl",
        root.parent / "prebake-progress.json",
        root.parent / "prebake-progress.jsonl",
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def read_prebake_progress(
    root: str | Path,
    *,
    path: str | Path | None = None,
    at: datetime | None = None,
) -> dict[str, Any] | None:
    """Ingest structured prebake progress from ``prebake-progress.json`` or ``.jsonl``."""
    target = _find_prebake_progress_file(Path(root), path)
    if target is None:
        return None
    now = at.astimezone(UTC) if at is not None else datetime.now(UTC)
    top_meta: dict[str, Any] = {}
    step_records: dict[str, dict[str, Any]] = {}

    def merge_step(raw: Mapping[str, Any], order: int) -> None:
        key = str(raw.get("step_id") or f"step_{raw.get('step_index') or order}")
        prev = step_records.get(key, {})
        merged = dict(prev)
        for field in (
            "step_index",
            "total_steps",
            "step_id",
            "label",
            "status",
            "percent",
            "started_at",
            "ended_at",
            "elapsed_s",
            "detail",
        ):
            if field in raw and raw[field] is not None:
                if field == "started_at" and prev.get("started_at"):
                    continue
                merged[field] = raw[field]
        step_records[key] = merged

    try:
        raw_bytes = target.read_bytes()
    except OSError:
        return None
    if not raw_bytes.strip():
        return None

    if target.suffix.lower() == ".jsonl":
        order = 0
        for line in raw_bytes.splitlines(keepends=True):
            if not line.endswith(b"\n") or not line.strip():
                continue
            try:
                rec = json.loads(line)
            except (ValueError, UnicodeError):
                continue
            if not isinstance(rec, dict):
                continue
            if at is not None:
                rec_ts = _parse_iso_dt(rec.get("updated_at") or rec.get("ended_at") or rec.get("started_at") or rec.get("at"))
                if rec_ts is not None and rec_ts > now:
                    continue
            if isinstance(rec.get("steps"), list):
                top_meta = {k: v for k, v in rec.items() if k != "steps"}
                step_records.clear()
                for idx, item in enumerate(rec["steps"], 1):
                    if isinstance(item, Mapping):
                        merge_step(item, idx)
            elif "step_id" in rec or "step_index" in rec:
                order += 1
                merge_step(rec, order)
    else:
        try:
            doc = json.loads(raw_bytes.decode("utf-8"))
        except (ValueError, UnicodeError):
            return None
        if isinstance(doc, dict):
            if isinstance(doc.get("steps"), list):
                top_meta = {k: v for k, v in doc.items() if k != "steps"}
                for idx, item in enumerate(doc["steps"], 1):
                    if isinstance(item, Mapping):
                        merge_step(item, idx)
            elif "step_id" in doc or "step_index" in doc:
                merge_step(doc, 1)
            else:
                return None
        elif isinstance(doc, list):
            for idx, item in enumerate(doc, 1):
                if isinstance(item, Mapping):
                    merge_step(item, idx)
        else:
            return None

    if not step_records and not top_meta:
        return None

    raw_total = top_meta.get("total_steps")
    declared_total = int(raw_total) if type(raw_total) is int and raw_total >= 1 else 0
    max_step_total = max(
        (int(r["total_steps"]) for r in step_records.values() if type(r.get("total_steps")) is int and r["total_steps"] >= 1),
        default=0,
    )
    max_step_idx = max(
        (int(r["step_index"]) for r in step_records.values() if type(r.get("step_index")) is int and r["step_index"] >= 1),
        default=0,
    )
    total_steps = max(declared_total, max_step_total, max_step_idx, len(step_records), 1)
    steps = [
        _normalize_prebake_step(rec, default_index=i, default_total=total_steps, now=now)
        for i, rec in enumerate(step_records.values(), 1)
    ]
    for step in steps:
        step["total_steps"] = total_steps
    steps.sort(key=lambda row: (row["step_index"], row["step_id"]))

    completed_steps = sum(1 for s in steps if s["status"] in ("done", "skipped"))
    running_steps = sum(1 for s in steps if s["status"] == "running")
    failed_steps = sum(1 for s in steps if s["status"] == "failed")
    if failed_steps:
        status = "failed"
    elif running_steps:
        status = "running"
    elif steps and completed_steps >= total_steps:
        status = "done"
    else:
        raw_top_status = str(top_meta.get("status") or "pending").strip().lower()
        status = raw_top_status if raw_top_status in VALID_PREBAKE_STATUSES else "pending"

    if steps:
        weighted_sum = sum(100.0 if s["status"] in ("done", "skipped") else s["percent"] for s in steps)
        percent = round(min(100.0, max(0.0, weighted_sum / total_steps)), 1)
    else:
        raw_p = top_meta.get("percent")
        percent = round(min(100.0, max(0.0, float(raw_p))), 1) if isinstance(raw_p, (int, float)) else 0.0

    started_candidates = [dt for dt in (_parse_iso_dt(top_meta.get("started_at")), *(_parse_iso_dt(s["started_at"]) for s in steps)) if dt is not None]
    started_dt = min(started_candidates) if started_candidates else None
    updated_candidates = [
        dt
        for dt in (
            _parse_iso_dt(top_meta.get("updated_at")),
            *(_parse_iso_dt(s["ended_at"]) for s in steps),
            *(_parse_iso_dt(s["started_at"]) for s in steps),
        )
        if dt is not None
    ]
    updated_dt = max(updated_candidates) if updated_candidates else None

    raw_top_elapsed = top_meta.get("elapsed_s")
    elapsed_s: float | None = None
    if isinstance(raw_top_elapsed, (int, float)) and not isinstance(raw_top_elapsed, bool) and math.isfinite(raw_top_elapsed) and raw_top_elapsed >= 0:
        elapsed_s = round(float(raw_top_elapsed), 3)
    elif started_dt is not None:
        if at is not None:
            end_ref = now if status == "running" else (updated_dt or started_dt)
        else:
            end_ref = updated_dt if updated_dt is not None else (now if status == "running" else started_dt)
        elapsed_s = round(max(0.0, (end_ref - started_dt).total_seconds()), 3)
    else:
        step_times = [s["elapsed_s"] for s in steps if isinstance(s["elapsed_s"], (int, float))]
        if step_times:
            elapsed_s = round(sum(step_times), 3)

    current_step = next(
        (s["label"] for s in steps if s["status"] in ("running", "failed")),
        steps[-1]["label"] if steps else None,
    )
    out: dict[str, Any] = {
        "schema": PREBAKE_PROGRESS_SCHEMA,
        "status": status,
        "total_steps": total_steps,
        "completed_steps": completed_steps,
        "running_steps": running_steps,
        "failed_steps": failed_steps,
        "percent": percent,
        "started_at": started_dt.astimezone(UTC).isoformat() if started_dt else None,
        "updated_at": updated_dt.astimezone(UTC).isoformat() if updated_dt else None,
        "elapsed_s": elapsed_s,
        "current_step": current_step,
        "source": target.name,
        "steps": steps,
    }
    if isinstance(top_meta.get("image"), str) and top_meta["image"].strip():
        out["image"] = top_meta["image"].strip()
    return out


def _compute_budget_status(spec: WorkflowSpec, root: Path, data: Mapping[str, Any]) -> dict[str, Any] | None:
    budget_file = root / "budget.json"
    budget_doc: dict[str, Any] = {}
    if budget_file.is_file():
        try:
            loaded = json.loads(budget_file.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                budget_doc = loaded
        except (OSError, ValueError):
            budget_doc = {}

    stage_map = spec.stage_map()
    raw_workers = budget_doc.get("workers_usd")
    workers_usd: dict[str, Any] = raw_workers if isinstance(raw_workers, dict) else {}
    prior_usd = float(budget_doc.get("prior_usd") or 0.0) if isinstance(budget_doc.get("prior_usd"), (int, float)) else 0.0
    limit_usd = float(budget_doc["limit_usd"]) if isinstance(budget_doc.get("limit_usd"), (int, float)) else None
    planned_expected = (
        float(budget_doc["expected_usd"]) if isinstance(budget_doc.get("expected_usd"), (int, float)) else None
    )
    planned_upper = (
        float(budget_doc["planned_upper_usd"]) if isinstance(budget_doc.get("planned_upper_usd"), (int, float)) else None
    )

    stage_machine: dict[str, str] = {}
    stage_transfer_usd: dict[str, float] = {}
    decision_limits: dict[str, float] = {}
    for entry in data.get("decisions") or ():
        stage = entry.get("stage")
        if not isinstance(stage, str):
            continue
        if entry.get("decision") in ("allocated", "request") and isinstance(entry.get("machine"), str):
            stage_machine[stage] = entry["machine"]
        if (
            entry.get("decision") in ("allocated", "transfer", "remote_transfer")
            and isinstance(entry.get("transfer_usd"), (int, float))
        ):
            stage_transfer_usd[stage] = max(stage_transfer_usd.get(stage, 0.0), float(entry["transfer_usd"]))
        if isinstance(entry.get("limit_usd"), (int, float)):
            decision_limits[stage] = max(decision_limits.get(stage, 0.0), float(entry["limit_usd"]))
    transfer_usd = sum(stage_transfer_usd.values())

    stage_costs: dict[str, float] = {}
    for row in data.get("stages") or ():
        name = row["stage"]
        elapsed_s = row.get("elapsed_s")
        if not isinstance(elapsed_s, (int, float)) or elapsed_s <= 0:
            continue
        stage_spec = stage_map.get(name)
        machine = stage_machine.get(name) or (
            str(stage_spec.params.get("shape")) if stage_spec and stage_spec.params.get("shape") else None
        )
        cost: float | None = None
        if machine and machine in GCP_HOURLY_USD:
            cost = (GCP_HOURLY_USD[machine] + GCP_BOOT_DISK_HOURLY_USD) * (float(elapsed_s) / 3600.0)
        elif name in workers_usd and isinstance(workers_usd[name], (int, float)):
            timeout_s = row.get("timeout_s") or (stage_spec.resources.timeout_seconds if stage_spec else None) or 3600
            cost = float(workers_usd[name]) * min(1.0, float(elapsed_s) / max(float(timeout_s), 1.0))
        elif stage_spec and isinstance(stage_spec.resources.max_hourly_usd, (int, float)):
            cost = float(stage_spec.resources.max_hourly_usd) * (float(elapsed_s) / 3600.0)
        if cost is not None:
            stage_costs[name] = round(cost, 4)

    if limit_usd is None and decision_limits:
        limit_usd = round(sum(decision_limits.values()), 2)
    if not budget_doc and not stage_costs and transfer_usd <= 0 and limit_usd is None:
        return None
    estimated_usd = round(prior_usd + transfer_usd + sum(stage_costs.values()), 2)
    cap = limit_usd if (limit_usd is not None and limit_usd > 0) else (planned_upper if planned_upper and planned_upper > 0 else None)
    budget_pct = round(min(100.0, estimated_usd / cap * 100.0), 1) if cap else None
    return {
        "estimated_usd": estimated_usd,
        "prior_usd": round(prior_usd, 2),
        "transfer_usd": round(transfer_usd, 2),
        "limit_usd": round(limit_usd, 2) if limit_usd is not None else None,
        "expected_plan_usd": round(planned_expected, 2) if planned_expected is not None else None,
        "planned_upper_usd": round(planned_upper, 2) if planned_upper is not None else None,
        "budget_percent": budget_pct,
        "stage_costs_usd": stage_costs,
    }


def resolve_stage_estimated_duration(
    stage: Any,
    *,
    row: Mapping[str, Any] | None = None,
    scheduled_durations: Mapping[str, float] | None = None,
    empirical_durations: Mapping[str, float] | None = None,
) -> tuple[float | None, str]:
    """Return calibrated ``(duration_seconds, source)`` for one stage, preferring empirical/scheduled estimates over timeout ceilings."""
    sid = stage.stage_id
    if empirical_durations and isinstance(empirical_durations.get(sid), (int, float)) and empirical_durations[sid] > 0:
        return float(empirical_durations[sid]), "empirical"
    if scheduled_durations and isinstance(scheduled_durations.get(sid), (int, float)) and scheduled_durations[sid] > 0:
        return float(scheduled_durations[sid]), "scheduled_estimate"
    active_impl = getattr(stage, "active_implementation", None)
    impl_dur = getattr(active_impl, "estimated_duration_s", None) if active_impl is not None else None
    if isinstance(impl_dur, (int, float)) and impl_dur > 0:
        return float(impl_dur), "implementation_estimate"
    params = getattr(stage, "params", None) or {}
    for key in ("estimated_duration_s", "target_seconds"):
        raw = params.get(key)
        if isinstance(raw, (int, float)) and raw > 0:
            return float(raw), "stage_param"
        if isinstance(raw, str):
            try:
                val = float(raw)
                if val > 0:
                    return val, "stage_param"
            except ValueError:
                pass
    if row is not None:
        raw_est = row.get("estimated_duration_s")
        if isinstance(raw_est, (int, float)) and raw_est > 0:
            return float(raw_est), "scheduled_estimate"
        raw_target = row.get("target_s")
        raw_timeout = row.get("timeout_s")
        if isinstance(raw_target, (int, float)) and raw_target > 0 and raw_target != raw_timeout:
            return float(raw_target), "stage_param"
    timeout_s = (
        (row.get("timeout_s") if row is not None else None)
        or getattr(stage.resources, "timeout_seconds", None)
    )
    if isinstance(timeout_s, (int, float)) and timeout_s > 0:
        return float(timeout_s), "timeout_ceiling"
    return None, "none"


def load_scheduled_durations(root: Path) -> dict[str, float]:
    """Read per-stage ``estimated_duration_s`` from ``schedule_plan.json`` (falling back to ``budget.json``)."""
    out: dict[str, float] = {}
    budget_path = root / "budget.json"
    if budget_path.is_file():
        try:
            bdoc = json.loads(budget_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            bdoc = {}
        if isinstance(bdoc, dict) and isinstance(bdoc.get("expected_stage_minutes"), dict):
            for sid, mins in bdoc["expected_stage_minutes"].items():
                if isinstance(sid, str) and isinstance(mins, (int, float)) and mins > 0:
                    out[sid] = round(float(mins) * 60.0, 2)
    plan_path = root / "schedule_plan.json"
    if not plan_path.is_file():
        return out
    try:
        doc = json.loads(plan_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return out
    if not isinstance(doc, dict):
        return out
    for entry in doc.get("stage_decisions") or ():
        if not isinstance(entry, dict):
            continue
        sid = entry.get("stage_id")
        dur = entry.get("estimated_duration_s")
        if isinstance(sid, str) and isinstance(dur, (int, float)) and dur > 0:
            out[sid] = float(dur)
    return out


def _estimate_dag_eta(
    spec: WorkflowSpec,
    data: Mapping[str, Any],
    *,
    scheduled_durations: Mapping[str, float] | None = None,
    empirical_durations: Mapping[str, float] | None = None,
) -> float | None:
    eta_s, _ = estimate_dag_eta_with_source(
        spec,
        data,
        scheduled_durations=scheduled_durations,
        empirical_durations=empirical_durations,
    )
    return eta_s


def estimate_dag_eta_with_source(
    spec: WorkflowSpec,
    data: Mapping[str, Any],
    *,
    scheduled_durations: Mapping[str, float] | None = None,
    empirical_durations: Mapping[str, float] | None = None,
) -> tuple[float | None, str]:
    """Compute critical-path remaining ETA using calibrated durations before falling back to timeout ceilings."""
    state = str(data.get("state") or "planned")
    if state in ("completed", "cached", "simulated"):
        return 0.0, "completed"
    if state not in ("running", "finalizing"):
        return None, "none"
    rows_by_id = {row["stage"]: row for row in data.get("stages") or ()}
    stage_map = spec.stage_map()
    remaining_by_stage: dict[str, float] = {}
    sources_used: set[str] = set()
    has_targets = False
    for sid, stage in stage_map.items():
        row = rows_by_id.get(sid)
        if row is None or row["state"] in ("completed", "cached", "simulated"):
            remaining_by_stage[sid] = 0.0
            continue
        target, source = resolve_stage_estimated_duration(
            stage,
            row=row,
            scheduled_durations=scheduled_durations,
            empirical_durations=empirical_durations,
        )
        if target is not None and target > 0:
            has_targets = True
            elapsed = float(row.get("elapsed_s") or 0.0)
            pct = float(row.get("progress_pct") or 0.0)
            if pct >= 15.0 and elapsed > 0:
                est_rem = min(float(target), elapsed * (100.0 - pct) / pct)
                sources_used.add("progress_extrapolation")
            else:
                est_rem = max(0.0, float(target) - elapsed)
                sources_used.add(source)
            remaining_by_stage[sid] = est_rem
        else:
            remaining_by_stage[sid] = 0.0
    if has_targets:
        finish: dict[str, float] = {}
        for wave in spec.execution_waves():
            for stage in wave:
                sid = stage.stage_id
                parent_finish = max((finish.get(p, 0.0) for p in stage.depends_on), default=0.0)
                finish[sid] = parent_finish + remaining_by_stage.get(sid, 0.0)
        for preferred in ("empirical", "scheduled_estimate", "implementation_estimate", "stage_param", "progress_extrapolation", "timeout_ceiling"):
            if preferred in sources_used:
                return round(max(finish.values(), default=0.0), 1), preferred
        return round(max(finish.values(), default=0.0), 1), "calibrated"
    summary = _derive_summary(data, list(rows_by_id.values()))
    eta_val = summary.get("eta_s")
    return (float(eta_val), "summary_fallback") if isinstance(eta_val, (int, float)) else (None, "none")


def render_status(
    data: dict[str, Any],
    *,
    dashboard: bool = False,
    refresh: bool = False,
    live_api: str | None = None,
) -> str:
    heading = f"{data['run_id'] or 'Workflow'} • {data['state']} • {data['elapsed_s']:.1f}s"
    if data.get("as_of"):
        heading = f"Dispatch replay at {data['as_of']} • {heading}"
    last = f"Last event {data['last_event'] or 'pending'}"
    rows = [("Stage", "Status", "Done", "Cached", "Elapsed")]
    for row in data["stages"]:
        duration = f"{row['elapsed_s']:.1f}s" if "elapsed_s" in row and row["elapsed_s"] is not None else "—"
        if row.get("waiting_for"):
            duration = "Needs " + ", ".join(row["waiting_for"])
        rows.append((row["stage"], row["state"], f"{row['done']}/{row['total']}", str(row["cached"]), duration))
    decisions = list(decision_rows(data))
    alerts = data.get("alerts") if "alerts" in data else telemetry_alerts(data.get("decisions", ()))
    if not dashboard:
        lines = [heading, last]
        prebake = data.get("prebake")
        if isinstance(prebake, Mapping):
            lines.append(
                f"Prebake • {prebake.get('status')} • {prebake.get('completed_steps')}/{prebake.get('total_steps')} steps • {prebake.get('percent')}%"
            )
            for step in prebake.get("steps") or ():
                st_elapsed = f"{step['elapsed_s']:.1f}s" if isinstance(step.get("elapsed_s"), (int, float)) else "—"
                lines.append(
                    f"  [{step['step_index']}/{step['total_steps']}] {step['label']:<42} {step['status']:<8} {step['percent']:>5.1f}%  {st_elapsed}"
                )
        lines.extend("{:<34} {:<12} {:<10} {:<8} {}".format(*r) for r in rows)
        if alerts:
            lines.append("Bottleneck alerts")
            lines.extend(f"  [{a['stage']}] {a['message']}" for a in alerts)
        if decisions:
            lines.append("Scheduling decisions (UTC, latest first)")
            lines.extend(" | ".join(v for v in row if v) for row in reversed(decisions))
        return "\n".join(lines)
    return status_page({**data, "alerts": alerts}, decisions, refresh, live_api=live_api)


def _bounds(value, field):
    if value is None:
        return None
    pair = value if isinstance(value, list) else [value, value]
    if (
        len(pair) != 2
        or any(type(v) not in (float, int) or not math.isfinite(v) or v < 0 for v in pair)
        or pair[0] > pair[1]
    ):
        raise ValueError(f"{field} must be a nonnegative number or an ordered pair")
    return pair


def _gcp_price(runtime, stage, duration):
    """Use runplz offline placement only. Never import or run the supplied workflow script."""
    if not runtime.gcp_project or not runtime.gcp_zone:
        return None
    try:
        rp = importlib.import_module("runplz")
        importlib.import_module("runplz.prices")
    except ImportError:
        return None
    app = rp.App("magnetar-estimate", gcp_config=rp.GcpConfig(**runtime.gcp_options()))

    @app.function(image=rp.Image.from_registry(stage.container_image), **stage.resources.runplz_options())
    def worker():
        pass

    plan = worker.plan("gcp", duration_seconds=duration)
    if not plan["ok"]:
        return None
    candidates = plan["candidates"]
    # Never assume the cheapest alternative wins, or that a partial quote is complete.
    if len(candidates) != 1:
        return None
    candidate = candidates[0]
    price = candidate["estimate"]
    if price.get("rate_source") != "bundled":
        return None
    return {
        "source": price["rate_source"], "rate_urls": price["rate_urls"],
        "machine": candidate["machine"], "zone": candidate["zone"], "as_of": price["as_of"],
        "hourly_usd": price["hourly_usd"], "billable_seconds": price["billable_seconds"],
        "allocation_usd": price["allocation_usd"],
    }


def estimate(spec: WorkflowSpec, rates: dict[str, Any]) -> dict[str, Any]:
    """Simulate bounded dispatch at the two endpoints of user-supplied duration and rate ranges."""
    if not isinstance(rates, dict) or set(rates) - {"cpu", "gpu", "stages", "storage_usd", "transfer_usd"}:
        raise ValueError("Expected a rate card with cpu, gpu, stages, storage_usd or transfer_usd")
    if not all(isinstance(rates.get(k, {}), dict) for k in ("cpu", "gpu", "stages")):
        raise ValueError("Expected JSON objects for cpu, gpu and stages")
    unknown = set()
    stages = spec.stage_map()
    by_stage = rates.get("stages", {})
    if set(by_stage) - set(stages):
        raise ValueError("Unknown stage in rate card")
    plans = {}
    quotes = {}
    for key, stage in stages.items():
        group = "gpu" if stage.resources.uses_gpu else "cpu"
        params = {**rates.get(group, {}), **by_stage.get(key, {})}
        if set(params) - {"seconds", "hourly_usd", "allocation"}:
            raise ValueError(f"Unknown rate card field for {key}")
        if "allocation" in params and (not isinstance(params["allocation"], str) or not params["allocation"].strip()):
            raise ValueError("Expected a nonempty allocation name")
        duration = _bounds(params.get("seconds"), "seconds")
        price = _bounds(params.get("hourly_usd"), "hourly_usd")
        if duration is None:
            unknown.add(key + ".seconds")
        if spec.runtime.backend == "gcp" and "hourly_usd" not in params and not params.get("allocation"):
            quote = _gcp_price(spec.runtime, stage, duration)
            if quote is not None:
                quotes[key] = quote
        if price is None:
            quote = quotes.get(key)
            if not quote or None in quote["hourly_usd"].values():
                unknown.add(key + ".hourly_usd")
            elif duration is not None and quote["allocation_usd"] is None:
                unknown.add(key + ".billing")
        plans[key] = (duration, price, params.get("allocation"))

    def critical_path(side):
        finish = {}
        for wave in spec.execution_waves():
            for stage in wave:
                duration = plans[stage.stage_id][0]
                finish[stage.stage_id] = (duration[side] if duration else 0) + max(
                    (finish[p] for p in stage.depends_on), default=0
                )
        return max(finish.values())

    requests = {k: {"resources": stage.resources.to_dict(), "retries": stage.retries} for k, stage in stages.items()}
    limits = (spec.runtime.max_cpus, spec.runtime.max_gpus, spec.runtime.max_memory_gb)

    def simulate(side):
        ready = deque(key for key, stage in stages.items() if not stage.depends_on)
        left = {key: len(stage.scatter_items) if stage.is_scattered else 1 for key, stage in stages.items()}
        pending = dict(left)
        active = []
        complete = set()
        windows = {}
        now = 0.0
        while ready or active:
            while ready and len(active) < spec.runtime.max_workers:
                key = next_ready(ready, (job[1] for job in active), requests, limits)
                if key is None:
                    break
                duration, price, allocation = plans[key]
                end = now + (duration[side] if duration else 0)
                pending[key] -= 1
                identity = ("shared", allocation) if allocation else ("call", key, pending[key])
                rate = price[side] if price else None
                start, stop, previous = windows.get(identity, (now, end, rate))
                if previous != rate:
                    raise ValueError(f"Inconsistent hourly rates for allocation {allocation}")
                windows[identity] = (start, max(stop, end), rate)
                heapq.heappush(active, (end, key))
                if pending[key]:
                    ready.append(key)
            now = active[0][0]
            while active and active[0][0] == now:
                _, key = heapq.heappop(active)
                left[key] -= 1
                if not left[key]:
                    complete.add(key)
                    for child, stage in stages.items():
                        if key in stage.depends_on and complete.issuperset(stage.depends_on):
                            ready.append(child)
        dollars = sum((stop - start) * rate / 3600 for start, stop, rate in windows.values() if rate is not None)
        for key, quote in quotes.items():
            if quote["allocation_usd"] is not None:
                stage = stages[key]
                count = len(stage.scatter_items) if stage.is_scattered else 1
                dollars += quote["allocation_usd"][side] * count
        return now, dollars

    times, costs = zip(simulate(0), simulate(1), strict=True)
    timed = not any(s.endswith(".seconds") for s in unknown)
    result: dict[str, Any] = {
        "seconds": sorted(times) if timed else None,
        "compute_usd": sorted(costs) if not unknown else None,
    }
    if quotes:
        result["runplz_per_call"] = quotes
    result["critical_path_seconds"] = [critical_path(i) for i in (0, 1)] if timed else None
    for field in ("storage_usd", "transfer_usd"):
        result[field] = _bounds(rates.get(field), field)
        if result[field] is None:
            unknown.add(field)
    total = (
        None
        if unknown
        else [sum(result[key][i] for key in ("compute_usd", "storage_usd", "transfer_usd")) for i in (0, 1)]
    )
    return {**result, "total_usd": total, "unknown": sorted(unknown)}


def submission_status(
    spec: WorkflowSpec,
    root: Path,
    *,
    at: datetime | None = None,
    prebake_path: str | Path | None = None,
) -> dict[str, Any]:
    """Include collection, telemetry, budget, prebake progress, and optional host-side ranking."""
    if at is not None and at.tzinfo is None:
        raise ValueError("--at requires a UTC or offset timestamp, for example 2026-12-20T16:00:00Z")
    data = read_status(spec, root / "events.jsonl", at=at)
    data["decisions"] = read_decisions(
        root / "decisions.jsonl", data["run_id"], {stage.stage_id for stage in spec.stages}, at=at,
    )
    data["alerts"] = telemetry_alerts(data["decisions"])
    stage_map = {s.stage_id: s for s in spec.stages}
    waiting = {r["stage"] for r in data["stages"] if r["state"] not in ("completed", "cached", "simulated")}
    reasons = {d["stage"]: d["reason"] for d in data["decisions"]}
    decisions_by_stage: dict[str, list[dict[str, Any]]] = {}
    for entry in data["decisions"]:
        decisions_by_stage.setdefault(entry["stage"], []).append(entry)
    alerts_by_stage: dict[str, list[dict[str, Any]]] = {}
    for alert in data["alerts"]:
        alerts_by_stage.setdefault(alert["stage"], []).append(alert)
    scheduled_durations = load_scheduled_durations(root)
    for row in data["stages"]:
        name = row["stage"]
        stage_spec = stage_map[name]
        if row["state"] == "waiting" and reasons.get(name) == "dependencies":
            row["waiting_for"] = [parent for parent in stage_spec.depends_on if parent in waiting]
        if stage_spec.resources.timeout_seconds and stage_spec.resources.timeout_seconds > 0:
            row["timeout_s"] = stage_spec.resources.timeout_seconds
        est_s, est_src = resolve_stage_estimated_duration(
            stage_spec,
            row=row,
            scheduled_durations=scheduled_durations,
        )
        if est_s is not None and est_s > 0:
            row["target_s"] = est_s
            row["eta_source"] = est_src
            if est_src != "timeout_ceiling":
                row["estimated_duration_s"] = est_s
        if stage_spec.resources.min_memory_gb and stage_spec.resources.min_memory_gb > 0:
            row["ram_limit_gib"] = stage_spec.resources.min_memory_gb
        s_decisions = decisions_by_stage.get(name, [])
        phase = _derive_stage_phase(row, s_decisions)
        row["phase"] = phase
        row["progress_pct"] = _derive_stage_progress(row, phase)
        row["telemetry"] = _derive_stage_telemetry(row, s_decisions)
        row["alerts"] = alerts_by_stage.get(name, [])

    data["prebake"] = read_prebake_progress(root, path=prebake_path, at=at)
    data["telemetry"] = {row["stage"]: row["telemetry"] for row in data["stages"] if row.get("telemetry")}

    if at is not None:
        # submission.json is a mutable snapshot and may belong to a later attempt.
        data["as_of"] = at.astimezone(UTC).isoformat()
        data["budget"] = _compute_budget_status(spec, root, data)
        summary = _derive_summary(data, data["stages"])
        eta_s, eta_source = estimate_dag_eta_with_source(spec, data, scheduled_durations=scheduled_durations)
        summary["eta_s"] = eta_s
        summary["eta_source"] = eta_source
        data["summary"] = summary
        return data

    path = root / "submission.json"
    if path.exists():
        progress = json.loads(path.read_text(encoding="utf-8"))
        state = progress["state"]
        if state in ("running", "finalizing"):
            if data["state"] != "failed":
                started = datetime.fromisoformat(progress["started_at"])
                data["elapsed_s"] = round(max(data["elapsed_s"], (datetime.now(UTC) - started).total_seconds()), 3)
                data["state"] = state
        elif state == "failed" or (state == "completed" and data["state"] == "completed"):
            data["state"] = state
            data["elapsed_s"] = progress["elapsed_seconds"]
            data["last_event"] = progress["ended_at"]

    data["budget"] = _compute_budget_status(spec, root, data)
    summary = _derive_summary(data, data["stages"])
    eta_s, eta_source = estimate_dag_eta_with_source(spec, data, scheduled_durations=scheduled_durations)
    summary["eta_s"] = eta_s
    summary["eta_source"] = eta_source
    data["summary"] = summary
    return data


def _resolve_active_run_root(root: Path) -> Path:
    """Resolve ``root`` or its newest direct child containing ``workflow_spec.json``."""
    if (root / "workflow_spec.json").is_file() or not root.is_dir():
        return root
    candidates: list[tuple[float, Path]] = []
    try:
        for child in root.iterdir():
            if not child.is_dir():
                continue
            spec_file = child / "workflow_spec.json"
            if spec_file.is_file():
                try:
                    mtime = spec_file.stat().st_mtime
                except OSError:
                    continue
                candidates.append((mtime, child))
    except OSError:
        return root
    if not candidates:
        return root
    candidates.sort(key=lambda item: (item[0], item[1].name))
    return candidates[-1][1]


def load_console_status(
    run_dir: str | Path,
    *,
    stage: str | None = None,
    at: datetime | None = None,
    prebake_path: str | Path | None = None,
    allow_empty: bool = False,
) -> dict[str, Any]:
    """Load live JSON console snapshot for a workflow directory (or prebake-only directory)."""
    base_root = Path(run_dir)
    root = _resolve_active_run_root(base_root)
    spec_path = root / "workflow_spec.json"
    if spec_path.is_file():
        spec = load_workflow_spec(spec_path)
        if stage is not None and stage not in spec.stage_map():
            raise ValueError(f"Unknown stage {stage}")
        data = submission_status(spec, root, at=at, prebake_path=prebake_path)
        if stage is not None:
            for key in ("decisions", "stages", "alerts"):
                if key in data:
                    data[key] = [row for row in data[key] if row["stage"] == stage]
            data["telemetry"] = {row["stage"]: row["telemetry"] for row in data["stages"] if row.get("telemetry")}
            data["summary"] = _derive_summary(data, data["stages"])
    else:
        prebake = read_prebake_progress(base_root, path=prebake_path, at=at)
        if prebake is None and not allow_empty:
            raise FileNotFoundError(f"Workflow spec not found: {spec_path}")
        state = prebake["status"] if prebake is not None else "planned"
        elapsed_s = float(prebake["elapsed_s"]) if (prebake and isinstance(prebake.get("elapsed_s"), (int, float))) else 0.0
        data = {
            "run_id": base_root.name,
            "state": state,
            "elapsed_s": round(elapsed_s, 3),
            "last_event": prebake.get("updated_at") if prebake else None,
            "stages": [],
            "decisions": [],
            "alerts": [],
            "telemetry": {},
            "budget": None,
            "prebake": prebake,
            "summary": _derive_summary({"state": state, "elapsed_s": elapsed_s}, []),
        }
    data["decision_rows"] = [list(row) for row in decision_rows(data)]
    data["server_time"] = datetime.now(UTC).isoformat()
    return data


def serve_dashboard(
    run_dir: str | Path,
    host: str = "127.0.0.1",
    port: int = 8765,
    publish_uri: str | Path | None = None,
    *,
    stage: str | None = None,
    publish_interval_s: float = 5.0,
    prebake_path: str | Path | None = None,
    blocking: bool = True,
) -> DashboardServer | int:
    """Serve the live auto-refreshing Magnetar web console via stdlib HTTP.

    Endpoints:
      - ``GET /``: live HTML console polling ``/api/status.json`` every 2s.
      - ``GET /api/status.json``: live JSON snapshot (run summary, stages, prebake, decisions, telemetry, budget).
      - ``GET /healthz``: ``{"ok": true}``.

    When ``blocking=False``, starts in a background daemon thread and returns the
    managed :class:`DashboardServer` handle (usable as a context manager).
    """
    root = Path(run_dir)
    if stage is not None and (root / "workflow_spec.json").is_file():
        spec = load_workflow_spec(root / "workflow_spec.json")
        if stage not in spec.stage_map():
            raise ValueError(f"Unknown stage {stage}")

    def loader() -> dict[str, Any]:
        return load_console_status(root, stage=stage, prebake_path=prebake_path, allow_empty=True)

    server = DashboardServer(
        loader,
        host=host,
        port=port,
        publish_uri=publish_uri,
        publish_interval_s=publish_interval_s,
    )
    if not blocking:
        return server.start_background()
    pub_note = f", publish_uri={publish_uri}" if publish_uri else ""
    print(f"Magnetar live console serving {server.url} (run_dir={root.resolve()}{pub_note})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


def inspect_workflow(args) -> int:
    root = Path(args.directory)
    if args.command == "estimate":
        spec = load_workflow_spec(root / "workflow_spec.json")
        rates = json.loads(Path(args.rates).read_text(encoding="utf-8")) if args.rates else {}
        data = estimate(spec, rates)
        if args.output_json:
            print(json.dumps(data, indent=2))
        else:
            print("Offline estimate using supplied durations and available rates")
            for key, value in data.items():
                print(key, value if value is not None else "unknown")
        return 0
    stage = getattr(args, "stage", None)
    prebake_path = getattr(args, "prebake_progress", None)
    if getattr(args, "serve", False):
        serve_dashboard(
            root,
            host=getattr(args, "host", "127.0.0.1"),
            port=getattr(args, "port", 8765),
            publish_uri=getattr(args, "publish_uri", None),
            stage=stage,
            prebake_path=prebake_path,
            blocking=True,
        )
        return 0
    active_root = _resolve_active_run_root(root)
    spec_path = active_root / "workflow_spec.json"
    at = datetime.fromisoformat(args.at) if getattr(args, "at", None) is not None else None
    if not spec_path.is_file():
        prebake = read_prebake_progress(root, path=prebake_path, at=at)
        if prebake is None:
            raise FileNotFoundError(f"Workflow spec not found: {spec_path}")
        if stage is not None:
            raise ValueError(f"Unknown stage {stage}")
        while True:
            data = load_console_status(root, at=at, prebake_path=prebake_path)
            watch = args.watch and data["state"] in ("running", "pending", "planned")
            if args.html:
                tmp = root / f".status-{os.getpid()}.tmp"
                tmp.write_text(render_html(data, refresh=watch), encoding="utf-8")
                tmp.replace(root / ("status-at.html" if at is not None else "status.html"))
            print(json.dumps(data) if args.output_json else render_status(data), flush=True)
            if not watch:
                return 0
            time.sleep(2)
    spec = load_workflow_spec(spec_path)
    if stage is not None and stage not in spec.stage_map():
        raise ValueError(f"Unknown stage {stage}")
    while True:
        data = submission_status(spec, active_root, at=at, prebake_path=prebake_path)
        if stage is not None:
            for key in ("decisions", "stages", "alerts"):
                if key in data:
                    data[key] = [row for row in data[key] if row["stage"] == stage]
        watch = args.watch and data["state"] in ("running", "planned", "finalizing")
        if args.html:
            tmp = active_root / f".status-{os.getpid()}.tmp"
            tmp.write_text(render_status(data, dashboard=True, refresh=watch), encoding="utf-8")
            tmp.replace(active_root / ("status-at.html" if at is not None else "status.html"))
        print(json.dumps(data) if args.output_json else render_status(data), flush=True)
        if not watch:
            return 0
        time.sleep(2)
