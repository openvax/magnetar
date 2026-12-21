"""Offline workflow monitoring and what-if estimates using only the Python standard library."""

from __future__ import annotations

import heapq
import importlib
import json
import math
import os
import time
from collections import deque
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .dashboard import status_page
from .dispatch import next_ready
from .workflow import WorkflowSpec, load_workflow_spec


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
                k: row[k] for k in ("at", "stage", "decision", "reason", "machine", "zone", "provisioning", "gpu", "region", "backend")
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
    for event in data.get("decisions", ()):
        stamp = datetime.fromisoformat(event["at"]).astimezone(UTC).strftime("%Y-%m-%d %H:%M:%S")
        location = "zone" if "zone" in event else "region"
        site = " ".join(str(event[k]) for k in ("machine", location, "provisioning") if k in event)
        detail = [f"{label} {event[k]}" for k, label in (
            ("preference", "preference"), ("shard", "shard"), ("attempt", "attempt"), ("placement_attempt", "placement"),
        ) if k in event]
        for k, unit in (
            ("queue_limit_s", "s queue limit"), ("files", "file" if event.get("files") == 1 else "files"),
            ("retries", "retry" if event.get("retries") == 1 else "retries"), ("peak_concurrency", "peak requests per file"),
            ("cpu", "CPU"), ("cpu_percent", "% CPU"), ("ram_gib", "GiB RAM"), ("gpus", event.get("gpu") or "GPU"),
            ("gpu_percent", "% GPU"),
            ("depth", "chain depth"), ("active", "active"), ("parents", "dependencies"),
            ("device", "device index"), ("vram", "GiB VRAM"), ("scratch", "GiB scratch"),
            ("transfers", "transfer slot" if event.get("transfers") == 1 else "transfer slots"),
            ("cpu_free", "CPU free"), ("gpu_free", "GPU free"), ("ram_free", "GiB free"),
            ("alternatives", "other ready"), ("bypasses", "bypasses"), ("elapsed_s", "s"),
        ):
            if k in event:
                detail.append(f"{event[k]} {unit}")
        if "uploaded_bytes" in event:
            count = event["uploaded_bytes"]
            detail.append(f"{count / 2**30:.2f} GiB uploaded" if count >= 2**30 else f"{count:,} bytes uploaded")
        if "verified_bytes" in event:
            count = event["verified_bytes"]
            detail.append(f"{count / 2**30:.2f} GiB verified" if count >= 2**30 else f"{count:,} bytes verified")
            if event.get("elapsed_s"):
                detail.append(f"{count / 2**20 / event['elapsed_s']:.1f} MiB/s effective")
        if "bytes_transferred" in event:
            detail.append(f"{event['bytes_transferred']:,} bytes transferred")
        if "input_bytes" in event:
            detail.append(f"{event['input_bytes'] / (1 << 30):.2f} GiB read")
        if "output_bytes" in event:
            detail.append(f"{event['output_bytes'] / (1 << 30):.2f} GiB write bound")
        for field, label in (("transfer_usd", "transfer estimate"), ("limit_usd", "worker budget")):
            if field in event:
                detail.append(f"${event[field]:.2f} {label}")
        yield (stamp, event["stage"], event["decision"], site, event["reason"], " · ".join(detail))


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


def render_status(data: dict[str, Any], *, dashboard: bool = False, refresh: bool = False) -> str:
    heading = f"{data['run_id'] or 'Workflow'} • {data['state']} • {data['elapsed_s']:.1f}s"
    if data.get("as_of"):
        heading = f"Dispatch replay at {data['as_of']} • {heading}"
    last = f"Last event {data['last_event'] or 'pending'}"
    rows = [("Stage", "Status", "Done", "Cached", "Elapsed")]
    for row in data["stages"]:
        duration = f"{row['elapsed_s']:.1f}s" if "elapsed_s" in row else "—"
        if row.get("waiting_for"):
            duration = "Needs " + ", ".join(row["waiting_for"])
        rows.append((row["stage"], row["state"], f"{row['done']}/{row['total']}", str(row["cached"]), duration))
    decisions = list(decision_rows(data))
    alerts = data.get("alerts") if "alerts" in data else telemetry_alerts(data.get("decisions", ()))
    if not dashboard:
        lines = [heading, last] + ["{:<34} {:<12} {:<10} {:<8} {}".format(*r) for r in rows]
        if alerts:
            lines.append("Bottleneck alerts")
            lines.extend(f"  [{a['stage']}] {a['message']}" for a in alerts)
        if decisions:
            lines.append("Scheduling decisions (UTC, latest first)")
            lines.extend(" | ".join(v for v in row if v) for row in reversed(decisions))
        return "\n".join(lines)
    return status_page({**data, "alerts": alerts}, decisions, refresh)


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


def submission_status(spec: WorkflowSpec, root: Path, *, at: datetime | None = None) -> dict[str, Any]:
    """Include collection and optional host-side ranking when monitoring explicit submission."""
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
    for row in data["stages"]:
        name = row["stage"]
        if row["state"] == "waiting" and reasons.get(name) == "dependencies":
            row["waiting_for"] = [parent for parent in stage_map[name].depends_on if parent in waiting]
    if at is not None:
        # submission.json is a mutable snapshot and may belong to a later attempt.
        data["as_of"] = at.astimezone(UTC).isoformat()
        return data
    path = root / "submission.json"
    if not path.exists():
        return data
    progress = json.loads(path.read_text(encoding="utf-8"))
    state = progress["state"]
    if state in ("running", "finalizing"):
        started = datetime.fromisoformat(progress["started_at"])
        data["elapsed_s"] = round(max(data["elapsed_s"], (datetime.now(UTC) - started).total_seconds()), 3)
        if data["state"] != "failed":
            data["state"] = state
    elif state == "failed" or (state == "completed" and data["state"] == "completed"):
        data["state"] = state
        data["elapsed_s"] = progress["elapsed_seconds"]
        data["last_event"] = progress["ended_at"]
    return data


def inspect_workflow(args) -> int:
    root = Path(args.directory)
    spec = load_workflow_spec(root / "workflow_spec.json")
    if args.command == "estimate":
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
    if stage is not None and stage not in spec.stage_map():
        raise ValueError(f"Unknown stage {stage}")
    at = datetime.fromisoformat(args.at) if getattr(args, "at", None) is not None else None
    while True:
        data = submission_status(spec, root, at=at)
        if stage is not None:
            for key in ("decisions", "stages", "alerts"):
                if key in data:
                    data[key] = [row for row in data[key] if row["stage"] == stage]
        watch = args.watch and data["state"] in ("running", "planned", "finalizing")
        if args.html:
            tmp = root / f".status-{os.getpid()}.tmp"
            tmp.write_text(render_status(data, dashboard=True, refresh=watch), encoding="utf-8")
            tmp.replace(root / ("status-at.html" if at is not None else "status.html"))
        print(json.dumps(data) if args.output_json else render_status(data), flush=True)
        if not watch:
            return 0
        time.sleep(2)
