"""Self-contained workflow & prebake web console with progress bars and live HTTP server."""

from __future__ import annotations

import importlib
import json
import logging
import os
import shutil
import subprocess
import tempfile
import threading
from collections.abc import Callable, Iterable, Mapping, Sequence
from datetime import UTC, datetime
from html import escape
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Self
from urllib.parse import urlsplit

_LOGGER = logging.getLogger(__name__)

STAGE_PHASES: tuple[str, ...] = ("provisioning", "staging", "computing", "verifying", "done")

_PHASE_INDEX: dict[str, int] = {name: i for i, name in enumerate(STAGE_PHASES)}

_STYLE = """
*{box-sizing:border-box}
body{--ink:#183c56;--muted:#486376;--line:#d4e2ec;--blue:#eaf3f9;--panel:#f7fafc;--teal:#107369;
 --rust:#9c4515;--amber:#9a6700;--live:#135c99;
 margin:0;color:var(--ink);background:#fff;font:15px/1.45 Aptos,"Segoe UI","Trebuchet MS",sans-serif;
 font-variant-numeric:tabular-nums;border-top:5px solid var(--teal)}
main{max-width:1520px;margin:auto;padding:1.6rem 3.5% 4rem}
header,h2{display:flex;align-items:baseline;justify-content:space-between;gap:1rem;flex-wrap:wrap}
h1,h2,h3{margin:0;font-family:"Trebuchet MS",Aptos,sans-serif;letter-spacing:-.025em}
h1{font-size:1.75rem}h2{font-size:1.28rem;margin:1.8rem 0 .85rem}h3{font-size:1.05rem}
small,section p{color:var(--muted);font:normal .88rem/1.4 Aptos,"Segoe UI",sans-serif;letter-spacing:0}
header strong{font-size:1.35rem}header strong em{margin-right:.5rem}
.run{margin:.25rem 0 1.25rem;overflow-wrap:anywhere;color:var(--muted);display:flex;gap:.8rem;
 flex-wrap:wrap;align-items:center}
.live-pill{display:inline-flex;align-items:center;gap:.4rem;padding:.18rem .6rem;border-radius:999px;
 background:#e6f4f1;color:var(--teal);font-size:.82rem;font-weight:600}
.live-pill.err{background:#fdf0e8;color:var(--rust)}
.live-dot{width:.5rem;height:.5rem;border-radius:50%;background:currentColor;display:inline-block}
.card{margin:1rem 0 1.4rem;padding:1.05rem 1.2rem;border:1px solid var(--line);border-radius:8px;
 background:var(--panel)}
.card-head{display:flex;align-items:baseline;justify-content:space-between;gap:.8rem;flex-wrap:wrap;
 margin-bottom:.65rem}
.card-head strong{font-size:1.1rem}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(175px,1fr));gap:.75rem;margin:.8rem 0 .25rem}
.kpi{background:#fff;border:1px solid var(--line);border-radius:6px;padding:.55rem .75rem}
.kpi-label{font-size:.78rem;text-transform:uppercase;letter-spacing:.04em;color:var(--muted)}
.kpi-val{font-size:1.12rem;font-weight:700;margin-top:.12rem}
.pbar{width:100%;height:.72rem;background:#dde8f0;border-radius:999px;overflow:hidden;position:relative}
.pbar.lg{height:.95rem}
.pbar.sm{height:.45rem}
.pfill{height:100%;background:var(--teal);border-radius:999px;transition:width .35s ease}
.pfill.live{background:repeating-linear-gradient(120deg,#135c99 0 8px,#2f7bb8 8px 14px)}
.pfill.issue{background:var(--rust)}
.pfill.warn{background:var(--amber)}
.pfill.muted{background:#9eb2c2}
.prebake-steps{display:grid;gap:.55rem;margin-top:.85rem}
.pb-step{background:#fff;border:1px solid var(--line);border-radius:6px;padding:.55rem .75rem;
 display:grid;grid-template-columns:minmax(200px,1.5fr) minmax(130px,1fr) auto;gap:.65rem;align-items:center}
.pb-title{font-weight:600;display:flex;align-items:center;gap:.45rem;flex-wrap:wrap}
.pb-idx{display:inline-block;padding:.05rem .4rem;border-radius:4px;background:var(--blue);
 font-size:.78rem;color:var(--ink)}
.pb-meta{text-align:right;white-space:nowrap;font-size:.86rem}
.pb-detail{display:block;color:var(--muted);font-size:.82rem;margin-top:.15rem}
.budget-box{margin-top:.65rem;background:#fff;border:1px solid var(--line);border-radius:6px;
 padding:.55rem .75rem}
.budget-head{display:flex;justify-content:space-between;gap:.5rem;flex-wrap:wrap;font-size:.86rem;
 margin-bottom:.35rem}
table{width:100%;border-collapse:collapse;text-align:left;font-size:.92rem}
th,td{padding:.65rem .75rem;border-bottom:1px solid var(--line);overflow-wrap:anywhere;vertical-align:top}
thead th{background:var(--blue);color:var(--ink);font-weight:600}
tbody tr:hover{background:#f5f9fc}
a{color:inherit;text-decoration-color:#6d989c;text-underline-offset:.21rem}
a:focus-visible{outline:3px solid var(--teal);outline-offset:3px}
em{font-style:normal;font-weight:600;color:var(--muted)}
.ok{color:var(--teal)}.issue{color:var(--rust)}.live{color:var(--live)}.warn{color:var(--amber)}
.badge{display:inline-block;padding:.1rem .45rem;border-radius:4px;font-size:.76rem;font-weight:600;
 margin:.2rem .25rem 0 0;background:var(--blue);color:var(--ink)}
.badge.issue{background:#fcebe2;color:var(--rust)}
.badge.warn{background:#fff3d6;color:var(--amber)}
.badge.ok{background:#e4f4f1;color:var(--teal)}
.alerts{margin:1rem 0 1.4rem;padding:.75rem 1rem;border-left:4px solid var(--rust);background:#fdf5ef;
 border-radius:4px}
.alerts h2{margin:0 0 .4rem;font-size:1.05rem;color:var(--rust)}
.alerts ul{margin:0;padding-left:1.2rem;font-size:.92rem}
.alerts li{margin:.2rem 0}
.stage-progress{min-width:195px}
.phases{display:flex;gap:.2rem;margin-bottom:.32rem;flex-wrap:wrap}
.ph{font-size:.7rem;padding:.06rem .32rem;border-radius:3px;background:#e6eef4;color:#627c8f}
.ph.done{background:#dff2ee;color:var(--teal);font-weight:600}
.ph.active{background:#dcebfa;color:var(--live);font-weight:700}
.ph.issue{background:#fcebe2;color:var(--rust);font-weight:700}
.stage-pct{display:flex;justify-content:space-between;font-size:.78rem;color:var(--muted);margin-top:.2rem}
.meters{display:grid;gap:.25rem;margin-top:.32rem}
.meter{display:grid;grid-template-columns:2.4rem 1fr auto;gap:.35rem;align-items:center;font-size:.76rem}
.meter .pbar{height:.36rem}
.timeline .plot{width:24%;padding-inline:.85rem}
.axis,.track{display:flex;align-items:center;justify-content:space-between}
.axis{font-size:.8rem;color:var(--muted)}
.track{height:.85rem;background:linear-gradient(#e2ecf2,#e2ecf2) center/100% 2px no-repeat;
 position:relative;border-inline:1px solid var(--line)}
.track:before{content:"";position:absolute;left:50%;height:100%;border-left:1px solid var(--line)}
.bar{background:currentColor;position:absolute;height:.68rem;min-width:2px;border-radius:2px}
.live.bar{background:repeating-linear-gradient(120deg,#135c99 0 6px,#3076af 6px 9px)}
td small{display:block;font-size:.83rem}.timing{white-space:nowrap}
.trace{position:relative}.filter{position:absolute;top:0;scroll-margin-top:.8rem}
nav{display:flex;gap:.4rem;flex-wrap:wrap;margin:0 0 1rem}
nav a{display:block;text-decoration:none;padding:.3rem .7rem;border-radius:4px;background:var(--blue)}
nav a:hover{box-shadow:inset 0 0 0 1px var(--ink)}
.trace:not(:has(.filter:target)) .all{background:var(--ink);color:white}
.records td{vertical-align:top}.records td:last-child{width:28%;color:var(--muted)}
.records td:nth-child(4){width:18%}.records td:nth-child(5){width:20%}
.records td:nth-child(2){font-weight:600}
@media(max-width:960px){
main{padding:1rem 3% 3rem}.timeline .plot{width:22%}th,td{padding:.55rem .4rem}
.pb-step{grid-template-columns:1fr}.pb-meta{text-align:left}
.records thead{display:none}.records,.records tbody{display:block}
.records tr{display:grid;grid-template-columns:1fr 1fr 1.1fr;gap:.35rem;border-top:1px solid var(--line);padding:.7rem 0}
.records td{border:none;padding:0}.records tr td:nth-child(n+4){grid-column:1/-1;width:auto}
.records td:empty{display:none}.records td small{display:inline;margin-left:.3rem}
}
@media(max-width:700px){
header,h2{gap:.3rem}header{align-items:center}h1{font-size:1.35rem}header strong{font-size:1.1rem}
.run{margin-bottom:1rem;font-size:.9rem}.timeline,.timeline tbody{display:block}
.timeline thead{display:none}.timeline tbody tr{padding:.65rem 0;display:grid;
 grid-template-columns:1.15fr 1fr auto;gap:.3rem;border-top:1px solid var(--line)}
.timeline td,.timeline th{padding:0;border:0}
.timeline .worker{grid-column:1/3;grid-row:2}.worker small{display:block;margin:0}
.timeline .timing{grid-column:3;grid-row:1;text-align:right}
.timeline .stage-progress,.timeline .plot{grid-column:1/-1;width:100%;padding:0}
.timeline .count{text-align:right;grid-column:3;grid-row:2;color:var(--muted)}.count:before{content:"Done "}
}
@media print{nav,.live-pill{display:none}main{padding:0}.bar,.pfill{print-color-adjust:exact}tr{break-inside:avoid}}
"""


def _duration(seconds: float) -> str:
    total = max(0, round(float(seconds)))
    minutes, secs = divmod(total, 60)
    return f"{minutes // 60}:{minutes % 60:02d}:{secs:02d}"


def _tone(state: str) -> str:
    if state in {
        "allocated",
        "requeued",
        "admitted",
        "task started",
        "running",
        "submitted",
        "prepared",
        "finalizing",
        "provisioning",
        "staging",
        "computing",
        "verifying",
    }:
        return "live"
    if state in {"completed", "verified", "cached", "released", "task released", "done", "skipped", "simulated"}:
        return "ok"
    if state in {"failed", "error", "rejected", "excluded", "blocked", "task failed"}:
        return "issue"
    if state in {"quota_wait", "placement_wait"}:
        return "warn"
    return ""


def _tag(state: str) -> str:
    return f'<em class="{_tone(state)}">{escape(str(state).replace("_", " "))}</em>'


def format_decision_rows(data: Mapping[str, Any]) -> Iterable[tuple[str, str, str, str, str, str]]:
    """Format public scheduling decision dicts into display tuples."""
    for event in data.get("decisions") or ():
        stamp = datetime.fromisoformat(event["at"]).astimezone(UTC).strftime("%Y-%m-%d %H:%M:%S")
        location = "zone" if "zone" in event else "region"
        site = " ".join(str(event[k]) for k in ("machine", location, "provisioning") if k in event)
        detail = [
            f"{label} {event[k]}"
            for k, label in (
                ("preference", "preference"),
                ("shard", "shard"),
                ("attempt", "attempt"),
                ("placement_attempt", "placement"),
            )
            if k in event
        ]
        for k, unit in (
            ("queue_limit_s", "s queue limit"),
            ("files", "file" if event.get("files") == 1 else "files"),
            ("retries", "retry" if event.get("retries") == 1 else "retries"),
            ("peak_concurrency", "peak requests per file"),
            ("cpu", "CPU"),
            ("cpu_percent", "% CPU"),
            ("ram_gib", "GiB RAM"),
            ("gpus", event.get("gpu") or "GPU"),
            ("gpu_percent", "% GPU"),
            ("depth", "chain depth"),
            ("active", "active"),
            ("parents", "dependencies"),
            ("device", "device index"),
            ("vram", "GiB VRAM"),
            ("scratch", "GiB scratch"),
            ("transfers", "transfer slot" if event.get("transfers") == 1 else "transfer slots"),
            ("cpu_free", "CPU free"),
            ("gpu_free", "GPU free"),
            ("ram_free", "GiB free"),
            ("alternatives", "other ready"),
            ("bypasses", "bypasses"),
            ("elapsed_s", "s"),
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


def _clamp_pct(value: float) -> float:
    return round(min(100.0, max(0.0, float(value))), 1)


def _derive_stage_phase(
    stage: Mapping[str, Any],
    stage_decisions: Sequence[Mapping[str, Any]],
) -> str:
    explicit = stage.get("phase")
    if isinstance(explicit, str) and explicit in (*STAGE_PHASES, "waiting", "failed", "blocked"):
        return explicit
    state = str(stage.get("state") or "waiting")
    if state in ("completed", "cached", "simulated"):
        return "done"
    if state in ("failed", "blocked"):
        return state
    if state == "waiting":
        return "waiting"
    phase = "provisioning"
    for entry in stage_decisions:
        dec = str(entry.get("decision") or "")
        reason = str(entry.get("reason") or "").lower()
        # A fused shard can release one task while another is still computing.
        if dec == "task started":
            phase = "computing"
        elif dec in ("publication", "verified") or "verif" in reason:
            phase = "verifying"
        elif dec in ("task released", "telemetry") and phase != "verifying":
            phase = "computing"
        elif dec in ("allocated", "reused", "task waiting") and phase == "provisioning":
            phase = "staging"
    return phase


def _derive_stage_progress(stage: Mapping[str, Any], phase: str) -> float:
    explicit = stage.get("progress_pct")
    if isinstance(explicit, (int, float)) and not isinstance(explicit, bool):
        return _clamp_pct(explicit)
    state = str(stage.get("state") or "waiting")
    total = max(1, int(stage.get("total") or 1))
    done = max(0, int(stage.get("done") or 0))
    if state in ("completed", "cached", "simulated"):
        return 100.0
    if state in ("waiting", "blocked"):
        return 0.0
    if total > 1:
        base = (done / total) * 100.0
        if state in ("submitted", "running", "allocated", "quota_wait", "placement_wait") and done < total:
            active_fraction = {"provisioning": 0.12, "staging": 0.25, "computing": 0.55, "verifying": 0.90}.get(
                phase, 0.1
            )
            return _clamp_pct(base + (active_fraction / total) * 100.0)
        return _clamp_pct(base)
    if state == "failed":
        return 15.0 if stage.get("start_s") is not None else 0.0
    elapsed = float(stage.get("elapsed_s") or 0.0)
    target = stage.get("target_s") or stage.get("timeout_s")
    if phase == "provisioning":
        return _clamp_pct(min(15.0, 6.0 + elapsed / 20.0))
    if phase == "staging":
        return 25.0
    if phase == "computing":
        if isinstance(target, (int, float)) and target > 0:
            return _clamp_pct(30.0 + 58.0 * min(1.0, elapsed / float(target)))
        return 55.0
    if phase == "verifying":
        return 92.0
    if phase == "done":
        return 100.0
    return 0.0


def _derive_stage_telemetry(
    stage: Mapping[str, Any],
    stage_decisions: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    existing = stage.get("telemetry")
    if isinstance(existing, Mapping):
        return dict(existing)
    tel: dict[str, Any] = {}
    ram_limit = stage.get("ram_limit_gib")
    if not isinstance(ram_limit, (int, float)):
        ram_limit = None
    for entry in stage_decisions:
        dec = entry.get("decision")
        if (
            dec in ("admitted", "waiting", "request", "allocated")
            and isinstance(entry.get("ram_gib"), (int, float))
            and ram_limit is None
        ):
            ram_limit = float(entry["ram_gib"])
        if dec == "telemetry":
            if isinstance(entry.get("cpu_percent"), (int, float)):
                tel["cpu_percent"] = round(float(entry["cpu_percent"]), 1)
            if isinstance(entry.get("gpu_percent"), (int, float)):
                tel["gpu_percent"] = round(float(entry["gpu_percent"]), 1)
            if isinstance(entry.get("ram_gib"), (int, float)):
                tel["ram_gib"] = round(float(entry["ram_gib"]), 2)
            if isinstance(entry.get("vram"), (int, float)):
                tel["vram_gib"] = round(float(entry["vram"]), 2)
    if "ram_gib" not in tel and isinstance(stage.get("peak_rss_mb"), (int, float)):
        tel["ram_gib"] = round(float(stage["peak_rss_mb"]) / 1024.0, 2)
    if ram_limit and ram_limit > 0:
        tel["ram_limit_gib"] = round(float(ram_limit), 1)
        if "ram_gib" in tel:
            tel["ram_percent"] = _clamp_pct(tel["ram_gib"] / float(ram_limit) * 100.0)
    return tel


def _derive_summary(data: Mapping[str, Any], enriched_stages: list[dict[str, Any]]) -> dict[str, Any]:
    existing = data.get("summary")
    if isinstance(existing, Mapping) and "weighted_percent" in existing:
        return dict(existing)
    total = len(enriched_stages)
    completed = sum(1 for s in enriched_stages if s["state"] in ("completed", "cached", "simulated"))
    failed = sum(1 for s in enriched_stages if s["state"] == "failed")
    blocked = sum(1 for s in enriched_stages if s["state"] == "blocked")
    waiting = sum(1 for s in enriched_stages if s["state"] == "waiting")
    running = total - completed - failed - blocked - waiting
    weights = [
        float(s.get("target_s") or s.get("timeout_s") or max(1, int(s.get("total") or 1)))
        for s in enriched_stages
    ]
    total_weight = sum(weights)
    if total == 0:
        weighted_pct = 0.0
    elif str(data.get("state") or "") in ("completed", "cached", "simulated"):
        weighted_pct = 100.0
    else:
        weighted_pct = _clamp_pct(
            sum(s["progress_pct"] * w for s, w in zip(enriched_stages, weights, strict=True))
            / max(total_weight, 1e-6)
        )
    elapsed_s = float(data.get("elapsed_s") or 0.0)
    state = str(data.get("state") or "planned")
    eta_s: float | None = None
    if state in ("completed", "cached", "simulated"):
        eta_s = 0.0
    elif state in ("running", "finalizing"):
        if weighted_pct >= 2.0 and elapsed_s > 0:
            eta_s = round(max(0.0, elapsed_s * (100.0 - weighted_pct) / weighted_pct), 1)
        else:
            rem = [
                max(0.0, float(s["target_s"] or s["timeout_s"]) - float(s.get("elapsed_s") or 0.0))
                for s in enriched_stages
                if s["state"] not in ("completed", "cached", "simulated")
                and (s.get("target_s") or s.get("timeout_s"))
            ]
            if rem:
                eta_s = round(max(rem), 1)
    return {
        "total_stages": total,
        "completed_stages": completed,
        "running_stages": running,
        "waiting_stages": waiting,
        "failed_stages": failed,
        "blocked_stages": blocked,
        "weighted_percent": weighted_pct,
        "elapsed_s": round(elapsed_s, 3),
        "eta_s": eta_s,
    }


def _enrich_for_render(data: Mapping[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    decisions_by_stage: dict[str, list[Mapping[str, Any]]] = {}
    for entry in data.get("decisions") or ():
        stage_name = entry.get("stage")
        if isinstance(stage_name, str):
            decisions_by_stage.setdefault(stage_name, []).append(entry)
    alerts_by_stage: dict[str, list[Mapping[str, Any]]] = {}
    for alert in data.get("alerts") or ():
        stage_name = alert.get("stage")
        if isinstance(stage_name, str):
            alerts_by_stage.setdefault(stage_name, []).append(alert)
    enriched: list[dict[str, Any]] = []
    for raw in data.get("stages") or ():
        stage = dict(raw)
        s_decisions = decisions_by_stage.get(stage["stage"], [])
        phase = _derive_stage_phase(stage, s_decisions)
        stage["phase"] = phase
        stage["progress_pct"] = _derive_stage_progress(stage, phase)
        stage["telemetry"] = _derive_stage_telemetry(stage, s_decisions)
        stage["alerts"] = list(stage.get("alerts") or alerts_by_stage.get(stage["stage"], ()))
        enriched.append(stage)
    summary = _derive_summary(data, enriched)
    return enriched, summary


def _prebake_card(prebake: Mapping[str, Any] | None) -> str:
    if not isinstance(prebake, Mapping):
        return ""
    status = str(prebake.get("status") or "pending")
    percent = _clamp_pct(prebake.get("percent") or 0.0)
    steps = list(prebake.get("steps") or ())
    total_steps = int(prebake.get("total_steps") or len(steps) or 1)
    raw_completed = prebake.get("completed_steps")
    completed_steps = (
        int(raw_completed)
        if isinstance(raw_completed, (int, float)) and not isinstance(raw_completed, bool)
        else sum(1 for s in steps if s.get("status") in ("done", "skipped"))
    )
    elapsed_s = prebake.get("elapsed_s")
    elapsed_txt = _duration(elapsed_s) if isinstance(elapsed_s, (int, float)) else "—"
    image = prebake.get("image")
    image_txt = f" · <small>{escape(str(image))}</small>" if image else ""
    fill_tone = "issue" if status == "failed" else ("live" if status == "running" else "")
    step_html: list[str] = []
    for step in steps:
        idx = int(step.get("step_index") or 0)
        tot = int(step.get("total_steps") or total_steps)
        label = escape(str(step.get("label") or step.get("step_id") or f"Step {idx}"))
        s_status = str(step.get("status") or "pending")
        s_pct = _clamp_pct(step.get("percent") or 0.0)
        s_elapsed = step.get("elapsed_s")
        s_time = _duration(s_elapsed) if isinstance(s_elapsed, (int, float)) else "—"
        detail = str(step.get("detail") or "")
        detail_html = f'<span class="pb-detail">{escape(detail)}</span>' if detail else ""
        s_fill = (
            "issue"
            if s_status == "failed"
            else ("live" if s_status == "running" else ("muted" if s_status == "pending" else ""))
        )
        step_html.append(
            f'<div class="pb-step" data-step-id="{escape(str(step.get("step_id") or ""))}">'
            f'<div><div class="pb-title"><span class="pb-idx">{idx}/{tot}</span>{label}</div>{detail_html}</div>'
            f'<div><div class="pbar sm" role="progressbar" aria-valuenow="{s_pct:.1f}" '
            f'aria-valuemin="0" aria-valuemax="100">'
            f'<div class="pfill {s_fill}" style="width:{s_pct:.1f}%"></div></div></div>'
            f'<div class="pb-meta">{_tag(s_status)} · {s_pct:.0f}% · {s_time}</div></div>'
        )
    steps_block = f'<div class="prebake-steps">{"".join(step_html)}</div>' if step_html else ""
    return (
        f'<section class="card prebake-card" id="prebake-card" aria-label="Prebake progress">'
        f'<div class="card-head"><div><h2>Prebake progress</h2>{image_txt}</div>'
        f'<strong>{_tag(status)} · {completed_steps}/{total_steps} steps · {percent:.1f}% · {elapsed_txt}</strong>'
        f'</div>'
        f'<div class="pbar lg" role="progressbar" aria-label="Prebake overall progress" '
        f'aria-valuenow="{percent:.1f}" aria-valuemin="0" aria-valuemax="100">'
        f'<div class="pfill {fill_tone}" style="width:{percent:.1f}%"></div></div>'
        f"{steps_block}</section>"
    )


def _budget_bar(budget: Mapping[str, Any] | None) -> str:
    if not isinstance(budget, Mapping):
        return ""
    est = budget.get("estimated_usd")
    limit = budget.get("limit_usd")
    expected_plan = budget.get("expected_plan_usd")
    planned = budget.get("planned_upper_usd")
    if est is None and limit is None and planned is None:
        return ""
    est_val = float(est) if isinstance(est, (int, float)) else 0.0
    cap_val = float(limit) if isinstance(limit, (int, float)) and limit > 0 else (
        float(planned) if isinstance(planned, (int, float)) and planned > 0 else 0.0
    )
    if cap_val > 0:
        pct = _clamp_pct(est_val / cap_val * 100.0)
        tone = "issue" if pct >= 90.0 else ("warn" if pct >= 75.0 else "")
        cap_label = f"${est_val:.2f} / ${cap_val:.2f} budget ({pct:.1f}%)"
        if isinstance(expected_plan, (int, float)) and expected_plan > 0:
            planned_note = f" · expected ~${float(expected_plan):.2f}"
        elif isinstance(planned, (int, float)) and limit and abs(float(planned) - float(limit)) > 0.01:
            planned_note = f" · planned upper ${float(planned):.2f}"
        else:
            planned_note = ""
        bar = (
            f'<div class="pbar sm" role="progressbar" aria-label="Budget utilization" '
            f'aria-valuenow="{pct:.1f}" aria-valuemin="0" aria-valuemax="100">'
            f'<div class="pfill {tone}" style="width:{pct:.1f}%"></div></div>'
        )
    else:
        cap_label = f"Estimated spend ${est_val:.2f} (no budget cap set)"
        planned_note = ""
        bar = ""
    return (
        f'<div class="budget-box" aria-label="Cost and budget">'
        f'<div class="budget-head"><span><strong>Live cost vs budget</strong>{planned_note}</span>'
        f"<span>{escape(cap_label)}</span></div>{bar}</div>"
    )


def _run_summary_card(data: Mapping[str, Any], summary: Mapping[str, Any]) -> str:
    total = int(summary.get("total_stages") or 0)
    if total == 0 and not data.get("budget"):
        return ""
    pct = _clamp_pct(summary.get("weighted_percent") or 0.0)
    state = str(data.get("state") or "planned")
    fill_tone = "issue" if state == "failed" else ("live" if state in ("running", "finalizing") else "")
    completed = int(summary.get("completed_stages") or 0)
    running = int(summary.get("running_stages") or 0)
    failed = int(summary.get("failed_stages") or 0)
    waiting = int(summary.get("waiting_stages") or 0)
    blocked = int(summary.get("blocked_stages") or 0)
    elapsed_txt = _duration(summary.get("elapsed_s") or data.get("elapsed_s") or 0.0)
    eta_s = summary.get("eta_s")
    if isinstance(eta_s, (int, float)):
        eta_txt = "Done" if eta_s <= 0 and state in ("completed", "cached", "simulated") else f"~{_duration(eta_s)}"
    else:
        eta_txt = "—"
    budget = data.get("budget") if isinstance(data.get("budget"), Mapping) else None
    est_usd = budget.get("estimated_usd") if budget else None
    limit_usd = budget.get("limit_usd") if budget else None
    if isinstance(est_usd, (int, float)) and isinstance(limit_usd, (int, float)) and limit_usd > 0:
        cost_kpi = f"${est_usd:.2f} / ${limit_usd:.2f}"
    elif isinstance(est_usd, (int, float)):
        cost_kpi = f"${est_usd:.2f}"
    elif isinstance(limit_usd, (int, float)):
        cost_kpi = f"$0.00 / ${limit_usd:.2f}"
    else:
        cost_kpi = "—"
    failed_part = f' · <em class="issue">{failed} failed</em>' if failed else ""
    blocked_part = f' · <em class="issue">{blocked} blocked</em>' if blocked else ""
    return (
        f'<section class="card run-summary" id="run-summary" aria-label="Overall run progress">'
        f'<div class="card-head"><h2>Overall run progress</h2>'
        f'<strong>{pct:.1f}% · {completed}/{total} stages complete</strong></div>'
        f'<div class="pbar lg" role="progressbar" aria-label="Overall run progress" '
        f'aria-valuenow="{pct:.1f}" aria-valuemin="0" aria-valuemax="100">'
        f'<div class="pfill {fill_tone}" style="width:{pct:.1f}%"></div></div>'
        f'<div class="kpis">'
        f'<div class="kpi"><div class="kpi-label">Stages</div>'
        f'<div class="kpi-val">{completed} done · {running} running · {waiting} waiting'
        f"{failed_part}{blocked_part}</div></div>"
        f'<div class="kpi"><div class="kpi-label">Elapsed wall time</div>'
        f'<div class="kpi-val">{elapsed_txt}</div></div>'
        f'<div class="kpi"><div class="kpi-label">Estimated remaining (ETA)</div>'
        f'<div class="kpi-val">{escape(eta_txt)}</div></div>'
        f'<div class="kpi"><div class="kpi-label">Live cost / budget</div>'
        f'<div class="kpi-val">{escape(cost_kpi)}</div></div>'
        f"</div>{_budget_bar(budget)}</section>"
    )


def _stage_phase_block(stage: Mapping[str, Any]) -> str:
    phase = str(stage.get("phase") or "waiting")
    pct = _clamp_pct(stage.get("progress_pct") or 0.0)
    state = str(stage.get("state") or "waiting")
    cur_idx = _PHASE_INDEX.get(phase, -1)
    pills: list[str] = []
    for idx, name in enumerate(STAGE_PHASES):
        if phase == "done":
            cls = "done"
        elif phase == "failed":
            cls = "issue" if idx == 0 else ""
        elif phase == "blocked":
            cls = ""
        elif cur_idx >= 0:
            if idx < cur_idx:
                cls = "done"
            elif idx == cur_idx:
                cls = "active"
            else:
                cls = ""
        else:
            cls = ""
        pills.append(f'<span class="ph {cls}">{name}</span>')
    fill_tone = (
        "issue"
        if state in ("failed", "blocked")
        else ("live" if state not in ("completed", "cached", "simulated", "waiting") else "")
    )
    target = stage.get("target_s") or stage.get("timeout_s")
    target_note = f"target {_duration(target)}" if isinstance(target, (int, float)) and target > 0 else ""
    meters_html = _telemetry_meters(stage.get("telemetry"))
    return (
        f'<div class="stage-progress">'
        f'<div class="phases" aria-label="Stage phase">{"".join(pills)}</div>'
        f'<div class="pbar sm" role="progressbar" aria-valuenow="{pct:.1f}" aria-valuemin="0" aria-valuemax="100">'
        f'<div class="pfill {fill_tone}" style="width:{pct:.1f}%"></div></div>'
        f'<div class="stage-pct"><span>{pct:.0f}%</span><span>{escape(target_note)}</span></div>'
        f"{meters_html}</div>"
    )


def _telemetry_meters(telemetry: Any) -> str:
    if not isinstance(telemetry, Mapping):
        return ""
    rows: list[str] = []
    cpu = telemetry.get("cpu_percent")
    if isinstance(cpu, (int, float)):
        w = _clamp_pct(cpu)
        tone = "warn" if cpu >= 90.0 else ""
        rows.append(
            f'<div class="meter"><span>CPU</span>'
            f'<div class="pbar"><div class="pfill {tone}" style="width:{w:.1f}%"></div></div>'
            f"<span>{cpu:.1f}%</span></div>"
        )
    gpu = telemetry.get("gpu_percent")
    if isinstance(gpu, (int, float)):
        w = _clamp_pct(gpu)
        tone = "warn" if gpu <= 15.0 else ""
        rows.append(
            f'<div class="meter"><span>GPU</span>'
            f'<div class="pbar"><div class="pfill {tone}" style="width:{w:.1f}%"></div></div>'
            f"<span>{gpu:.1f}%</span></div>"
        )
    ram_pct = telemetry.get("ram_percent")
    ram_gib = telemetry.get("ram_gib")
    ram_lim = telemetry.get("ram_limit_gib")
    if isinstance(ram_pct, (int, float)):
        w = _clamp_pct(ram_pct)
        tone = "issue" if ram_pct >= 90.0 else ("warn" if ram_pct >= 75.0 else "")
        lbl = f"{ram_gib:.0f}/{ram_lim:.0f}G" if isinstance(ram_gib, (int, float)) and ram_lim else f"{ram_pct:.0f}%"
        rows.append(
            f'<div class="meter"><span>RAM</span>'
            f'<div class="pbar"><div class="pfill {tone}" style="width:{w:.1f}%"></div></div>'
            f"<span>{escape(lbl)}</span></div>"
        )
    elif isinstance(ram_gib, (int, float)):
        rows.append(
            f'<div class="meter"><span>RAM</span>'
            f'<div class="pbar"><div class="pfill muted" style="width:100%"></div></div>'
            f"<span>{ram_gib:.1f}G</span></div>"
        )
    if not rows:
        return ""
    return f'<div class="meters">{"".join(rows)}</div>'


def _timeline(data: Mapping[str, Any], stages: list[dict[str, Any]], index: dict[str, int]) -> str:
    if not stages:
        return ""
    elapsed = max(float(data.get("elapsed_s") or 0.0), 0.001)
    workers: dict[str, Mapping[str, Any]] = {}
    started: set[str] = set()
    for entry in data.get("decisions") or ():
        if entry.get("decision") == "task started":
            started.add(entry["stage"])
        if entry.get("decision") in ("request", "allocated"):
            workers[entry["stage"]] = entry
        elif entry.get("decision") in ("rejected", "requeued", "error"):
            workers.pop(entry["stage"], None)
    rows: list[str] = []
    for stage in stages:
        name, state = stage["stage"], stage["state"]
        worker = workers.get(name, {})
        if state == "submitted":
            if name in started:
                state = "running"
            elif worker.get("decision") == "allocated":
                state = "allocated"
        machine = escape(str(worker.get("machine", "—")))
        if stage.get("waiting_for"):
            machine = "<small>Needs " + escape(", ".join(stage["waiting_for"])) + "</small>"
        if worker.get("zone"):
            zone = escape(str(worker["zone"]))
            prefix = "Requested " if worker.get("decision") == "request" else ""
            machine += f"<small>{prefix}{zone}</small>"
        if sample := stage.get("resource_summary"):
            machine += f"<small>{escape(str(sample))}</small>"
        left = min(100.0, max(0.0, (stage.get("start_s") or 0.0) / elapsed * 100.0))
        width = min(100.0 - left, max(0.0, float(stage.get("elapsed_s") or 0.0) / elapsed * 100.0))
        bar = ""
        if width:
            bar = f'<i class="bar {_tone(state)}" style="left:{left:.3f}%;width:{width:.3f}%"></i>'
        duration = _duration(stage["elapsed_s"]) if "elapsed_s" in stage and stage["elapsed_s"] is not None else "—"
        timeout_s = stage.get("timeout_s")
        if isinstance(timeout_s, (int, float)) and timeout_s > 0:
            duration += f"<small>/ {_duration(timeout_s)}</small>"
        label = escape(name)
        if name in index:
            label = f'<a href="#s{index[name]}">{label}</a>'
        stage_alerts = stage.get("alerts") or ()
        badges = "".join(
            f'<span class="badge issue" title="{escape(str(a.get("message", "")))}">'
            f'{escape(str(a.get("message") or a.get("kind") or "alert"))}</span>'
            for a in stage_alerts
        )
        if badges:
            label += f"<div>{badges}</div>"
        cached = f'<small>{stage["cached"]} cached</small>' if stage.get("cached") else ""
        rows.append(
            f'<tr><th scope="row">{label}</th><td>{_tag(state)}</td><td class="worker">{machine}</td>'
            f'<td class="count">{stage["done"]}/{stage["total"]}{cached}</td>'
            f"<td>{_stage_phase_block(stage)}</td>"
            f'<td class="plot"><div class="track">{bar}</div></td><td class="timing">{duration}</td></tr>'
        )
    return (
        f'<table class="timeline" aria-label="Run timeline"><thead><tr><th>Stage</th>'
        f"<th>Status</th><th>Worker</th><th>Done</th><th>Progress &amp; telemetry</th>"
        f'<th class="plot"><div class="axis"><b>Start</b><b>{_duration(elapsed / 2)}</b>'
        f"<b>{_duration(elapsed)}</b></div></th>"
        f'<th>Elapsed</th></tr></thead><tbody>{"".join(rows)}</tbody></table>'
    )


def _history(rows: list[tuple[str, str, str, str, str, str]], index: dict[str, int]) -> str:
    if not rows:
        return ""
    targets, links, styles = [], ['<a class="all" href="#history">All stages</a>'], []
    for name, i in index.items():
        targets.append(f'<span class="filter" id="s{i}"></span>')
        links.append(f'<a class="s{i}" href="#s{i}">{escape(name)}</a>')
        styles.extend((
            f"#s{i}:target~table tbody tr:not(.s{i}){{display:none}}",
            f"#s{i}:target~nav .s{i}{{background:var(--ink);color:white}}",
        ))
    events = []
    days = len({item[0][:10] for item in rows})
    for stamp, name, decision, site, reason, details in reversed(rows):
        date = f"<small>{escape(stamp[:10])}</small>" if days > 1 else ""
        events.append(
            f'<tr class="s{index[name]}"><td>{escape(stamp[11:])}{date}</td><td>{escape(name)}</td>'
            f"<td>{_tag(decision)}</td><td>{escape(site)}</td><td>{escape(reason)}</td><td>{escape(details)}</td></tr>"
        )
    return (
        f'<section class="trace" id="history"><style>{"".join(styles)}</style>{"".join(targets)}'
        f'<h2>Scheduling decisions <small>{escape(rows[-1][0][:10]) if days == 1 else ""} UTC, latest first</small></h2>'
        f'<nav aria-label="Filter decisions by stage">{"".join(links)}</nav>'
        f'<table class="records"><thead><tr><th>Time</th><th>Stage</th><th>Decision</th>'
        f'<th>Worker</th><th>Reason</th><th>Details</th></tr></thead><tbody>{"".join(events)}</tbody></table></section>'
    )


def _alerts(data: Mapping[str, Any]) -> str:
    alerts = data.get("alerts") or ()
    if not alerts:
        return ""
    items = "".join(
        f'<li><strong>{escape(str(a["stage"]))}</strong>: {escape(str(a["message"]))}</li>'
        for a in alerts
    )
    return (
        f'<section class="alerts" aria-label="Bottleneck alerts">'
        f"<h2>Bottleneck alerts</h2><ul>{items}</ul></section>"
    )


def _live_polling_script(live_api: str) -> str:
    api_literal = json.dumps(live_api)
    return f"""<script>
(() => {{
  const API_URL = {api_literal};
  const PHASES = ["provisioning", "staging", "computing", "verifying", "done"];
  const esc = (v) => String(v == null ? "" : v)
    .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;").replace(/'/g, "&#39;");
  const dur = (s) => {{
    const t = Math.max(0, Math.round(Number(s) || 0));
    const m = Math.floor(t / 60), sec = t % 60;
    return `${{Math.floor(m / 60)}}:${{String(m % 60).padStart(2, "0")}}:${{String(sec).padStart(2, "0")}}`;
  }};
  const clamp = (v) => Math.min(100, Math.max(0, Number(v) || 0));
  const tone = (st) => {{
    if (["allocated","requeued","admitted","task started","running","submitted","prepared","finalizing",
         "provisioning","staging","computing","verifying"].includes(st)) return "live";
    if (["completed","verified","cached","released","task released","done","skipped","simulated"].includes(st)) return "ok";
    if (["failed","error","rejected","excluded","blocked","task failed"].includes(st)) return "issue";
    if (["quota_wait","placement_wait"].includes(st)) return "warn";
    return "";
  }};
  const tag = (st) => `<em class="${{tone(st)}}">${{esc(String(st || "").replace(/_/g, " "))}}</em>`;

  const renderPrebake = (pb) => {{
    if (!pb) return "";
    const steps = pb.steps || [];
    const total = pb.total_steps || steps.length || 1;
    const done = pb.completed_steps != null ? pb.completed_steps : steps.filter(s => s.status === "done" || s.status === "skipped").length;
    const pct = clamp(pb.percent);
    const fill = pb.status === "failed" ? "issue" : (pb.status === "running" ? "live" : "");
    const el = pb.elapsed_s != null ? dur(pb.elapsed_s) : "\\u2014";
    const img = pb.image ? ` \\u00b7 <small>${{esc(pb.image)}}</small>` : "";
    const rows = steps.map(s => {{
      const sp = clamp(s.percent);
      const sf = s.status === "failed" ? "issue" : (s.status === "running" ? "live" : (s.status === "pending" ? "muted" : ""));
      const st = s.elapsed_s != null ? dur(s.elapsed_s) : "\\u2014";
      const det = s.detail ? `<span class="pb-detail">${{esc(s.detail)}}</span>` : "";
      return `<div class="pb-step"><div><div class="pb-title"><span class="pb-idx">${{esc(s.step_index)}}/${{esc(s.total_steps || total)}}</span>${{esc(s.label || s.step_id)}}</div>${{det}}</div>`
        + `<div><div class="pbar sm"><div class="pfill ${{sf}}" style="width:${{sp.toFixed(1)}}%"></div></div></div>`
        + `<div class="pb-meta">${{tag(s.status)}} \\u00b7 ${{sp.toFixed(0)}}% \\u00b7 ${{st}}</div></div>`;
    }}).join("");
    return `<section class="card prebake-card" id="prebake-card"><div class="card-head"><div><h2>Prebake progress</h2>${{img}}</div>`
      + `<strong>${{tag(pb.status)}} \\u00b7 ${{done}}/${{total}} steps \\u00b7 ${{pct.toFixed(1)}}% \\u00b7 ${{el}}</strong></div>`
      + `<div class="pbar lg"><div class="pfill ${{fill}}" style="width:${{pct.toFixed(1)}}%"></div></div>`
      + (rows ? `<div class="prebake-steps">${{rows}}</div>` : "") + `</section>`;
  }};

  const renderBudget = (b) => {{
    if (!b || (b.estimated_usd == null && b.limit_usd == null && b.planned_upper_usd == null)) return "";
    const est = Number(b.estimated_usd || 0);
    const cap = Number(b.limit_usd || b.planned_upper_usd || 0);
    if (cap > 0) {{
      const pct = clamp(est / cap * 100);
      const cls = pct >= 90 ? "issue" : (pct >= 75 ? "warn" : "");
      return `<div class="budget-box"><div class="budget-head"><span><strong>Live cost vs budget</strong></span>`
        + `<span>$${{est.toFixed(2)}} / $${{cap.toFixed(2)}} budget (${{pct.toFixed(1)}}%)</span></div>`
        + `<div class="pbar sm"><div class="pfill ${{cls}}" style="width:${{pct.toFixed(1)}}%"></div></div></div>`;
    }}
    return `<div class="budget-box"><div class="budget-head"><span><strong>Live cost vs budget</strong></span>`
      + `<span>Estimated spend $${{est.toFixed(2)}}</span></div></div>`;
  }};

  const renderSummary = (d) => {{
    const sm = d.summary || {{}};
    const total = Number(sm.total_stages || (d.stages || []).length);
    if (!total && !d.budget) return "";
    const pct = clamp(sm.weighted_percent);
    const fill = d.state === "failed" ? "issue" : ((d.state === "running" || d.state === "finalizing") ? "live" : "");
    const eta = sm.eta_s != null ? (sm.eta_s <= 0 && ["completed","cached","simulated"].includes(d.state) ? "Done" : "~" + dur(sm.eta_s)) : "\\u2014";
    const b = d.budget || {{}};
    const cost = b.estimated_usd != null && b.limit_usd ? `$${{Number(b.estimated_usd).toFixed(2)}} / $${{Number(b.limit_usd).toFixed(2)}}` : (b.estimated_usd != null ? `$${{Number(b.estimated_usd).toFixed(2)}}` : "\\u2014");
    const failTxt = sm.failed_stages ? ` \\u00b7 <em class="issue">${{sm.failed_stages}} failed</em>` : "";
    const blkTxt = sm.blocked_stages ? ` \\u00b7 <em class="issue">${{sm.blocked_stages}} blocked</em>` : "";
    return `<section class="card run-summary" id="run-summary"><div class="card-head"><h2>Overall run progress</h2>`
      + `<strong>${{pct.toFixed(1)}}% \\u00b7 ${{sm.completed_stages || 0}}/${{total}} stages complete</strong></div>`
      + `<div class="pbar lg"><div class="pfill ${{fill}}" style="width:${{pct.toFixed(1)}}%"></div></div>`
      + `<div class="kpis">`
      + `<div class="kpi"><div class="kpi-label">Stages</div><div class="kpi-val">${{sm.completed_stages || 0}} done \\u00b7 ${{sm.running_stages || 0}} running \\u00b7 ${{sm.waiting_stages || 0}} waiting${{failTxt}}${{blkTxt}}</div></div>`
      + `<div class="kpi"><div class="kpi-label">Elapsed wall time</div><div class="kpi-val">${{dur(d.elapsed_s)}}</div></div>`
      + `<div class="kpi"><div class="kpi-label">Estimated remaining (ETA)</div><div class="kpi-val">${{esc(eta)}}</div></div>`
      + `<div class="kpi"><div class="kpi-label">Live cost / budget</div><div class="kpi-val">${{esc(cost)}}</div></div>`
      + `</div>${{renderBudget(d.budget)}}</section>`;
  }};

  const renderAlerts = (alerts) => {{
    if (!alerts || !alerts.length) return "";
    return `<section class="alerts"><h2>Bottleneck alerts</h2><ul>`
      + alerts.map(a => `<li><strong>${{esc(a.stage)}}</strong>: ${{esc(a.message)}}</li>`).join("")
      + `</ul></section>`;
  }};

  const renderMeters = (tel) => {{
    if (!tel) return "";
    const rows = [];
    if (tel.cpu_percent != null) {{
      const w = clamp(tel.cpu_percent), c = tel.cpu_percent >= 90 ? "warn" : "";
      rows.push(`<div class="meter"><span>CPU</span><div class="pbar"><div class="pfill ${{c}}" style="width:${{w.toFixed(1)}}%"></div></div><span>${{Number(tel.cpu_percent).toFixed(1)}}%</span></div>`);
    }}
    if (tel.gpu_percent != null) {{
      const w = clamp(tel.gpu_percent), c = tel.gpu_percent <= 15 ? "warn" : "";
      rows.push(`<div class="meter"><span>GPU</span><div class="pbar"><div class="pfill ${{c}}" style="width:${{w.toFixed(1)}}%"></div></div><span>${{Number(tel.gpu_percent).toFixed(1)}}%</span></div>`);
    }}
    if (tel.ram_percent != null) {{
      const w = clamp(tel.ram_percent), c = tel.ram_percent >= 90 ? "issue" : (tel.ram_percent >= 75 ? "warn" : "");
      const l = tel.ram_gib != null && tel.ram_limit_gib ? `${{Number(tel.ram_gib).toFixed(0)}}/${{Number(tel.ram_limit_gib).toFixed(0)}}G` : `${{w.toFixed(0)}}%`;
      rows.push(`<div class="meter"><span>RAM</span><div class="pbar"><div class="pfill ${{c}}" style="width:${{w.toFixed(1)}}%"></div></div><span>${{esc(l)}}</span></div>`);
    }} else if (tel.ram_gib != null) {{
      rows.push(`<div class="meter"><span>RAM</span><div class="pbar"><div class="pfill muted" style="width:100%"></div></div><span>${{Number(tel.ram_gib).toFixed(1)}}G</span></div>`);
    }}
    return rows.length ? `<div class="meters">${{rows.join("")}}</div>` : "";
  }};

  const renderStages = (d, idxMap) => {{
    const stages = d.stages || [];
    if (!stages.length) return "";
    const elapsed = Math.max(Number(d.elapsed_s) || 0, 0.001);
    const workers = {{}}, started = new Set();
    for (const e of (d.decisions || [])) {{
      if (e.decision === "task started") started.add(e.stage);
      if (e.decision === "request" || e.decision === "allocated") workers[e.stage] = e;
      else if (["rejected","requeued","error"].includes(e.decision)) delete workers[e.stage];
    }}
    const rows = stages.map(s => {{
      let st = s.state;
      const w = workers[s.stage] || {{}};
      if (st === "submitted") {{
        if (started.has(s.stage)) st = "running";
        else if (w.decision === "allocated") st = "allocated";
      }}
      let machine = esc(w.machine || "\\u2014");
      if (s.waiting_for && s.waiting_for.length) machine = `<small>Needs ${{esc(s.waiting_for.join(", "))}}</small>`;
      if (w.zone) machine += `<small>${{w.decision === "request" ? "Requested " : ""}}${{esc(w.zone)}}</small>`;
      const left = Math.min(100, Math.max(0, (Number(s.start_s) || 0) / elapsed * 100));
      const width = Math.min(100 - left, Math.max(0, (Number(s.elapsed_s) || 0) / elapsed * 100));
      const bar = width ? `<i class="bar ${{tone(st)}}" style="left:${{left.toFixed(3)}}%;width:${{width.toFixed(3)}}%"></i>` : "";
      const phIdx = PHASES.indexOf(s.phase);
      const pills = PHASES.map((p, i) => {{
        let c = "";
        if (s.phase === "done") c = "done";
        else if (s.phase === "failed") c = i === 0 ? "issue" : "";
        else if (phIdx >= 0) c = i < phIdx ? "done" : (i === phIdx ? "active" : "");
        return `<span class="ph ${{c}}">${{p}}</span>`;
      }}).join("");
      const pct = clamp(s.progress_pct);
      const fill = ["failed","blocked"].includes(st) ? "issue" : (!["completed","cached","simulated","waiting"].includes(st) ? "live" : "");
      const tgt = s.target_s || s.timeout_s;
      const tgtNote = tgt ? `target ${{dur(tgt)}}` : "";
      let lbl = esc(s.stage);
      if (idxMap[s.stage] != null) lbl = `<a href="#s${{idxMap[s.stage]}}">${{lbl}}</a>`;
      const badges = (s.alerts || []).map(a => `<span class="badge issue">${{esc(a.message || a.kind || "alert")}}</span>`).join("");
      if (badges) lbl += `<div>${{badges}}</div>`;
      const cached = s.cached ? `<small>${{esc(s.cached)}} cached</small>` : "";
      const timing = (s.elapsed_s != null ? dur(s.elapsed_s) : "\\u2014") + (s.timeout_s ? `<small>/ ${{dur(s.timeout_s)}}</small>` : "");
      return `<tr><th scope="row">${{lbl}}</th><td>${{tag(st)}}</td><td class="worker">${{machine}}</td>`
        + `<td class="count">${{esc(s.done)}}/${{esc(s.total)}}${{cached}}</td>`
        + `<td><div class="stage-progress"><div class="phases">${{pills}}</div>`
        + `<div class="pbar sm"><div class="pfill ${{fill}}" style="width:${{pct.toFixed(1)}}%"></div></div>`
        + `<div class="stage-pct"><span>${{pct.toFixed(0)}}%</span><span>${{esc(tgtNote)}}</span></div>`
        + `${{renderMeters(s.telemetry)}}</div></td>`
        + `<td class="plot"><div class="track">${{bar}}</div></td><td class="timing">${{timing}}</td></tr>`;
    }}).join("");
    return `<table class="timeline"><thead><tr><th>Stage</th><th>Status</th><th>Worker</th><th>Done</th>`
      + `<th>Progress &amp; telemetry</th><th class="plot"><div class="axis"><b>Start</b><b>${{dur(elapsed / 2)}}</b><b>${{dur(elapsed)}}</b></div></th>`
      + `<th>Elapsed</th></tr></thead><tbody>${{rows}}</tbody></table>`;
  }};

  const renderDecisions = (d, idxMap) => {{
    const rows = d.decision_rows || [];
    if (!rows.length) return "";
    const targets = [], links = ['<a class="all" href="#history">All stages</a>'], styles = [];
    for (const [name, i] of Object.entries(idxMap)) {{
      targets.push(`<span class="filter" id="s${{i}}"></span>`);
      links.push(`<a class="s${{i}}" href="#s${{i}}">${{esc(name)}}</a>`);
      styles.push(`#s${{i}}:target~table tbody tr:not(.s${{i}}){{display:none}}`);
      styles.push(`#s${{i}}:target~nav .s${{i}}{{background:var(--ink);color:white}}`);
    }}
    const events = rows.slice().reverse().map(r => `<tr class="s${{idxMap[r[1]]}}"><td>${{esc(r[0].slice(11))}}</td>`
      + `<td>${{esc(r[1])}}</td><td>${{tag(r[2])}}</td><td>${{esc(r[3])}}</td><td>${{esc(r[4])}}</td><td>${{esc(r[5])}}</td></tr>`).join("");
    return `<section class="trace" id="history"><style>${{styles.join("")}}</style>${{targets.join("")}}`
      + `<h2>Scheduling decisions <small>UTC, latest first</small></h2>`
      + `<nav>${{links.join("")}}</nav>`
      + `<table class="records"><thead><tr><th>Time</th><th>Stage</th><th>Decision</th><th>Worker</th><th>Reason</th><th>Details</th></tr></thead>`
      + `<tbody>${{events}}</tbody></table></section>`;
  }};

  const poll = async () => {{
    const pill = document.getElementById("live-pill");
    try {{
      const resp = await fetch(API_URL, {{cache: "no-store"}});
      if (!resp.ok) throw new Error("HTTP " + resp.status);
      const data = await resp.json();
      const hdr = document.getElementById("run-header-state");
      if (hdr) hdr.innerHTML = `${{tag(data.state)}} ${{dur(data.elapsed_s)}}`;
      const idxMap = {{}};
      const decStages = new Set((data.decision_rows || []).map(r => r[1]));
      (data.stages || []).forEach((s, i) => {{ if (decStages.has(s.stage)) idxMap[s.stage] = i; }});
      const body = document.getElementById("console-dynamic");
      if (body) {{
        body.innerHTML = renderPrebake(data.prebake) + renderSummary(data)
          + renderAlerts(data.alerts) + renderStages(data, idxMap) + renderDecisions(data, idxMap);
      }}
      if (pill) {{
        pill.className = "live-pill";
        pill.innerHTML = `<span class="live-dot"></span>Live \\u00b7 ${{new Date().toISOString().slice(11, 19)}} UTC`;
      }}
    }} catch (_e) {{
      if (pill) {{
        pill.className = "live-pill err";
        pill.innerHTML = `<span class="live-dot"></span>Reconnecting\\u2026`;
      }}
    }}
  }};
  setInterval(poll, 2000);
}})();
</script>"""


def render_html(
    data: Mapping[str, Any],
    decisions: list[tuple[str, str, str, str, str, str]] | None = None,
    *,
    refresh: bool = False,
    live_api: str | None = None,
) -> str:
    """Render the self-contained workflow & prebake progress console HTML.

    When ``live_api`` is None (static export / offline replay), emits zero ``<script>``
    tags. When served via ``serve_dashboard`` with ``live_api='/api/status.json'``,
    attaches lightweight client-side JSON polling every 2s without full-page flicker.
    """
    meta = '<meta http-equiv="refresh" content="3">' if (refresh and not live_api) else ""
    run = escape(str(data.get("run_id") or "Workflow"))
    if data.get("as_of"):
        run = f"Dispatch replay at {escape(str(data['as_of']))} · {run}"
    decision_list = list(format_decision_rows(data)) if decisions is None else list(decisions)
    enriched_stages, summary = _enrich_for_render(data)
    dec_stages = {row[1] for row in decision_list}
    index = {s["stage"]: i for i, s in enumerate(enriched_stages) if s["stage"] in dec_stages}
    live_badge = (
        '<span class="live-pill" id="live-pill"><span class="live-dot"></span>Live · polling 2s</span>'
        if live_api
        else ""
    )
    script = _live_polling_script(live_api) if live_api else ""
    dynamic = (
        f'{_prebake_card(data.get("prebake"))}'
        f"{_run_summary_card(data, summary)}"
        f"{_alerts(data)}"
        f"{_timeline(data, enriched_stages, index)}"
        f"{_history(decision_list, index)}"
    )
    return (
        f'<!doctype html><html lang="en"><head><meta charset="utf-8">{meta}'
        f'<meta name="viewport" content="width=device-width,initial-scale=1">'
        f"<title>Magnetar · {run}</title><style>{_STYLE}</style></head><body><main>"
        f'<header><h1>Magnetar workflow</h1>'
        f'<strong id="run-header-state">{_tag(str(data.get("state") or "planned"))} '
        f'{_duration(data.get("elapsed_s") or 0.0)}</strong></header>'
        f'<p class="run"><span>{run}</span>{live_badge}</p>'
        f'<div id="console-dynamic">{dynamic}</div>'
        f"</main>{script}</body></html>"
    )


def status_page(
    data: Mapping[str, Any],
    decisions: list[tuple[str, str, str, str, str, str]],
    refresh: bool = False,
    *,
    live_api: str | None = None,
) -> str:
    """Backwards-compatible entry point delegating to :func:`render_html`."""
    return render_html(data, decisions, refresh=refresh, live_api=live_api)


def _upload_gcs_bytes(uri: str, payload: bytes, content_type: str) -> bool:
    if shutil.which("gcloud"):
        with tempfile.NamedTemporaryFile(delete=False) as tmp:
            tmp.write(payload)
            tmp_path = Path(tmp.name)
        try:
            proc = subprocess.run(
                [
                    "gcloud",
                    "storage",
                    "cp",
                    f"--content-type={content_type}",
                    str(tmp_path),
                    uri,
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=30,
                check=False,
            )
            return proc.returncode == 0
        except (OSError, subprocess.SubprocessError):
            return False
        finally:
            tmp_path.unlink(missing_ok=True)
    try:
        storage_mod = importlib.import_module("runplz.storage")
        storage_mod.ref(uri, kind="file").put(payload, overwrite=True)
        return True
    except (ImportError, OSError, RuntimeError, ValueError, TypeError) as exc:
        _LOGGER.debug("Best-effort GCS console upload failed for %s: %s", uri, exc)
        return False


def publish_dashboard_snapshot(
    html: str,
    payload: Mapping[str, Any],
    publish_uri: str | Path,
) -> dict[str, Any]:
    """Best-effort publish of ``index.html`` and ``status.json`` to a local dir or ``gs://`` URI."""
    target = str(publish_uri).strip()
    html_bytes = html.encode("utf-8")
    json_bytes = (json.dumps(payload, indent=2) + "\n").encode("utf-8")
    if target.startswith("gs://"):
        base = target.rstrip("/")
        html_ok = _upload_gcs_bytes(f"{base}/index.html", html_bytes, "text/html; charset=utf-8")
        json_ok = _upload_gcs_bytes(f"{base}/status.json", json_bytes, "application/json; charset=utf-8")
        return {
            "ok": html_ok and json_ok,
            "target": base,
            "html_uri": f"{base}/index.html",
            "json_uri": f"{base}/status.json",
        }
    dest = Path(target.removeprefix("file://")) if target.startswith("file://") else Path(target)
    dest.mkdir(parents=True, exist_ok=True)
    for name, content in (("index.html", html_bytes), ("status.json", json_bytes)):
        tmp = dest / f".{name}.{os.getpid()}.{threading.get_ident()}.tmp"
        tmp.write_bytes(content)
        tmp.replace(dest / name)
    return {
        "ok": True,
        "target": str(dest),
        "html_uri": str(dest / "index.html"),
        "json_uri": str(dest / "status.json"),
    }


class _DashboardHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(
        self,
        server_address: tuple[str, int],
        status_loader: Callable[[], dict[str, Any]],
    ) -> None:
        self.status_loader = status_loader
        super().__init__(server_address, _DashboardRequestHandler)


class _DashboardRequestHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:
        return

    def _load_status(self) -> dict[str, Any]:
        if not isinstance(self.server, _DashboardHTTPServer):
            raise TypeError("Unexpected HTTP server type")
        return self.server.status_loader()

    def _send_bytes(self, status: int, content_type: str, body: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        path = urlsplit(self.path).path
        if path == "/healthz":
            self._send_bytes(HTTPStatus.OK, "application/json; charset=utf-8", b'{"ok": true}')
            return
        if path == "/api/status.json":
            try:
                payload = self._load_status()
                body = json.dumps(payload).encode("utf-8")
                self._send_bytes(HTTPStatus.OK, "application/json; charset=utf-8", body)
            except (OSError, RuntimeError, ValueError, TypeError, KeyError) as exc:
                err = json.dumps({"error": str(exc)}).encode("utf-8")
                self._send_bytes(HTTPStatus.INTERNAL_SERVER_ERROR, "application/json; charset=utf-8", err)
            return
        if path in ("/", "/index.html"):
            try:
                payload = self._load_status()
                html = render_html(payload, live_api="/api/status.json")
                self._send_bytes(HTTPStatus.OK, "text/html; charset=utf-8", html.encode("utf-8"))
            except (OSError, RuntimeError, ValueError, TypeError, KeyError) as exc:
                err = f"<!doctype html><pre>Magnetar console error: {escape(str(exc))}</pre>".encode()
                self._send_bytes(HTTPStatus.INTERNAL_SERVER_ERROR, "text/html; charset=utf-8", err)
            return
        self._send_bytes(HTTPStatus.NOT_FOUND, "application/json; charset=utf-8", b'{"error": "not found"}')


class DashboardServer:
    """Managed stdlib HTTP console server with optional background snapshot publisher."""

    def __init__(
        self,
        status_loader: Callable[[], dict[str, Any]],
        *,
        host: str = "127.0.0.1",
        port: int = 8765,
        publish_uri: str | Path | None = None,
        publish_interval_s: float = 5.0,
    ) -> None:
        if type(port) is not int or not (0 <= port <= 65535):
            raise ValueError(f"Invalid port: {port!r} (expected integer 0..65535)")
        if publish_interval_s <= 0:
            raise ValueError("publish_interval_s must be positive")
        self._status_loader = status_loader
        self._publish_uri = str(publish_uri) if publish_uri else None
        self._publish_interval_s = float(publish_interval_s)
        self._httpd = _DashboardHTTPServer((host, port), status_loader)
        self._stop_event = threading.Event()
        self._server_thread: threading.Thread | None = None
        self._publish_thread: threading.Thread | None = None

    @property
    def host(self) -> str:
        return str(self._httpd.server_address[0])

    @property
    def port(self) -> int:
        return int(self._httpd.server_address[1])

    @property
    def url(self) -> str:
        display_host = "127.0.0.1" if self.host in ("0.0.0.0", "") else self.host
        return f"http://{display_host}:{self.port}"

    def publish_once(self) -> dict[str, Any] | None:
        if not self._publish_uri:
            return None
        payload = self._status_loader()
        html = render_html(payload, live_api=None)
        return publish_dashboard_snapshot(html, payload, self._publish_uri)

    def _publish_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                self.publish_once()
            except (OSError, RuntimeError, ValueError, TypeError, KeyError) as exc:
                _LOGGER.debug("Dashboard snapshot publish error: %s", exc)
            self._stop_event.wait(self._publish_interval_s)

    def _start_publisher(self) -> None:
        if self._publish_uri and self._publish_thread is None:
            self._publish_thread = threading.Thread(
                target=self._publish_loop,
                name="magnetar-dashboard-publisher",
                daemon=True,
            )
            self._publish_thread.start()

    def start_background(self) -> Self:
        """Start serving in a background daemon thread (ideal for tests or embedded drivers)."""
        self._start_publisher()
        if self._server_thread is None:
            self._server_thread = threading.Thread(
                target=self._httpd.serve_forever,
                kwargs={"poll_interval": 0.1},
                name="magnetar-dashboard-http",
                daemon=True,
            )
            self._server_thread.start()
        return self

    def serve_forever(self) -> None:
        """Block and serve HTTP requests until interrupted."""
        self._start_publisher()
        try:
            self._httpd.serve_forever(poll_interval=0.25)
        finally:
            self.close()

    def close(self) -> None:
        """Shut down the HTTP server and stop any background publisher."""
        self._stop_event.set()
        self._httpd.shutdown()
        self._httpd.server_close()
        if self._server_thread is not None:
            self._server_thread.join(timeout=2.0)
            self._server_thread = None
        if self._publish_thread is not None:
            self._publish_thread.join(timeout=2.0)
            self._publish_thread = None

    def __enter__(self) -> Self:
        return self.start_background()

    def __exit__(self, *_: object) -> None:
        self.close()
