"""End-of-run execution report summarizing machines, tool choices, timings, and data processed.

Generates auditable ``run_report.json``, Markdown (``run_report.md``), and zero-JS static HTML
(``run_report.html``) directly from any Magnetar run directory containing ``workflow_spec.json``,
``events.jsonl``, ``decisions.jsonl``, optional ``schedule_plan.json``, ``budget.json``, and
``artifact_manifest.json``.
"""

from __future__ import annotations

import html as _html
import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .operations import read_decisions, read_status
from .scheduler import SchedulePlan
from .workflow import WorkflowSpec, load_workflow_spec

RUN_REPORT_SCHEMA = "magnetar.run_report.v1"


def _fmt_duration(seconds: float | None) -> str:
    if seconds is None:
        return "-"
    total = max(0, round(seconds))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours}h {minutes:02d}m {secs:02d}s"
    return f"{minutes}m {secs:02d}s"


def _fmt_bytes(num_bytes: float | None) -> str:
    if not num_bytes:
        return "0 B"
    val = float(num_bytes)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if val < 1024.0 or unit == "TiB":
            return f"{val:.2f} {unit}" if unit != "B" else f"{int(val)} B"
        val /= 1024.0
    return f"{val:.2f} TiB"


def _safe_load_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def build_run_report(
    run_dir: str | Path,
    *,
    spec: WorkflowSpec | None = None,
    schedule_plan: SchedulePlan | None = None,
    target_wall_clock_s: float = 3600.0,
) -> dict[str, Any]:
    """Assemble a comprehensive structured report covering machines, tool choices, timings, and data."""
    root = Path(run_dir)
    if spec is None:
        spec_path = root / "workflow_spec.json"
        if not spec_path.is_file():
            raise FileNotFoundError(f"Missing workflow_spec.json in {root}")
        spec = load_workflow_spec(spec_path)

    status = read_status(spec, root / "events.jsonl")
    run_id = str(status.get("run_id") or spec.metadata.get("run_id") or root.name)
    stage_map = spec.stage_map()
    decisions = read_decisions(root / "decisions.jsonl", run_id, set(stage_map))
    budget = _safe_load_json(root / "budget.json") or {}
    sched_doc = schedule_plan.to_dict() if schedule_plan is not None else (_safe_load_json(root / "schedule_plan.json") or {})
    artifact_manifest = _safe_load_json(root / "artifact_manifest.json") or {}

    if sched_doc.get("policy", {}).get("target_wall_clock_s"):
        target_wall_clock_s = float(sched_doc["policy"]["target_wall_clock_s"])

    sched_by_stage = {row["stage_id"]: row for row in sched_doc.get("stage_decisions", []) if isinstance(row, dict)}
    alloc_by_stage = {row["stage_id"]: row for row in sched_doc.get("machine_allocations", []) if isinstance(row, dict)}
    stage_costs = budget.get("stage_costs_usd") or budget.get("workers_usd") or {}

    # Aggregate observed decisions per stage (machine, zone, GPU, provisioning, bytes, telemetry).
    obs_by_stage: dict[str, dict[str, Any]] = {}
    for row in decisions:
        sid = row["stage"]
        bucket = obs_by_stage.setdefault(sid, {
            "machines": [],
            "zones": [],
            "gpus": [],
            "provisionings": [],
            "backends": [],
            "input_bytes": 0,
            "output_bytes": 0,
            "verified_bytes": 0,
            "uploaded_bytes": 0,
            "files": 0,
            "peak_cpu_pct": 0.0,
            "peak_gpu_pct": 0.0,
            "peak_ram_gib": 0.0,
            "reasons": [],
        })
        for field_name, list_key in (
            ("machine", "machines"),
            ("zone", "zones"),
            ("gpu", "gpus"),
            ("provisioning", "provisionings"),
            ("backend", "backends"),
        ):
            val = row.get(field_name)
            if isinstance(val, str) and val and val not in bucket[list_key]:
                bucket[list_key].append(val)
        for byte_key in ("input_bytes", "output_bytes", "verified_bytes", "uploaded_bytes", "files"):
            bval = row.get(byte_key)
            if isinstance(bval, (int, float)):
                bucket[byte_key] = max(int(bucket[byte_key]), int(bval))
        if isinstance(row.get("cpu_percent"), (int, float)):
            bucket["peak_cpu_pct"] = max(float(bucket["peak_cpu_pct"]), float(row["cpu_percent"]))
        if isinstance(row.get("gpu_percent"), (int, float)):
            bucket["peak_gpu_pct"] = max(float(bucket["peak_gpu_pct"]), float(row["gpu_percent"]))
        if isinstance(row.get("ram_gib"), (int, float)):
            bucket["peak_ram_gib"] = max(float(bucket["peak_ram_gib"]), float(row["ram_gib"]))
        if row.get("decision") in ("scheduled", "allocated", "fallback"):
            bucket["reasons"].append(f"[{row['decision']}] {row['reason']}")

    stage_rows: list[dict[str, Any]] = []
    machine_rows: list[dict[str, Any]] = []
    normalization_rows: list[dict[str, Any]] = list(sched_doc.get("normalization_actions", []))
    seen_norm_keys = {(n.get("stage_id"), n.get("impl_id")) for n in normalization_rows if isinstance(n, dict)}

    total_stage_compute_s = 0.0
    total_input_bytes = 0
    total_output_bytes = 0
    total_verified_bytes = 0
    total_files = 0
    total_cost_usd = float(budget.get("prior_usd") or 0.0) + float(budget.get("transfer_usd") or 0.0)

    for st_status in status.get("stages", []):
        sid = st_status["stage"]
        spec_stage = stage_map[sid]
        obs = obs_by_stage.get(sid, {})
        sdec = sched_by_stage.get(sid, {})
        alloc = alloc_by_stage.get(sid, {})
        active_impl = spec_stage.active_implementation

        elapsed_s = st_status.get("elapsed_s")
        if elapsed_s is None and sdec.get("estimated_duration_s") is not None:
            elapsed_s = float(sdec["estimated_duration_s"])
        if elapsed_s is not None:
            total_stage_compute_s += float(elapsed_s) * max(1, int(sdec.get("machine_count") or st_status.get("total") or 1))

        machine = (obs.get("machines") or [None])[0] or alloc.get("machine_type") or sdec.get("machine_type") or "unassigned"
        zone = (obs.get("zones") or [None])[0] or alloc.get("zone") or sdec.get("zone") or spec.runtime.gcp_zone or spec.runtime.backend
        prov = (obs.get("provisionings") or [None])[0] or alloc.get("provisioning") or sdec.get("provisioning") or "on_demand"
        gpu = (obs.get("gpus") or [None])[0] or alloc.get("gpu") or sdec.get("gpu") or spec_stage.resources.gpu
        gpu_count = int(alloc.get("gpu_count") or sdec.get("gpu_count") or (spec_stage.resources.min_gpus if gpu else 0))
        machine_count = int(alloc.get("count") or sdec.get("machine_count") or st_status.get("total") or 1)
        accel_mode = sdec.get("accelerator_mode") or ("gpu" if (gpu or spec_stage.resources.uses_gpu) else "cpu")
        canonical = bool(sdec.get("canonical", active_impl.canonical if active_impl else True))
        output_semantics = sdec.get("output_semantics") or (active_impl.output_semantics if active_impl else "")
        postprocess_notes = sdec.get("postprocess_notes") or (active_impl.postprocess_notes if active_impl else "")
        impl_id = sdec.get("selected_impl_id") or spec_stage.selected_implementation or f"{spec_stage.tool}_{accel_mode}"
        reason = sdec.get("reason") or ("; ".join(obs.get("reasons", [])[:2]) if obs.get("reasons") else spec_stage.notes)

        cost_usd = float(stage_costs.get(sid) or sdec.get("estimated_cost_usd") or alloc.get("estimated_total_usd") or 0.0)
        total_cost_usd += cost_usd

        in_b = int(obs.get("input_bytes") or 0)
        out_b = int(obs.get("output_bytes") or obs.get("uploaded_bytes") or 0)
        ver_b = int(obs.get("verified_bytes") or 0)
        files = int(obs.get("files") or 0)
        total_input_bytes += in_b
        total_output_bytes += out_b
        total_verified_bytes += ver_b
        total_files += files

        stage_rows.append({
            "stage_id": sid,
            "state": st_status["state"],
            "tool": spec_stage.tool,
            "selected_impl_id": impl_id,
            "accelerator_mode": accel_mode,
            "acceleration_policy": sdec.get("acceleration_policy") or spec_stage.acceleration_policy,
            "canonical": canonical,
            "machine_type": machine,
            "machine_count": machine_count,
            "zone": zone,
            "provisioning": prov,
            "gpu": gpu,
            "gpu_count": gpu_count,
            "start_s": st_status.get("start_s"),
            "end_s": st_status.get("end_s"),
            "elapsed_s": elapsed_s,
            "cost_usd": round(cost_usd, 4),
            "input_bytes": in_b,
            "output_bytes": out_b,
            "verified_bytes": ver_b,
            "peak_cpu_percent": round(float(obs.get("peak_cpu_pct") or 0.0), 1),
            "peak_gpu_percent": round(float(obs.get("peak_gpu_pct") or 0.0), 1),
            "peak_ram_gib": round(float(obs.get("peak_ram_gib") or (st_status.get("peak_rss_mb", 0) / 1024.0)), 1),
            "reason": reason,
            "output_semantics": output_semantics,
            "postprocess_notes": postprocess_notes,
            "rejected_alternatives": sdec.get("rejected_alternatives", []),
        })

        machine_rows.append({
            "stage_id": sid,
            "machine_type": machine,
            "count": machine_count,
            "vcpus": int(alloc.get("vcpus") or spec_stage.resources.min_cpu),
            "memory_gb": int(alloc.get("memory_gb") or spec_stage.resources.min_memory_gb),
            "gpu": gpu,
            "gpu_count": gpu_count,
            "bundled_nvme_gb": int(alloc.get("bundled_nvme_gb") or spec_stage.resources.local_nvme_gb or 0),
            "zone": zone,
            "provisioning": prov,
            "elapsed_s": elapsed_s,
            "cost_usd": round(cost_usd, 4),
            "peak_cpu_percent": round(float(obs.get("peak_cpu_pct") or 0.0), 1),
            "peak_gpu_percent": round(float(obs.get("peak_gpu_pct") or 0.0), 1),
            "peak_ram_gib": round(float(obs.get("peak_ram_gib") or (st_status.get("peak_rss_mb", 0) / 1024.0)), 1),
        })

        if (not canonical or postprocess_notes) and (sid, impl_id) not in seen_norm_keys:
            seen_norm_keys.add((sid, impl_id))
            normalization_rows.append({
                "stage_id": sid,
                "selected_tool": spec_stage.tool,
                "impl_id": impl_id,
                "canonical": canonical,
                "output_semantics": output_semantics,
                "postprocess_notes": postprocess_notes,
            })

    # Include artifact manifest byte totals if present and decisions did not record bytes.
    manifest_artifacts = artifact_manifest.get("artifacts", []) if isinstance(artifact_manifest.get("artifacts"), list) else []
    manifest_bytes = sum(int(a.get("size_bytes") or 0) for a in manifest_artifacts if isinstance(a, dict))
    total_output_bytes = max(total_output_bytes, manifest_bytes)
    total_files = max(total_files, len(manifest_artifacts))

    wall_clock_s = float(status.get("elapsed_s") or 0.0)
    if wall_clock_s <= 0.0 and sched_doc.get("summary", {}).get("estimated_wall_clock_s"):
        wall_clock_s = float(sched_doc["summary"]["estimated_wall_clock_s"])
    if budget.get("estimated_usd") is not None:
        total_cost_usd = float(budget["estimated_usd"])

    total_data_bytes = total_input_bytes + total_output_bytes
    throughput_gib_per_min = (
        round((total_data_bytes / (1024**3)) / max(wall_clock_s / 60.0, 1e-6), 2)
        if total_data_bytes > 0 and wall_clock_s > 0
        else 0.0
    )

    bottleneck_stage = max(
        (r for r in stage_rows if r.get("elapsed_s") is not None),
        key=lambda r: float(r["elapsed_s"]),
        default=None,
    )

    return {
        "schema": RUN_REPORT_SCHEMA,
        "generated_at": datetime.now(UTC).isoformat(),
        "run_id": run_id,
        "patient_id": spec.patient_id,
        "workflow_name": spec.name,
        "state": status.get("state", "unknown"),
        "summary": {
            "wall_clock_s": round(wall_clock_s, 1),
            "wall_clock_human": _fmt_duration(wall_clock_s),
            "target_wall_clock_s": target_wall_clock_s,
            "meets_target_wall_clock": wall_clock_s <= target_wall_clock_s if wall_clock_s > 0 else True,
            "total_stage_compute_s": round(total_stage_compute_s, 1),
            "overlap_speedup": round(total_stage_compute_s / max(wall_clock_s, 1.0), 2),
            "total_stages": len(stage_rows),
            "completed_stages": sum(1 for r in stage_rows if r["state"] in ("completed", "cached")),
            "failed_stages": sum(1 for r in stage_rows if r["state"] == "failed"),
            "gpu_stages": sum(1 for r in stage_rows if r["accelerator_mode"] == "gpu"),
            "cpu_stages": sum(1 for r in stage_rows if r["accelerator_mode"] == "cpu"),
            "non_canonical_stages": sum(1 for r in stage_rows if not r["canonical"]),
            "total_machines_provisioned": sum(m["count"] for m in machine_rows),
            "total_cost_usd": round(total_cost_usd, 4),
            "budget_limit_usd": budget.get("limit_usd") or sched_doc.get("policy", {}).get("budget_limit_usd"),
            "total_input_bytes": total_input_bytes,
            "total_output_bytes": total_output_bytes,
            "total_verified_bytes": total_verified_bytes,
            "total_files": total_files,
            "throughput_gib_per_min": throughput_gib_per_min,
            "bottleneck_stage": bottleneck_stage["stage_id"] if bottleneck_stage else None,
            "bottleneck_elapsed_s": bottleneck_stage["elapsed_s"] if bottleneck_stage else None,
        },
        "machines": machine_rows,
        "stages": stage_rows,
        "normalization_actions": normalization_rows,
        "waves": sched_doc.get("waves", []),
        "warnings": sched_doc.get("warnings", []),
        "artifacts": manifest_artifacts[:200],
    }


def render_run_report_markdown(report: dict[str, Any]) -> str:
    """Render a clean human-readable Markdown execution report."""
    s = report["summary"]
    lines: list[str] = [
        f"# Magnetar Execution Report — `{report['run_id']}`",
        "",
        f"- **Patient / Workflow:** `{report['patient_id']}` / `{report['workflow_name']}`",
        f"- **Status:** `{report['state']}` · **Generated:** {report['generated_at']}",
        (
            f"- **Wall-Clock Time:** **{s['wall_clock_human']}** (target: {_fmt_duration(s['target_wall_clock_s'])}, "
            f"{'MET' if s['meets_target_wall_clock'] else 'EXCEEDED'}) · "
            f"Overlap speedup: **{s['overlap_speedup']}x** ({_fmt_duration(s['total_stage_compute_s'])} aggregate compute)"
        ),
        (
            f"- **Compute & Spend:** **{s['total_machines_provisioned']}** machine(s) "
            f"({s['gpu_stages']} GPU / {s['cpu_stages']} CPU stages) · "
            f"**${s['total_cost_usd']:.2f}**"
            + (f" / ${float(s['budget_limit_usd']):.2f} budget" if s.get("budget_limit_usd") else "")
        ),
        (
            f"- **Data Processed:** input **{_fmt_bytes(s['total_input_bytes'])}** · "
            f"output **{_fmt_bytes(s['total_output_bytes'])}** · "
            f"verified **{_fmt_bytes(s['total_verified_bytes'])}** · "
            f"files: **{s['total_files']}** · throughput: **{s['throughput_gib_per_min']} GiB/min**"
        ),
    ]
    if s.get("bottleneck_stage"):
        lines.append(
            f"- **Longest Stage (Bottleneck):** `{s['bottleneck_stage']}` ({_fmt_duration(s['bottleneck_elapsed_s'])})"
        )

    lines.extend([
        "",
        "## Machines Provisioned",
        "",
        "| Stage | Machine | Count | vCPU | RAM | GPU | NVMe | Zone / Prov | Duration | Peak CPU/GPU/RAM | Cost |",
        "| --- | --- | ---: | ---: | ---: | --- | ---: | --- | ---: | --- | ---: |",
    ])
    for m in report.get("machines", []):
        gpu_str = f"{m['gpu_count']}x {m['gpu']}" if m.get("gpu") else "-"
        nvme_str = f"{m['bundled_nvme_gb']}G" if m.get("bundled_nvme_gb") else "-"
        tel_str = f"{m['peak_cpu_percent']}% / {m['peak_gpu_percent']}% / {m['peak_ram_gib']}G"
        lines.append(
            f"| `{m['stage_id']}` | `{m['machine_type']}` | {m['count']} | {m['vcpus']} | {m['memory_gb']}G | "
            f"{gpu_str} | {nvme_str} | {m['zone']} ({m['provisioning']}) | {_fmt_duration(m['elapsed_s'])} | "
            f"{tel_str} | ${m['cost_usd']:.2f} |"
        )

    lines.extend([
        "",
        "## Tool Choices, Timings & Scheduling Rationale",
        "",
        "| Stage | State | Tool / Impl | Mode | Canonical | Policy | Duration | Data (In / Out) | Decision Rationale |",
        "| --- | --- | --- | --- | --- | --- | ---: | --- | --- |",
    ])
    for r in report.get("stages", []):
        data_str = f"{_fmt_bytes(r['input_bytes'])} / {_fmt_bytes(r['output_bytes'])}"
        canon_str = "yes" if r["canonical"] else "NO (normalize)"
        reason_clean = str(r.get("reason") or "").replace("|", "/")
        lines.append(
            f"| `{r['stage_id']}` | `{r['state']}` | `{r['tool']}` (`{r['selected_impl_id']}`) | "
            f"`{r['accelerator_mode']}` | {canon_str} | `{r['acceleration_policy']}` | "
            f"{_fmt_duration(r['elapsed_s'])} | {data_str} | {reason_clean} |"
        )

    if report.get("normalization_actions"):
        lines.extend([
            "",
            "## Output Semantics & Comparability / Normalization Notes",
            "",
        ])
        for n in report["normalization_actions"]:
            lines.append(
                f"- **`{n['stage_id']}` (`{n['selected_tool']}` / `{n['impl_id']}`, "
                f"canonical={n['canonical']}):** {n.get('output_semantics', '')} "
                + (f"**Post-process:** {n['postprocess_notes']}" if n.get("postprocess_notes") else "")
            )

    if report.get("warnings"):
        lines.extend(["", "## Warnings", ""])
        for w in report["warnings"]:
            lines.append(f"- {w}")

    lines.append("")
    return "\n".join(lines)


def render_run_report_html(report: dict[str, Any]) -> str:
    """Render a self-contained zero-JavaScript static HTML execution report."""
    esc = _html.escape
    s = report["summary"]
    machine_trs = []
    for m in report.get("machines", []):
        gpu_str = f"{m['gpu_count']}x {m['gpu']}" if m.get("gpu") else "-"
        machine_trs.append(
            "<tr>"
            f"<td><code>{esc(m['stage_id'])}</code></td>"
            f"<td><code>{esc(m['machine_type'])}</code></td>"
            f"<td>{m['count']}</td>"
            f"<td>{m['vcpus']}</td>"
            f"<td>{m['memory_gb']} GiB</td>"
            f"<td>{esc(gpu_str)}</td>"
            f"<td>{esc(str(m['zone']))} ({esc(str(m['provisioning']))})</td>"
            f"<td>{esc(_fmt_duration(m['elapsed_s']))}</td>"
            f"<td>${m['cost_usd']:.2f}</td>"
            "</tr>"
        )
    stage_trs = []
    for r in report.get("stages", []):
        canon_badge = "canonical" if r["canonical"] else "non-canonical"
        stage_trs.append(
            "<tr>"
            f"<td><code>{esc(r['stage_id'])}</code></td>"
            f"<td>{esc(r['state'])}</td>"
            f"<td><code>{esc(r['tool'])}</code> / {esc(r['selected_impl_id'])}</td>"
            f"<td>{esc(r['accelerator_mode'])} ({esc(r['acceleration_policy'])})</td>"
            f"<td>{esc(canon_badge)}</td>"
            f"<td>{esc(_fmt_duration(r['elapsed_s']))}</td>"
            f"<td>{esc(_fmt_bytes(r['input_bytes']))} / {esc(_fmt_bytes(r['output_bytes']))}</td>"
            f"<td>{esc(str(r.get('reason') or ''))}</td>"
            "</tr>"
        )
    norm_lis = "".join(
        f"<li><strong><code>{esc(n['stage_id'])}</code> ({esc(n['selected_tool'])})</strong>: "
        f"{esc(str(n.get('output_semantics', '')))} {esc(str(n.get('postprocess_notes', '')))}</li>"
        for n in report.get("normalization_actions", [])
    )
    norm_section = f"<h2>Output Semantics &amp; Normalization</h2><ul>{norm_lis}</ul>" if norm_lis else ""
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Magnetar Run Report — {esc(report['run_id'])}</title>
<style>
body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; margin: 2rem; color: #1f2937; }}
h1, h2 {{ color: #111827; }}
.cards {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 1rem; margin: 1.25rem 0; }}
.card {{ border: 1px solid #e5e7eb; border-radius: 8px; padding: 0.9rem; background: #f9fafb; }}
.card .label {{ font-size: 0.8rem; color: #6b7280; text-transform: uppercase; }}
.card .val {{ font-size: 1.25rem; font-weight: 600; margin-top: 0.25rem; }}
table {{ border-collapse: collapse; width: 100%; margin: 1rem 0; font-size: 0.9rem; }}
th, td {{ border: 1px solid #e5e7eb; padding: 0.5rem 0.65rem; text-align: left; }}
th {{ background: #f3f4f6; }}
code {{ background: #f3f4f6; padding: 0.1rem 0.3rem; border-radius: 4px; }}
</style>
</head>
<body>
<h1>Magnetar Execution Report: <code>{esc(report['run_id'])}</code></h1>
<p>Patient: <code>{esc(report['patient_id'])}</code> &middot; Status: <strong>{esc(report['state'])}</strong> &middot; Generated: {esc(report['generated_at'])}</p>
<div class="cards">
  <div class="card"><div class="label">Wall-Clock</div><div class="val">{esc(s['wall_clock_human'])}</div></div>
  <div class="card"><div class="label">Overlap Speedup</div><div class="val">{s['overlap_speedup']}x</div></div>
  <div class="card"><div class="label">Machines</div><div class="val">{s['total_machines_provisioned']} ({s['gpu_stages']} GPU / {s['cpu_stages']} CPU)</div></div>
  <div class="card"><div class="label">Total Cost</div><div class="val">${s['total_cost_usd']:.2f}</div></div>
  <div class="card"><div class="label">Data Processed</div><div class="val">{esc(_fmt_bytes(s['total_input_bytes'] + s['total_output_bytes']))}</div></div>
</div>
<h2>Machines Provisioned</h2>
<table><thead><tr><th>Stage</th><th>Machine</th><th>Count</th><th>vCPU</th><th>RAM</th><th>GPU</th><th>Zone / Prov</th><th>Duration</th><th>Cost</th></tr></thead>
<tbody>{''.join(machine_trs)}</tbody></table>
<h2>Tool Choices, Timings &amp; Decision Rationale</h2>
<table><thead><tr><th>Stage</th><th>State</th><th>Tool / Impl</th><th>Mode (Policy)</th><th>Parity</th><th>Duration</th><th>Data (In / Out)</th><th>Rationale</th></tr></thead>
<tbody>{''.join(stage_trs)}</tbody></table>
{norm_section}
</body>
</html>
"""


def write_run_report(
    run_dir: str | Path,
    *,
    spec: WorkflowSpec | None = None,
    schedule_plan: SchedulePlan | None = None,
    output_dir: str | Path | None = None,
    target_wall_clock_s: float = 3600.0,
) -> dict[str, Path]:
    """Generate and atomically write ``run_report.json``, ``run_report.md``, and ``run_report.html``."""
    report = build_run_report(
        run_dir,
        spec=spec,
        schedule_plan=schedule_plan,
        target_wall_clock_s=target_wall_clock_s,
    )
    out_root = Path(output_dir) if output_dir is not None else Path(run_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    written: dict[str, Path] = {}
    for key, filename, body in (
        ("json", "run_report.json", json.dumps(report, indent=2, sort_keys=True) + "\n"),
        ("markdown", "run_report.md", render_run_report_markdown(report)),
        ("html", "run_report.html", render_run_report_html(report)),
    ):
        dest = out_root / filename
        tmp = dest.with_suffix(dest.suffix + ".tmp")
        tmp.write_text(body, encoding="utf-8")
        os.replace(tmp, dest)
        written[key] = dest
    return written
