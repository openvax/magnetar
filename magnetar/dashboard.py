"""Self-contained, script-free workflow timeline and filterable decision history."""

from html import escape

_STYLE = """
*{box-sizing:border-box}
body{--ink:#183c56;--muted:#486376;--line:#d4e2ec;--blue:#eaf3f9;--teal:#107369;--rust:#9c4515;
 margin:0;color:var(--ink);font:16px/1.4 Aptos,"Segoe UI","Trebuchet MS",sans-serif;
 font-variant-numeric:tabular-nums;border-top:5px solid var(--teal)}
main{max-width:1480px;margin:auto;padding:2rem 4% 4rem}
header,h2{display:flex;align-items:baseline;justify-content:space-between;gap:1rem;flex-wrap:wrap}
h1,h2{margin:0;font-family:"Trebuchet MS",Aptos,sans-serif;letter-spacing:-.03em}
h1{font-size:1.8rem}h2{font-size:1.35rem;margin:2rem 0 1rem}
small,section p{color:var(--muted);font:normal .92rem/1.45 Aptos,"Segoe UI",sans-serif;letter-spacing:0}
header strong{font-size:1.55rem}header strong em{margin-right:.55rem}
.run{margin:.2rem 0 1.5rem;overflow-wrap:anywhere;color:var(--muted)}
table{width:100%;border-collapse:collapse;text-align:left;font-size:.94rem}
th,td{padding:.68rem .8rem;border-bottom:1px solid var(--line);overflow-wrap:anywhere}
thead th{background:var(--blue);color:var(--ink);font-weight:600}
tbody tr:hover{background:#f5f9fc}
a{color:inherit;text-decoration-color:#6d989c;text-underline-offset:.21rem}
a:focus-visible{outline:3px solid var(--teal);outline-offset:3px}
em{font-style:normal;font-weight:600;color:var(--muted)}
.ok{color:var(--teal)}.issue{color:var(--rust)}.live{color:#135c99}
.alerts{margin:1rem 0 1.4rem;padding:.75rem 1rem;border-left:4px solid var(--rust);background:#fdf5ef;border-radius:4px}
.alerts h2{margin:0 0 .4rem;font-size:1.05rem;color:var(--rust)}
.alerts ul{margin:0;padding-left:1.2rem;font-size:.93rem}
.alerts li{margin:.2rem 0}
.timeline .plot{width:34%;padding-inline:1rem}
.axis,.track{display:flex;align-items:center;justify-content:space-between}
.axis{font-size:.82rem;color:var(--muted)}
.track{height:.9rem;background:linear-gradient(#e2ecf2,#e2ecf2) center/100% 2px no-repeat;
 position:relative;border-inline:1px solid var(--line)}
.track:before{content:"";position:absolute;left:50%;height:100%;border-left:1px solid var(--line)}
.bar{background:currentColor;position:absolute;height:.72rem;min-width:2px;border-radius:2px}
.live.bar{background:repeating-linear-gradient(120deg,#135c99 0 6px,#3076af 6px 9px)}
td small{display:block;font-size:.86rem}.timing{white-space:nowrap}
.trace{position:relative}.filter{position:absolute;top:0;scroll-margin-top:.8rem}
nav{display:flex;gap:.4rem;flex-wrap:wrap;margin:0 0 1rem}
nav a{display:block;text-decoration:none;padding:.3rem .7rem;border-radius:4px;background:var(--blue)}
nav a:hover{box-shadow:inset 0 0 0 1px var(--ink)}
.trace:not(:has(.filter:target)) .all{background:var(--ink);color:white}
.records td{vertical-align:top}.records td:last-child{width:30%;color:var(--muted)}
.records td:nth-child(4){width:18%}.records td:nth-child(5){width:20%}
.records td:nth-child(2){font-weight:600}
@media(max-width:960px){
main{padding:1rem 3% 3rem}.timeline .plot{width:27%}th,td{padding:.6rem .4rem}
.records thead{display:none}.records,.records tbody{display:block}
.records tr{display:grid;grid-template-columns:1fr 1fr 1.1fr;gap:.35rem;border-top:1px solid var(--line);padding:.7rem 0}
.records td{border:none;padding:0}.records tr td:nth-child(n+4){grid-column:1/-1;width:auto}
.records td:empty{display:none}.records td small{display:inline;margin-left:.3rem}
}
@media(max-width:700px){
header,h2{gap:.3rem}header{align-items:center}h1{font-size:1.35rem}header strong{font-size:1.12rem}
.run{margin-bottom:1rem;font-size:.9rem}.timeline,.timeline tbody{display:block}
.timeline thead{display:none}.timeline tbody tr{padding:.65rem 0;display:grid;
 grid-template-columns:1.15fr 1fr auto;gap:.3rem;border-top:1px solid var(--line)}
.timeline td,.timeline th{padding:0;border:0}
.timeline .worker{grid-column:1/3;grid-row:2}.worker small{display:block;margin:0}
.timeline .timing{grid-column:3;grid-row:1;text-align:right}.timeline .plot{grid-column:1/-1;width:100%;padding:0}
.timeline .count{text-align:right;grid-column:3;grid-row:2;color:var(--muted)}.count:before{content:"Done "}
}
@media print{nav{display:none}main{padding:0}.bar{print-color-adjust:exact}tr{break-inside:avoid}}
"""


def _duration(seconds):
    minutes, secs = divmod(int(seconds), 60)
    return f"{minutes // 60}:{minutes % 60:02d}:{secs:02d}"


def _tone(state):
    if state in {"allocated", "requeued", "admitted", "task started", "running", "submitted", "prepared"}:
        return "live"
    if state in {"completed", "verified", "cached", "released", "task released"}:
        return "ok"
    if state in {"failed", "error", "rejected", "excluded", "blocked", "task failed"}:
        return "issue"
    return ""


def _tag(state):
    return f'<em class="{_tone(state)}">{escape(state.replace("_", " "))}</em>'


def _timeline(data, index):
    elapsed = max(data["elapsed_s"], .001)
    workers, started = {}, set()
    for entry in data.get("decisions", ()):
        if entry["decision"] == "task started":
            started.add(entry["stage"])
        if entry["decision"] in ("request", "allocated"):
            workers[entry["stage"]] = entry
        elif entry["decision"] in ("rejected", "requeued", "error"):
            workers.pop(entry["stage"], None)
    rows = []
    for stage in data["stages"]:
        name, state = stage["stage"], stage["state"]
        worker = workers.get(name, {})
        if state == "submitted":
            if name in started:
                state = "running"
            elif worker.get("decision") == "allocated":
                state = "allocated"
        machine = escape(worker.get("machine", "—"))
        if stage.get("waiting_for"):
            machine = "<small>Needs " + escape(", ".join(stage["waiting_for"])) + "</small>"
        if worker.get("zone"):
            zone = escape(worker["zone"])
            prefix = "Requested " if worker["decision"] == "request" else ""
            machine += f"<small>{prefix}{zone}</small>"
        if sample := stage.get("resource_summary"):
            machine += f"<small>{escape(sample)}</small>"
        left = min(100, max(0, (stage["start_s"] or 0) / elapsed * 100))
        width = min(100 - left, max(0, stage.get("elapsed_s", 0) / elapsed * 100))
        bar = ""
        if width:
            bar = f'<i class="bar {_tone(state)}" style="left:{left:.3f}%;width:{width:.3f}%"></i>'
        duration = _duration(stage["elapsed_s"]) if "elapsed_s" in stage else "—"
        label = escape(name)
        if name in index:
            label = f'<a href="#s{index[name]}">{label}</a>'
        cached = f'<small>{stage["cached"]} cached</small>' if stage["cached"] else ""
        rows.append(
            f'<tr><th scope="row">{label}</th><td>{_tag(state)}</td><td class="worker">{machine}</td>'
            f'<td class="count">{stage["done"]}/{stage["total"]}{cached}</td>'
            f'<td class="plot"><div class="track">{bar}</div></td><td class="timing">{duration}</td></tr>'
        )
    return f"""<table class="timeline" aria-label="Run timeline"><thead><tr><th>Stage</th>
<th>Status</th><th>Worker</th><th>Done</th>
<th class="plot"><div class="axis"><b>Start</b><b>{_duration(elapsed / 2)}</b><b>{_duration(elapsed)}</b></div></th>
<th>Elapsed</th></tr></thead><tbody>{"".join(rows)}</tbody></table>"""


def _history(rows, index):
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
        date = f'<small>{escape(stamp[:10])}</small>' if days > 1 else ""
        events.append(
            f'<tr class="s{index[name]}"><td>{escape(stamp[11:])}{date}</td><td>{escape(name)}</td>'
            f'<td>{_tag(decision)}</td><td>{escape(site)}</td><td>{escape(reason)}</td><td>{escape(details)}</td></tr>'
        )
    return f"""<section class="trace" id="history"><style>{"".join(styles)}</style>{"".join(targets)}
<h2>Scheduling decisions <small>{escape(rows[-1][0][:10]) if days == 1 else ""} UTC, latest first</small></h2>
<nav aria-label="Filter decisions by stage">{"".join(links)}</nav>
<table class="records"><thead><tr><th>Time</th><th>Stage</th><th>Decision</th>
<th>Worker</th><th>Reason</th><th>Details</th></tr></thead><tbody>{"".join(events)}</tbody></table></section>"""


def _alerts(data):
    alerts = data.get("alerts") or ()
    if not alerts:
        return ""
    items = "".join(
        f'<li><strong>{escape(a["stage"])}</strong>: {escape(a["message"])}</li>'
        for a in alerts
    )
    return f'<section class="alerts" aria-label="Bottleneck alerts"><h2>Bottleneck alerts</h2><ul>{items}</ul></section>'


def status_page(data, decisions, refresh):
    meta = '<meta http-equiv="refresh" content="3">' if refresh else ""
    run = escape(data["run_id"] or "Workflow")
    if data.get("as_of"):
        run = f"Dispatch replay at {escape(data['as_of'])} · {run}"
    stages = {row[1] for row in decisions}
    index = {s["stage"]: i for i, s in enumerate(data["stages"]) if s["stage"] in stages}
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">{meta}
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Magnetar · {run}</title><style>{_STYLE}</style></head><body><main>
<header><h1>Magnetar workflow</h1><strong>{_tag(data["state"])} {_duration(data["elapsed_s"])}</strong></header>
<p class="run">{run}</p>{_alerts(data)}{_timeline(data, index)}{_history(decisions, index)}</main></body></html>"""
