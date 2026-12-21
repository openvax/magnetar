"""Explicit runplz catalog reads. A listing or forecast is never an allocation."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor


def _catalog(scope, candidates):
    from runplz import inventory

    if not candidates or any(
        c["provider"] != scope.provider or c["region"] != scope.region or c["zone"] not in scope.zones
        or (scope.provider == "gcp" and c["project"] != scope.account)
        for c in candidates
    ):
        raise ValueError("Candidate outside approved scope")
    machines = list(dict.fromkeys(c["machine"] for c in candidates))
    catalog = inventory.snapshot(scope, machines)
    rows = {(r["machine"], r["zone"]): r for r in catalog["offerings"]}

    def forecast(candidate):
        row = rows.get((candidate["machine"], candidate["zone"]))
        if candidate["machine"].startswith("n1-") and not candidate.get("accelerator"):
            return None  # A CPU-only forecast could be confused with a GPU attachment.
        if not row or candidate["provisioning"] == "on_demand":
            return None
        return inventory.forecast(scope, candidate)

    with ThreadPoolExecutor(max_workers=4) as pool:
        signals = list(pool.map(forecast, candidates))
    return catalog, rows, signals


def _coverage(candidate, row, status):
    if status != "observed":
        return status
    if not row:
        return "unlisted"
    if candidate.get("accelerator"):
        if any(
            a["gpu"] == candidate["gpu"] and candidate["gpu_count"] in a["counts"]
            for a in row.get("attached", [])
        ):
            return "listed"
        # runplz 5.11+ distinguishes complete N1 attachment coverage from unknown tables.
        if row.get("attachment_coverage") == "complete" and row.get("zonal_device_status") == "observed":
            return "attachment unsupported"
        return "attachment unknown"
    if candidate.get("gpu") and (
        candidate["gpu"] != row.get("gpu") or candidate["gpu_count"] != row.get("gpu_count")
    ):
        return "accelerator unknown"
    return "listed"


def _advice(signal):
    from runplz import inventory

    if not signal:
        return "no forecast", (1, 0)
    status = inventory.status(signal)
    if status == "observed":
        if signal.get("wait_category") == "within_30_minutes":
            return "Flex-start within 30 min", (0, 0)
        if signal.get("wait_category") == "over_30_minutes_or_unknown":
            return "Flex-start over 30 min or unknown", (1, 0)
        value = signal.get("obtainability")
        if type(value) in (int, float) and 0 <= value <= 1:
            return f"Spot obtainability {value:.3f}", (0, -value)
        value = signal.get("placement_score")
        if type(value) is int and 1 <= value <= 10:
            return f"Spot placement score {value}/10", (0, -value)
        status = "missing"
    return f"forecast {status}", (1, 0)


def order_zones(scope, candidates, *, locality=None, flows=(), record=None):
    """Order approved zones of one fixed job. Return only exact input candidates."""
    from runplz import inventory

    candidates = list(candidates)
    if not candidates or len({(c["machine"], c["provisioning"], c.get("accelerator")) for c in candidates}) != 1:
        raise ValueError("Compare one machine and provisioning model at a time")
    flows = tuple(flows)
    if locality and not locality.group(candidates, flows).allowed:
        raise ValueError("Cannot inspect a group outside the data movement policy")
    catalog, rows, signals = _catalog(scope, candidates)
    status = inventory.status(catalog)
    ranked = []
    for c, signal in zip(candidates, signals, strict=True):
        row = rows.get((c["machine"], c["zone"]))
        coverage = _coverage(c, row, status)
        reason, score = _advice(signal) if coverage == "listed" else ("no forecast", (1, 0))
        if record:
            record(f"catalog {coverage}, {reason}", zone=c["zone"], provisioning=c["provisioning"])
        cost = locality.assess(c, flows).priority if locality else (0, 0)
        ranked.append(((cost, coverage != "listed", score), c))
    return [c for _, c in sorted(ranked, key=lambda pair: pair[0])]


def inspect_sites(sites):
    """Read explicitly named GCE or EC2 sites for a capacity report. Never launch."""
    from runplz import inventory

    if not isinstance(sites, list) or not sites:
        raise ValueError("Supply a list of approved sites")
    result = []
    for site in sites:
        scope = inventory.Scope(**site["scope"])
        model = site.get("provisioning", "on_demand")
        machines = site["machines"]
        if scope.provider not in ("gcp", "aws") or model not in ("spot", "on_demand", "flex_start"):
            raise ValueError("Unsupported inventory provider or provisioning model")
        if not isinstance(machines, list) or not machines or not all(isinstance(m, str) for m in machines):
            raise ValueError("Expected a list of machine types")
        lifetime = site.get("worker_lifetime_seconds")
        if model != "flex_start" and lifetime is not None:
            raise ValueError("Only specify worker_lifetime_seconds for Flex-start advice")
        if model == "flex_start" and (
            scope.provider != "gcp" or type(lifetime) is not int or not 600 <= lifetime <= 604800
        ):
            raise ValueError("Flex-start requires a GCP scope and bounded worker lifetime")
        candidates = [
            {"provider": scope.provider, "project": scope.account, "region": scope.region, "zone": z, "machine": m,
                 "provisioning": model, "worker_lifetime_seconds": lifetime}
            for m in dict.fromkeys(machines) for z in scope.zones
        ]
        catalog, rows, signals = _catalog(scope, candidates)
        # Keep the provider's time, TTL, resource facts and explicit unknowns.
        for c, signal in zip(candidates, signals, strict=True):
            row = rows.get((c["machine"], c["zone"]))
            if row and signal:
                row["forecast"] = signal
        catalog.update(provisioning=model, worker_lifetime_seconds=lifetime)
        result.append(catalog)
    return result


def inspect_network_dependencies(
    scope,
    subnet: str,
    *,
    nat: str | None = None,
    include_shared: bool = True,
    expected_identity=None,
    ttl_seconds: int = 60,
    group_id: str | None = None,
):
    """Inspect GCE subnet and NAT dependencies via runplz 5.11+ (read-only)."""
    from runplz import network

    return network.dependencies(
        scope,
        subnet,
        nat=nat,
        include_shared=include_shared,
        expected_identity=expected_identity,
        ttl_seconds=ttl_seconds,
        group_id=group_id,
    )


def safe_to_delete_network(report: dict) -> tuple[bool, tuple[str, ...]]:
    """Fail-closed safety gate before touching any subnet, router, or Cloud NAT."""
    from runplz import inventory

    reasons: list[str] = []
    status = inventory.status(report)
    if status != "observed":
        reasons.append(f"dependency observation is {status}")
    unknowns = tuple(report.get("unknowns") or ())
    if unknowns:
        reasons.append("unknowns present: " + ", ".join(unknowns))
    observed_vms = report.get("observed_vms")
    if type(observed_vms) is not int or observed_vms > 0:
        reasons.append(f"observed_vms={observed_vms!r}")
    nat_mappings = report.get("nat_mappings")
    if nat_mappings not in (None, 0):
        reasons.append(f"active nat_mappings={nat_mappings!r}")
    return (not reasons, tuple(reasons))
