"""Select among compiled runplz targets with the same input and output contract."""

from __future__ import annotations

import json
import time


class PlacementPool:
    """One unsharded stage. Keep each runplz job and its hardware plan together.

    Supports both single-provider GCE placement groups and multi-target handles
    compiled from one function via ``runplz 5.14`` ``fn.with_options(...).for_backend(...)``.
    A locality policy can authorize additional regions/providers, and an optional
    capability ``rank_key`` orders equally priced targets by bottleneck fitness
    (vCPUs, GPU FLOPS, RAM, NVMe) instead of fixed marketing names.
    Stockouts may advance the pool. A worker failure must never advance it.
    """

    def __init__(
        self,
        choices,
        log,
        *,
        locality=None,
        flows=None,
        before_submit=None,
        discover=False,
        allow_multi_provider=False,
        allow_launcher_bound_expiry=False,
        rank_key=None,
        check_readiness=False,
    ):
        self.locality = locality
        self.flows = flows
        self.discover = discover
        self.before_submit = before_submit
        self.allow_multi_provider = allow_multi_provider
        self.allow_launcher_bound_expiry = allow_launcher_bound_expiry
        self.rank_key = rank_key
        self.check_readiness = check_readiness
        if (locality is None) != (flows is None):
            raise ValueError("A locality policy requires a transfer inventory")
        self.log = log
        self.remaining = list(choices)
        self.selected = None
        self.unknown_priority = None
        self.placement_observer = None
        scopes = set()
        if not self.remaining:
            raise ValueError("No placement choices")
        for _, plan in self.remaining:
            worker = plan["worker"]
            lifetime = worker["lifetime"]
            expiry_ok = bool(lifetime["survives_launcher_loss"]) or (
                allow_launcher_bound_expiry and plan["candidates"][0]["provider"] == "aws"
            )
            if (
                not plan["ok"] or not plan["candidates"] or worker["on_finish"] != "delete"
                or worker["detached"] or worker.get("reuse")
                or lifetime["termination_action"] != "DELETE"
                or not expiry_ok
            ):
                raise ValueError("Require attached, deadline-bound workers with deletion")
            first = plan["candidates"][0]
            allowed_providers = ("gcp", "aws") if allow_multi_provider else ("gcp",)
            for c in plan["candidates"]:
                scopes.add((c["provider"], c["project"], c["region"]))
                models = ("on_demand", "spot", "flex_start") if (locality or allow_multi_provider) else ("on_demand",)
                if c["provider"] not in allowed_providers or c["provisioning"] not in models or any(
                    c.get(k) != first.get(k)
                    for k in ("provider", "machine", "gpu", "gpu_count", "boot_type", "boot_gb", "provisioning", "project", "region")
                ):
                    raise ValueError("Only zones may differ within a placement in one project and region")
        if not allow_multi_provider and (
            len({(provider, project) for provider, project, _ in scopes}) != 1
            or (len(scopes) != 1 and not locality)
        ):
            raise ValueError("All placements must stay in one project and region")

    def record(self, event, **fields):
        if self.placement_observer:
            self.placement_observer(event, self.selected, **fields)
        with self.log.open("a") as out:
            print(json.dumps({"at": time.time(), "machine": self.selected, "event": event, **fields}), file=out)

    def _capability_order(self, plan, index):
        if self.rank_key is None:
            return (0, index)
        return (self.rank_key(plan["candidates"][0], plan), index)

    def prioritize(self, bindings):
        """Refresh after a stockout. Never filter just one zone from a bound job."""
        if self.flows is None or self.locality is None:
            raise ValueError("Missing locality policy")
        flows = tuple(self.flows(bindings))
        ordered = []
        self.priorities = {}
        for index, (fn, plan) in enumerate(self.remaining):
            group = plan["candidates"]
            quote = self.locality.group(group, flows)
            for candidate in group:
                self.selected = candidate["machine"]
                self.record(
                    quote.reason, zone=candidate["zone"], provisioning=candidate["provisioning"],
                    input_bytes=quote.read_bytes, output_bytes=quote.write_bytes, transfer_usd=quote.usd,
                    eligible=quote.allowed,
                )
            if quote.allowed:
                self.priorities[id(plan)] = quote.priority
                ordered.append((quote.priority, self._capability_order(plan, index), fn, plan))
        self.selected = None
        ordered.sort(key=lambda row: (row[0], row[1]))
        self.remaining = [(fn, plan) for _, _, fn, plan in ordered]
        if not self.remaining:
            raise RuntimeError("No placement within the data movement policy")

    def _resolve_aws_scope(self, fn):
        app = getattr(fn, "app", None)
        resolve = getattr(app, "resolve_config", None)
        if not callable(resolve):
            return None
        cfg = resolve("aws", fn)
        placement = getattr(cfg, "placement", None)
        return getattr(placement, "scope", None)

    def _check_readiness(self, fn, plan):
        if not self.check_readiness:
            return True
        from runplz import readiness

        candidate = plan["candidates"][0]
        if candidate["provider"] != "gcp":
            return True
        app = getattr(fn, "app", None)
        resolve = getattr(app, "resolve_config", None)
        cfg = resolve("gcp", fn) if callable(resolve) else getattr(app, "gcp_config", None)
        if cfg is None or getattr(cfg, "readiness", None) is None:
            return True
        assessment = readiness.assess(cfg)
        status = assessment["status"]
        ok = status in ("ready", "not_required")
        self.record("readiness " + status, region=candidate["region"], eligible=ok)
        return ok

    def arrange(self, fn, plan, args):
        """Rebind only the zone order of an independently compiled GCE app."""
        from dataclasses import replace

        from runplz import inventory

        from .providers import order_zones

        group = plan["candidates"]
        first = group[0]
        if first["provider"] != "gcp":
            return plan
        scope = inventory.Scope("gcp", first["project"], first["region"], tuple(c["zone"] for c in group))
        order = order_zones(
            scope, group, locality=self.locality, flows=tuple(self.flows(*args)) if self.flows else (),
            record=self.record,
        )
        if order != group:
            config = fn.app.gcp_config
            fn.app.gcp_config = replace(config, zone=order[0]["zone"], fallback_zones=tuple(c["zone"] for c in order[1:]))
            try:
                actual = fn.plan("gcp", worker_lifetime_seconds=first["worker_lifetime_seconds"])
                if not actual["ok"] or actual["candidates"] != order or actual["worker"]["lifetime"] != plan["worker"]["lifetime"]:
                    raise ValueError("Reordered placement no longer matches the approved plan")
            except BaseException:
                fn.app.gcp_config = config
                raise
        for index, candidate in enumerate(order, 1):
            self.record("approved zone order", zone=candidate["zone"], provisioning=first["provisioning"], preference=index)
        return {**plan, "candidates": order}

    def check_quota(self, plan, snapshot, priority, *, recheck=False):
        import re

        from runplz import quota

        candidate = plan["candidates"][0]
        assessment = quota.assess(candidate, snapshot, max_age=60)
        status = assessment["status"]
        self.record(("quota recheck " if recheck else "") + status, region=candidate["region"], eligible=status == "fits")
        for check in assessment.get("checks", []):
            free, need = check.get("headroom"), check.get("requested")
            if free is not None and need is not None and free >= need:
                continue
            metric = check.get("metric", "")
            if re.fullmatch("[A-Za-z0-9_:/.-]{1,96}", metric):
                detail = "unknown headroom" if free is None or need is None else f"need {need}, available {free}"
                self.record(f"quota {metric}, {detail}", region=candidate["region"], eligible=False)
        if status == "unknown" and (self.unknown_priority is None or priority < self.unknown_priority):
            self.unknown_priority = priority
        return status == "fits"

    def spawn(self, *args):
        from runplz import quota

        if self.selected is not None:
            raise RuntimeError("Placement already submitted")
        if self.locality:
            self.prioritize(*args)
        elif self.rank_key is not None:
            indexed = [(self._capability_order(plan, i), fn, plan) for i, (fn, plan) in enumerate(self.remaining)]
            indexed.sort(key=lambda row: row[0])
            self.remaining = [(fn, plan) for _, fn, plan in indexed]
        snapshots = {}
        while self.remaining:
            fn, plan = self.remaining.pop(0)
            candidate = plan["candidates"][0]
            self.selected = candidate["machine"]
            provider = candidate["provider"]
            region = candidate["region"]
            scope_key = (provider, candidate["project"], region)
            priority = self.priorities[id(plan)] if self.locality else (0, 0)
            if self.unknown_priority is not None and priority > self.unknown_priority:
                self.record("cheaper placement quota unknown", region=region, eligible=False)
                continue
            if not self._check_readiness(fn, plan):
                continue
            if scope_key not in snapshots:
                if provider == "aws":
                    aws_scope = self._resolve_aws_scope(fn)
                    snapshots[scope_key] = quota.snapshot(candidate, scope=aws_scope)
                else:
                    snapshots[scope_key] = quota.snapshot(candidate)
            if self.check_quota(plan, snapshots[scope_key], priority):
                if self.discover:
                    plan = self.arrange(fn, plan, args)
                    # Catalog probes can take longer than the quota freshness window.
                    if provider == "aws":
                        snapshots[scope_key] = quota.snapshot(plan["candidates"][0], scope=self._resolve_aws_scope(fn))
                    else:
                        snapshots[scope_key] = quota.snapshot(plan["candidates"][0])
                    if not self.check_quota(plan, snapshots[scope_key], priority, recheck=True):
                        continue
                if self.before_submit:
                    self.before_submit(plan, *args)
                return fn.spawn(*args, retries=0)
        raise RuntimeError("No placement with verified quota headroom")

    def retry_placement(self, exc):
        from runplz import CapacityExhausted

        if not isinstance(exc, CapacityExhausted) or exc.worker_created is not False:
            return False
        self.record("stockout")
        self.selected = None
        return bool(self.remaining)
