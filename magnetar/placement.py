"""Select among compiled runplz targets with the same input and output contract."""

from __future__ import annotations

import json
import threading
import time
from contextlib import ExitStack, suppress
from typing import Any

_GCE_CLOUD_QUOTAS_V2_ONLY_METRICS: tuple[str, ...] = (
    "PREEMPTIBLE_NVIDIA_RTX_PRO_6000_GPUS",
    "NVIDIA_RTX_PRO_6000_GPUS",
    "PREEMPTIBLE_NVIDIA_H100_GPUS",
    "NVIDIA_H100_GPUS",
    "PREEMPTIBLE_NVIDIA_H100_MEGA_GPUS",
    "NVIDIA_H100_MEGA_GPUS",
    "PREEMPTIBLE_NVIDIA_H200_GPUS",
    "NVIDIA_H200_GPUS",
    "PREEMPTIBLE_NVIDIA_B200_GPUS",
    "NVIDIA_B200_GPUS",
    "HDB_TOTAL_GB",
    "HDB-TOTAL-GB",
    # Workaround for pirl-unc/runplz#353 where non-catalog CPU shapes (e.g. n2d-standard-224) emit NVIDIA_None_GPUS.
    "NVIDIA_None_GPUS",
)
_GCE_CLOUD_QUOTAS_V2_ONLY_PREFIXES: tuple[str, ...] = (
    "GPU_FAMILY:",
    "LOCAL_SSD_TOTAL_GB_PER_VM_FAMILY/",
)


def _is_gce_cloud_quotas_v2_only_metric(metric: str) -> bool:
    return metric in _GCE_CLOUD_QUOTAS_V2_ONLY_METRICS or metric.startswith(_GCE_CLOUD_QUOTAS_V2_ONLY_PREFIXES)


def _only_unreported_cloud_quota_metrics(assessment: dict, snapshot: object) -> list[str]:
    """Return unreported Cloud-Quotas-v2-only metric names if all other GCE quotas fit cleanly.

    ``gcloud compute regions describe`` omits newer Cloud Quotas v2 metrics (such as
    ``PREEMPTIBLE_NVIDIA_RTX_PRO_6000_GPUS`` and ``HDB_TOTAL_GB`` for Blackwell G4 +
    Hyperdisk Balanced). When the regional quota snapshot itself succeeded, zero metrics
    are exhausted, and *only* those Cloud-Quotas-v2-only metrics have unknown headroom,
    do not silently disqualify G4 before calling GCE.
    """
    if assessment.get("status") != "unknown":
        return []
    if not isinstance(snapshot, dict) or not isinstance(snapshot.get("regional_quotas"), dict) or not snapshot["regional_quotas"]:
        return []
    checks = assessment.get("checks") or []
    if not checks:
        return []
    unreported: list[str] = []
    for check in checks:
        free, need = check.get("headroom"), check.get("requested")
        if free is not None and need is not None:
            if free < need:
                return []
            continue
        metric = str(check.get("metric") or "")
        if not metric or not _is_gce_cloud_quotas_v2_only_metric(metric):
            return []
        unreported.append(metric)
    return unreported


class QuotaBackpressureError(RuntimeError):
    """Raised when all eligible placements are transiently blocked by active sibling reservations.

    Distinct from permanent quota exhaustion: ``dispatch_ready`` pauses admission in
    ``quota_wait`` and retries as soon as a running worker releases its reservation.
    """

    is_quota_backpressure: bool = True

    def __init__(self, message: str, *, blocked_candidates: tuple[dict, ...] = ()):
        super().__init__(message)
        self.blocked_candidates = blocked_candidates


class StockoutLedger:
    """Thread-safe TTL ledger of recently stocked-out placements shared across stages.

    When one stage hits a provider stockout on ``(provider, region, machine, provisioning)``,
    concurrent and downstream stages immediately defer that shape instead of each burning
    minutes re-probing the same dry pool.
    """

    def __init__(self, ttl_seconds: float = 900.0):
        self.ttl_seconds = float(ttl_seconds)
        self._lock = threading.Lock()
        self._entries: dict[tuple[str, str, str, str], float] = {}

    @staticmethod
    def _key(candidate: dict) -> tuple[str, str, str, str]:
        return (
            str(candidate.get("provider") or ""),
            str(candidate.get("region") or ""),
            str(candidate.get("machine") or ""),
            str(candidate.get("provisioning") or ""),
        )

    def mark_stockout(self, candidate: dict | None, *, now: float | None = None) -> None:
        if not isinstance(candidate, dict):
            return
        stamp = time.monotonic() if now is None else now
        with self._lock:
            self._entries[self._key(candidate)] = stamp

    def is_stocked_out(self, candidate: dict | None, *, now: float | None = None) -> bool:
        if not isinstance(candidate, dict):
            return False
        stamp = time.monotonic() if now is None else now
        key = self._key(candidate)
        with self._lock:
            seen = self._entries.get(key)
            if seen is None:
                return False
            if stamp - seen > self.ttl_seconds:
                self._entries.pop(key, None)
                return False
            return True


class PlacementPool:
    """One unsharded stage. Keep each runplz job and its hardware plan together.

    Supports both single-provider GCE placement groups, multi-target handles
    compiled from one function via ``runplz 5.14`` ``fn.with_options(...).for_backend(...)``,
    and capability-selected ``runplz 5.15`` ``Accelerator(...)`` plans across GCE, EC2,
    and Slurm (CUDA, ROCm, Level Zero, XLA/TPU, or site-configured NPUs).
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
        allow_capability_fallback=False,
        allow_flex_start=True,
        allow_spot=False,
        rank_key=None,
        check_readiness=False,
        stockout_ledger=None,
        reservations=None,
        demote_slow_flex_start=False,
    ):
        self.locality = locality
        self.flows = flows
        self.discover = discover
        self.before_submit = before_submit
        self.allow_multi_provider = allow_multi_provider
        self.allow_launcher_bound_expiry = allow_launcher_bound_expiry
        self.allow_capability_fallback = allow_capability_fallback
        self.allow_flex_start = allow_flex_start
        self.allow_spot = allow_spot
        self.rank_key = rank_key
        self.check_readiness = check_readiness
        self.stockout_ledger = stockout_ledger
        self.reservations = reservations
        self.demote_slow_flex_start = demote_slow_flex_start
        if (locality is None) != (flows is None):
            raise ValueError("A locality policy requires a transfer inventory")
        self.log = log
        self.remaining = list(choices)
        self._quota_blocked: list[tuple[Any, dict]] = []
        self.selected = None
        self._last_candidate = None
        self._active_candidate = None
        self._reservation_token = None
        self.unknown_priority = None
        self.placement_observer = None
        scopes = set()
        if not self.remaining:
            raise ValueError("No placement choices")
        for _, plan in self.remaining:
            worker = plan["worker"]
            lifetime = worker["lifetime"]
            if not plan["ok"] or not plan.get("candidates"):
                raise ValueError("Require attached, deadline-bound workers with deletion")
            first = plan["candidates"][0]
            provider = first["provider"]
            is_slurm = allow_multi_provider and provider == "slurm"
            expiry_ok = bool(lifetime["survives_launcher_loss"]) or (
                allow_launcher_bound_expiry and provider == "aws"
            )
            cleanup_ok = (
                is_slurm
                or (
                    worker["on_finish"] == "delete"
                    and lifetime["termination_action"] == "DELETE"
                )
            )
            if worker["detached"] or worker.get("reuse") or not cleanup_ok or not expiry_ok:
                raise ValueError("Require attached, deadline-bound workers with deletion")
            allowed_providers = ("gcp", "aws", "slurm") if allow_multi_provider else ("gcp",)
            has_capability_request = bool(allow_capability_fallback and worker.get("accelerator_request"))
            uniform_keys = (
                ("provider", "boot_type", "boot_gb", "provisioning", "project", "region")
                if has_capability_request
                else ("provider", "machine", "gpu", "gpu_count", "boot_type", "boot_gb", "provisioning", "project", "region")
            )
            for c in plan["candidates"]:
                scopes.add((c["provider"], c.get("project"), c.get("region")))
                if locality or allow_multi_provider:
                    models: tuple[str | None, ...] = ("on_demand", "spot", "flex_start", None)
                else:
                    allowed_models: list[str | None] = ["on_demand"]
                    if allow_flex_start:
                        allowed_models.append("flex_start")
                    if allow_spot:
                        allowed_models.append("spot")
                    models = tuple(allowed_models)
                if c["provider"] not in allowed_providers or c["provisioning"] not in models or any(
                    c.get(k) != first.get(k) for k in uniform_keys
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
        forecast_events: list[str] = []
        fast_zones: set[str] = set()
        slow_zones: set[str] = set()
        listed_zones: set[str] = set()
        unlisted_zones: set[str] = set()

        def _record_and_capture(event, **fields):
            ev = str(event)
            forecast_events.append(ev)
            z = fields.get("zone")
            if isinstance(z, str) and z:
                if ev.startswith("catalog listed,"):
                    listed_zones.add(z)
                elif ev.startswith(("catalog unlisted,", "catalog attachment unsupported,")):
                    unlisted_zones.add(z)
                if "within 30 min" in ev:
                    fast_zones.add(z)
                elif "over 30 min" in ev:
                    slow_zones.add(z)
            self.record(event, **fields)

        order = order_zones(
            scope, group, locality=self.locality, flows=tuple(self.flows(*args)) if self.flows else (),
            record=_record_and_capture,
        )
        # Drop zones confirmed by the live GCE catalog as not offering this machine/GPU so
        # a capacity stockout on listed zones never falls into a fatal GCE validation error.
        if listed_zones and unlisted_zones:
            trimmed_listed = [c for c in order if c["zone"] not in unlisted_zones]
            if trimmed_listed:
                for dropped in order:
                    if dropped["zone"] in unlisted_zones:
                        self.record(
                            "trimmed unlisted zone (machine unsupported in zone catalog)",
                            zone=dropped["zone"],
                            provisioning=first["provisioning"],
                            eligible=False,
                        )
                order = trimmed_listed
        # When some Flex-Start zones are forecast within 30 min and others are over 30 min,
        # drop the slow fallback zones so we never burn extra 180s waits on dry zones before failing over.
        if (
            self.demote_slow_flex_start
            and first.get("provisioning") == "flex_start"
            and fast_zones
            and slow_zones
        ):
            trimmed = [c for c in order if c["zone"] not in slow_zones]
            if trimmed:
                for dropped in order:
                    if dropped["zone"] in slow_zones:
                        self.record(
                            "trimmed slow Flex-start fallback zone",
                            zone=dropped["zone"],
                            provisioning=first["provisioning"],
                            eligible=False,
                        )
                order = trimmed
        if order != group:
            config = fn.app.gcp_config
            fn.app.gcp_config = replace(config, zone=order[0]["zone"], fallback_zones=tuple(c["zone"] for c in order[1:]))
            try:
                actual = fn.plan("gcp", worker_lifetime_seconds=first["worker_lifetime_seconds"])
                id_keys = (
                    "project",
                    "region",
                    "zone",
                    "machine",
                    "gpu",
                    "gpu_count",
                    "provisioning",
                    "subnet",
                    "boot_type",
                    "native_image_id",
                    "local_ssd_gb",
                    "bundled_ssd",
                )
                actual_ids = [{k: c.get(k) for k in id_keys} for c in actual.get("candidates") or ()]
                expected_ids = [{k: c.get(k) for k in id_keys} for c in order]
                actual_lt = (actual.get("worker") or {}).get("lifetime")
                orig_lt = (plan.get("worker") or {}).get("lifetime")
                reuse_active = bool((actual.get("worker") or {}).get("reuse"))
                if actual_lt == orig_lt:
                    lt_ok = True
                elif isinstance(actual_lt, dict) and isinstance(orig_lt, dict):
                    act_sec = actual_lt.get("worker_lifetime_seconds")
                    orig_sec = orig_lt.get("worker_lifetime_seconds")
                    sec_ok = act_sec == orig_sec or (
                        isinstance(act_sec, (int, float))
                        and isinstance(orig_sec, (int, float))
                        and act_sec >= orig_sec
                    )
                    surv_ok = actual_lt.get("survives_launcher_loss") == orig_lt.get("survives_launcher_loss")
                    term_ok = actual_lt.get("termination_action") == orig_lt.get("termination_action") or (
                        reuse_active and actual_lt.get("termination_action") in ("DELETE", "STOP")
                    )
                    lt_ok = bool(sec_ok and surv_ok and term_ok)
                else:
                    lt_ok = False
                if not actual["ok"] or actual_ids != expected_ids or not lt_ok:
                    raise ValueError("Reordered placement no longer matches the approved plan")
                order = list(actual["candidates"])
            except BaseException:
                fn.app.gcp_config = config
                raise
        for index, candidate in enumerate(order, 1):
            self.record("approved zone order", zone=candidate["zone"], provisioning=first["provisioning"], preference=index)
        out_plan = {**plan, "candidates": order}
        if not listed_zones and unlisted_zones and len(unlisted_zones) >= len(group):
            out_plan["_all_zones_unlisted"] = True
        if first.get("provisioning") == "flex_start":
            has_fast = any("within 30 min" in ev for ev in forecast_events)
            has_slow = any("over 30 min" in ev for ev in forecast_events)
            out_plan["_flex_start_slow"] = bool(has_slow and not has_fast)
        return out_plan

    @staticmethod
    def _candidate_resources(candidate: dict) -> tuple[int, int, int]:
        vcpus = int(candidate.get("vcpus") or 1)
        gpu_count = int(candidate.get("gpu_count") or 0) if candidate.get("gpu") else 0
        ram_gib = int(candidate.get("memory_gb") or 1)
        return (vcpus, gpu_count, ram_gib)

    def planned_resources(self) -> tuple[int, int, int] | None:
        """Return ``(vcpus, gpu_count, ram_gib)`` for the next primary candidate (not fallback max)."""
        if self._last_candidate is not None:
            return self._candidate_resources(self._last_candidate)
        if not self.remaining:
            return None
        return self._candidate_resources(self.remaining[0][1]["candidates"][0])

    def selected_resources(self) -> tuple[int, int, int] | None:
        """Return ``(vcpus, gpu_count, ram_gib)`` for the currently allocated candidate, if any."""
        if self._active_candidate is None:
            return None
        return self._candidate_resources(self._active_candidate)

    def release_reservation(self):
        token = self._reservation_token
        self._reservation_token = None
        self._active_candidate = None
        if token is not None and self.reservations is not None:
            with suppress(OSError, RuntimeError, ValueError):
                self.reservations.release(token)

    def _reserve_candidate(self, candidate, snapshot) -> str:
        """Reserve quota tokens for ``candidate``. Returns ``'reserved'``, ``'backpressure'``, or ``'blocked'``."""
        if self.reservations is None:
            return "reserved"
        res = self.reservations.reserve(candidate, snapshot, max_age=60)
        if res.get("status") == "fits" and res.get("reservation"):
            self._reservation_token = res["reservation"]
            return "reserved"
        if _only_unreported_cloud_quota_metrics(res, snapshot):
            # Cloud Quotas v2 metrics (e.g. G4 RTX PRO 6000) are not in regions describe;
            # allow admission without poisoning legacy quota reservations.
            return "reserved"
        status = res.get("status")
        if status == "exhausted" and self.reservations.pending():
            self.record(
                "quota reservation full",
                region=candidate.get("region"),
                gpu=candidate.get("gpu"),
                gpus=candidate.get("gpu_count") or 0,
                eligible=False,
            )
            return "backpressure"
        self.record(
            "quota reservation full",
            region=candidate.get("region"),
            gpu=candidate.get("gpu"),
            gpus=candidate.get("gpu_count") or 0,
            eligible=False,
        )
        return "blocked"

    def _is_transient_reservation_exhaustion(self, candidate, snapshot) -> bool:
        """True when ``candidate`` fits project quota alone and is blocked solely by active sibling reservations."""
        if self.reservations is None or not self.reservations.pending():
            return False
        from runplz import quota

        alone = quota.assess(candidate, snapshot, pending=(), max_age=60)
        return alone.get("status") == "fits" or bool(_only_unreported_cloud_quota_metrics(alone, snapshot))

    def check_quota(self, plan, snapshot, priority, *, recheck=False):
        import re

        from runplz import quota

        candidate = plan["candidates"][0]
        if self.reservations is not None:
            pending = tuple(self.reservations.pending().values())
            assessment = quota.assess(candidate, snapshot, pending=pending, max_age=60)
        else:
            assessment = quota.assess(candidate, snapshot, max_age=60)
        status = assessment["status"]
        unreported_v2 = _only_unreported_cloud_quota_metrics(assessment, snapshot)
        if unreported_v2:
            self.record(
                ("quota recheck " if recheck else "") + "fits (cloud-quotas v2 unreported)",
                region=candidate["region"],
                eligible=True,
                unreported_metrics=unreported_v2,
            )
            return True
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
        if self._quota_blocked:
            # Re-admit previously sibling-blocked placements so if a sibling freed quota during a
            # spillover stockout we reclaim the preferred shape, or pause cleanly in quota_wait.
            existing_ids = {id(fn) for fn, _ in self.remaining}
            for item in self._quota_blocked:
                if id(item[0]) not in existing_ids:
                    self.remaining.append(item)
                    existing_ids.add(id(item[0]))
            self._quota_blocked.clear()
        if self.locality:
            self.prioritize(*args)
        elif self.rank_key is not None:
            indexed = [(self._capability_order(plan, i), fn, plan) for i, (fn, plan) in enumerate(self.remaining)]
            indexed.sort(key=lambda row: row[0])
            self.remaining = [(fn, plan) for _, fn, plan in indexed]
        snapshots = {}
        demoted_ids: set[int] = set()
        deferred_ids: set[int] = set()
        quota_blocked: list[tuple[Any, dict]] = []
        spillover_from: dict | None = None
        while self.remaining:
            fn, plan = self.remaining.pop(0)
            candidate = plan["candidates"][0]
            self.selected = candidate.get("machine") or (candidate.get("device") or {}).get("name") or candidate["provider"]
            provider = candidate["provider"]
            region = candidate.get("region")
            worker = plan["worker"]
            if (
                self.stockout_ledger is not None
                and self.stockout_ledger.is_stocked_out(candidate)
                and id(fn) not in deferred_ids
                and self.remaining
            ):
                deferred_ids.add(id(fn))
                self.record(
                    "deferred via shared stockout ledger",
                    region=region,
                    provisioning=candidate.get("provisioning"),
                    eligible=False,
                )
                self.remaining.append((fn, plan))
                self.selected = None
                continue
            if worker.get("accelerator_source"):
                self.record(
                    f"accelerator resolved ({worker['accelerator_source']})",
                    region=region,
                    eligible=True,
                    devices=[d.get("name") for d in worker.get("devices", ())],
                    excluded_accelerators=worker.get("excluded_accelerators") or {},
                )
            equiv = plan.get("equivalence")
            if isinstance(equiv, dict) and equiv.get("summary"):
                self.record(
                    equiv["summary"],
                    region=region,
                    provisioning=candidate.get("provisioning"),
                    eligible=True,
                    preferred_match=equiv.get("preferred_match"),
                    meets_desired=equiv.get("meets_desired"),
                )
            scope_key = (provider, candidate.get("project"), region)
            priority = self.priorities[id(plan)] if self.locality else (0, 0)
            if self.unknown_priority is not None and priority > self.unknown_priority:
                self.record("cheaper placement quota unknown", region=region, eligible=False)
                continue
            if not self._check_readiness(fn, plan):
                continue
            if provider == "slurm":
                if self.before_submit:
                    self.before_submit(plan, *args)
                self._last_candidate = candidate
                self._active_candidate = candidate
                return fn.spawn(*args, retries=0)
            if scope_key not in snapshots:
                if provider == "aws":
                    aws_scope = self._resolve_aws_scope(fn)
                    snapshots[scope_key] = quota.snapshot(candidate, scope=aws_scope)
                else:
                    snapshots[scope_key] = quota.snapshot(candidate)
            if self.check_quota(plan, snapshots[scope_key], priority):
                if self.discover:
                    plan = self.arrange(fn, plan, args)
                    if plan.get("_all_zones_unlisted"):
                        self.record(
                            "skipped placement (all zones unlisted in catalog)",
                            region=region,
                            provisioning=candidate.get("provisioning"),
                            eligible=False,
                        )
                        self.selected = None
                        continue
                    if (
                        self.demote_slow_flex_start
                        and plan.get("_flex_start_slow")
                        and id(fn) not in demoted_ids
                        and self.remaining
                    ):
                        demoted_ids.add(id(fn))
                        if self.stockout_ledger is not None:
                            self.stockout_ledger.mark_stockout(candidate)
                        self.record(
                            "demoted slow Flex-start (over 30 min in all zones)",
                            region=region,
                            provisioning=candidate.get("provisioning"),
                            eligible=False,
                        )
                        self.remaining.append((fn, plan))
                        self.selected = None
                        continue
                    # Catalog probes can take longer than the quota freshness window.
                    if provider == "aws":
                        snapshots[scope_key] = quota.snapshot(plan["candidates"][0], scope=self._resolve_aws_scope(fn))
                    else:
                        snapshots[scope_key] = quota.snapshot(plan["candidates"][0])
                    if not self.check_quota(plan, snapshots[scope_key], priority, recheck=True):
                        if self._is_transient_reservation_exhaustion(plan["candidates"][0], snapshots[scope_key]):
                            quota_blocked.append((fn, plan))
                            if spillover_from is None:
                                spillover_from = plan["candidates"][0]
                        continue
                chosen_cand = plan["candidates"][0]
                res_status = self._reserve_candidate(chosen_cand, snapshots[scope_key])
                if res_status != "reserved":
                    if res_status == "backpressure":
                        quota_blocked.append((fn, plan))
                        if spillover_from is None:
                            spillover_from = chosen_cand
                    continue
                if self.reservations is not None:
                    self.record(
                        "quota reserved",
                        region=chosen_cand.get("region"),
                        provisioning=chosen_cand.get("provisioning"),
                        gpu=chosen_cand.get("gpu"),
                        gpus=chosen_cand.get("gpu_count") or 0,
                        eligible=True,
                    )
                if spillover_from is not None and (
                    spillover_from.get("gpu") != chosen_cand.get("gpu")
                    or spillover_from.get("region") != chosen_cand.get("region")
                    or spillover_from.get("machine") != chosen_cand.get("machine")
                ):
                    self.record(
                        "quota spillover",
                        region=chosen_cand.get("region"),
                        provisioning=chosen_cand.get("provisioning"),
                        gpu=chosen_cand.get("gpu"),
                        gpus=chosen_cand.get("gpu_count") or 0,
                        from_machine=spillover_from.get("machine"),
                        from_gpu=spillover_from.get("gpu"),
                        from_region=spillover_from.get("region"),
                        to_machine=chosen_cand.get("machine"),
                        to_gpu=chosen_cand.get("gpu"),
                        to_region=chosen_cand.get("region"),
                        eligible=True,
                    )
                if self.before_submit:
                    try:
                        self.before_submit(plan, *args)
                    except BaseException:
                        self.release_reservation()
                        raise
                self._last_candidate = chosen_cand
                self._active_candidate = chosen_cand
                self._quota_blocked = list(quota_blocked)
                try:
                    return fn.spawn(*args, retries=0)
                except BaseException:
                    self.release_reservation()
                    raise
            elif self._is_transient_reservation_exhaustion(candidate, snapshots[scope_key]):
                quota_blocked.append((fn, plan))
                if spillover_from is None:
                    spillover_from = candidate
        if quota_blocked:
            self.remaining = quota_blocked
            self.selected = None
            blocked_cands = tuple(p["candidates"][0] for _, p in quota_blocked)
            first_blocked = blocked_cands[0]
            self.record(
                "quota backpressure",
                region=first_blocked.get("region"),
                gpu=first_blocked.get("gpu"),
                gpus=first_blocked.get("gpu_count") or 0,
                eligible=False,
            )
            raise QuotaBackpressureError(
                "All eligible placements transiently blocked by active sibling quota reservations",
                blocked_candidates=blocked_cands,
            )
        raise RuntimeError("No placement with verified quota headroom")

    def retry_placement(self, exc):
        from runplz import CapacityExhausted

        is_capacity = isinstance(exc, CapacityExhausted)
        worker_created = getattr(exc, "worker_created", None)
        msg = str(exc).lower()
        is_precreate_zone_unavailable = worker_created is not True and (
            "does not exist in zone" in msg
            or "zone_resource_pool_exhausted" in msg
            or "resource_availability" in msg
        )
        if not ((is_capacity and worker_created is False) or is_precreate_zone_unavailable):
            self.release_reservation()
            return False
        if is_capacity:
            self.record("stockout")
        else:
            self.record("zone_unavailable", detail=str(exc)[:240])
        if self.stockout_ledger is not None and self._last_candidate is not None:
            self.stockout_ledger.mark_stockout(self._last_candidate)
        self.release_reservation()
        self.selected = None
        self._last_candidate = None
        return bool(self.remaining or self._quota_blocked)


def expand_accelerator_plans(
    fn,
    targets,
    *,
    worker_lifetime_seconds=None,
):
    """Compile one capability-annotated runplz Function across multiple backends/sites.

    Each target is a ``(backend, binding_kwargs, backend_config_overrides)`` tuple
    (or ``(backend, binding_kwargs)``). Calls ``fn.with_options(...).for_backend(...)``
    and offline ``.plan()``, returning ``(choices, excluded)`` without provisioning.
    """
    choices = []
    excluded = []
    for spec in targets:
        if len(spec) == 2:
            backend, binding = spec
            config_override = None
        elif len(spec) == 3:
            backend, binding, config_override = spec
        else:
            raise ValueError("Expected (backend, binding_kwargs) or (backend, binding_kwargs, backend_config)")
        configured = fn.with_options(backend_config={backend: config_override}) if config_override else fn
        bound = configured.for_backend(backend, **dict(binding or {}))
        plan_kw = {}
        if worker_lifetime_seconds is not None and backend == "gcp":
            plan_kw["worker_lifetime_seconds"] = worker_lifetime_seconds
        plan = bound.plan(backend, **plan_kw)
        if plan["ok"] and not plan["worker"].get("error"):
            choices.append((bound, plan))
        else:
            excluded.append({
                "backend": backend,
                "error": plan["worker"].get("error") or "plan blocked",
                "excluded_accelerators": plan["worker"].get("excluded_accelerators") or {},
            })
    return choices, excluded


class PrewarmController:
    """Trigger bounded runplz 5.20+ ``pool.warm(fn)`` calls near downstream readiness (#159).

    Supports both a single shared pool and per-function ``fn.app.worker_pool`` scopes
    created via ``App.reuse_workers(...)``. For multi-parent stages (e.g., ``rank_unified``
    depending on 6 DNA shards + RNA), waits until all parents have entered publication
    rather than firing on the first parent (which would warm rank ~40 minutes early).
    Records ``attempted``, ``skipped``, ``reused``, ``unsupported``, and ``idle_seconds``.
    """

    def __init__(
        self,
        pool,
        triggers,
        *,
        record=None,
        required_parents: dict[str, tuple[str, ...]] | None = None,
        resolve_pool=None,
        budget_guard=None,
        unsupported: dict[str, str] | None = None,
        min_publication_bytes: dict[str, int] | None = None,
    ):
        self.pool = pool
        self.triggers = {k: tuple(v) for k, v in triggers.items()}
        self.record = record
        self.required_parents: dict[str, frozenset[str]] = {
            str(target): frozenset(str(p) for p in parents)
            for target, parents in (required_parents or {}).items()
            if parents
        }
        self.resolve_pool = resolve_pool
        self.budget_guard = budget_guard
        self.min_publication_bytes: dict[str, int] = {
            str(k): int(v) for k, v in (min_publication_bytes or {}).items() if int(v) > 0
        }
        self.warmed: dict[str, object] = {}
        self.seen_parents: dict[str, set[str]] = {}
        self.failed_parents: set[str] = set()
        self.attempted: list[dict[str, Any]] = []
        self.skipped: list[dict[str, Any]] = []
        self.reused: list[dict[str, Any]] = []
        self.unsupported: dict[str, str] = dict(unsupported or {})
        self.warm_started_at: dict[str, float] = {}
        self.idle_seconds: dict[str, float] = {}
        self._lock = threading.Lock()

    def on_failure(self, stage: str, shard=None) -> None:
        """Mark ``stage`` as failed so downstream targets are never prewarmed after failure."""
        with self._lock:
            self.failed_parents.add(str(stage))

    def _pool_for(self, fn):
        if self.resolve_pool is not None:
            resolved = self.resolve_pool(fn)
            if resolved is not None:
                return resolved
        app = getattr(fn, "app", None)
        app_pool = getattr(app, "worker_pool", None)
        if app_pool is not None:
            return app_pool
        return self.pool

    def on_publication(self, upstream_stage: str, shard=None, fields=None):
        """Callback suitable for ``PlacementTrace(..., on_publication=ctrl.on_publication)``."""
        targets = self.triggers.get(upstream_stage)
        if not targets:
            return []
        min_bytes = self.min_publication_bytes.get(upstream_stage)
        if min_bytes and isinstance(fields, dict):
            uploaded = fields.get("uploaded_bytes")
            if isinstance(uploaded, (int, float)) and uploaded < min_bytes:
                return []
        started = []
        for target_stage, fn in targets:
            with self._lock:
                if target_stage in self.warmed:
                    continue
                req = self.required_parents.get(target_stage)
                failed_deps = (
                    (req & self.failed_parents)
                    if req
                    else ({upstream_stage} & self.failed_parents)
                )
                if failed_deps:
                    reason = f"upstream parent failed: {sorted(failed_deps)}"
                    self.skipped.append({"stage": target_stage, "upstream": upstream_stage, "reason": reason})
                    if self.record:
                        self.record(target_stage, "prewarm skipped", reason)
                    continue
                if req and len(req) > 1:
                    seen = self.seen_parents.setdefault(target_stage, set())
                    seen.add(upstream_stage)
                    remaining = req - seen
                    if remaining:
                        self.skipped.append(
                            {
                                "stage": target_stage,
                                "upstream": upstream_stage,
                                "reason": f"waiting for remaining parents: {sorted(remaining)}",
                            }
                        )
                        continue
                if target_stage in self.unsupported:
                    reason = self.unsupported[target_stage]
                    self.skipped.append({"stage": target_stage, "upstream": upstream_stage, "reason": reason})
                    if self.record:
                        self.record(target_stage, "prewarm unsupported", reason)
                    continue
                if self.budget_guard is not None:
                    allowed, why = self.budget_guard(target_stage, fn)
                    if not allowed:
                        self.skipped.append({"stage": target_stage, "upstream": upstream_stage, "reason": why})
                        if self.record:
                            self.record(target_stage, "prewarm skipped", why)
                        continue
                pool = self._pool_for(fn)
                if pool is None or not callable(getattr(pool, "warm", None)):
                    reason = "no active runplz worker_pool on target app"
                    self.unsupported[target_stage] = reason
                    self.skipped.append({"stage": target_stage, "upstream": upstream_stage, "reason": reason})
                    if self.record:
                        self.record(target_stage, "prewarm unsupported", reason)
                    continue
                try:
                    future = pool.warm(fn)
                except (ValueError, RuntimeError) as exc:
                    self.skipped.append({"stage": target_stage, "upstream": upstream_stage, "reason": str(exc)})
                    if self.record:
                        self.record(target_stage, "prewarm skipped", str(exc))
                    continue
                now = time.monotonic()
                self.warmed[target_stage] = future
                self.warm_started_at[target_stage] = now
                self.attempted.append({"stage": target_stage, "upstream": upstream_stage, "at": time.time()})
                started.append((target_stage, future))
                if self.record:
                    self.record(target_stage, "prewarm", f"triggered by {upstream_stage} publication")
        return started

    def record_reuse(self, target_stage: str) -> float | None:
        """Record that ``target_stage`` leased its warmed worker and return elapsed idle seconds."""
        with self._lock:
            t0 = self.warm_started_at.get(target_stage)
            if t0 is None:
                return None
            idle = round(max(0.0, time.monotonic() - t0), 3)
            self.idle_seconds[target_stage] = idle
            self.reused.append({"stage": target_stage, "idle_seconds": idle, "at": time.time()})
            return idle

    def summary(self) -> dict[str, Any]:
        """Return structured prewarming telemetry for run audit and benchmarking (#159)."""
        with self._lock:
            now = time.monotonic()
            idle_map = dict(self.idle_seconds)
            for stage, t0 in self.warm_started_at.items():
                if stage not in idle_map:
                    idle_map[stage] = round(max(0.0, now - t0), 3)
            return {
                "attempted_count": len(self.attempted),
                "skipped_count": len(self.skipped),
                "reused_count": len(self.reused),
                "unsupported_count": len(self.unsupported),
                "attempted": list(self.attempted),
                "skipped": list(self.skipped),
                "reused": list(self.reused),
                "unsupported": dict(self.unsupported),
                "idle_seconds": idle_map,
                "total_idle_seconds": round(sum(idle_map.values()), 3),
            }


def open_prewarm_scopes(
    functions: dict[str, object],
    *,
    lifetime_seconds: int | None = None,
    idle_seconds: int = 300,
    max_concurrency: int = 1,
) -> tuple[ExitStack, dict[str, str]]:
    """Open live ``runplz`` ``App.reuse_workers(...)`` scopes for eligible target stages (#159).

    Returns ``(stack, status_by_stage)``. Callers must close ``stack`` (e.g. via ``with stack:``)
    so unused warmed workers are always expired cleanly when the run ends. Derives each app's
    lifetime from at least its bound ``worker_lifetime_seconds`` so long-running stages are never
    silently truncated by a smaller global prewarm lifetime. Any stage whose backend or config
    does not support worker reuse is recorded explicitly as ``"unsupported: <reason>"``.
    """
    stack = ExitStack()
    status_by_stage: dict[str, str] = {}
    entered_apps: set[int] = set()
    for stage_id, fn_or_pool in functions.items():
        if isinstance(fn_or_pool, PlacementPool) and fn_or_pool.remaining:
            targets = [item[0] for item in fn_or_pool.remaining]
        else:
            targets = [fn_or_pool]
        stage_status: str | None = None
        for target in targets:
            app = getattr(target, "app", None)
            reuse_fn = getattr(app, "reuse_workers", None) if app is not None else None
            if app is None or not callable(reuse_fn):
                if stage_status is None:
                    stage_status = "unsupported: target function has no runplz App.reuse_workers"
                continue
            if id(app) in entered_apps:
                stage_status = "active"
                continue
            bound_kw = getattr(app, "_backend_kwargs", None)
            bound_lt = bound_kw.get("worker_lifetime_seconds") if isinstance(bound_kw, dict) else None
            has_bound_lt = isinstance(bound_lt, (int, float)) and bound_lt > 0
            if lifetime_seconds is None:
                eff_lt = int(bound_lt) if has_bound_lt else 3600
            else:
                eff_lt = max(int(lifetime_seconds), int(bound_lt)) if has_bound_lt else int(lifetime_seconds)
            eff_idle = min(int(idle_seconds), eff_lt)
            try:
                ctx = reuse_fn(
                    lifetime_seconds=eff_lt,
                    idle_seconds=eff_idle,
                    max_concurrency=int(max_concurrency),
                )
                stack.enter_context(ctx)
                entered_apps.add(id(app))
                stage_status = "active"
            except (ValueError, RuntimeError, TypeError) as exc:
                if stage_status is None:
                    stage_status = f"unsupported: {exc}"
        status_by_stage[stage_id] = stage_status or "unsupported: no callable targets"
    return stack, status_by_stage


def build_prewarm_triggers(stages, functions) -> dict[str, tuple[tuple[str, object], ...]]:
    """Derive upstream -> downstream ``PrewarmController`` trigger mapping from stage DAG dependencies.

    For each stage that depends on one or more parent stages, resolves the primary callable
    target (either the direct ``runplz`` function or ``pool.remaining[0][0]`` for a
    :class:`PlacementPool`) and registers it against each parent so Wave 2/3 VMs can be
    warmed once the final parent enters publication.
    """
    triggers: dict[str, list[tuple[str, object]]] = {}
    for stage_id, stage in stages.items():
        deps = stage.get("depends_on") or ()
        if not deps:
            continue
        fn = functions.get(stage_id)
        if fn is None:
            continue
        warm_target = fn.remaining[0][0] if isinstance(fn, PlacementPool) and fn.remaining else fn
        for parent in deps:
            triggers.setdefault(str(parent), []).append((stage_id, warm_target))
    return {parent: tuple(targets) for parent, targets in triggers.items()}
