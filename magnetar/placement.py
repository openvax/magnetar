"""Select among compiled runplz targets with the same input and output contract."""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Collection, Mapping
from concurrent.futures import CancelledError, ThreadPoolExecutor
from contextlib import ExitStack, suppress
from types import TracebackType
from typing import Any

from .matching import canonical_gpu_name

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


def only_unreported_cloud_quota_metrics(assessment: dict, snapshot: object) -> list[str]:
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


_only_unreported_cloud_quota_metrics = only_unreported_cloud_quota_metrics


class QuotaBackpressureError(RuntimeError):
    """Raised when all eligible placements are transiently blocked by active sibling reservations.

    Distinct from permanent quota exhaustion: ``dispatch_ready`` pauses admission in
    ``quota_wait`` and retries as soon as a running worker releases its reservation.
    """

    is_quota_backpressure: bool = True

    def __init__(self, message: str, *, blocked_candidates: tuple[dict, ...] = ()):
        super().__init__(message)
        self.blocked_candidates = blocked_candidates


class WarmInFlightError(RuntimeError):
    """Raised when a stage's prewarmed worker is still provisioning/booting asynchronously.

    ``dispatch_ready`` yields immediately so sibling stages admit in parallel without
    blocking the single-threaded scheduler loop, waking this stage as soon as ``future``
    completes.
    """

    is_warm_in_flight: bool = True

    def __init__(self, message: str, *, future: Any = None):
        super().__init__(message)
        self.future = future


def candidate_gpu_family(candidate: dict | None) -> str:
    """Return canonical GPU family name for a placement candidate, or ``''`` for CPU-only."""
    if not isinstance(candidate, dict):
        return ""
    raw = candidate.get("gpu")
    if not raw:
        return ""
    return str(canonical_gpu_name(str(raw)) or raw).strip()


class StockoutLedger:
    """Thread-safe TTL ledger of stocked-out and proven-available placements shared across stages.

    Tracks three complementary signals:
    1. Exact shape stockouts keyed by ``(provider, region, machine, provisioning)``.
    2. Regional GPU-family stockout monotonicity (#286): if ``k`` GPUs of a family stock out in
       ``(provider, region, gpu_family, provisioning)``, larger counts (``>= k``) in the same
       regional family/provisioning pool are immediately treated as stocked out too, while
       smaller counts (``< k``) remain eligible.
    3. Proven-available GPU families (#286): when a stage allocates a GPU worker cleanly (e.g.,
       Wave 2 proving ``H100`` in ``us-central1``), downstream stages and prewarming prefer that
       proven-available family over unverified fallback GPU families when the preferred GPU is
       unavailable.
    """

    def __init__(self, ttl_seconds: float = 1800.0):
        self.ttl_seconds = float(ttl_seconds)
        self._lock = threading.Lock()
        self._entries: dict[tuple[str, str, str, str], tuple[float, float]] = {}
        self._family_stockouts: dict[tuple[str, str, str, str], dict[int, tuple[float, float]]] = {}
        self._available_families: dict[tuple[str, str, str, str], tuple[float, float, int]] = {}
        self._preferred_zones: dict[tuple[str, str, str, str], tuple[str, float, float]] = {}
        self._zone_stockouts: dict[tuple[str, str, str, str, str], tuple[float, float]] = {}

    @staticmethod
    def _key(candidate: dict) -> tuple[str, str, str, str]:
        return (
            str(candidate.get("provider") or ""),
            str(candidate.get("region") or ""),
            str(candidate.get("machine") or ""),
            str(candidate.get("provisioning") or ""),
        )

    @staticmethod
    def _family_key(candidate: dict) -> tuple[str, str, str, str] | None:
        gpu_family = candidate_gpu_family(candidate)
        if not gpu_family:
            return None
        return (
            str(candidate.get("provider") or ""),
            str(candidate.get("region") or ""),
            gpu_family,
            str(candidate.get("provisioning") or ""),
        )

    @staticmethod
    def _gpu_count(candidate: dict) -> int:
        if not candidate.get("gpu"):
            return 0
        raw = candidate.get("gpu_count")
        if raw is None:
            raw = candidate.get("gpus")
        try:
            return max(0, int(raw or 0))
        except (TypeError, ValueError):
            return 0

    def mark_stockout(
        self,
        candidate: dict | None,
        *,
        now: float | None = None,
        ttl_seconds: float | None = None,
    ) -> None:
        if not isinstance(candidate, dict):
            return
        stamp = time.monotonic() if now is None else now
        entry_ttl = self.ttl_seconds if ttl_seconds is None else float(ttl_seconds)
        fkey = self._family_key(candidate)
        gcount = self._gpu_count(candidate)
        with self._lock:
            self._entries[self._key(candidate)] = (stamp, entry_ttl)
            if fkey is not None and gcount > 0:
                counts = self._family_stockouts.setdefault(fkey, {})
                counts[gcount] = (stamp, entry_ttl)
                avail = self._available_families.get(fkey)
                if avail is not None and gcount <= avail[2]:
                    if gcount > 1:
                        # A k-GPU stockout (e.g., 2x H100) still leaves smaller proven counts
                        # (< k, e.g., 1x H100) eligible and preferred over unverified fallbacks.
                        self._available_families[fkey] = (avail[0], avail[1], gcount - 1)
                    else:
                        self._available_families.pop(fkey, None)

    def mark_available(
        self,
        candidate: dict | None,
        *,
        now: float | None = None,
        ttl_seconds: float | None = None,
    ) -> None:
        """Record a live successful allocation, clearing stale stockouts and marking GPU family proven."""
        if not isinstance(candidate, dict):
            return
        stamp = time.monotonic() if now is None else now
        entry_ttl = self.ttl_seconds if ttl_seconds is None else float(ttl_seconds)
        fkey = self._family_key(candidate)
        gcount = self._gpu_count(candidate)
        key = self._key(candidate)
        zone = str(candidate.get("zone") or "").strip()
        with self._lock:
            self._entries.pop(key, None)
            if zone:
                self._zone_stockouts.pop((*key, zone), None)
                self._preferred_zones[key] = (zone, stamp, entry_ttl)
            if fkey is not None:
                eff_gpus = max(1, gcount)
                counts = self._family_stockouts.get(fkey)
                if counts:
                    for k in [k for k in counts if k <= eff_gpus]:
                        counts.pop(k, None)
                    if not counts:
                        self._family_stockouts.pop(fkey, None)
                prev = self._available_families.get(fkey)
                prev_gpus = prev[2] if (prev is not None and stamp - prev[0] <= prev[1]) else 0
                self._available_families[fkey] = (stamp, entry_ttl, max(prev_gpus, eff_gpus))

    def mark_zone_stockout(
        self,
        candidate: dict | None,
        *,
        now: float | None = None,
        ttl_seconds: float | None = None,
    ) -> None:
        """Record a single-zone capacity rejection/timeout without blacklisting the entire region."""
        if not isinstance(candidate, dict):
            return
        zone = str(candidate.get("zone") or "").strip()
        if not zone:
            return
        stamp = time.monotonic() if now is None else now
        entry_ttl = min(self.ttl_seconds, 600.0) if ttl_seconds is None else float(ttl_seconds)
        key = self._key(candidate)
        with self._lock:
            self._zone_stockouts[(*key, zone)] = (stamp, entry_ttl)
            pref = self._preferred_zones.get(key)
            if pref is not None and pref[0] == zone:
                self._preferred_zones.pop(key, None)

    def zone_preference_rank(self, candidate: dict | None, *, now: float | None = None) -> int:
        """Return ``0`` for recently proven zone, ``1`` for neutral, ``2`` for recently stocked-out zone."""
        if not isinstance(candidate, dict):
            return 1
        zone = str(candidate.get("zone") or "").strip()
        if not zone:
            return 1
        stamp = time.monotonic() if now is None else now
        key = self._key(candidate)
        with self._lock:
            zentry = self._zone_stockouts.get((*key, zone))
            if zentry is not None:
                seen, zttl = zentry
                if stamp - seen > zttl:
                    self._zone_stockouts.pop((*key, zone), None)
                else:
                    return 2
            pref = self._preferred_zones.get(key)
            if pref is not None:
                pref_zone, seen, pttl = pref
                if stamp - seen > pttl:
                    self._preferred_zones.pop(key, None)
                elif pref_zone == zone:
                    return 0
        return 1

    def is_family_stocked_out_anywhere(self, candidate: dict | None, *, now: float | None = None) -> bool:
        """Return True if ``candidate``'s GPU family recently stocked out at ``<= gcount`` GPUs in any region."""
        if not isinstance(candidate, dict):
            return False
        gpu_family = candidate_gpu_family(candidate)
        if not gpu_family:
            return False
        provider = str(candidate.get("provider") or "")
        gcount = self._gpu_count(candidate)
        if gcount <= 0:
            return False
        stamp = time.monotonic() if now is None else now
        with self._lock:
            for (prov, _region, fam, _prov_model), counts in list(self._family_stockouts.items()):
                if prov != provider or fam != gpu_family:
                    continue
                expired = [k for k, (seen, ttl) in counts.items() if stamp - seen > ttl]
                for k in expired:
                    counts.pop(k, None)
                if not counts:
                    self._family_stockouts.pop((prov, _region, fam, _prov_model), None)
                    continue
                if any(k <= gcount for k in counts):
                    return True
        return False

    def is_proven_available(self, candidate: dict | None, *, now: float | None = None) -> bool:
        """Return True if ``candidate``'s regional GPU family recently allocated cleanly and is not stocked out."""
        if not isinstance(candidate, dict):
            return False
        fkey = self._family_key(candidate)
        if fkey is None:
            return False
        stamp = time.monotonic() if now is None else now
        if self.is_stocked_out(candidate, now=stamp):
            return False
        with self._lock:
            entry = self._available_families.get(fkey)
            if entry is None:
                return False
            seen, entry_ttl, _ = entry
            if stamp - seen > entry_ttl:
                self._available_families.pop(fkey, None)
                return False
            return True

    def is_stocked_out(self, candidate: dict | None, *, now: float | None = None) -> bool:
        if not isinstance(candidate, dict):
            return False
        stamp = time.monotonic() if now is None else now
        key = self._key(candidate)
        fkey = self._family_key(candidate)
        gcount = self._gpu_count(candidate)
        with self._lock:
            entry = self._entries.get(key)
            if entry is not None:
                seen, entry_ttl = entry
                if stamp - seen > entry_ttl:
                    self._entries.pop(key, None)
                else:
                    return True
            if fkey is not None and gcount > 0:
                counts = self._family_stockouts.get(fkey)
                if counts:
                    expired = [k for k, (seen, ttl) in counts.items() if stamp - seen > ttl]
                    for k in expired:
                        counts.pop(k, None)
                    if not counts:
                        self._family_stockouts.pop(fkey, None)
                    elif any(k <= gcount for k in counts):
                        return True
            return False


def is_quota_insert_rejection_error(exc: BaseException) -> bool:
    """Return True if ``exc`` indicates a pre-allocation GCE/provider quota insert rejection (#267)."""
    worker_created = getattr(exc, "worker_created", None)
    if worker_created is True:
        return False
    msg = str(exc).lower()
    return (
        "quota_exceeded" in msg
        or "gce quota rejected the insert" in msg
        or ("quota" in msg and "exceeded" in msg)
    )


def is_released_dead_boot_error(exc: BaseException) -> bool:
    """Return True when a pre-execution dead-boot VM was confirmed deleted (pirl-unc/runplz#465)."""
    try:
        from runplz import WorkerBootError
    except ImportError:
        is_boot = type(exc).__name__ == "WorkerBootError"
    else:
        is_boot = isinstance(exc, WorkerBootError)
    return bool(is_boot and getattr(exc, "worker_released", False) is True)


def is_capacity_stockout_error(exc: BaseException, *, require_explicit_uncreated: bool = True) -> bool:
    """Return True if ``exc`` indicates a pre-allocation provider capacity or zone stockout."""
    try:
        from runplz import CapacityExhausted
    except ImportError:
        is_capacity = type(exc).__name__ == "CapacityExhausted"
    else:
        is_capacity = isinstance(exc, CapacityExhausted)
    worker_created = getattr(exc, "worker_created", None)
    uncreated_ok = (worker_created is False) if require_explicit_uncreated else (worker_created is not True)
    msg = str(exc).lower()
    is_precreate_zone_unavailable = worker_created is not True and (
        "does not exist in zone" in msg
        or "zone_resource_pool_exhausted" in msg
        or "resource_availability" in msg
    )
    return bool((is_capacity and uncreated_ok) or is_precreate_zone_unavailable)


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
        egress_budget=None,
        stage_name=None,
        estimated_spillover_benefit_usd=None,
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
        self.egress_budget = egress_budget
        self.stage_name = stage_name
        self.estimated_spillover_benefit_usd = estimated_spillover_benefit_usd
        if (locality is None) != (flows is None):
            raise ValueError("A locality policy requires a transfer inventory")
        self.log = log
        self.remaining = list(choices)
        self._quota_blocked: list[tuple[Any, dict]] = []
        self._quota_unknown: list[tuple[Any, dict]] = []
        self._last_quota_status: str | None = None
        self.selected = None
        self._submitted: bool = False
        self._last_candidate = None
        self._active_candidate = None
        self._active_fn = None
        self._active_plan = None
        self._dead_boot_retries: dict[int, int] = {}
        self._reservation_token = None
        self._egress_token = None
        self._quotes: dict[int, Any] = {}
        self._warm_futures: dict[int, Any] = {}
        self._warm_lock = threading.Lock()
        self._arrange_lock = threading.Lock()
        self._log_lock = threading.Lock()
        self._spawn_start_hooks: list[Any] = []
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

    def record(self, event, *, machine=None, **fields):
        eff_machine = self.selected if machine is None else machine
        if self.placement_observer:
            self.placement_observer(event, eff_machine, **fields)
        with self._log_lock, self.log.open("a") as out:
            print(json.dumps({"at": time.time(), "machine": eff_machine, "event": event, **fields}), file=out)

    def _capability_order(self, plan, index):
        if self.rank_key is None:
            return (0, index)
        return (self.rank_key(plan["candidates"][0], plan), index)

    def _any_proven_available(self, plans: list[dict]) -> bool:
        if self.stockout_ledger is None:
            return False
        return any(
            bool(p.get("candidates")) and self.stockout_ledger.is_proven_available(p["candidates"][0])
            for p in plans
        )

    def _proven_affinity_tier(self, plan: dict, *, any_proven: bool) -> int:
        """Order GPU candidates using live proven-available capacity when available (#286).

        Returns a uniform ``0`` when no candidate in the pool has proven-available
        evidence yet, preserving baseline ordering untouched. Once an earlier stage
        proves live capacity in a regional GPU family (e.g., Wave 2 proving ``H100``
        in ``us-central1``), non-stocked-out preferred candidates stay first, followed
        immediately by proven-available candidates ahead of unverified fallback families.
        """
        if not any_proven or self.stockout_ledger is None:
            return 0
        cands = plan.get("candidates") or ()
        if not cands or not cands[0].get("gpu"):
            return 0
        cand = cands[0]
        if self.stockout_ledger.is_stocked_out(cand):
            return 5
        is_proven = self.stockout_ledger.is_proven_available(cand)
        equiv = plan.get("equivalence") if isinstance(plan.get("equivalence"), dict) else None
        is_preferred = bool(equiv and equiv.get("preferred_match") and equiv.get("meets_desired", True))
        if is_preferred and is_proven:
            return 0
        if is_preferred:
            if self.stockout_ledger.is_family_stocked_out_anywhere(cand):
                # Preferred family already stocked out elsewhere; try proven-available capacity
                # before burning Flex-Start waits on an unverified remote site of the same dry GPU.
                return 3
            return 1
        if is_proven:
            return 2
        return 4

    def prioritize(self, bindings):
        """Refresh after a stockout. Never filter just one zone from a bound job."""
        if self.flows is None or self.locality is None:
            raise ValueError("Missing locality policy")
        flows = tuple(self.flows(bindings))
        any_proven = self._any_proven_available([plan for _, plan in self.remaining])
        evaluated = [
            (index, fn, plan, self.locality.group(plan["candidates"], flows))
            for index, (fn, plan) in enumerate(self.remaining)
        ]
        has_home_fallback = any(
            quote.allowed and (quote.read_bytes + quote.write_bytes == 0) and not quote.usd
            for _, _, _, quote in evaluated
        )
        ordered = []
        self.priorities = {}
        self._quotes = {}
        egress_denied_reason: str | None = None
        for index, fn, plan, quote in evaluated:
            group = plan["candidates"]
            transfer_bytes = quote.read_bytes + quote.write_bytes
            egress_allowed = True
            egress_decision = None
            if quote.allowed and self.egress_budget is not None and (transfer_bytes > 0 or (quote.usd or 0.0) > 0):
                egress_decision = self.egress_budget.evaluate(
                    self.stage_name or "stage",
                    transfer_bytes,
                    quote.usd or 0.0,
                    has_home_fallback=has_home_fallback,
                    estimated_compute_benefit_usd=self.estimated_spillover_benefit_usd,
                )
                egress_allowed = egress_decision.allowed
                if not egress_allowed:
                    egress_denied_reason = egress_decision.reason
            for candidate in group:
                self.selected = candidate["machine"]
                extra_fields: dict[str, Any] = {}
                reason = quote.reason
                if egress_decision is not None:
                    extra_fields.update(
                        egress_tier=egress_decision.tier,
                        egress_pressure_ratio=egress_decision.pressure_ratio,
                        egress_remaining_bytes=egress_decision.remaining_bytes,
                    )
                    if not egress_allowed:
                        reason = egress_decision.reason
                self.record(
                    reason, zone=candidate["zone"], provisioning=candidate["provisioning"],
                    input_bytes=quote.read_bytes, output_bytes=quote.write_bytes, transfer_usd=quote.usd,
                    eligible=bool(quote.allowed and egress_allowed),
                    **extra_fields,
                )
            if quote.allowed and egress_allowed:
                self.priorities[id(plan)] = quote.priority
                self._quotes[id(plan)] = quote
                warm_rank = 0 if self.has_active_warm(fn) else 1
                is_gpu = bool(group and group[0].get("gpu"))
                affinity_tier = self._proven_affinity_tier(plan, any_proven=any_proven) if is_gpu else 0
                if is_gpu and self.rank_key is not None:
                    # Keep active prewarmed workers first, then proven-available / preferred GPU
                    # affinity tier (#286), then capability fitness across approved sites.
                    sort_key: tuple = (warm_rank, affinity_tier, self.rank_key(group[0], plan), quote.priority, index)
                else:
                    sort_key = (warm_rank, affinity_tier, quote.priority, self._capability_order(plan, index))
                ordered.append((sort_key, fn, plan))
        self.selected = None
        ordered.sort(key=lambda row: row[0])
        self.remaining = [(fn, plan) for _, fn, plan in ordered]
        if not self.remaining:
            if egress_denied_reason:
                raise RuntimeError(f"No placement within the cross-region egress budget: {egress_denied_reason}")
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

    def arrange(self, fn, plan, args, *, machine=None):
        """Rebind only the zone order of an independently compiled GCE app."""
        from dataclasses import replace

        from runplz import inventory

        from .providers import order_zones

        group = plan["candidates"]
        first = group[0]
        if first["provider"] != "gcp":
            return plan
        eff_machine = machine if machine is not None else (first.get("machine") or self.selected)
        with self._arrange_lock:
            if self.has_active_warm(fn):
                self.record(
                    "kept prewarmed zone config (warm worker active)",
                    machine=eff_machine,
                    zone=first["zone"],
                    provisioning=first["provisioning"],
                    eligible=True,
                )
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
                self.record(event, machine=eff_machine, **fields)

            order = order_zones(
                scope, group, locality=self.locality, flows=tuple(self.flows(*args)) if (self.flows and args) else (),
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
                                machine=eff_machine,
                                zone=dropped["zone"],
                                provisioning=first["provisioning"],
                                eligible=False,
                            )
                    order = trimmed_listed
            # When some Flex-Start zones are forecast within 30 min and others are over 30 min
            # or unknown, keep one alternate listed zone for preferred multi-GPU Blackwell (G4)
            # shapes (rotated across sibling shards via rotate_zones_for_shard) so a stocked-out
            # primary zone tries a sibling zone (e.g. us-central1-c/f) before dropping to
            # slower 52-vCPU a3-highgpu-2g. For non-G4 or single-GPU shapes, trim all slow zones.
            if (
                self.demote_slow_flex_start
                and first.get("provisioning") == "flex_start"
                and fast_zones
                and slow_zones
            ):
                keep_slow_fallback = (
                    1
                    if (
                        candidate_gpu_family(first) == "G4"
                        and StockoutLedger._gpu_count(first) >= 2
                    )
                    else 0
                )
                fast_order = [c for c in order if c["zone"] not in slow_zones]
                slow_order = [c for c in order if c["zone"] in slow_zones]
                retained_slow = slow_order[:keep_slow_fallback]
                dropped_slow = slow_order[keep_slow_fallback:]
                trimmed = fast_order + retained_slow
                if trimmed and dropped_slow:
                    for dropped in dropped_slow:
                        self.record(
                            "trimmed slow Flex-start fallback zone",
                            machine=eff_machine,
                            zone=dropped["zone"],
                            provisioning=first["provisioning"],
                            eligible=False,
                        )
                    order = trimmed
            # Prefer recently proven-available zones and demote recently rejected/timed-out
            # zones within the same region so sibling shards route around dry zones immediately.
            ledger = self.stockout_ledger
            if ledger is not None and len(order) > 1:
                reordered = sorted(
                    order,
                    key=lambda c: ledger.zone_preference_rank(c),
                )
                if reordered != order:
                    self.record(
                        "reordered zones via live zone availability ledger",
                        machine=eff_machine,
                        zone=reordered[0]["zone"],
                        provisioning=first["provisioning"],
                        eligible=True,
                    )
                    order = reordered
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
                self.record(
                    "approved zone order",
                    machine=eff_machine,
                    zone=candidate["zone"],
                    provisioning=first["provisioning"],
                    preference=index,
                )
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

    @property
    def active_fn(self) -> Any:
        """Return the concrete ``runplz`` function currently active in ``spawn()``, if any."""
        return self._active_fn

    def register_warm_future(self, fn: Any, future: Any) -> None:
        """Record an active ``pool.warm(fn)`` handle so ``arrange()`` never races ``gcp_config``."""
        with self._warm_lock:
            self._warm_futures[id(fn)] = future

    def register_spawn_start_hook(self, hook: Any) -> None:
        """Register a callback invoked as soon as ``spawn()`` begins for this pool."""
        if hook not in self._spawn_start_hooks:
            self._spawn_start_hooks.append(hook)

    def has_warm_future(self, fn: Any) -> bool:
        """Return True if a warm future handle is currently tracked for ``fn``."""
        with self._warm_lock:
            return id(fn) in self._warm_futures

    def has_active_warm(self, fn: Any) -> bool:
        """Return True if ``fn`` has a running or live succeeded warm future (never if failed/expired)."""
        with self._warm_lock:
            future = self._warm_futures.get(id(fn))
        if future is None:
            return False
        done_fn = getattr(future, "done", None)
        if not callable(done_fn):
            return True
        if not done_fn():
            return True
        cancelled_fn = getattr(future, "cancelled", None)
        if callable(cancelled_fn) and cancelled_fn():
            return False
        exc_fn = getattr(future, "exception", None)
        if callable(exc_fn):
            try:
                if exc_fn() is not None:
                    return False
            except (CancelledError, TimeoutError, RuntimeError):
                return False
        # Guard against an expired warm worker whose Future completed earlier (#267).
        app = getattr(fn, "app", None)
        pool = getattr(app, "worker_pool", None) if app is not None else None
        workers = getattr(pool, "_workers", None) if pool is not None else None
        return not (isinstance(workers, (list, tuple, set)) and len(workers) == 0)

    def resolve_warm_state(self, fn: Any, candidate: dict) -> tuple[str, Any]:
        """Inspect a tracked warm future for ``fn`` without blocking the scheduler loop.

        Returns ``(state, future)`` where ``state`` is:
        - ``"ready"``: warm worker finished booting and is live in the pool; skip double-counting GCE quota.
        - ``"in_flight"``: warm worker is still provisioning/booting asynchronously; yield without blocking.
        - ``"failed"``: warm future failed with stockout or quota rejection; skip this candidate now.
        - ``"none"``: no live warm future (normal cold-boot path).
        """
        with self._warm_lock:
            future = self._warm_futures.get(id(fn))
        if future is None:
            return "none", None
        done_fn = getattr(future, "done", None)
        if callable(done_fn) and not done_fn():
            return "in_flight", future
        cancelled_fn = getattr(future, "cancelled", None)
        if callable(cancelled_fn) and cancelled_fn():
            with self._warm_lock:
                if self._warm_futures.get(id(fn)) is future:
                    self._warm_futures.pop(id(fn), None)
            return "none", None
        result_fn = getattr(future, "result", None)
        if callable(result_fn):
            try:
                result_fn()
            except Exception as exc:  # noqa: BLE001
                with self._warm_lock:
                    if self._warm_futures.get(id(fn)) is future:
                        self._warm_futures.pop(id(fn), None)
                is_stockout = is_capacity_stockout_error(exc, require_explicit_uncreated=False)
                is_quota_reject = is_quota_insert_rejection_error(exc)
                if is_stockout or is_quota_reject:
                    if self.stockout_ledger is not None:
                        self.stockout_ledger.mark_stockout(
                            candidate,
                            ttl_seconds=60.0 if (is_quota_reject and not is_stockout) else None,
                        )
                    self.record(
                        "prewarm failed before spawn",
                        region=candidate.get("region"),
                        provisioning=candidate.get("provisioning"),
                        detail=str(exc)[:240],
                        eligible=False,
                    )
                    return "failed", None
                return "none", None
        # Re-check pool liveness after warm completion in case idle timer already retired it.
        if not self.has_active_warm(fn):
            with self._warm_lock:
                if self._warm_futures.get(id(fn)) is future:
                    self._warm_futures.pop(id(fn), None)
            return "none", None
        if self.stockout_ledger is not None:
            self.stockout_ledger.mark_available(candidate)
        return "ready", future

    def release_reservation(self):
        token = self._reservation_token
        self._reservation_token = None
        self._active_candidate = None
        self._active_fn = None
        self._active_plan = None
        if token is not None and self.reservations is not None:
            with suppress(OSError, RuntimeError, ValueError):
                self.reservations.release(token)

    def release_egress_reservation(self):
        """Release a cross-region egress reservation ONLY when a stage aborts before running."""
        egress_token = self._egress_token
        self._egress_token = None
        if egress_token is not None and self.egress_budget is not None:
            with suppress(OSError, RuntimeError, ValueError):
                self.egress_budget.release(egress_token)

    def _has_home_candidate(self, items) -> bool:
        for _, cand_plan in items:
            q = self._quotes.get(id(cand_plan))
            if q is not None and (q.read_bytes + q.write_bytes == 0) and not q.usd:
                return True
        return False

    def _reserve_egress_for_plan(self, plan: dict, chosen_cand: dict, *, fallback_items) -> bool:
        """Atomically claim run-wide cross-region egress headroom right before spawn."""
        if self.egress_budget is None:
            return True
        quote = self._quotes.get(id(plan))
        if quote is None:
            return True
        transfer_bytes = quote.read_bytes + quote.write_bytes
        transfer_usd = float(quote.usd or 0.0)
        if transfer_bytes <= 0 and transfer_usd <= 0.0:
            return True
        decision, token = self.egress_budget.reserve(
            self.stage_name or "stage",
            transfer_bytes,
            transfer_usd,
            has_home_fallback=self._has_home_candidate(fallback_items),
            estimated_compute_benefit_usd=self.estimated_spillover_benefit_usd,
            region=chosen_cand.get("region"),
        )
        if not decision.allowed:
            self.record(
                decision.reason,
                region=chosen_cand.get("region"),
                provisioning=chosen_cand.get("provisioning"),
                input_bytes=quote.read_bytes,
                output_bytes=quote.write_bytes,
                transfer_usd=quote.usd,
                egress_tier=decision.tier,
                egress_pressure_ratio=decision.pressure_ratio,
                egress_remaining_bytes=decision.remaining_bytes,
                eligible=False,
            )
            return False
        self._egress_token = token
        self.record(
            "egress reserved",
            region=chosen_cand.get("region"),
            provisioning=chosen_cand.get("provisioning"),
            input_bytes=quote.read_bytes,
            output_bytes=quote.write_bytes,
            transfer_usd=decision.transfer_usd,
            egress_tier=decision.tier,
            egress_pressure_ratio=decision.pressure_ratio,
            egress_remaining_bytes=decision.remaining_bytes,
            eligible=True,
        )
        return True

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
            self._last_quota_status = "fits"
            self.record(
                ("quota recheck " if recheck else "") + "fits (cloud-quotas v2 unreported)",
                region=candidate["region"],
                eligible=True,
                unreported_metrics=unreported_v2,
            )
            return True
        self._last_quota_status = status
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

        if self._submitted:
            raise RuntimeError("Placement already submitted")
        for hook in list(self._spawn_start_hooks):
            with suppress(Exception):
                hook()
        # Reset per-pass unknown-quota priority gate so a transient quota API glitch on an
        # earlier attempt never permanently blocks fallback regions on retry (#259).
        self.unknown_priority = None
        if self._quota_blocked or self._quota_unknown:
            # Re-admit previously sibling-blocked or transient-unknown placements so if a
            # sibling freed quota or the regional quota API recovered we can place cleanly (#259).
            existing_ids = {id(fn) for fn, _ in self.remaining}
            for item in (*self._quota_blocked, *self._quota_unknown):
                if id(item[0]) not in existing_ids:
                    self.remaining.append(item)
                    existing_ids.add(id(item[0]))
            self._quota_blocked.clear()
            self._quota_unknown.clear()
        if self.locality:
            self.prioritize(*args)
        else:
            any_proven = self._any_proven_available([plan for _, plan in self.remaining])
            if self.rank_key is not None or any_proven:
                indexed = [
                    (
                        0 if self.has_active_warm(fn) else 1,
                        self._proven_affinity_tier(plan, any_proven=any_proven),
                        self._capability_order(plan, i),
                        fn,
                        plan,
                    )
                    for i, (fn, plan) in enumerate(self.remaining)
                ]
                indexed.sort(key=lambda row: (row[0], row[1], row[2]))
                self.remaining = [(fn, plan) for _, _, _, fn, plan in indexed]
        snapshots = {}
        demoted_ids: set[int] = set()
        deferred_ids: set[int] = set()
        quota_blocked: list[tuple[Any, dict]] = []
        quota_unknown: list[tuple[Any, dict]] = []
        spillover_from: dict | None = None
        while self.remaining:
            fn, plan = self.remaining.pop(0)
            candidate = plan["candidates"][0]
            self.selected = candidate.get("machine") or (candidate.get("device") or {}).get("name") or candidate["provider"]
            provider = candidate["provider"]
            region = candidate.get("region")
            worker = plan["worker"]
            tracked_warm = self.has_warm_future(fn)
            if (
                not tracked_warm
                and self.stockout_ledger is not None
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
            # Never launch a stockout-blacklisted or demoted slow Flex-Start candidate when
            # healthy sibling-blocked shapes are merely waiting on QuotaBackpressureError (#267).
            if quota_blocked and not tracked_warm and (
                id(fn) in deferred_ids
                or id(fn) in demoted_ids
                or (self.stockout_ledger is not None and self.stockout_ledger.is_stocked_out(candidate))
            ):
                self.record(
                    "skipped stocked-out candidate in favor of sibling quota backpressure",
                    region=region,
                    provisioning=candidate.get("provisioning"),
                    eligible=False,
                )
                self.selected = None
                continue
            warm_state, warm_future = self.resolve_warm_state(fn, candidate)
            if warm_state == "failed":
                self.selected = None
                continue
            if warm_state == "in_flight":
                self.remaining.insert(0, (fn, plan))
                self._quota_blocked = list(quota_blocked)
                self._quota_unknown = list(quota_unknown)
                self.selected = None
                raise WarmInFlightError(
                    f"Prewarm still in flight for {candidate.get('machine') or provider}",
                    future=warm_future,
                )
            warm_ready = warm_state == "ready"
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
            if self.unknown_priority is not None and priority > self.unknown_priority and not warm_ready:
                self.record("cheaper placement quota unknown", region=region, eligible=False)
                quota_unknown.append((fn, plan))
                continue
            if not warm_ready and not self._check_readiness(fn, plan):
                continue
            if provider == "slurm" or warm_ready:
                if warm_ready:
                    self.record(
                        "reusing active prewarmed worker (quota already allocated)",
                        region=region,
                        provisioning=candidate.get("provisioning"),
                        eligible=True,
                    )
                if not self._reserve_egress_for_plan(
                    plan, candidate, fallback_items=(*self.remaining, *quota_blocked, *quota_unknown)
                ):
                    self.selected = None
                    continue
                if self.before_submit:
                    try:
                        self.before_submit(plan, *args)
                    except BaseException:
                        self.release_egress_reservation()
                        self.release_reservation()
                        raise
                self._last_candidate = candidate
                self._active_candidate = candidate
                self._active_fn = fn
                self._active_plan = plan
                self._quota_blocked = list(quota_blocked)
                self._quota_unknown = list(quota_unknown)
                self._submitted = True
                try:
                    return fn.spawn(*args, retries=0)
                except BaseException:
                    self._submitted = False
                    self.selected = None
                    self.release_egress_reservation()
                    self.release_reservation()
                    raise
            if scope_key not in snapshots:
                try:
                    if provider == "aws":
                        aws_scope = self._resolve_aws_scope(fn)
                        snapshots[scope_key] = quota.snapshot(candidate, scope=aws_scope)
                    else:
                        snapshots[scope_key] = quota.snapshot(candidate)
                except (OSError, RuntimeError, TimeoutError, ValueError) as exc:
                    self.record(
                        "quota snapshot error",
                        region=region,
                        detail=f"{type(exc).__name__}: {exc}"[:240],
                        eligible=False,
                    )
                    quota_unknown.append((fn, plan))
                    self.selected = None
                    continue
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
                        if self._last_quota_status == "unknown":
                            quota_unknown.append((fn, plan))
                        elif self._is_transient_reservation_exhaustion(plan["candidates"][0], snapshots[scope_key]):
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
                if not self._reserve_egress_for_plan(
                    plan, chosen_cand, fallback_items=(*self.remaining, *quota_blocked, *quota_unknown)
                ):
                    self.release_reservation()
                    self.selected = None
                    continue
                if self.before_submit:
                    try:
                        self.before_submit(plan, *args)
                    except BaseException:
                        self.release_egress_reservation()
                        self.release_reservation()
                        raise
                self._last_candidate = chosen_cand
                self._active_candidate = chosen_cand
                self._active_fn = fn
                self._active_plan = plan
                self._quota_blocked = list(quota_blocked)
                self._quota_unknown = list(quota_unknown)
                self._submitted = True
                try:
                    return fn.spawn(*args, retries=0)
                except BaseException:
                    self._submitted = False
                    self.selected = None
                    self.release_egress_reservation()
                    self.release_reservation()
                    raise
            elif self._last_quota_status == "unknown":
                quota_unknown.append((fn, plan))
            elif self._is_transient_reservation_exhaustion(candidate, snapshots[scope_key]):
                quota_blocked.append((fn, plan))
                if spillover_from is None:
                    spillover_from = candidate
        if quota_blocked:
            preserved = list(quota_blocked)
            seen_ids = {id(fn) for fn, _ in preserved}
            for item in quota_unknown:
                if id(item[0]) not in seen_ids:
                    preserved.append(item)
                    seen_ids.add(id(item[0]))
            self.remaining = preserved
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
        is_stockout = is_capacity_stockout_error(exc, require_explicit_uncreated=True)
        is_quota_reject = is_quota_insert_rejection_error(exc)
        is_dead_boot = is_released_dead_boot_error(exc)
        if not is_stockout and not is_quota_reject and not is_dead_boot:
            self.release_reservation()
            return False
        if is_dead_boot:
            # Confirmed-deleted dead-boot host: demote only the failed zone without blacklisting
            # the GPU family (pirl-unc/runplz#465), and allow one zone-avoiding retry on the same
            # multi-GPU shape (gpu_count >= 2) before downgrading to a slower fallback shape.
            failed_fn = self._active_fn
            failed_plan = self._active_plan
            failed_cand = self._last_candidate
            failed_zone = str(
                getattr(exc, "zone", None)
                or (failed_cand.get("zone") if isinstance(failed_cand, dict) else "")
                or ""
            ).strip()
            self.record(
                "dead_boot",
                reason=getattr(exc, "reason", "boot_failed"),
                zone=failed_zone or None,
                detail=str(exc)[:240],
            )
            if failed_fn is not None:
                with self._warm_lock:
                    self._warm_futures.pop(id(failed_fn), None)
            if self.stockout_ledger is not None and isinstance(failed_cand, dict) and failed_zone:
                self.stockout_ledger.mark_zone_stockout({**failed_cand, "zone": failed_zone})
            gpu_count = StockoutLedger._gpu_count(failed_cand) if isinstance(failed_cand, dict) else 0
            if (
                failed_fn is not None
                and failed_plan is not None
                and isinstance(failed_cand, dict)
                and gpu_count >= 2
                and self._dead_boot_retries.get(id(failed_fn), 0) < 1
            ):
                attempt = self._dead_boot_retries.get(id(failed_fn), 0) + 1
                self._dead_boot_retries[id(failed_fn)] = attempt
                self.remaining.insert(0, (failed_fn, failed_plan))
                self.record(
                    "dead_boot_retry_same_shape",
                    machine=failed_cand.get("machine"),
                    region=failed_cand.get("region"),
                    zone=failed_zone or None,
                    gpu=failed_cand.get("gpu"),
                    gpus=gpu_count,
                    attempt=attempt,
                )
            self.release_egress_reservation()
            self.release_reservation()
            self._submitted = False
            self.selected = None
            self._last_candidate = None
            return bool(self.remaining or self._quota_blocked or self._quota_unknown)
        try:
            from runplz import CapacityExhausted

            is_capacity = isinstance(exc, CapacityExhausted)
        except ImportError:
            is_capacity = type(exc).__name__ == "CapacityExhausted"
        if is_capacity:
            self.record("stockout")
        elif is_quota_reject:
            self.record("quota_rejected", detail=str(exc)[:240])
        else:
            self.record("zone_unavailable", detail=str(exc)[:240])
        if self.stockout_ledger is not None and self._last_candidate is not None:
            # Transient sibling quota collisions (e.g. 6x 4-A100 vs 16-A100 regional limit) get a
            # short 60s cooldown so they advance immediately without blacklisting the family for 30m.
            self.stockout_ledger.mark_stockout(
                self._last_candidate,
                ttl_seconds=60.0 if (is_quota_reject and not is_capacity) else None,
            )
        self.release_egress_reservation()
        self.release_reservation()
        self._submitted = False
        self.selected = None
        self._last_candidate = None
        return bool(self.remaining or self._quota_blocked or self._quota_unknown)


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
        lead_parent_groups: dict[str, tuple[Collection[str], ...]] | None = None,
        lead_parent_min_seen: dict[str, int] | None = None,
        lead_task_triggers: Mapping[str, Collection[str]] | None = None,
        resolve_pool=None,
        budget_guard=None,
        unsupported: dict[str, str] | None = None,
        min_publication_bytes: dict[str, int] | None = None,
        stockout_ledger: StockoutLedger | None = None,
        placement_pools: dict[str, PlacementPool] | None = None,
        scope_registry: Any = None,
        max_fallback_attempts: int = 4,
    ):
        self.pool = pool
        self.triggers = {k: tuple(v) for k, v in triggers.items()}
        self.record = record
        self.required_parents: dict[str, frozenset[str]] = {
            str(target): frozenset(str(p) for p in parents)
            for target, parents in (required_parents or {}).items()
            if parents
        }
        self.lead_parent_groups: dict[str, tuple[frozenset[str], ...]] = {
            str(target): tuple(frozenset(str(p) for p in grp) for grp in groups if grp)
            for target, groups in (lead_parent_groups or {}).items()
            if groups
        }
        self.lead_parent_min_seen: dict[str, int] = {
            str(target): max(1, int(cnt))
            for target, cnt in (lead_parent_min_seen or {}).items()
        }
        self.lead_task_triggers: dict[str, frozenset[str]] = {
            str(upstream): frozenset(str(t) for t in tasks if t)
            for upstream, tasks in (lead_task_triggers or {}).items()
            if tasks
        }
        self.resolve_pool = resolve_pool
        self.budget_guard = budget_guard
        self.min_publication_bytes: dict[str, int] = {
            str(k): int(v) for k, v in (min_publication_bytes or {}).items() if int(v) > 0
        }
        self.stockout_ledger = stockout_ledger
        self.placement_pools: dict[str, PlacementPool] = dict(placement_pools or {})
        self.scope_registry = scope_registry
        self.max_fallback_attempts = max(0, int(max_fallback_attempts))
        self._arrange_lock = threading.Lock()
        self.warmed: dict[str, object] = {}
        self._warming: set[str] = set()
        self._released_targets: set[str] = set()
        self._spawned_targets: set[str] = set()
        self._warmed_fn: dict[str, object] = {}
        self._warmed_machine: dict[str, str | None] = {}
        self._warmed_candidate: dict[str, dict | None] = {}
        self._warm_attempts: dict[str, int] = {}
        self._warm_upstream: dict[str, str] = {}
        self._warm_default_fn: dict[str, object] = {}
        self._failed_warm_fn_ids: dict[str, set[int]] = {}
        self._warmed_worker_id: dict[str, Any] = {}
        self._pending_prestage: dict[str, dict[str, dict[str, Any]]] = {}
        self._prestaged_keys: dict[str, set[str]] = {}
        self.prestaged: list[dict[str, Any]] = []
        self.warm_failed: dict[str, str] = {}
        self.seen_parents: dict[str, set[str]] = {}
        self.failed_parents: set[str] = set()
        self.attempted: list[dict[str, Any]] = []
        self.skipped: list[dict[str, Any]] = []
        self.reused: list[dict[str, Any]] = []
        self.missed: list[dict[str, Any]] = []
        self.unsupported: dict[str, str] = dict(unsupported or {})
        self.warm_started_at: dict[str, float] = {}
        self.idle_seconds: dict[str, float] = {}
        self._recorded_outcomes: set[str] = set()
        self._seen_skip_keys: set[tuple[str, str, str]] = set()
        self._lock = threading.Lock()
        for target_stage, pool_obj in self.placement_pools.items():
            register_hook = getattr(pool_obj, "register_spawn_start_hook", None)
            if callable(register_hook):
                register_hook(lambda stage=str(target_stage): self.mark_released(stage))

    def mark_released(self, target_stage: str) -> None:
        """Mark ``target_stage`` as released for spawn so background fallback prewarms stop."""
        with self._lock:
            self._released_targets.add(str(target_stage))

    def _record_skip_locked(
        self,
        target_stage: str,
        upstream_stage: str,
        reason: str,
        *,
        event_kind: str | None = "prewarm skipped",
    ) -> None:
        key = (target_stage, upstream_stage, reason)
        if key in self._seen_skip_keys:
            return
        self._seen_skip_keys.add(key)
        self.skipped.append({"stage": target_stage, "upstream": upstream_stage, "reason": reason})
        if self.record and event_kind:
            self.record(target_stage, event_kind, reason)

    def _resolve_warm_target(self, target_stage: str, default_fn: object) -> tuple[object | None, dict | None, PlacementPool | None, str | None]:
        """Select the highest-priority non-stocked-out candidate for ``target_stage``.

        Applies live proven-available GPU affinity from ``stockout_ledger`` (#286) so
        downstream prewarming prefers GPU families already proven available by earlier waves
        ahead of unverified fallback families when preferred GPUs are stocked out.
        """
        pool_obj = self.placement_pools.get(target_stage)
        if pool_obj is None:
            return default_fn, None, None, None
        choices = list(pool_obj.remaining)
        if not choices:
            return None, None, pool_obj, "no remaining placement candidates"
        any_proven = pool_obj._any_proven_available([cand_plan for _, cand_plan in choices])
        if any_proven:
            indexed = [
                (pool_obj._proven_affinity_tier(cand_plan, any_proven=True), idx, cand_fn, cand_plan)
                for idx, (cand_fn, cand_plan) in enumerate(choices)
            ]
            indexed.sort(key=lambda row: (row[0], row[1]))
            choices = [(cand_fn, cand_plan) for _, _, cand_fn, cand_plan in indexed]
        with self._lock:
            failed_ids = set(self._failed_warm_fn_ids.get(target_stage, ()))
        for idx, (cand_fn, cand_plan) in enumerate(choices):
            if id(cand_fn) in failed_ids:
                continue
            cands = cand_plan.get("candidates") or ()
            cand = cands[0] if cands else None
            if self.stockout_ledger is not None and self.stockout_ledger.is_stocked_out(cand):
                continue
            # When live Flex-Start discovery + slow-queue demotion are enabled, probe and
            # trim zones BEFORE calling pool.warm() so we never prewarm a dry Flex-Start
            # queue (causing double 180s timeouts when spawn() binds to it; #259).
            if (
                pool_obj.discover
                and pool_obj.demote_slow_flex_start
                and isinstance(cand, dict)
                and cand.get("provider") == "gcp"
                and cand.get("provisioning") == "flex_start"
            ):
                # Serialize Flex-Start catalog probes across sibling prewarm threads to avoid
                # concurrent gcloud SQLite lock contention, and re-check stockout_ledger inside
                # the lock so only the first shard probes a dry machine family (#267).
                with self._arrange_lock:
                    with self._lock:
                        if target_stage in self._released_targets or target_stage in self._spawned_targets:
                            return None, None, pool_obj, "stage already released for spawn"
                    if self.stockout_ledger is not None and self.stockout_ledger.is_stocked_out(cand):
                        continue
                    arranged = cand_plan
                    try:
                        arranged = pool_obj.arrange(cand_fn, cand_plan, (), machine=cand.get("machine"))
                    except (OSError, RuntimeError, ValueError):
                        arranged = cand_plan
                    if arranged.get("_all_zones_unlisted") or (
                        arranged.get("_flex_start_slow") and idx < len(choices) - 1
                    ):
                        if self.stockout_ledger is not None:
                            self.stockout_ledger.mark_stockout(cand)
                        continue
                    arranged_cands = arranged.get("candidates") or ()
                    if arranged_cands:
                        cand = arranged_cands[0]
            return cand_fn, cand, pool_obj, None
        return None, None, pool_obj, "all candidates marked stocked out"

    def _attach_warm_callback(
        self,
        target_stage: str,
        target_fn: object,
        candidate: dict | None,
        future: object,
    ) -> None:
        add_cb = getattr(future, "add_done_callback", None)
        if not callable(add_cb):
            return

        def _on_done(fut):
            exc: BaseException | None = None
            try:
                if callable(getattr(fut, "cancelled", None)) and fut.cancelled():
                    exc = RuntimeError("prewarm cancelled")
                else:
                    exc = fut.exception()
            except (CancelledError, TimeoutError, RuntimeError) as err:
                exc = err
            if exc is None:
                if self.stockout_ledger is not None and candidate is not None:
                    self.stockout_ledger.mark_available(candidate)
                worker_id = None
                with suppress(Exception):
                    if callable(getattr(fut, "result", None)):
                        worker_id = fut.result()
                pending_batch: dict[str, dict[str, Any]] = {}
                with self._lock:
                    if worker_id is not None:
                        self._warmed_worker_id[target_stage] = worker_id
                    if (
                        worker_id is not None
                        and target_stage not in self._released_targets
                        and target_stage not in self._spawned_targets
                    ):
                        pending_batch = self._pending_prestage.pop(target_stage, {})
                if worker_id is not None and pending_batch:
                    self._submit_prestage(target_stage, target_fn, worker_id, pending_batch, source_stage="queued")
                return
            detail = f"{type(exc).__name__}: {exc}"
            is_stockout = is_capacity_stockout_error(exc, require_explicit_uncreated=False)
            is_quota_reject = is_quota_insert_rejection_error(exc)
            is_stockout_or_quota = is_stockout or is_quota_reject
            if is_stockout_or_quota and self.stockout_ledger is not None and candidate is not None:
                proven_sibling = self.stockout_ledger.is_proven_available(candidate)
                if is_stockout:
                    self.stockout_ledger.mark_zone_stockout(candidate)
                ttl = (
                    60.0
                    if (is_quota_reject and not is_stockout)
                    else (120.0 if proven_sibling else None)
                )
                self.stockout_ledger.mark_stockout(
                    candidate,
                    ttl_seconds=ttl,
                )
            should_retry = False
            upstream_stage = ""
            default_fn: object = target_fn
            with self._lock:
                self._failed_warm_fn_ids.setdefault(target_stage, set()).add(id(target_fn))
                self.warm_failed[target_stage] = detail
                attempts = self._warm_attempts.get(target_stage, 1)
                req = self.required_parents.get(target_stage)
                has_failed_parent = bool(req and (req & self.failed_parents))
                if (
                    is_stockout_or_quota
                    and target_stage in self.placement_pools
                    and target_stage not in self._released_targets
                    and target_stage not in self._spawned_targets
                    and target_stage not in self._warming
                    and not has_failed_parent
                    and attempts < 1 + self.max_fallback_attempts
                ):
                    should_retry = True
                    upstream_stage = self._warm_upstream.get(target_stage, "")
                    default_fn = self._warm_default_fn.get(target_stage, target_fn)
                    self.warmed.pop(target_stage, None)
                    self._warming.add(target_stage)
            pool_obj = self.placement_pools.get(target_stage)
            if should_retry and pool_obj is not None:
                with pool_obj._warm_lock:
                    if pool_obj._warm_futures.get(id(target_fn)) is fut:
                        pool_obj._warm_futures.pop(id(target_fn), None)
            if is_stockout_or_quota:
                if self.record:
                    with self._lock, suppress(Exception):
                        self.record(target_stage, "prewarm stockout", detail[:240])
            elif self.record:
                with self._lock, suppress(Exception):
                    self.record(target_stage, "prewarm failed", detail[:240])
            if should_retry:
                threading.Thread(
                    target=self._warm_one_target,
                    args=(upstream_stage, target_stage, default_fn),
                    name=f"prewarm-fallback-{target_stage}",
                    daemon=True,
                ).start()

        add_cb(_on_done)

    def on_failure(self, stage: str, shard=None) -> None:
        """Mark ``stage`` as failed and immediately retire any unspawned prewarmed workers (#267)."""
        idle_to_close: list[str] = []
        with self._lock:
            self.failed_parents.add(str(stage))
            if self.scope_registry is not None:
                for target_stage in list(self.warmed):
                    if target_stage not in self._spawned_targets:
                        idle_to_close.append(target_stage)
        close_stage = getattr(self.scope_registry, "close_stage", None)
        if callable(close_stage):
            for target_stage in idle_to_close:
                with suppress(Exception):
                    close_stage(target_stage)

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

    def _remaining_parent_requirements_locked(
        self, target_stage: str, seen: set[str]
    ) -> list[str]:
        req = self.required_parents.get(target_stage)
        if not req or len(req) <= 1:
            return []
        groups = self.lead_parent_groups.get(target_stage, ())
        if not groups:
            return sorted(req - seen)
        grouped = frozenset().union(*groups)
        missing = sorted((req - grouped) - seen)
        min_seen = self.lead_parent_min_seen.get(target_stage, 1)
        for grp in groups:
            need = min(len(grp), min_seen)
            have = len(grp & seen)
            if have < need:
                missing.append(f"at_least_{need}_of({', '.join(sorted(grp))})")
        return missing

    def _warm_one_target(
        self,
        upstream_stage: str,
        target_stage: str,
        fn: object,
        *,
        trigger_label: str = "publication",
    ) -> tuple[str, object] | None:
        try:
            max_tries = 1 + self.max_fallback_attempts
            for _ in range(max_tries):
                target_fn, cand_dict, pool_obj, skip_reason = self._resolve_warm_target(
                    target_stage, fn
                )
                if target_fn is None:
                    with self._lock:
                        self._record_skip_locked(
                            target_stage, upstream_stage, skip_reason or "no warm target"
                        )
                    return None
                if self.budget_guard is not None:
                    allowed, why = self.budget_guard(target_stage, target_fn)
                    if not allowed:
                        with self._lock:
                            self._record_skip_locked(target_stage, upstream_stage, why)
                        return None
                pool = self._pool_for(target_fn)
                if pool is None or not callable(getattr(pool, "warm", None)):
                    reason = "no active runplz worker_pool on target app"
                    with self._lock:
                        self.unsupported[target_stage] = reason
                        self._record_skip_locked(
                            target_stage, upstream_stage, reason, event_kind="prewarm unsupported"
                        )
                    return None
                with self._lock:
                    if target_stage in self._spawned_targets or target_stage in self._released_targets:
                        return None
                    req = self.required_parents.get(target_stage)
                    failed_deps = (
                        (req & self.failed_parents)
                        if req
                        else ({upstream_stage} & self.failed_parents)
                    )
                    if failed_deps:
                        self._record_skip_locked(
                            target_stage,
                            upstream_stage,
                            f"upstream parent failed: {sorted(failed_deps)}",
                        )
                        return None
                try:
                    future = pool.warm(target_fn)
                except (OSError, ValueError, RuntimeError) as exc:
                    is_stockout = is_capacity_stockout_error(exc, require_explicit_uncreated=False)
                    is_quota_reject = is_quota_insert_rejection_error(exc)
                    if (is_stockout or is_quota_reject) and pool_obj is not None:
                        if self.stockout_ledger is not None and cand_dict is not None:
                            self.stockout_ledger.mark_stockout(
                                cand_dict,
                                ttl_seconds=60.0 if (is_quota_reject and not is_stockout) else None,
                            )
                        with self._lock:
                            self._failed_warm_fn_ids.setdefault(target_stage, set()).add(id(target_fn))
                            self.warm_failed[target_stage] = f"{type(exc).__name__}: {exc}"
                            self._warm_attempts[target_stage] = self._warm_attempts.get(target_stage, 0) + 1
                            if self.record:
                                with suppress(Exception):
                                    self.record(target_stage, "prewarm stockout", str(exc)[:240])
                        continue
                    with self._lock:
                        self._record_skip_locked(target_stage, upstream_stage, str(exc))
                    return None
                now = time.monotonic()
                machine = cand_dict.get("machine") if isinstance(cand_dict, dict) else None
                with self._lock:
                    self.warm_failed.pop(target_stage, None)
                    self.warmed[target_stage] = future
                    self._warmed_fn[target_stage] = target_fn
                    self._warmed_machine[target_stage] = machine
                    self._warmed_candidate[target_stage] = cand_dict
                    self._warm_attempts[target_stage] = self._warm_attempts.get(target_stage, 0) + 1
                    self._warm_upstream[target_stage] = upstream_stage
                    self._warm_default_fn[target_stage] = fn
                    self.warm_started_at[target_stage] = now
                    if pool_obj is not None:
                        pool_obj.register_warm_future(target_fn, future)
                    attempt_entry: dict[str, Any] = {
                        "stage": target_stage,
                        "upstream": upstream_stage,
                        "at": time.time(),
                    }
                    if machine:
                        attempt_entry["machine"] = machine
                    self.attempted.append(attempt_entry)
                    if self.record:
                        self.record(target_stage, "prewarm", f"triggered by {upstream_stage} {trigger_label}")
                self._attach_warm_callback(target_stage, target_fn, cand_dict, future)
                return (target_stage, future)
            return None
        finally:
            with self._lock:
                self._warming.discard(target_stage)

    def _trigger_prewarm(self, upstream_stage: str, *, trigger_label: str = "publication"):
        targets = self.triggers.get(upstream_stage)
        if not targets:
            return []
        eligible: list[tuple[str, object]] = []
        with self._lock:
            for target_stage, fn in targets:
                if (
                    target_stage in self.warmed
                    or target_stage in self._warming
                    or target_stage in self._released_targets
                    or target_stage in self._spawned_targets
                ):
                    continue
                req = self.required_parents.get(target_stage)
                failed_deps = (
                    (req & self.failed_parents)
                    if req
                    else ({upstream_stage} & self.failed_parents)
                )
                if failed_deps:
                    reason = f"upstream parent failed: {sorted(failed_deps)}"
                    self._record_skip_locked(target_stage, upstream_stage, reason)
                    continue
                if req and len(req) > 1:
                    seen = self.seen_parents.setdefault(target_stage, set())
                    seen.add(upstream_stage)
                    remaining = self._remaining_parent_requirements_locked(target_stage, seen)
                    if remaining:
                        self._record_skip_locked(
                            target_stage,
                            upstream_stage,
                            f"waiting for remaining parents: {remaining}",
                            event_kind=None,
                        )
                        continue
                if target_stage in self.unsupported:
                    reason = self.unsupported[target_stage]
                    self._record_skip_locked(
                        target_stage, upstream_stage, reason, event_kind="prewarm unsupported"
                    )
                    continue
                self._warming.add(target_stage)
                eligible.append((target_stage, fn))
        if not eligible:
            return []
        started: list[tuple[str, object]] = []
        if len(eligible) == 1:
            res = self._warm_one_target(
                upstream_stage, eligible[0][0], eligible[0][1], trigger_label=trigger_label
            )
            if res is not None:
                started.append(res)
            return started
        with ThreadPoolExecutor(max_workers=len(eligible)) as executor:
            futures = [
                executor.submit(
                    self._warm_one_target,
                    upstream_stage,
                    target_stage,
                    fn,
                    trigger_label=trigger_label,
                )
                for target_stage, fn in eligible
            ]
            for fut in futures:
                res = fut.result()
                if res is not None:
                    started.append(res)
        return started

    def on_task_event(
        self,
        upstream_stage: str,
        shard=None,
        kind: str | None = None,
        task: str | None = None,
        fields=None,
    ):
        """Trigger early downstream prewarming when an upstream stage enters a configured tail task."""
        if kind != "admit" or not task:
            return []
        allowed = self.lead_task_triggers.get(str(upstream_stage))
        if not allowed or str(task) not in allowed:
            return []
        return self._trigger_prewarm(str(upstream_stage), trigger_label=f"task {task}")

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
        return self._trigger_prewarm(str(upstream_stage), trigger_label="publication")

    def _submit_prestage(
        self,
        target_stage: str,
        target_fn: object,
        worker_id: Any,
        bindings: dict[str, dict[str, Any]],
        *,
        source_stage: str | None = None,
    ) -> Any | None:
        pool = self._pool_for(target_fn)
        prestage_fn = getattr(pool, "prestage", None) if pool is not None else None
        if not callable(prestage_fn):
            return None
        with self._lock:
            if target_stage in self._released_targets or target_stage in self._spawned_targets:
                return None
            seen = self._prestaged_keys.setdefault(target_stage, set())
            fresh = {k: v for k, v in bindings.items() if k not in seen}
            if not fresh:
                return None
            seen.update(fresh)
        try:
            future = prestage_fn(worker_id, fresh)
        except (OSError, RuntimeError, ValueError) as exc:
            with self._lock:
                seen = self._prestaged_keys.get(target_stage)
                if seen is not None:
                    seen.difference_update(fresh)
                if self.record:
                    with suppress(Exception):
                        self.record(target_stage, "prestage skipped", f"{type(exc).__name__}: {exc}"[:240])
            return None
        total_bytes = sum(int(item.get("size") or 0) for item in fresh.values() if isinstance(item, Mapping))
        entry: dict[str, Any] = {
            "stage": target_stage,
            "worker_id": str(worker_id),
            "files": sorted(fresh),
            "bytes": total_bytes,
            "at": time.time(),
        }
        if source_stage:
            entry["source"] = source_stage
        with self._lock:
            self.prestaged.append(entry)
            if self.record:
                with suppress(Exception):
                    self.record(
                        target_stage,
                        "prestage",
                        f"queued {len(fresh)} verified file(s) from {source_stage or 'upstream'}",
                    )
        return future

    def prestage_inputs(
        self,
        target_stage: str,
        bindings: Mapping[str, Any],
        *,
        source_stage: str | None = None,
    ) -> Any | None:
        """Queue SHA-256-verified handoff bindings onto an idle warmed worker (runplz 5.28+ #473).

        If ``target_stage`` is still warming, buffers the verified bindings and flushes them
        as soon as the warm future yields ``worker_id``. Safe no-op on older ``runplz`` pools
        without ``WorkerPool.prestage`` or once ``target_stage`` has already been spawned.
        """
        verified: dict[str, dict[str, Any]] = {}
        for name, item in (bindings or {}).items():
            if not isinstance(item, Mapping):
                continue
            if item.get("uri") and item.get("sha256"):
                verified[str(name)] = dict(item)
        if not verified:
            return None
        with self._lock:
            if target_stage in self._released_targets or target_stage in self._spawned_targets:
                return None
            seen = self._prestaged_keys.get(target_stage, set())
            fresh = {k: v for k, v in verified.items() if k not in seen}
            if not fresh:
                return None
            worker_id = self._warmed_worker_id.get(target_stage)
            target_fn = self._warmed_fn.get(target_stage)
            if worker_id is None or target_fn is None:
                self._pending_prestage.setdefault(target_stage, {}).update(fresh)
                return None
        return self._submit_prestage(target_stage, target_fn, worker_id, fresh, source_stage=source_stage)

    def _record_miss_locked(
        self,
        target_stage: str,
        reason: str,
        *,
        machine: str | None = None,
    ) -> None:
        if target_stage in self._recorded_outcomes:
            return
        self._recorded_outcomes.add(target_stage)
        entry: dict[str, Any] = {"stage": target_stage, "reason": reason, "at": time.time()}
        warmed_machine = self._warmed_machine.get(target_stage)
        if warmed_machine:
            entry["warmed_machine"] = warmed_machine
        if machine:
            entry["spawned_machine"] = machine
        self.missed.append(entry)

    def on_spawn(
        self,
        target_stage: str,
        shard=None,
        *,
        spawned_fn: object | None = None,
        machine: str | None = None,
    ) -> None:
        """Validate a newly spawned stage against any prewarmed target without fabricating reuse."""
        with self._lock:
            self._spawned_targets.add(str(target_stage))
            if target_stage not in self.warm_started_at or target_stage in self._recorded_outcomes:
                return
            warm_err = self.warm_failed.get(target_stage)
            if warm_err:
                self._record_miss_locked(target_stage, f"prewarm failed: {warm_err}", machine=machine)
                return
            warmed_fn = self._warmed_fn.get(target_stage)
            if spawned_fn is not None and warmed_fn is not None and spawned_fn is not warmed_fn:
                self._record_miss_locked(
                    target_stage,
                    "spawned fallback target instead of prewarmed target",
                    machine=machine,
                )
                return
            warmed_machine = self._warmed_machine.get(target_stage)
            if machine is not None and warmed_machine is not None and machine != warmed_machine:
                self._record_miss_locked(
                    target_stage,
                    f"spawned {machine} instead of prewarmed {warmed_machine}",
                    machine=machine,
                )

    def on_allocation(
        self,
        target_stage: str,
        shard=None,
        state: str = "",
        fields: dict[str, Any] | None = None,
    ) -> float | None:
        """Record authoritative ``runplz`` allocation truth (``reused`` vs ``allocated`` vs zone ``rejected``)."""
        if state == "rejected" and self.stockout_ledger is not None and isinstance(fields, dict):
            if fields.get("reason") in ("capacity", "expired") and fields.get("zone") and fields.get("region"):
                self.stockout_ledger.mark_zone_stockout(
                    {
                        "provider": fields.get("provider") or fields.get("backend") or "gcp",
                        "region": fields.get("region"),
                        "zone": fields.get("zone"),
                        "machine": fields.get("machine") or "",
                        "gpu": fields.get("gpu"),
                        "gpu_count": fields.get("gpus") or fields.get("gpu_count") or 0,
                        "provisioning": fields.get("provisioning") or "",
                    }
                )
            return None
        if state in ("allocated", "reused") and self.stockout_ledger is not None:
            pool_obj = self.placement_pools.get(target_stage)
            cand = getattr(pool_obj, "_active_candidate", None) if pool_obj is not None else None
            if cand is None and isinstance(fields, dict) and fields.get("region") and fields.get("gpu"):
                cand = {
                    "provider": fields.get("provider") or fields.get("backend") or "gcp",
                    "region": fields.get("region"),
                    "zone": fields.get("zone") or "",
                    "machine": fields.get("machine") or "",
                    "gpu": fields.get("gpu"),
                    "gpu_count": fields.get("gpus") or fields.get("gpu_count") or 1,
                    "provisioning": fields.get("provisioning") or "",
                }
            elif isinstance(cand, dict) and isinstance(fields, dict) and fields.get("zone"):
                cand = {**cand, "zone": fields["zone"]}
            if isinstance(cand, dict):
                self.stockout_ledger.mark_available(cand)
        machine = fields.get("machine") if isinstance(fields, dict) else None
        if state == "reused":
            return self.record_reuse(target_stage, machine=machine, allocation="reused")
        if state == "allocated":
            return self.record_reuse(target_stage, machine=machine, allocation="allocated")
        return None

    def record_reuse(
        self,
        target_stage: str,
        *,
        spawned_fn: object | None = None,
        machine: str | None = None,
        allocation: str | None = None,
    ) -> float | None:
        """Record verified prewarmed-worker reuse for ``target_stage``, or a miss on fallback/cold boot."""
        with self._lock:
            t0 = self.warm_started_at.get(target_stage)
            if t0 is None:
                return None
            if target_stage in self._recorded_outcomes:
                return self.idle_seconds.get(target_stage)
            warm_err = self.warm_failed.get(target_stage)
            if warm_err:
                self._record_miss_locked(target_stage, f"prewarm failed: {warm_err}", machine=machine)
                return None
            warmed_fn = self._warmed_fn.get(target_stage)
            if spawned_fn is not None and warmed_fn is not None and spawned_fn is not warmed_fn:
                self._record_miss_locked(
                    target_stage,
                    "spawned fallback target instead of prewarmed target",
                    machine=machine,
                )
                return None
            warmed_machine = self._warmed_machine.get(target_stage)
            if machine is not None and warmed_machine is not None and machine != warmed_machine:
                self._record_miss_locked(
                    target_stage,
                    f"spawned {machine} instead of prewarmed {warmed_machine}",
                    machine=machine,
                )
                return None
            if allocation == "allocated":
                self._record_miss_locked(
                    target_stage,
                    "cold allocation (prewarmed worker not reused)",
                    machine=machine,
                )
                return None
            idle = round(max(0.0, time.monotonic() - t0), 3)
            self.idle_seconds[target_stage] = idle
            self._recorded_outcomes.add(target_stage)
            entry: dict[str, Any] = {
                "stage": target_stage,
                "idle_seconds": idle,
                "verified": allocation == "reused",
                "at": time.time(),
            }
            eff_machine = machine or warmed_machine
            if eff_machine:
                entry["machine"] = eff_machine
            self.reused.append(entry)
            return idle

    def summary(self) -> dict[str, Any]:
        """Return structured prewarming telemetry for run audit and benchmarking (#159, #200)."""
        with self._lock:
            now = time.monotonic()
            idle_map = dict(self.idle_seconds)
            for stage, t0 in self.warm_started_at.items():
                if stage not in idle_map and stage not in self.warm_failed and stage not in self._recorded_outcomes:
                    idle_map[stage] = round(max(0.0, now - t0), 3)
            return {
                "attempted_count": len(self.attempted),
                "skipped_count": len(self.skipped),
                "reused_count": len(self.reused),
                "missed_count": len(self.missed),
                "prestaged_count": len(self.prestaged),
                "warm_failed_count": len(self.warm_failed),
                "unsupported_count": len(self.unsupported),
                "attempted": list(self.attempted),
                "skipped": list(self.skipped),
                "reused": list(self.reused),
                "missed": list(self.missed),
                "prestaged": list(self.prestaged),
                "warm_failed": dict(self.warm_failed),
                "unsupported": dict(self.unsupported),
                "idle_seconds": idle_map,
                "total_idle_seconds": round(sum(idle_map.values()), 3),
            }


class PrewarmScopeRegistry(ExitStack):
    """``ExitStack`` subclass that can retire individual one-shot stage pools immediately on completion (#267)."""

    def __init__(self) -> None:
        super().__init__()
        self._stage_stacks: dict[str, ExitStack] = {}
        self._stage_lock = threading.Lock()

    def register_stage_context(self, stage_id: str, ctx: Any) -> None:
        with self._stage_lock:
            sub = self._stage_stacks.get(stage_id)
            if sub is None:
                sub = ExitStack()
                self._stage_stacks[stage_id] = sub
            sub.enter_context(ctx)

    def close_stage(self, stage_id: str) -> bool:
        with self._stage_lock:
            sub = self._stage_stacks.pop(str(stage_id), None)
        if sub is None:
            return False
        sub.close()
        return True

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
        /,
    ) -> bool:
        with self._stage_lock:
            subs = list(self._stage_stacks.values())
            self._stage_stacks.clear()
        for sub in reversed(subs):
            with suppress(Exception):
                sub.close()
        return bool(super().__exit__(exc_type, exc_value, traceback))


def open_prewarm_scopes(
    functions: dict[str, object],
    *,
    lifetime_seconds: int | None = None,
    idle_seconds: int = 300,
    max_concurrency: int = 1,
    target_stages: Collection[str] | None = None,
) -> tuple[PrewarmScopeRegistry, dict[str, str]]:
    """Open live ``runplz`` ``App.reuse_workers(...)`` scopes for eligible target stages (#159, #259, #267).

    Returns ``(registry, status_by_stage)`` where ``registry`` is a :class:`PrewarmScopeRegistry`
    (an ``ExitStack`` subclass). Callers may call ``registry.close_stage(stage_id)`` as soon as
    a one-shot stage finishes so its completed GPU VM tears down immediately rather than idling
    for ``idle_seconds`` holding GCE quota, and must close ``registry`` when the run ends.
    """
    stack = PrewarmScopeRegistry()
    status_by_stage: dict[str, str] = {}
    entered_apps: set[int] = set()
    allowed_targets = {str(s) for s in target_stages} if target_stages is not None else None
    for stage_id, fn_or_pool in functions.items():
        if allowed_targets is not None and str(stage_id) not in allowed_targets:
            continue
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
                stack.register_stage_context(str(stage_id), ctx)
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
