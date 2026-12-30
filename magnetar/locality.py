"""Rank already compatible runplz placements without network calls or implicit data movement."""

from __future__ import annotations

import math
import os
import threading
import uuid
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal

DEFAULT_CROSS_REGION_RATE_USD_PER_GIB: float = 0.02
MAX_CROSS_REGION_STAGE_BYTES: int = 256 << 30
DEFAULT_CROSS_REGION_OUTPUT_BYTES: int = 10 << 30
DEFAULT_MAX_CROSS_REGION_RUN_BYTES: int = 512 << 30
DEFAULT_MAX_CROSS_REGION_RUN_USD: float = round(
    (DEFAULT_MAX_CROSS_REGION_RUN_BYTES / float(1 << 30)) * DEFAULT_CROSS_REGION_RATE_USD_PER_GIB,
    4,
)
DEFAULT_EGRESS_SOFT_PRESSURE_RATIO: float = 0.70
DEFAULT_EGRESS_HOME_ONLY_RATIO: float = 0.95


@dataclass(frozen=True)
class CloudExecutionPolicy:
    """Configurable cross-region egress limits and graceful degradation thresholds.

    All USD stage/run ceilings default dynamically from the byte limits and transfer
    rate so updating one limit keeps every derived cap synchronized.
    """

    max_cross_region_stage_bytes: int = MAX_CROSS_REGION_STAGE_BYTES
    cross_region_output_allowance_bytes: int = DEFAULT_CROSS_REGION_OUTPUT_BYTES
    max_cross_region_run_bytes: int = DEFAULT_MAX_CROSS_REGION_RUN_BYTES
    max_cross_region_run_usd: float | None = None
    cross_region_rate_usd_per_gib: float = DEFAULT_CROSS_REGION_RATE_USD_PER_GIB
    soft_pressure_ratio: float = DEFAULT_EGRESS_SOFT_PRESSURE_RATIO
    home_only_ratio: float = DEFAULT_EGRESS_HOME_ONLY_RATIO
    min_compute_savings_per_egress_usd: float = 1.0

    def __post_init__(self) -> None:
        if type(self.max_cross_region_stage_bytes) is not int or self.max_cross_region_stage_bytes < 0:
            raise ValueError("max_cross_region_stage_bytes must be a nonnegative integer")
        if (
            type(self.cross_region_output_allowance_bytes) is not int
            or self.cross_region_output_allowance_bytes < 0
        ):
            raise ValueError("cross_region_output_allowance_bytes must be a nonnegative integer")
        if type(self.max_cross_region_run_bytes) is not int or self.max_cross_region_run_bytes < 0:
            raise ValueError("max_cross_region_run_bytes must be a nonnegative integer")
        if self.max_cross_region_run_usd is not None and not _valid(self.max_cross_region_run_usd):
            raise ValueError("max_cross_region_run_usd must be finite and nonnegative")
        if not _valid(self.cross_region_rate_usd_per_gib):
            raise ValueError("cross_region_rate_usd_per_gib must be finite and nonnegative")
        if not (0.0 <= self.soft_pressure_ratio <= self.home_only_ratio <= 1.0):
            raise ValueError(
                "Expected 0.0 <= soft_pressure_ratio <= home_only_ratio <= 1.0"
            )
        if not _valid(self.min_compute_savings_per_egress_usd):
            raise ValueError("min_compute_savings_per_egress_usd must be finite and nonnegative")

    @property
    def effective_max_stage_total_bytes(self) -> int:
        return self.max_cross_region_stage_bytes + self.cross_region_output_allowance_bytes

    @property
    def effective_max_stage_usd(self) -> float:
        return round(
            (self.effective_max_stage_total_bytes / float(1 << 30)) * self.cross_region_rate_usd_per_gib,
            4,
        )

    @property
    def effective_max_run_usd(self) -> float:
        if self.max_cross_region_run_usd is not None:
            return float(self.max_cross_region_run_usd)
        return round(
            (self.max_cross_region_run_bytes / float(1 << 30)) * self.cross_region_rate_usd_per_gib,
            4,
        )

    @classmethod
    def from_env(
        cls,
        env: Mapping[str, str] | None = None,
        *,
        max_cross_region_run_gib: float | None = None,
        max_cross_region_stage_gib: float | None = None,
        max_cross_region_run_usd: float | None = None,
        cross_region_rate_usd_per_gib: float | None = None,
    ) -> CloudExecutionPolicy:
        """Build a :class:`CloudExecutionPolicy` from optional env vars and explicit overrides."""
        src = os.environ if env is None else env

        def _env_float(name: str) -> float | None:
            raw = str(src.get(name, "") or "").strip()
            if not raw:
                return None
            val = float(raw)
            if not math.isfinite(val) or val < 0:
                raise ValueError(f"{name} must be a finite nonnegative number (got {raw!r})")
            return val

        stage_gib = (
            float(max_cross_region_stage_gib)
            if max_cross_region_stage_gib is not None
            else _env_float("MAGNETAR_MAX_CROSS_REGION_STAGE_GIB")
        )
        run_gib = (
            float(max_cross_region_run_gib)
            if max_cross_region_run_gib is not None
            else _env_float("MAGNETAR_MAX_CROSS_REGION_RUN_GIB")
        )
        run_usd = (
            float(max_cross_region_run_usd)
            if max_cross_region_run_usd is not None
            else _env_float("MAGNETAR_MAX_CROSS_REGION_RUN_USD")
        )
        rate = (
            float(cross_region_rate_usd_per_gib)
            if cross_region_rate_usd_per_gib is not None
            else _env_float("MAGNETAR_CROSS_REGION_RATE_USD_PER_GIB")
        )
        stage_bytes = (
            round(stage_gib * (1 << 30))
            if stage_gib is not None
            else MAX_CROSS_REGION_STAGE_BYTES
        )
        run_bytes = (
            round(run_gib * (1 << 30))
            if run_gib is not None
            else max(DEFAULT_MAX_CROSS_REGION_RUN_BYTES, stage_bytes)
        )
        return cls(
            max_cross_region_stage_bytes=stage_bytes,
            max_cross_region_run_bytes=run_bytes,
            max_cross_region_run_usd=run_usd,
            cross_region_rate_usd_per_gib=(
                rate if rate is not None else DEFAULT_CROSS_REGION_RATE_USD_PER_GIB
            ),
        )


@dataclass(frozen=True)
class EgressDecision:
    """Result of evaluating one candidate cross-region transfer against the run-wide budget."""

    allowed: bool
    tier: Literal["normal", "conserve", "home_only"]
    reason: str
    transfer_bytes: int
    transfer_usd: float
    remaining_bytes: int
    remaining_usd: float
    pressure_ratio: float


class CrossRegionEgressBudget:
    """Thread-safe run-wide cross-region egress ledger with 3-tier graceful degradation (#327).

    Tracks cumulative cross-region transfer bytes and USD across all stages in a run:
    - **normal** (``< 70%``): standard spillover allowed when home is unavailable.
    - **conserve** (``70%–95%``): preserves remaining headroom for compact high-value
      stages, steering bulky or low-benefit transfers back to the home region when a
      home placement exists.
    - **home_only** (``>= 95%``): degrades gracefully to home-region-only placement
      whenever a home fallback exists instead of exceeding the run cap or crashing mid-run;
      fails early and loudly only when a remote-only placement exceeds the hard ceiling.
    """

    def __init__(self, policy: CloudExecutionPolicy | None = None) -> None:
        self.policy = policy or CloudExecutionPolicy()
        self._lock = threading.Lock()
        self._reservations: dict[str, dict[str, Any]] = {}
        self._degradations: list[dict[str, Any]] = []

    def _used_locked(self) -> tuple[int, float]:
        used_bytes = sum(int(item["bytes"]) for item in self._reservations.values())
        used_usd = math.fsum(float(item["usd"]) for item in self._reservations.values())
        return used_bytes, used_usd

    def _pressure_locked(self, used_bytes: int, used_usd: float) -> float:
        max_bytes = self.policy.max_cross_region_run_bytes
        max_usd = self.policy.effective_max_run_usd
        byte_ratio = (used_bytes / float(max_bytes)) if max_bytes > 0 else 1.0
        usd_ratio = (used_usd / float(max_usd)) if max_usd > 0 else 1.0
        return max(byte_ratio, usd_ratio)

    def _tier_for_pressure(self, pressure: float) -> Literal["normal", "conserve", "home_only"]:
        if pressure >= self.policy.home_only_ratio:
            return "home_only"
        if pressure >= self.policy.soft_pressure_ratio:
            return "conserve"
        return "normal"

    @property
    def tier(self) -> Literal["normal", "conserve", "home_only"]:
        with self._lock:
            used_bytes, used_usd = self._used_locked()
            return self._tier_for_pressure(self._pressure_locked(used_bytes, used_usd))

    def _evaluate_locked(
        self,
        stage_id: str,
        transfer_bytes: int,
        transfer_usd: float,
        *,
        has_home_fallback: bool,
        estimated_compute_benefit_usd: float | None = None,
        record_degradation: bool = False,
    ) -> EgressDecision:
        t_bytes = max(0, int(transfer_bytes))
        t_usd = max(0.0, float(transfer_usd))
        used_bytes, used_usd = self._used_locked()
        max_bytes = self.policy.max_cross_region_run_bytes
        max_usd = self.policy.effective_max_run_usd
        rem_bytes = max(0, max_bytes - used_bytes)
        rem_usd = max(0.0, round(max_usd - used_usd, 6))
        pressure = self._pressure_locked(used_bytes, used_usd)
        tier = self._tier_for_pressure(pressure)

        if t_bytes == 0 and t_usd == 0.0:
            return EgressDecision(True, tier, "local data", 0, 0.0, rem_bytes, rem_usd, round(pressure, 4))

        def _deny(reason: str, eff_tier: Literal["normal", "conserve", "home_only"] | None = None) -> EgressDecision:
            out_tier = tier if eff_tier is None else eff_tier
            if record_degradation:
                self._degradations.append({
                    "stage": stage_id,
                    "tier": out_tier,
                    "reason": reason,
                    "transfer_bytes": t_bytes,
                    "transfer_usd": round(t_usd, 4),
                    "used_bytes": used_bytes,
                    "used_usd": round(used_usd, 4),
                    "has_home_fallback": has_home_fallback,
                })
            return EgressDecision(
                False, out_tier, reason, t_bytes, round(t_usd, 4), rem_bytes, round(rem_usd, 4), round(pressure, 4)
            )

        exceeds_bytes = used_bytes + t_bytes > max_bytes
        exceeds_usd = (used_usd + t_usd) > (max_usd + 1e-9)
        if exceeds_bytes or exceeds_usd:
            if has_home_fallback:
                return _deny(
                    "run cross-region egress cap reached — degrading to home region",
                    eff_tier="home_only",
                )
            return _deny(
                f"run cross-region egress cap exceeded ({(used_bytes + t_bytes) / (1 << 30):.1f} GiB / "
                f"${used_usd + t_usd:.2f} > {max_bytes / (1 << 30):.1f} GiB / ${max_usd:.2f}) with no home-region fallback",
                eff_tier="home_only",
            )

        projected_pressure = self._pressure_locked(used_bytes + t_bytes, used_usd + t_usd)
        if tier == "home_only":
            if has_home_fallback:
                return _deny(
                    "egress budget near cap (>=95%) — degrading to home region",
                    eff_tier="home_only",
                )
            return EgressDecision(
                True,
                "home_only",
                "approved within hard cap (no home-region fallback)",
                t_bytes,
                round(t_usd, 4),
                rem_bytes,
                round(rem_usd, 4),
                round(projected_pressure, 4),
            )

        if tier == "conserve" and has_home_fallback:
            if (
                estimated_compute_benefit_usd is not None
                and t_usd > 0.0
                and float(estimated_compute_benefit_usd)
                < t_usd * self.policy.min_compute_savings_per_egress_usd
            ):
                return _deny(
                    "egress conservation — transfer cost exceeds estimated compute benefit; preferring home region",
                    eff_tier="conserve",
                )
            if rem_bytes > 0 and t_bytes > (rem_bytes // 2):
                return _deny(
                    "egress conservation — reserving remaining headroom for compact stages; preferring home region",
                    eff_tier="conserve",
                )

        if (
            has_home_fallback
            and projected_pressure >= self.policy.home_only_ratio
            and t_bytes > (rem_bytes // 2)
        ):
            return _deny(
                "egress conservation — transfer would exhaust run egress budget; preferring home region",
                eff_tier="conserve",
            )

        return EgressDecision(
            True,
            self._tier_for_pressure(projected_pressure),
            "approved within run egress budget",
            t_bytes,
            round(t_usd, 4),
            rem_bytes,
            round(rem_usd, 4),
            round(projected_pressure, 4),
        )

    def evaluate(
        self,
        stage_id: str,
        transfer_bytes: int,
        transfer_usd: float,
        *,
        has_home_fallback: bool,
        estimated_compute_benefit_usd: float | None = None,
    ) -> EgressDecision:
        """Check whether a stage's cross-region transfer is allowed under current run-wide headroom."""
        with self._lock:
            return self._evaluate_locked(
                stage_id,
                transfer_bytes,
                transfer_usd,
                has_home_fallback=has_home_fallback,
                estimated_compute_benefit_usd=estimated_compute_benefit_usd,
                record_degradation=False,
            )

    def reserve(
        self,
        stage_id: str,
        transfer_bytes: int,
        transfer_usd: float,
        *,
        has_home_fallback: bool,
        estimated_compute_benefit_usd: float | None = None,
        region: str | None = None,
    ) -> tuple[EgressDecision, str | None]:
        """Atomically evaluate and reserve cross-region bytes/USD for ``stage_id``."""
        with self._lock:
            decision = self._evaluate_locked(
                stage_id,
                transfer_bytes,
                transfer_usd,
                has_home_fallback=has_home_fallback,
                estimated_compute_benefit_usd=estimated_compute_benefit_usd,
                record_degradation=True,
            )
            if not decision.allowed or (decision.transfer_bytes == 0 and decision.transfer_usd == 0.0):
                return decision, None
            token = f"{stage_id}:{uuid.uuid4().hex[:10]}"
            self._reservations[token] = {
                "stage": stage_id,
                "region": region,
                "bytes": decision.transfer_bytes,
                "usd": decision.transfer_usd,
            }
            return decision, token

    def release(self, token: str | None) -> bool:
        """Release a prior egress reservation (for example after a pre-allocation stockout)."""
        if not token:
            return False
        with self._lock:
            return self._reservations.pop(token, None) is not None

    def summary(self) -> dict[str, Any]:
        """Return structured run-wide egress accounting and graceful-degradation telemetry."""
        with self._lock:
            used_bytes, used_usd = self._used_locked()
            pressure = self._pressure_locked(used_bytes, used_usd)
            max_bytes = self.policy.max_cross_region_run_bytes
            max_usd = self.policy.effective_max_run_usd
            return {
                "tier": self._tier_for_pressure(pressure),
                "used_bytes": used_bytes,
                "used_gib": round(used_bytes / float(1 << 30), 3),
                "used_usd": round(used_usd, 4),
                "max_run_bytes": max_bytes,
                "max_run_gib": round(max_bytes / float(1 << 30), 3),
                "max_run_usd": round(max_usd, 4),
                "pressure_ratio": round(pressure, 4),
                "active_reservations": list(self._reservations.values()),
                "degradations": list(self._degradations),
            }


@dataclass(frozen=True)
class Site:
    provider: str
    region: str
    # Omit only for an explicitly regional storage service.
    zone: str | None = None

    def __post_init__(self):
        if not self.provider or not self.region or self.zone == "":
            raise ValueError("Missing placement scope")

    def contains(self, worker):
        return (self.provider, self.region) == (worker.provider, worker.region) and (
            self.zone is None or self.zone == worker.zone
        )


@dataclass(frozen=True)
class Flow:
    storage: Site
    size: int
    direction: Literal["read", "write"] = "read"

    def __post_init__(self):
        if type(self.size) is not int or self.size < 0 or self.direction not in ("read", "write"):
            raise ValueError("Require a known nonnegative byte count and direction")


@dataclass(frozen=True)
class Route:
    """An explicit, directional quote. Include all applicable network charges."""

    source: Site
    destination: Site
    usd_per_gib: float

    def __post_init__(self):
        if not _valid(self.usd_per_gib):
            raise ValueError("Missing or invalid transfer rate")


def _valid(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


@dataclass(frozen=True)
class Transfer:
    allowed: bool
    reason: str
    read_bytes: int = 0
    write_bytes: int = 0
    usd: float | None = None

    @property
    def priority(self):
        # A confirmed zero can compete on compute preference. Otherwise
        # minimize transfer cost, then bytes, then use the caller's ordering.
        return (self.usd, self.read_bytes + self.write_bytes if self.usd else 0)


@dataclass(frozen=True)
class Locality:
    """A bounded set of worker sites and approved routes for a single stage."""

    workers: tuple[Site, ...]
    routes: tuple[Route, ...] = ()
    max_bytes: int = 0
    max_usd: float = 0.0

    def __post_init__(self):
        if not self.workers or not _valid(self.max_usd) or type(self.max_bytes) is not int or self.max_bytes < 0:
            raise ValueError("Require explicit placement and transfer bounds")

    def assess(self, candidate, flows):
        site = Site(candidate["provider"], candidate["region"], candidate.get("zone"))
        if site.zone is None or not any(worker.contains(site) for worker in self.workers):
            return Transfer(False, "site outside approved scope")
        reads = writes = 0
        costs = []
        for flow in flows:
            if not flow.size or flow.storage.contains(site):
                continue
            incoming = flow.direction == "read"
            if incoming:
                reads += flow.size
            else:
                writes += flow.size
            src, dst = (flow.storage, site) if incoming else (site, flow.storage)
            rates = [
                route.usd_per_gib for route in self.routes
                if route.source.contains(src) and route.destination.contains(dst)
            ]
            if len(rates) != 1:
                return Transfer(False, "missing or ambiguous transfer price", reads, writes)
            costs.append(rates[0] * (flow.size / (1 << 30)))
        total = math.fsum(costs)
        if reads + writes > self.max_bytes:
            return Transfer(False, "transfer byte limit", reads, writes, total)
        if total > self.max_usd:
            return Transfer(False, "transfer cost limit", reads, writes, total)
        reason = "local data"
        if costs:
            reason = "approved paid transfer" if total else "confirmed free transfer"
        return Transfer(True, reason, reads, writes, total)

    def group(self, candidates, flows):
        """Check every zone that runplz could select. Budget the worst case."""
        if not candidates:
            raise ValueError("Empty placement")
        flows = tuple(flows)
        quotes = [self.assess(candidate, flows) for candidate in candidates]
        for quote in quotes:
            if not quote.allowed:
                return quote
        return max(quotes, key=lambda item: (item.priority, item.read_bytes + item.write_bytes))
