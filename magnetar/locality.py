"""Rank already compatible runplz placements without network calls or implicit data movement."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal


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
