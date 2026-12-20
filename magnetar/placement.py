"""Select among fully compiled GCE jobs with the same input and output contract."""

from __future__ import annotations

import json
import time


class PlacementPool:
    """One unsharded stage. Keep each runplz job and its hardware plan together.

    Each choice covers one machine across one or more zones in the same
    project and region. The caller budgets and admits the largest choice.
    Stockouts may advance the pool. A worker failure must never advance it.
    """

    def __init__(self, choices, log):
        self.log = log
        self.remaining = list(choices)
        self.selected = None
        self.placement_observer = None
        scopes = set()
        if not self.remaining:
            raise ValueError("No placement choices")
        for _, plan in self.remaining:
            worker = plan["worker"]
            if (
                not plan["ok"] or not plan["candidates"] or worker["on_finish"] != "delete"
                or worker["detached"] or worker.get("reuse")
                or worker["lifetime"]["termination_action"] != "DELETE"
                or not worker["lifetime"]["survives_launcher_loss"]
            ):
                raise ValueError("Require attached, deadline-bound workers with deletion")
            first = plan["candidates"][0]
            for c in plan["candidates"]:
                scopes.add((c["project"], c["region"]))
                if c["provider"] != "gcp" or c["provisioning"] != "on_demand" or any(
                    c[k] != first[k] for k in ("machine", "gpu", "gpu_count", "boot_type", "boot_gb")
                ):
                    raise ValueError("Only zones may differ within a placement")
        if len(scopes) != 1:
            raise ValueError("All placements must stay in one project and region")

    def record(self, event):
        if self.placement_observer:
            self.placement_observer(event, self.selected)
        with self.log.open("a") as out:
            print(json.dumps({"at": time.time(), "machine": self.selected, "event": event}), file=out)

    def spawn(self, *args):
        from runplz import quota

        if self.selected is not None:
            raise RuntimeError("Placement already submitted")
        snapshot = quota.snapshot(self.remaining[0][1]["candidates"][0])
        while self.remaining:
            fn, plan = self.remaining.pop(0)
            candidate = plan["candidates"][0]
            self.selected = candidate["machine"]
            status = quota.assess(candidate, snapshot, max_age=60)["status"]
            self.record(status)
            if status == "fits":
                return fn.spawn(*args, retries=0)
        raise RuntimeError("No placement with verified quota headroom")

    def retry_placement(self, exc):
        from runplz import CapacityExhausted

        if not isinstance(exc, CapacityExhausted) or exc.worker_created is not False:
            return False
        self.record("stockout")
        self.selected = None
        return bool(self.remaining)
