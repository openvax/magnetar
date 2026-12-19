"""Dependency-driven dispatch for standalone runplz drivers."""

from __future__ import annotations


def dispatch_ready(stages, functions, cleanup, max_workers=8, emit=None, handoff=None):
    """Submit ready shards through runplz. Stop new submissions and drain on error."""
    import time
    from collections import deque
    from contextlib import suppress

    if type(max_workers) is not int or max_workers < 1:
        raise ValueError("max_workers must be a positive integer")
    if emit is None:
        def emit(*args):
            pass

    deps = {key: set(stage.get("depends_on", ())) for key, stage in stages.items()}
    consumers = {key: [] for key in stages}
    for child, parents in deps.items():
        for parent in parents:
            consumers[parent].append(child)
    shards = {
        key: deque(stage.get("scatter_items") or [None]) if stage.get("scatter_by") else deque([None])
        for key, stage in stages.items()
    }
    remaining = {key: len(items) for key, items in shards.items()}
    ready = deque(key for key in stages if not deps[key])
    active = []
    completed = set()
    try:
        while ready or active:
            # Round-robin ready stages so a scatter cannot monopolize every slot.
            while ready and len(active) < max_workers:
                key = ready.popleft()
                shard = shards[key].popleft()
                if shards[key]:
                    ready.append(key)
                args = () if shard is None else (shard,)
                try:
                    if handoff:
                        args = (*args, handoff.inputs(key, shard))
                    handle = functions[key].spawn(*args)
                except BaseException:
                    emit(key, shard, "failed", None)
                    raise
                active.append((key, shard, handle))
                emit(key, shard, "submitted", None)

            finished = [item for item in active if item[2].done()]
            if not finished:
                time.sleep(0.05)
                continue
            for item in finished:
                key, shard, handle = item
                active.remove(item)
                try:
                    receipt = handle.result()
                    if handoff:
                        handoff.commit(key, shard, handle)
                except BaseException:
                    emit(key, shard, "failed", None)
                    raise
                emit(key, shard, "completed", receipt)
                remaining[key] -= 1
                if remaining[key]:
                    continue
                completed.add(key)
                for child in consumers[key]:
                    deps[child].remove(key)
                    if not deps[child]:
                        ready.append(child)
                for producer in (*stages[key].get("depends_on", ()), key):
                    if not handoff and stages[producer].get("temp_outputs") and completed.issuperset(consumers[producer]):
                        cleanup(producer)
        if len(completed) != len(stages):
            raise ValueError("Unresolved workflow dependencies")
    finally:
        # A failed branch must not leave billable sibling calls unobserved.
        for key, shard, handle in active:
            receipt = None
            state = "failed"
            with suppress(Exception):
                receipt = handle.result()
                state = "completed"
            with suppress(Exception):
                emit(key, shard, state, receipt)


def observe_run(dispatch, stages, functions, cleanup, max_workers, root, run_id, handoff=None):
    """Keep a driver-local, append-only history without arguments or worker logs."""
    import json
    import time
    from datetime import UTC, datetime

    ordinals = {k: {s: i for i, s in enumerate(v.get("scatter_items") or (), 1)} for k,v in stages.items()}
    root.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    with (root / "events.jsonl").open("a", encoding="utf-8") as stream:
        simulated = False

        def emit(key, shard, state, receipt):
            nonlocal simulated
            event = {
                "run_id": run_id,
                "stage": key, "shard": ordinals.get(key, {}).get(shard), "state": state,
                "at": datetime.now(UTC).isoformat(),
                "elapsed_s": round(time.monotonic() - start, 3),
            }
            if isinstance(receipt, dict):
                if receipt.get("dry_run"):
                    event["state"] = "simulated"
                    simulated = True
                elif receipt.get("cached"):
                    event["state"] = "cached"
                for field in ("peak_rss_mb", "elapsed_s"):
                    if isinstance(receipt.get(field), (int, float)):
                        event["worker_" + field] = receipt[field]
            stream.write(json.dumps(event) + "\n")
            stream.flush()

        # A previous abrupt exit may have left an unterminated last record.
        if stream.tell():
            stream.write("\n")
        emit(None, None, "started", None)
        try:
            if handoff:
                dispatch(stages, functions, cleanup, max_workers, emit, handoff)
            else:
                dispatch(stages, functions, cleanup, max_workers, emit)
        except BaseException:
            emit(None, None, "failed", None)
            raise
        emit(None, None, "simulated" if simulated else "completed", None)
