"""Dependency-driven dispatch for standalone runplz drivers."""

from __future__ import annotations


def dispatch_ready(stages, functions, cleanup, max_workers=8, emit=None):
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
                    if stages[producer].get("temp_outputs") and completed.issuperset(consumers[producer]):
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
