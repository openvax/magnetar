"""Dependency-driven dispatch for standalone runplz drivers."""

from __future__ import annotations


def quota_release_confirmed(handle: object, exc: BaseException) -> bool:
    """Return True iff provider state confirms no live VM remains after ``exc`` (#213).

    Distinguishes confirmed teardown / pre-create rejection (safe to release quota token)
    from uncertain provider state (must retain an explicit quota hold until reconciled).
    """
    if getattr(exc, "worker_created", None) is False or getattr(exc, "teardown_confirmed", False):
        return True
    events_fn = getattr(handle, "events", None)
    if callable(events_fn):
        try:
            events = events_fn(redact=True)
        except (OSError, RuntimeError, ValueError, TypeError):
            return False
        if isinstance(events, (list, tuple)):
            saw_released = False
            for row in events:
                if not isinstance(row, dict):
                    continue
                teardown = row.get("teardown")
                if teardown in ("failed", "retained", "unknown"):
                    return False
                if teardown == "released":
                    saw_released = True
            if saw_released:
                return True
    return False


def stage_resource_request(
    stage: dict,
    *,
    memory_limit: int | None = None,
    selected_resources: tuple[int, int, int] | None = None,
) -> tuple[int, int, int]:
    """Compute unified ``(cpu, gpu, ram_gib)`` reservation for admission, running tracking, and traces (#212).

    Accounts for capability-only GPU requests (e.g. ``accelerator_runtimes``, ``accelerator_kind="gpu"``,
    ``min_total_vram_gb``, ``min_tensor_cores``, ``min_gpu_tflops``, ``preferred_gpu``) and applies
    retry memory escalation (``ram << retries``) consistently for both ready and running stages.
    """
    spec = stage.get("resources") or {}
    if selected_resources is not None:
        cpu, gpu, ram = (int(selected_resources[0]), int(selected_resources[1]), int(selected_resources[2]))
    else:
        cpu = max(1, int(spec.get("min_cpu", 1)))
        acc_kind = spec.get("accelerator_kind")
        if acc_kind is not None:
            uses_gpu = str(acc_kind).strip().lower() == "gpu"
        else:
            uses_gpu = bool(
                spec.get("gpu")
                or spec.get("min_gpu_memory_gb")
                or spec.get("min_total_vram_gb")
                or spec.get("min_tensor_cores")
                or spec.get("min_tensor_core_gen")
                or spec.get("min_gpu_tflops")
                or spec.get("preferred_gpu")
                or spec.get("accelerator_runtimes")
                or spec.get("accelerator_features")
                or spec.get("accelerator_vendor")
                or spec.get("accelerator_min_cuda_cc")
            )
        gpu = max(1, int(spec.get("min_gpus", 1))) if uses_gpu else 0
        ram = max(1, int(spec.get("min_memory_gb", 1)))
    if memory_limit is not None:
        retries = int(stage.get("retries") or 0)
        if retries > 0:
            ram = ram << retries if retries < memory_limit.bit_length() else memory_limit + 1
    return cpu, gpu, ram


def next_ready(ready, active_keys, resources, limits, *, depth=None, bypasses=None, explain=None, active_usage=None, planned_usage=None):
    """Prefer long dependent chains. Limit bypasses so a large job can drain the pool."""
    cpu_limit, gpu_limit, *memory = limits or (None, None, None)
    memory_limit = memory[0] if memory else None

    def request(key):
        override = planned_usage.get(key) if planned_usage is not None else None
        return stage_resource_request(resources[key], memory_limit=memory_limit, selected_resources=override)

    used = list(active_usage) if active_usage is not None else [request(key) for key in active_keys]
    available = [
        None if limit is None else limit - sum(row[i] for row in used)
        for i, limit in enumerate((cpu_limit, gpu_limit, memory_limit))
    ]
    def priority(key):
        # FIFO breaks ties, preserving round-robin scheduling of shards.
        age = (bypasses or {}).get(key, 0)
        return age >= 4, age if age >= 4 else 0, (depth or {}).get(key, 0), bool(gpu_limit and request(key)[1])

    candidate = None
    reserved = max(ready, key=priority)
    for key in sorted(ready, key=priority, reverse=True):
        short = [
            label for label, free, count in zip(("CPU", "GPU", "RAM"), available, request(key), strict=True)
            if free is not None and count > free
        ]
        if not short:
            candidate = key
            if explain:
                reason = "priority within limits" if key == reserved else "backfilled available resources"
                if (bypasses or {}).get(key, 0) >= 4:
                    reason = "bounded bypass priority"
                explain(key, "admitted", reason, alternatives=len(ready) - 1)
            break
        draining = key == reserved and (bypasses or {}).get(key, 0) >= 4
        if explain:
            reason = ("draining for " if draining else "insufficient ") + ", ".join(short)
            explain(key, "waiting", reason, cpu_free=available[0], gpu_free=available[1], ram_free=available[2])
        if draining:
            break
    if candidate is not None:
        ready.remove(candidate)
    elif not used:
        raise ValueError("No ready stage fits the configured CPU, GPU and host memory limits")
    return candidate


class GcpQuota:
    """Optional same-host admission using the runplz 5.7 ledger. Only the driver calls GCE."""

    def __init__(self, functions, stages, path, wait_seconds):
        import time

        try:
            from runplz import quota
        except ImportError as exc:
            raise RuntimeError("gcp_quota_db requires runplz >=5.7") from exc
        self.quota = quota
        self.ledger = quota.Reservations(path)
        self.wait_seconds = wait_seconds
        self.candidates = {}
        self.snapshot = None
        self.refresh_at = time.monotonic()
        for key, fn in functions.items():
            plan = fn.plan("gcp")
            worker = plan["worker"]
            if (
                not plan["ok"] or len(plan["candidates"]) != 1
                or worker["detached"] or worker["on_finish"] != "delete" or worker.get("reuse")
                or stages[key].get("retries")
            ):
                raise ValueError(f"{key}: quota accounting requires one fixed, attached GCE placement with deletion and no retries")
            self.candidates[key] = plan["candidates"][0]
        if len({(c["project"], c["region"]) for c in self.candidates.values()}) != 1:
            raise ValueError("All quota-controlled stages must target one project and region")

    def claim(self, key):
        import time

        candidate = self.candidates[key]
        if self.snapshot is None or time.monotonic() >= self.refresh_at:
            self.snapshot = self.quota.snapshot(candidate)
            self.refresh_at = time.monotonic() + 15
        decision = self.ledger.reserve(candidate, self.snapshot, max_age=60)
        if decision["status"] == "exhausted":
            return None
        if decision["status"] != "fits":
            raise RuntimeError(f"{key}: unknown GCE quota, check permissions, disk size, type and quota metrics")
        return decision["reservation"]

    def release(self, token):
        self.ledger.release(token)


class PlacementTrace:
    """Poll local runplz snapshots and live worker telemetry (runplz 5.13+).

    Keep provider time and omit arguments, IDs and raw errors.
    """

    def __init__(self, decide, stages, *, on_publication=None, on_allocation=None, on_task_event=None):
        self.decide = decide
        self.on_publication = on_publication
        self.on_allocation = on_allocation
        self.on_task_event = on_task_event
        self.cursors = {}
        self.obs_cursors = {}
        self.ordinals = {
            k: {s: i for i, s in enumerate(v.get("scatter_items") or (), 1)} for k, v in stages.items()
        }

    def disable_publication(self):
        """Stop forwarding publication callbacks once the run enters failure teardown."""
        self.on_publication = None
        self.on_task_event = None

    def poll(self, key, shard, handle, *, final=False):
        import time
        from contextlib import suppress

        if (
            not self.decide
            and not callable(self.on_publication)
            and not callable(self.on_allocation)
            and not callable(self.on_task_event)
        ):
            return
        now = time.monotonic()
        cursor = self.cursors.setdefault(id(handle), [0, 0.0])
        if not final and now < cursor[1]:
            return
        cursor[1] = now + 1
        # Monitoring must never replay a job, hide its failure or prevent cleanup.
        if callable(getattr(handle, "events", None)):
            with suppress(Exception):
                events = handle.events(redact=True)
                while cursor[0] < len(events):
                    i = cursor[0]
                    cursor[0] += 1
                    with suppress(Exception):
                        self.transition(key, shard, events[i], events[i - 1] if i else {})
        if callable(getattr(handle, "observations", None)):
            with suppress(Exception):
                obs_cursor = self.obs_cursors.get(id(handle), 0)
                batch = handle.observations(obs_cursor)
                if isinstance(batch, dict) and batch.get("status") in ("active", "finished"):
                    for row in batch.get("events", ()):
                        with suppress(Exception):
                            self.observation(key, shard, row)
                    if isinstance(batch.get("cursor"), int) and batch["cursor"] >= obs_cursor:
                        self.obs_cursors[id(handle)] = batch["cursor"]
        if final:
            self.cursors.pop(id(handle), None)
            self.obs_cursors.pop(id(handle), None)

    def observation(self, key, shard, row):
        import re
        from datetime import UTC, datetime

        kind = row.get("kind")
        stamp = row.get("observed_at")
        if type(stamp) not in (int, float) or not 0 < stamp < 253402300799:
            return
        fields = {"at": datetime.fromtimestamp(stamp, UTC).isoformat()}
        if shard is not None:
            fields["shard"] = self.ordinals[key][shard]
        if kind == "publication":
            uploaded = row.get("uploaded_bytes")
            upload_s = row.get("upload_seconds")
            if type(uploaded) in (int, float) and uploaded >= 0:
                fields["uploaded_bytes"] = int(uploaded)
            if type(upload_s) in (int, float) and upload_s >= 0:
                fields["elapsed_s"] = round(float(upload_s), 3)
            retries = row.get("retries")
            if type(retries) is int and retries >= 0:
                fields["retries"] = retries
            if self.decide:
                self.decide(key, "publication", "live upload progress", **fields)
            if callable(self.on_publication):
                self.on_publication(key, shard, fields)
            return
        task = row.get("task")
        if not isinstance(task, str) or not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_-]{0,47}", task):
            return
        action = {
            "admit": "task started",
            "wait": "task waiting",
            "release": "task released",
            "sample": "telemetry",
        }.get(kind)
        if not action:
            return
        reason = row.get("reason")
        detail = f"{task} ({reason})" if reason and reason != "unknown" else task
        observed = row.get("observed") or {}
        if type(observed.get("cpu_percent")) in (int, float) and 0 <= observed["cpu_percent"] <= 10000:
            fields["cpu_percent"] = round(float(observed["cpu_percent"]), 1)
        if type(observed.get("gpu_percent")) in (int, float) and 0 <= observed["gpu_percent"] <= 100:
            fields["gpu_percent"] = round(float(observed["gpu_percent"]), 1)
        if type(observed.get("ram_bytes")) in (int, float) and observed["ram_bytes"] >= 0:
            fields["ram_gib"] = round(float(observed["ram_bytes"]) / (1 << 30), 2)
        if type(observed.get("vram_bytes")) in (int, float) and observed["vram_bytes"] >= 0:
            fields["vram"] = round(float(observed["vram_bytes"]) / (1 << 30), 2)
        if self.decide:
            self.decide(key, action, detail, **fields)
        if callable(self.on_task_event):
            self.on_task_event(key, shard, kind, task, fields)

    def transition(self, key, shard, row, prev):
        import re
        from datetime import UTC, datetime

        fields = {"at": datetime.fromtimestamp(row["timestamp"], UTC).isoformat()}
        if shard is not None:
            fields["shard"] = self.ordinals[key][shard]
        for k in ("machine", "zone", "region", "gpu", "backend"):
            value = row.get(k)
            if isinstance(value, str) and re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,95}", value):
                fields[k] = value
        if row.get("provisioning") in ("spot", "flex_start", "on_demand"):
            fields["provisioning"] = row["provisioning"]
        for src, dest in (
            ("attempt", "attempt"), ("gpu_count", "gpus"), ("capacity_attempts", "placement_attempt"),
            ("request_valid_for_seconds", "queue_limit_s"), ("vcpus", "cpu"),
        ):
            value = row.get(src)
            if type(value) is int and 0 <= value < 10**9:
                fields[dest] = value
        state = row.get("allocation")
        start = row.get("placement_started_at")
        if state != prev.get("allocation") or start != prev.get("placement_started_at"):
            reason = row.get("reason")
            if reason not in ("capacity", "quota", "validation", "expired", "cancelled", "transport"):
                reason = "provider reason unknown"
            reasons = {
                "requested": "provider request", "pending": "provider queue",
                "allocated": "worker allocated", "reused": "existing worker",
                "rejected": reason, "uncertain": reason,
            }
            if state in reasons:
                if type(start) in (float, int) and 0 <= start <= row["timestamp"]:
                    fields["elapsed_s"] = round(row["timestamp"] - start, 3)
                if self.decide:
                    self.decide(key, "request" if state == "requested" else state, reasons[state], **fields)
                if callable(self.on_allocation):
                    if state in ("allocated", "reused"):
                        self.on_allocation(key, shard, state, fields)
                    elif state == "rejected" and reason in ("capacity", "expired"):
                        self.on_allocation(key, shard, state, {**fields, "reason": reason})
        teardown = row.get("teardown")
        if (
            self.decide
            and teardown != prev.get("teardown")
            and teardown in ("requested", "released", "failed", "retained", "unknown")
        ):
            self.decide(key, "teardown", "worker teardown " + teardown, **fields)


def dispatch_ready(
    stages,
    functions,
    cleanup,
    max_workers=8,
    emit=None,
    handoff=None,
    limits=None,
    quota=None,
    *,
    on_publication=None,
    on_spawn=None,
    on_failure=None,
    on_allocation=None,
    on_stage_done=None,
    on_task_event=None,
    quota_wait_seconds=300,
    extend_after=None,
):
    """Submit ready shards through runplz. Stop new submissions and drain on error.

    An optional (producer keys, planner) pair appends one batch of dependent
    stages once all designated producers have delivered. Active siblings
    keep their original handles, resource charges and publication state.
    """
    import time
    from collections import deque
    from contextlib import suppress

    if type(max_workers) is not int or max_workers < 1:
        raise ValueError("max_workers must be a positive integer")
    if extend_after is not None:
        producers, plan_children = extend_after
        if not producers or not set(producers).issubset(stages) or quota is not None or not handoff:
            raise ValueError("Dynamic stages need known producers, receipt handoff and per-stage quota admission")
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
    # Compute the longest remaining chain once, in reverse topological order.
    # A worker timeout is a safety limit, not a duration estimate.
    depth = {key: 1 for key in stages}
    degree = {key: len(children) for key, children in consumers.items()}
    leaves = [key for key in stages if not degree[key]]
    while leaves:
        child = leaves.pop()
        for parent in deps[child]:
            depth[parent] = max(depth[parent], depth[child] + 1)
            degree[parent] -= 1
            if not degree[parent]:
                leaves.append(parent)
    bypasses = {}
    active = []
    completed = set()
    deferred = {}
    warm_wait = {}
    waiting = set()
    stalled_since = None
    early = getattr(handoff, "try_early_handoff", None)
    next_poll = 0.0

    # No extra status transitions. Observers can attach a separate trace.
    decide = getattr(emit, "decision", None)
    blocked = {}
    trace = PlacementTrace(
        decide,
        stages,
        on_publication=on_publication,
        on_allocation=on_allocation,
        on_task_event=on_task_event,
    )

    memory_limit = limits[2] if limits and len(limits) > 2 else None

    def _active_resource_usage():
        return [admitted for _, _, _, _, admitted in active]

    def _planned_resource_usage():
        planned = {}
        for r_key in ready:
            fn = functions.get(r_key)
            getter = getattr(fn, "planned_resources", None)
            res = getter() if callable(getter) else None
            if res is not None:
                planned[r_key] = res
        return planned or None

    def explain(key, action, reason, **fields):
        if not decide:
            return
        if action == "waiting":
            if blocked.get(key) == (reason, fields):
                return
            blocked[key] = (reason, fields)
        else:
            blocked.pop(key, None)
        cpu, gpus, ram_gib = stage_resource_request(stages[key], memory_limit=memory_limit)
        decide(
            key, action, reason, cpu=cpu, ram_gib=ram_gib, gpus=gpus,
            active=len(active), depth=depth[key], bypasses=bypasses.get(key, 0), **fields,
        )

    relocate = object()

    def collect(key, shard, handle, token, *, draining=False):
        # Only a typed pre-allocation failure may choose a different job.
        # Distinguish confirmed teardown from uncertain provider state so each claim has
        # exactly one terminal release when teardown is confirmed, or an explicit hold otherwise (#213).
        token_released = False

        def _release_once(*, allow_quota_release: bool = True):
            nonlocal token_released
            if allow_quota_release:
                release_res = getattr(functions[key], "release_reservation", None)
                if callable(release_res):
                    release_res()
            if allow_quota_release and not token_released and quota is not None and token is not None:
                token_released = True
                quota.release(token)

        def _notify_stage_done(*, ok: bool) -> None:
            if on_stage_done is not None and not stages[key].get("scatter_by"):
                with suppress(Exception):
                    on_stage_done(key, shard, ok=ok)

        try:
            try:
                result = handle.result()
            finally:
                trace.poll(key, shard, handle, final=True)
        except Exception as exc:
            retry = getattr(functions[key], "retry_placement", None)
            if (
                not draining and quota is None and not stages[key].get("scatter_by")
                and not stages[key].get("retries") and retry and retry(exc)
            ):
                return relocate
            confirmed = quota_release_confirmed(handle, exc)
            _notify_stage_done(ok=False)
            _release_once(allow_quota_release=confirmed)
            if not confirmed and quota is not None and token is not None:
                explain(key, "quota_held", "uncertain provider teardown; reservation held for reconciliation")
            raise
        try:
            if handoff:
                handoff.commit(key, shard, handle)
        except Exception:
            _notify_stage_done(ok=False)
            _release_once(allow_quota_release=True)
            raise
        _notify_stage_done(ok=True)
        _release_once(allow_quota_release=True)
        return result

    try:
        for key, parents in deps.items():
            if parents:
                explain(key, "waiting", "dependencies", parents=len(parents))
        while ready or active or deferred or warm_wait:
            now = time.monotonic()
            for pending_key, retry_at in list(deferred.items()):
                if now >= retry_at:
                    ready.append(pending_key)
                    del deferred[pending_key]
            for pending_key, (retry_at, warm_fut) in list(warm_wait.items()):
                done_fn = getattr(warm_fut, "done", None) if warm_fut is not None else None
                if callable(done_fn):
                    if done_fn():
                        ready.append(pending_key)
                        del warm_wait[pending_key]
                elif now >= retry_at:
                    ready.append(pending_key)
                    del warm_wait[pending_key]
            # Round-robin ready stages so a scatter cannot monopolize every slot.
            while ready and len(active) < max_workers:
                if len(ready) <= max_workers - len(active) and not any(x is not None for x in limits or ()):
                    key = ready.popleft()
                    explain(key, "admitted", "available worker slot", alternatives=len(ready))
                else:
                    key = next_ready(
                        ready, (job[0] for job in active), stages, limits, depth=depth, bypasses=bypasses,
                        explain=explain if decide else None,
                        active_usage=_active_resource_usage(),
                        planned_usage=_planned_resource_usage(),
                    )
                if key is None:
                    break
                shard = shards[key][0]
                args = () if shard is None else (shard,)
                token = None
                try:
                    if handoff:
                        args = (*args, handoff.inputs(key, shard))
                    if quota is not None:
                        token = quota.claim(key)
                        if token is None:
                            if (key, shard) not in waiting:
                                explain(key, "waiting", "quota exhausted")
                                emit(key, shard, "quota_wait", None)
                                waiting.add((key, shard))
                            deferred[key] = time.monotonic() + 5
                            continue
                    try:
                        if decide and hasattr(functions[key], "placement_observer"):
                            functions[key].placement_observer = lambda event, machine, k=key, **data: decide(
                                k, "placement" if data.pop("eligible", True) else "excluded", event, machine=machine, **data,
                            )
                        handle = functions[key].spawn(*args)
                    except Exception as exc:
                        if quota is not None and token is not None:
                            quota.release(token)
                        if getattr(exc, "is_warm_in_flight", False):
                            if (key, shard) not in waiting:
                                explain(key, "waiting", "prewarm in flight")
                                waiting.add((key, shard))
                            warm_wait[key] = (time.monotonic() + 0.5, getattr(exc, "future", None))
                            continue
                        if getattr(exc, "is_quota_backpressure", False):
                            if (key, shard) not in waiting:
                                explain(key, "waiting", "quota backpressure")
                                emit(key, shard, "quota_wait", None)
                                waiting.add((key, shard))
                            # Poll every 30s while siblings are active; immediate wakeup fires on sibling completion.
                            deferred[key] = time.monotonic() + (30.0 if active else 5.0)
                            continue
                        raise
                except BaseException:
                    trace.disable_publication()
                    if on_failure is not None:
                        with suppress(Exception):
                            on_failure(key, shard)
                    emit(key, shard, "failed", None)
                    raise
                # Track the live handle immediately after spawn succeeds so a throwing
                # on_spawn callback can never orphan a billable worker or leak quota (#213).
                fn_obj = functions.get(key)
                sel_fn = getattr(fn_obj, "selected_resources", None)
                admitted = stage_resource_request(
                    stages[key],
                    memory_limit=memory_limit,
                    selected_resources=sel_fn() if callable(sel_fn) else None,
                )
                for pending in ready:
                    bypasses[pending] = bypasses.get(pending, 0) + 1
                bypasses.pop(key, None)
                active.append((key, shard, handle, token, admitted))
                waiting.discard((key, shard))
                shards[key].popleft()
                if shards[key]:
                    ready.append(key)
                emit(key, shard, "submitted", None)
                if on_spawn is not None:
                    try:
                        on_spawn(key, shard)
                    except BaseException:
                        trace.disable_publication()
                        if on_failure is not None:
                            with suppress(Exception):
                                on_failure(key, shard)
                        raise

            if decide and len(active) >= max_workers:
                for pending in ready:
                    explain(pending, "waiting", "worker limit")
            if deferred and not active and not warm_wait:
                wait_limit = quota.wait_seconds if quota is not None else quota_wait_seconds
                if stalled_since is None:
                    stalled_since = time.monotonic()
                if time.monotonic() - stalled_since >= wait_limit:
                    key = next(iter(deferred))
                    emit(key, shards[key][0], "failed", None)
                    raise TimeoutError(f"{key}: GCE quota exhausted, check usage and pending reservations")
            else:
                stalled_since = None
            for key, shard, handle, _, _ in active:
                trace.poll(key, shard, handle)
            finished = [item for item in active if item[2].done()]
            # Only consider a single, unsharded producer when all other inputs
            # are ready. Keep the producer active and account for its resources
            # and final delivery even if a child can already consume its files.
            if early and not finished and len(active) < max_workers and now >= next_poll:
                next_poll = now + 5
                for parent, shard, _, _, _ in active:
                    if shard is not None or stages[parent].get("scatter_by"):
                        continue
                    for child in consumers[parent]:
                        if deps[child] == {parent} and early(parent, child):
                            deps[child].remove(parent)
                            explain(child, "released", "verified checkpoint")
                            ready.append(child)
            if not finished:
                time.sleep(0.05)
                continue
            for item in finished:
                key, shard, handle, token, _ = item
                active.remove(item)
                try:
                    receipt = collect(key, shard, handle, token)
                except BaseException:
                    trace.disable_publication()
                    if on_failure is not None:
                        with suppress(Exception):
                            on_failure(key, shard)
                    emit(key, shard, "failed", None)
                    raise
                if receipt is relocate:
                    shards[key].appendleft(shard)
                    ready.append(key)
                    explain(key, "requeued", "no worker created")
                    emit(key, shard, "placement_wait", None)
                    continue
                emit(key, shard, "completed", receipt)
                if deferred:
                    ready.extend(deferred)
                    deferred.clear()
                remaining[key] -= 1
                if remaining[key]:
                    continue
                completed.add(key)
                for child in consumers[key]:
                    if key not in deps[child]:
                        continue  # Already released by a verified handoff.
                    deps[child].remove(key)
                    if not deps[child]:
                        explain(child, "released", "dependencies complete")
                        ready.append(child)
                for producer in (*stages[key].get("depends_on", ()), key):
                    if not handoff and stages[producer].get("temp_outputs") and completed.issuperset(consumers[producer]):
                        cleanup(producer)
            if extend_after is not None and completed.issuperset(producers):
                additions, bindings, new_limit = plan_children(frozenset(completed))
                if not additions or set(additions) != set(bindings) or new_limit < 1:
                    raise ValueError("Invalid dynamic stage bindings or worker limit")
                for child, stage in additions.items():
                    parents = set(stage["depends_on"])
                    if child in stages or not parents or not parents.issubset(stages) or stage.get("scatter_by"):
                        raise ValueError(f"Invalid dynamic stage or dependency order for {child}")
                    stages[child] = stage
                    functions[child] = bindings[child]
                    deps[child] = parents - completed
                    consumers[child] = []
                    for parent in parents:
                        consumers[parent].append(child)
                    shards[child] = deque([None])
                    remaining[child] = depth[child] = 1
                    if not deps[child]:
                        ready.append(child)
                for child in reversed(additions):
                    for parent in stages[child]["depends_on"]:
                        depth[parent] = max(depth[parent], depth[child] + 1)
                max_workers = new_limit
                extend_after = None
        if len(completed) != len(stages):
            raise ValueError("Unresolved workflow dependencies")
    finally:
        # A failed branch must not leave billable sibling calls unobserved,
        # and draining sibling stages must never trigger downstream prewarming.
        trace.disable_publication()
        while active:
            # Preserve verified deliveries in completion order, even if an earlier
            # submission takes hours. A broken status poll must not mask the first error.
            index = 0
            for key, shard, handle, _, _ in active:
                trace.poll(key, shard, handle)
            if len(active) > 1 or decide:
                with suppress(Exception):
                    index = next((i for i, job in enumerate(active) if job[2].done()), None)
                if index is None:
                    time.sleep(0.05)
                    continue
            key, shard, handle, token, _ = active.pop(index)
            receipt = None
            state = "failed"
            with suppress(Exception):
                receipt = collect(key, shard, handle, token, draining=True)
                state = "completed"
            with suppress(Exception):
                emit(key, shard, state, receipt)


def observe_run(
    dispatch,
    stages,
    functions,
    cleanup,
    max_workers,
    root,
    run_id,
    handoff=None,
    limits=None,
    quota_db=None,
    quota_wait=300,
    *,
    on_publication=None,
    on_spawn=None,
    on_failure=None,
    on_allocation=None,
    on_stage_done=None,
    on_task_event=None,
):
    """Keep a driver-local, append-only history without arguments or worker logs."""
    import inspect
    import json
    import time
    from datetime import UTC, datetime

    ordinals = {k: {s: i for i, s in enumerate(v.get("scatter_items") or (), 1)} for k,v in stages.items()}
    root.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    with (root / "events.jsonl").open("a", encoding="utf-8") as stream:
        simulated = False

        def transfer_event(key, shard, metrics):
            if not isinstance(metrics, dict):
                return
            safe = {k: metrics[k] for k in (
                "files", "transfers", "verified_bytes", "elapsed_s", "bytes_transferred", "retries", "peak_concurrency",
            ) if type(metrics.get(k)) in (int, float) and 0 <= metrics[k] < 1e25}
            stamp = metrics.get("at")
            if (
                not {"files", "verified_bytes", "elapsed_s"} <= safe.keys()
                or type(stamp) not in (int, float) or not 0 <= stamp < 253402300799
            ):
                return
            decision(
                key, "verified", "worker inputs verified", at=datetime.fromtimestamp(stamp, UTC).isoformat(),
                shard=ordinals.get(key, {}).get(shard), **safe,
            )

        def emit(key, shard, state, receipt):
            nonlocal simulated
            event = {
                "run_id": run_id,
                "stage": key, "shard": ordinals.get(key, {}).get(shard), "state": state,
                "at": datetime.now(UTC).isoformat(),
                "elapsed_s": round(time.monotonic() - start, 3),
            }
            if isinstance(receipt, dict):
                if state == "completed" and not receipt.get("dry_run"):
                    transfer_event(key, shard, receipt.get("handoff_metrics"))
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

        def decision(key, action, reason, **fields):
            entry = {
                "at": datetime.now(UTC).isoformat(), "run_id": run_id, "stage": key,
                "decision": action, "reason": reason, **fields,
            }
            # One record per write. No worker arguments, URIs, keys or logs.
            with (root / "decisions.jsonl").open("a", encoding="utf-8") as trace:
                trace.write(json.dumps(entry) + "\n")

        vars(emit)["decision"] = decision
        # Preserve historical invocations, even after a truncated final line.
        with (root / "decisions.jsonl").open("a", encoding="utf-8") as trace:
            if trace.tell():
                trace.write("\n")
            trace.write(json.dumps({"run_id": run_id, "decision": "start", "at": datetime.now(UTC).isoformat()}) + "\n")
        # A previous abrupt exit may have left an unterminated last record.
        if stream.tell():
            stream.write("\n")
        emit(None, None, "started", None)
        extra_kw = {}
        if (
            on_publication is not None
            or on_spawn is not None
            or on_failure is not None
            or on_allocation is not None
            or on_stage_done is not None
            or on_task_event is not None
        ):
            sig = inspect.signature(dispatch)
            has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
            if on_publication is not None and ("on_publication" in sig.parameters or has_var_kw):
                extra_kw["on_publication"] = on_publication
            if on_spawn is not None and ("on_spawn" in sig.parameters or has_var_kw):
                extra_kw["on_spawn"] = on_spawn
            if on_failure is not None and ("on_failure" in sig.parameters or has_var_kw):
                extra_kw["on_failure"] = on_failure
            if on_allocation is not None and ("on_allocation" in sig.parameters or has_var_kw):
                extra_kw["on_allocation"] = on_allocation
            if on_stage_done is not None and ("on_stage_done" in sig.parameters or has_var_kw):
                extra_kw["on_stage_done"] = on_stage_done
            if on_task_event is not None and ("on_task_event" in sig.parameters or has_var_kw):
                extra_kw["on_task_event"] = on_task_event
        try:
            if quota_db is not None:
                guard = GcpQuota(functions, stages, quota_db, quota_wait)
                dispatch(stages, functions, cleanup, max_workers, emit, handoff, limits, guard, **extra_kw)
            elif handoff or limits or extra_kw:
                dispatch(stages, functions, cleanup, max_workers, emit, handoff, limits, **extra_kw)
            else:
                dispatch(stages, functions, cleanup, max_workers, emit)
        except BaseException:
            emit(None, None, "failed", None)
            raise
        emit(None, None, "simulated" if simulated else "completed", None)
