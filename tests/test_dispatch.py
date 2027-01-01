"""Offline checks for the standalone workflow scheduler."""

from concurrent.futures import Future

import pytest

from magnetar.dispatch import dispatch_ready
from magnetar.workflow import BackendRuntimeConfig


def test_no_barrier_and_scatter_limit():
    stages = {
        "slow": {},
        "fast": {"temp_outputs": ["temporary"]},
        "scatter": {"depends_on": ["fast"], "scatter_by": "chr", "scatter_items": ["1", "2"]},
        "join": {"depends_on": ["slow", "scatter"]},
    }
    events = []
    slow = Future()

    class Job:
        def __init__(self, key):
            self.key = key

        def spawn(self, *args):
            events.append((self.key, *args))
            if self.key == "slow":
                return slow
            if args == ("2",):
                assert "done1" in events
                slow.set_result({})
            done = Future()
            done.set_result({})
            return done

    def record(key, shard, state, receipt):
        if state == "completed":
            events.append("done" + (shard or key))

    dispatch_ready(stages, {key: Job(key) for key in stages}, lambda key: events.append("release" + key), 2, record)
    assert events.index(("scatter", "1")) < events.index("doneslow")
    assert events.index(("join",)) > max(events.index("doneslow"), events.index("done2"))
    assert events.count("releasefast") == 1
    assert events.index("releasefast") > events.index("done2")


@pytest.mark.parametrize("submission_error", [True, False])
def test_failure_drains_sibling_and_preserves_inputs(submission_error):
    stages = {
        "initial": {"temp_outputs": ["work"]},
        "sibling": {"depends_on": ["initial"]},
        "bad": {"depends_on": ["initial"]},
        "blocked": {"depends_on": ["bad"]},
    }
    drained = []

    class Handle:
        def __init__(self, key):
            self.key = key

        def spawn(self):
            assert self.key != "blocked"
            if submission_error and self.key == "bad":
                raise RuntimeError("submission")
            return self

        def done(self):
            return self.key != "sibling"

        def result(self):
            if self.key == "bad":
                raise RuntimeError("worker")
            drained.append(self.key)

    with pytest.raises(RuntimeError, match="submission" if submission_error else "worker"):
        dispatch_ready(stages, {k: Handle(k) for k in stages}, lambda _: pytest.fail("premature cleanup"))
    assert drained == ["initial", "sibling"]


@pytest.mark.parametrize("limit", [0, -1, True, "8"])
def test_reject_invalid_limits(limit):
    with pytest.raises(ValueError, match="max_workers"):
        BackendRuntimeConfig.from_dict({"max_workers": limit})


@pytest.mark.parametrize("delivery_error", [False, True])
def test_drain_verifies_deliveries_in_completion_order_without_launching_children(delivery_error):
    from types import SimpleNamespace

    stages = {"bad": {}, "slow": {}, "ready": {}, "child": {"depends_on": ["ready"]}}
    events = []
    checked = []

    class BoundedFuture(Future):
        def result(self, timeout=1):
            return super().result(timeout=timeout)

    handles = {key: BoundedFuture() for key in stages}
    handles["bad"].set_exception(RuntimeError("capacity"))
    handles["ready"].set_result({"elapsed_s": 45})

    def spawn(key):
        assert key != "child"
        return handles[key]

    def verify(key, shard, handle):
        assert handle is handles[key]
        checked.append(key)
        if key == "ready":
            handles["slow"].set_result({"elapsed_s": 100})
            if delivery_error:
                raise ValueError("missing artifact")

    jobs = {key: SimpleNamespace(spawn=lambda *args, key=key: spawn(key)) for key in stages}
    handoff = SimpleNamespace(inputs=lambda *args: {}, commit=verify)
    with pytest.raises(RuntimeError, match="capacity"):
        dispatch_ready(
            stages,
            jobs,
            None,
            3,
            lambda key, shard, state, result: events.append((key, state, result)),
            handoff,
        )
    assert checked == ["ready", "slow"]
    assert events[-3:] == [
        ("bad", "failed", None),
        ("ready", "failed", None) if delivery_error else ("ready", "completed", {"elapsed_s": 45}),
        ("slow", "completed", {"elapsed_s": 100}),
    ]


@pytest.mark.parametrize("count", [1, 4, 8])
@pytest.mark.parametrize("rna_early", [False, True])
def test_append_pending_jobs_after_delivery_without_resubmitting_active_siblings(count, rna_early):
    stages = {"normal": {}, "tumor": {}, "rna": {}}
    calls = []
    receipts = []
    rna = Future()
    if rna_early:
        rna.set_result({})

    class Handoff:
        def inputs(self, key, shard):
            return tuple(receipts)

        def commit(self, key, shard, handle):
            receipts.append(key)

    class Job:
        def __init__(self, key):
            self.key = key

        def spawn(self, inputs):
            calls.append(self.key)
            if self.key == "rna":
                return rna
            if self.key.startswith("call"):
                assert {"normal", "tumor"}.issubset(inputs)
                if not rna.done():
                    rna.set_result({})
            if self.key == "rank":
                assert len(inputs) == 3 + count and "rna" in inputs
            result = Future()
            result.set_result({})
            return result

    def extend(completed):
        assert completed == set(receipts)
        assert ("rna" in completed) == rna_early
        new = {f"call_{i}": {"depends_on": ["normal", "tumor"]} for i in range(count)}
        new["rank"] = {"depends_on": [*new, "rna"]}
        return new, {k: Job(k) for k in new}, count + 1

    dispatch_ready(
        stages, {k: Job(k) for k in stages}, None, 3, handoff=Handoff(),
        extend_after=(("normal", "tumor"), extend),
    )
    assert len(calls) == len(set(calls)) == 4 + count
    assert calls[-1] == receipts[-1] == "rank"


@pytest.mark.parametrize("failure", ["budget", "duplicate", "missing", "mismatch"])
def test_bad_replan_drains_rna_without_launching_pending_jobs(failure):
    calls, drained = [], []

    class Job:
        def __init__(self, key):
            self.key = key

        def spawn(self, inputs):
            calls.append(self.key)
            return self

        def done(self):
            return self.key != "rna"

        def result(self):
            drained.append(self.key)
            return {}

    class Handoff:
        def inputs(self, key, shard):
            return {}

        def commit(self, key, shard, handle):
            pass

    def extend(completed):
        if failure == "budget":
            raise ValueError("Budget exceeded")
        child = "dna" if failure == "duplicate" else "caller"
        parent = "missing" if failure == "missing" else "dna"
        return {child: {"depends_on": [parent]}}, {} if failure == "mismatch" else {child: Job(child)}, 2

    stages = {"dna": {}, "rna": {}}
    with pytest.raises(ValueError, match="Invalid dynamic|Budget exceeded"):
        dispatch_ready(
            stages, {k: Job(k) for k in stages}, None, 2, handoff=Handoff(),
            extend_after=(("dna",), extend),
        )
    assert drained == calls == ["dna", "rna"]
