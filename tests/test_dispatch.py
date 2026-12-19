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
