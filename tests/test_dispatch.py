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
