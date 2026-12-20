"""Replay a pinned DAG and controlled host pressure without provisioning workers."""

import json
from collections import deque
from concurrent.futures import Future
from io import StringIO
from threading import Event

import pytest

from magnetar.admission import Task, schedule
from magnetar.dispatch import dispatch_ready, next_ready


def test_long_chain_has_priority_and_backfill_has_a_bound():
    events = []

    class Job:
        def __init__(self, key):
            self.key = key

        def spawn(self):
            events.append(self.key)
            future = Future()
            future.set_result({})
            return future

    stages = {
        "rna": {}, "tumor": {}, "normal": {}, "deepvariant": {"depends_on": ["normal"]},
        "deepsomatic": {"depends_on": ["normal", "tumor"]},
        "phase": {"depends_on": ["normal", "deepvariant", "tumor"]},
        "rank": {"depends_on": ["phase", "rna", "deepsomatic"]},
    }
    dispatch_ready(stages, {k: Job(k) for k in stages}, None, 2)
    assert events[0] == "normal"
    assert events[-1] == "rank"
    pool = {"small": {}, "big": {"resources": {"min_memory_gb": 8}}}
    queue = deque(["big", "small"])
    assert next_ready(queue, ["small"], pool, (8, 2, 8)) == "small"
    queue.append("small")
    assert next_ready(queue, ["small"], pool, (8, 2, 8), bypasses={"big": 4}) is None
    assert next_ready(queue, [], pool, (8, 2, 8), bypasses={"big": 4}) == "big"


def test_exclusive_gpu_through_prep_with_cpu_backfill():
    ready = Event()
    released = Event()
    log = StringIO()

    def producer(gpu):
        assert gpu == 0
        assert ready.wait(3)
        released.set()
        return 12

    def scoring(gpu):
        assert gpu == 0 and released.is_set()

    tasks = {
        "prepare": Task(producer, 2, 8, vram=8, priority=1),
        "score": Task(scoring, 2, 8, vram=8),
        "qc": Task(lambda gpu: ready.set(), 1, 2, transfers=1),
    }
    result = schedule(tasks, cpu=4, ram=16, scratch=8, devices={0: 12}, transfers=1, log=log,
                      sample=lambda _: {"devices": {0: 12}})
    assert result["prepare"] == 12
    events = [json.loads(row) for row in log.getvalue().splitlines()]
    assert [e["task"] for e in events if e["event"] == "start"] == ["prepare", "qc", "score"]
    assert any("gpu" in e.get("blocked", []) for e in events)


@pytest.mark.parametrize("resource", ["ram", "scratch", "devices"])
def test_pressure_blocks_admission(resource):
    def sample(_):
        return {resource: {0: 1} if resource == "devices" else 1}

    with pytest.raises(TimeoutError):
        schedule({"gpu": Task(lambda gpu: pytest.fail("overcommit"), 1, 2, scratch=2, vram=2)},
                 cpu=2, ram=4, scratch=4, devices={0: 4}, transfers=1, sample=sample, timeout=0, log=StringIO())


def test_failure_stops_waiting_work_and_drains():
    def fail(_):
        raise RuntimeError("producer")

    with pytest.raises(RuntimeError, match="producer"):
        schedule({"fail": Task(fail, 1, 1, transfers=1), "wait": Task(lambda _: pytest.fail(), 1, 1, transfers=1)},
                 cpu=4, ram=4, scratch=4, devices={}, transfers=1, sample=lambda _: {}, log=StringIO())
