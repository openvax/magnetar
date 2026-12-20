"""Admission for independent subprocesses on one exclusively allocated worker."""

import json
import shutil
import subprocess
import time
from collections.abc import Callable
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path

GIB = 1 << 30


@dataclass(frozen=True)
class Task:
    run: Callable
    cpu: int
    ram: int
    scratch: int = 0
    transfers: int = 0
    vram: int = 0  # GiB on one exclusive device, zero for CPU work
    priority: int = 0


def snapshot(devices):
    """Sample this worker only. Never turn idle GPU percentages into capacity."""
    free = {}
    try:
        mem = dict(line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines())
        free["ram"] = int(mem["MemAvailable"].split()[0]) * 1024 // GIB
        group = Path("/sys/fs/cgroup")
        limit = (group / "memory.max").read_text().strip()
        if limit != "max":
            remaining = int(limit) - int((group / "memory.current").read_text())
            free["ram"] = min(free["ram"], max(0, remaining // GIB))
    except (OSError, KeyError, ValueError, IndexError):
        pass
    free["scratch"] = shutil.disk_usage(".").free // GIB
    if devices:
        try:
            rows = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
                text=True, timeout=5,
            )
            free["devices"] = {int(i): int(n) // 1024 for i, n in (line.split(",") for line in rows.splitlines())}
        except (OSError, subprocess.SubprocessError, ValueError):
            pass
    return free


def schedule(tasks, *, cpu, ram, scratch, devices, transfers, log, sample=snapshot, timeout=300):
    """Run a finite batch, drain on failure and keep device leases until subprocess exit.

    All quantities except CPU and transfer slots are GiB. Static capacity is
    a ceiling even when a task is still warming up. Missing observations can
    never increase the ceiling. Each batch belongs to exactly one worker.
    """
    capacity = {"cpu": cpu, "ram": ram, "scratch": scratch, "transfers": transfers}
    if any(type(n) is not int or n < 0 for n in (*capacity.values(), *devices.values())):
        raise ValueError("Invalid worker capacity")
    for name, task in tasks.items():
        if (
            any(type(n) is not int or n < 0 for n in (task.cpu, task.ram, task.scratch, task.transfers, task.vram))
            or min(task.ram, task.cpu) < 1
            or any(getattr(task, k) > v for k, v in capacity.items())
            or task.vram > max(devices.values(), default=0)
        ):
            raise ValueError(f"{name} exceeds worker capacity")
    pending = sorted(tasks, key=lambda k: (tasks[k].priority, bool(tasks[k].vram)), reverse=True)
    active = {}
    done = {}
    reasons = {}
    stalled = None

    def record(name, event, **fields):
        print(json.dumps(dict(task=name, at=time.time(), event=event, **fields)), file=log, flush=True)

    with ThreadPoolExecutor(max_workers=max(1, len(tasks))) as pool:
        while pending or active:
            for future in list(active):
                if future.done():
                    name, device = active.pop(future)
                    try:
                        done[name] = future.result()
                    except BaseException:
                        record(name, "failed", device=device)
                        raise
                    record(name, "released", device=device)
            if pending:
                free = sample(devices)
                available = {
                    k: min(v - sum(getattr(tasks[name], k) for name, _ in active.values()), free.get(k, v))
                    for k, v in capacity.items()
                }
                idle = {
                    i: min(v, free.get("devices", devices).get(i, 0))
                    for i, v in devices.items() if all(i != gpu for _, gpu in active.values())
                }
                for name in pending.copy():
                    task = tasks[name]
                    need = {k: getattr(task, k) for k in capacity}
                    device = next((i for i, v in idle.items() if v >= task.vram), None) if task.vram else None
                    blocked = [k for k, v in need.items() if available[k] < v]
                    if task.vram and device is None:
                        blocked.append("gpu")
                    if blocked:
                        if reasons.get(name) != blocked:
                            record(name, "wait", blocked=blocked, available=available, idle=idle)
                            reasons[name] = blocked
                        continue
                    for k, v in need.items():
                        available[k] -= v
                    if device is not None:
                        del idle[device]
                    record(name, "start", request=need, device=device, vram=task.vram, observed=free)
                    active[pool.submit(task.run, device)] = (name, device)
                    pending.remove(name)
            if active:
                stalled = None
                wait(active, timeout=2, return_when=FIRST_COMPLETED)
            elif pending:
                if stalled is None:
                    stalled = time.monotonic()
                if time.monotonic() - stalled >= timeout:
                    raise TimeoutError(f"Worker pressure blocked {pending} for {timeout}s")
                time.sleep(1)
    return done
