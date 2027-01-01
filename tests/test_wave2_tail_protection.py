"""Tests for v0.3.17 Wave 2 dead-boot same-shape retry and severus_and_cn tail-aware Wave 3 prewarming."""

from __future__ import annotations

from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace

import pytest

from magnetar.cloud_pipeline import runner, worker
from magnetar.placement import PlacementPool, PrewarmController, StockoutLedger


def _make_gpu_plan(
    *,
    machine: str,
    gpu: str = "H100",
    gpu_count: int = 2,
    region: str = "us-central1",
    zones: tuple[str, ...] = ("us-central1-a", "us-central1-b", "us-central1-c"),
    provisioning: str = "flex_start",
) -> dict:
    return {
        "ok": True,
        "worker": {
            "detached": False,
            "reuse": False,
            "on_finish": "delete",
            "lifetime": {"survives_launcher_loss": True, "termination_action": "DELETE"},
        },
        "candidates": [
            {
                "provider": "gcp",
                "project": "demo",
                "region": region,
                "zone": z,
                "machine": machine,
                "gpu": gpu,
                "gpu_count": gpu_count,
                "vcpus": 26 * gpu_count,
                "memory_gb": 234 * gpu_count,
                "boot_type": "pd-ssd",
                "boot_gb": 1000,
                "provisioning": provisioning,
                "worker_lifetime_seconds": 3600,
            }
            for z in zones
        ],
    }


def test_dead_boot_retries_multi_gpu_same_shape_once_avoiding_failed_zone_before_downgrade(tmp_path: Path):
    """A confirmed-deleted dead boot on 2x H100 demotes only the dead zone and retries 2x H100 once before 1x H100."""
    from runplz import WorkerBootError

    ledger = StockoutLedger(ttl_seconds=1800.0)
    plan_2x = _make_gpu_plan(machine="a3-highgpu-2g", gpu="H100", gpu_count=2)
    plan_1x = _make_gpu_plan(machine="a3-highgpu-1g", gpu="H100", gpu_count=1)
    fn_2x = SimpleNamespace(name="h100_2x", app=None)
    fn_1x = SimpleNamespace(name="h100_1x", app=None)

    pool = PlacementPool(
        [(fn_2x, plan_2x), (fn_1x, plan_1x)],
        tmp_path / "dead_boot_retry.jsonl",
        stockout_ledger=ledger,
    )
    # Simulate a popped primary 2x H100 that also had a stale warm future tracked.
    popped_fn, popped_plan = pool.remaining.pop(0)
    assert popped_fn is fn_2x
    stale_warm: Future = Future()
    stale_warm.set_result("dead-worker-1")
    pool.register_warm_future(fn_2x, stale_warm)
    pool.selected = "a3-highgpu-2g"
    pool._last_candidate = popped_plan["candidates"][0]
    pool._active_candidate = popped_plan["candidates"][0]
    pool._active_fn = fn_2x
    pool._active_plan = popped_plan
    pool._submitted = True

    # 1st dead boot in us-central1-a: retries 2x H100 once, demotes only us-central1-a, clears stale warm future.
    err1 = WorkerBootError("silent serial console", worker_released=True, reason="dead_boot_silent_serial")
    assert pool.retry_placement(err1) is True
    assert pool.has_warm_future(fn_2x) is False
    assert ledger.is_stocked_out(plan_2x["candidates"][0]) is False
    assert ledger.zone_preference_rank(plan_2x["candidates"][0]) == 2  # us-central1-a demoted
    assert ledger.zone_preference_rank(plan_2x["candidates"][1]) == 1  # us-central1-b preferred ahead of a
    assert pool.remaining[0][0] is fn_2x

    # 2nd dead boot on the same 2x H100 must NOT loop: immediately falls back to 1x H100.
    retry_fn, retry_plan = pool.remaining.pop(0)
    assert retry_fn is fn_2x
    pool.selected = "a3-highgpu-2g"
    pool._last_candidate = retry_plan["candidates"][1]
    pool._active_candidate = retry_plan["candidates"][1]
    pool._active_fn = fn_2x
    pool._active_plan = retry_plan
    pool._submitted = True

    err2 = WorkerBootError("second dead boot", worker_released=True, reason="dead_boot_silent_serial")
    assert pool.retry_placement(err2) is True
    assert ledger.zone_preference_rank(plan_2x["candidates"][1]) == 2  # us-central1-b also demoted
    assert [fn for fn, _ in pool.remaining] == [fn_1x]


def test_dead_boot_on_single_gpu_shape_advances_directly_to_fallback(tmp_path: Path):
    """Single-GPU dead boots do not trigger same-shape multi-GPU retry; they advance straight to the next candidate."""
    from runplz import WorkerBootError

    ledger = StockoutLedger(ttl_seconds=1800.0)
    plan_1x = _make_gpu_plan(machine="g4-standard-48", gpu="G4", gpu_count=1)
    plan_fb = _make_gpu_plan(machine="a3-highgpu-1g", gpu="H100", gpu_count=1)
    fn_1x = SimpleNamespace(name="g4_1x", app=None)
    fn_fb = SimpleNamespace(name="h100_1x", app=None)

    pool = PlacementPool(
        [(fn_1x, plan_1x), (fn_fb, plan_fb)],
        tmp_path / "dead_boot_1gpu.jsonl",
        stockout_ledger=ledger,
    )
    popped_fn, popped_plan = pool.remaining.pop(0)
    pool.selected = "g4-standard-48"
    pool._last_candidate = popped_plan["candidates"][0]
    pool._active_candidate = popped_plan["candidates"][0]
    pool._active_fn = popped_fn
    pool._active_plan = popped_plan
    pool._submitted = True

    err = WorkerBootError("boot failed", worker_released=True, reason="dead_boot_silent_serial")
    assert pool.retry_placement(err) is True
    assert [fn for fn, _ in pool.remaining] == [fn_fb]
    assert ledger.zone_preference_rank(plan_1x["candidates"][0]) == 2
    assert ledger.is_stocked_out(plan_1x["candidates"][0]) is False


def test_wave3_prewarm_waits_for_all_six_shards_to_reach_severus_and_cn():
    """Wave 3 prewarming stays gated until the slowest 6th shard enters severus_and_cn (~3-4.5m left)."""
    warmed: list[object] = []

    class _FakePool:
        def warm(self, fn):
            warmed.append(fn)
            fut: Future = Future()
            fut.set_result("warm-rank-vm")
            return fut

    pool = _FakePool()
    stages = {
        "normal": {"depends_on": []},
        "tumor": {"depends_on": []},
        "rna": {"depends_on": []},
    }
    functions: dict[str, object] = {}
    for i in range(6):
        sid = f"call_phase_shard_{i:02d}"
        stages[sid] = {"depends_on": ["normal", "tumor"]}
        functions[sid] = SimpleNamespace(name=sid, app=SimpleNamespace(worker_pool=pool))
    stages["rank_unified"] = {"depends_on": [*[f"call_phase_shard_{i:02d}" for i in range(6)], "rna"]}
    rank_fn = SimpleNamespace(name="rank_unified", app=SimpleNamespace(worker_pool=pool))
    functions["rank_unified"] = rank_fn

    ctrl = runner.build_cloud_prewarm_controller(None, stages, functions)
    assert isinstance(ctrl, PrewarmController)
    assert ctrl.lead_parent_min_seen["rank_unified"] == 6
    for i in range(6):
        assert "severus_and_cn" in ctrl.lead_task_triggers[f"call_phase_shard_{i:02d}"]

    # RNA + 5 fast shards publishing must NOT prematurely warm rank_unified while shard_00 lags in DeepSomatic.
    assert ctrl.on_publication("rna") == []
    for i in range(1, 6):
        assert ctrl.on_publication(f"call_phase_shard_{i:02d}") == []
    assert warmed == []

    # Earlier shard_00 tasks (e.g., deepsomatic) must NOT trigger rank_unified prewarm yet.
    assert ctrl.on_task_event("call_phase_shard_00", kind="admit", task="deepsomatic_shard_00") == []
    assert warmed == []

    # The instant lagging shard_00 enters severus_and_cn, rank_unified prewarms once.
    started = ctrl.on_task_event("call_phase_shard_00", kind="admit", task="severus_and_cn")
    assert [s for s, _ in started] == ["rank_unified"]
    assert warmed == [rank_fn]

    # Subsequent shard_00 publication does not double-warm.
    assert ctrl.on_publication("call_phase_shard_00") == []
    assert warmed == [rank_fn]


def test_worker_call_phase_shard_emits_severus_and_cn_telemetry_and_runner_uses_450s_idle():
    """Verify worker.py emits severus_and_cn admit/release telemetry and runner.py configures 450s prewarm idle grace."""
    import inspect

    worker_src = inspect.getsource(worker.call_phase_shard)
    assert 'emit_telemetry("admit", "severus_and_cn"' in worker_src
    assert 'emit_telemetry("release", "severus_and_cn")' in worker_src

    runner_src = inspect.getsource(runner.main)
    assert "idle_seconds=450" in runner_src


def test_prewarm_proven_sibling_stockout_marks_zone_and_uses_120s_cooldown(tmp_path: Path):
    """When a sibling shard already proved G4 available, a concurrent zone stockout uses 120s TTL (not 600s)."""
    from runplz import CapacityExhausted

    ledger = StockoutLedger(ttl_seconds=600.0)
    plan_g4 = _make_gpu_plan(
        machine="g4-standard-96",
        gpu="G4",
        gpu_count=2,
        region="us-central1",
        zones=("us-central1-b", "us-central1-c"),
        provisioning="flex_start",
    )
    cand_b = plan_g4["candidates"][0]
    cand_c = plan_g4["candidates"][1]
    ledger.mark_available(cand_b)
    assert ledger.is_proven_available(cand_b) is True

    class _FailOncePool:
        def warm(self, fn):
            fut: Future = Future()
            fut.set_exception(
                CapacityExhausted("g4-standard-96 unavailable in us-central1-b", attempts=1, waited_seconds=90.0)
            )
            return fut

    fn = SimpleNamespace(name="shard_01", app=SimpleNamespace(worker_pool=_FailOncePool()))
    placement_pool = PlacementPool([(fn, plan_g4)], tmp_path / "p.jsonl", stockout_ledger=ledger)
    ctrl = PrewarmController(
        None,
        {"normal": [("call_phase_shard_01", fn)]},
        stockout_ledger=ledger,
        placement_pools={"call_phase_shard_01": placement_pool},
    )
    ctrl.on_publication("normal")
    # Zone b is marked stocked out (rank 2) while neutral alternate zone c stays rank 1.
    assert ledger.zone_preference_rank(cand_b) == 2
    assert ledger.zone_preference_rank(cand_c) == 1
    # Regional stockout TTL is capped at 120s (not 600s) because a sibling shard proved G4 available.
    key = ledger._key(cand_b)
    _seen, entry_ttl = ledger._entries[key]
    assert entry_ttl == 120.0


@pytest.mark.parametrize("rna_last", [True, False])
@pytest.mark.parametrize("failed", [True, False])
def test_rank_can_overlap_indexed_rna_tail_only_after_all_parents(rna_last, failed):
    warmed = []
    shards = ["call_phase_shard_00", "call_phase_shard_01"]
    stages = {"rank_unified": {"depends_on": [*shards, "rna"]}}
    target = SimpleNamespace(name="rank_unified")
    pool = SimpleNamespace(warm=lambda fn: warmed.append(fn.name) or "rank-worker")
    ctrl = runner.build_cloud_prewarm_controller(pool, stages, {"rank_unified": target})
    assert ctrl is not None
    if failed:
        ctrl.on_failure("rna")
    assert ctrl.on_publication(shards[0]) == []
    assert ctrl.on_task_event("rna", kind="admit", task="align_rna") == []
    events = [("rna", "indexed_rna_quant"), (shards[1], "severus_and_cn")]
    if rna_last:
        events.reverse()
    for stage, task in events:
        assert warmed == []
        ctrl.on_task_event(stage, kind="admit", task=task)
    expected = [] if failed else ["rank_unified"]
    assert warmed == expected
    for stage, task in events:
        assert ctrl.on_task_event(stage, kind="release", task=task) == []
        assert ctrl.on_publication(stage, fields={"uploaded_bytes": 50 << 20}) == []
    assert warmed == expected


@pytest.mark.parametrize("other_child", [True, False])
def test_indexed_rna_does_not_warm_unrelated_or_single_shard_children(other_child):
    shards = ["call_phase_shard_00", "call_phase_shard_01"] if other_child else ["call_phase_shard_00"]
    stages = {"rank_unified": {"depends_on": [*shards, "rna"]}}
    if other_child:
        stages["qc"] = {"depends_on": ["rna"]}
    warmed = []
    pool = SimpleNamespace(warm=lambda fn: warmed.append(fn.name) or "worker")
    ctrl = runner.build_cloud_prewarm_controller(pool, stages, {k: SimpleNamespace(name=k) for k in stages})
    assert ctrl is not None
    for shard in shards:
        ctrl.on_publication(shard)
    assert ctrl.on_task_event("rna", kind="admit", task="indexed_rna_quant") == []
    assert warmed == []
    ctrl.on_publication("rna", fields={"uploaded_bytes": 50 << 20})
    assert set(warmed) == set(stages)


@pytest.mark.parametrize(
    "indexed,fusion_first,fail", [(True, True, False), (False, True, False), (True, False, False), (True, True, True)]
)
def test_rna_worker_signals_only_short_indexed_tail(tmp_path, monkeypatch, indexed, fusion_first, fail):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("MAGNETAR_PREBAKED_DIR", raising=False)
    Path("fusion.bam").touch()
    Path("transcripts.sfi" if indexed else "transcripts.fa").touch()
    events = []

    def simulate_command(cmd, *args):
        if cmd == "reset":
            Path("rna_quant_reads.fq").touch()
        else:
            assert cmd == "oarfish"
            assert events == ([("admit", "indexed_rna_quant")] if indexed and fusion_first else [])
            if fail:
                raise RuntimeError("quantification failed")
            Path("oarfish.quant").write_text("tname\tlen\tnum_reads\nENST000001.1\t1000\t50\n")

    # Exercise both legal completion orders deterministically.
    def ordered(expression, fusion):
        for fn in ((fusion, expression) if fusion_first else (expression, fusion)):
            fn()

    monkeypatch.setattr(worker, "parallel", ordered)
    monkeypatch.setattr(worker, "fusions", lambda *_: None)
    monkeypatch.setattr(worker, "ensure_bam_reset_fastq", lambda: "reset")
    monkeypatch.setattr(worker, "run", simulate_command)
    monkeypatch.setattr(worker, "emit_telemetry", lambda kind, task: events.append((kind, task)))
    genes = {"ENST000001.1": ("ENSG000001.1", "BRAF")}
    if fail:
        with pytest.raises(RuntimeError, match="quantification failed"):
            worker.quantify(tmp_path, genes, 224, quant_mode="oarfish-reads")
    else:
        worker.quantify(tmp_path, genes, 224, quant_mode="oarfish-reads")
        assert "BRAF" in Path("expression.tsv").read_text()
    assert events == ([(k, "indexed_rna_quant") for k in ("admit", "release")] if indexed and fusion_first else [])
    assert not Path("rna_quant_reads.fq").exists()


@pytest.mark.parametrize("fusion_first", [False, True])
@pytest.mark.parametrize("fail", ["", "quant", "fusion"])
def test_rna_reuse_skips_reset_signals_once_and_propagates_failure(tmp_path, monkeypatch, fusion_first, fail):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("MAGNETAR_PREBAKED_DIR", raising=False)
    Path("fusion.bam").touch()
    Path("transcripts.sfi").touch()
    reads = tmp_path / "primary.fq"
    reads.write_bytes(b"@a\nAA\n+\n!!\n")
    events = []

    def run_command(*cmd):
        assert cmd[0] == "oarfish" and cmd[cmd.index("--reads") + 1] == str(reads)
        assert Path(cmd[cmd.index("--index") + 1]) == Path("transcripts.sfi")
        assert events == [("admit", "indexed_rna_quant")]
        if fail == "quant":
            raise RuntimeError("quant")
        Path("oarfish.quant").write_text("tname\tlen\tnum_reads\nENST000001.1\t1000\t50\n")

    def fusion(*args):
        if fail == "fusion":
            raise RuntimeError("fusion")

    def both(expression, fusions):
        # Like the real pool, wait for both branches even on error.
        first, second = (fusions, expression) if fusion_first else (expression, fusions)
        try:
            first()
        finally:
            second()

    monkeypatch.setattr(worker, "parallel", both)
    monkeypatch.setattr(worker, "run", run_command)
    monkeypatch.setattr(worker, "fusions", fusion)
    monkeypatch.setattr(worker, "ensure_bam_reset_fastq", lambda: pytest.fail("Unexpected RNA BAM reset"))
    monkeypatch.setattr(worker, "emit_telemetry", lambda kind, task: events.append((kind, task)))
    genes = {"ENST000001.1": ("ENSG000001.1", "BRAF")}
    size = reads.stat().st_size
    if fail:
        with pytest.raises(RuntimeError, match=fail):
            worker.quantify(tmp_path, genes, 224, quant_fastq=reads)
    else:
        metrics = worker.quantify(tmp_path, genes, 224, quant_fastq=reads)
        assert metrics["bam_reset_s"] == 0 and metrics["reused_fastq_bytes"] == size
        assert "BRAF" in Path("expression.tsv").read_text()
    assert events == [(k, "indexed_rna_quant") for k in ("admit", "release")]
    assert not reads.exists()


@pytest.mark.parametrize("indexed", [True, False])
def test_rna_reuse_requires_nonempty_reads_and_index(tmp_path, monkeypatch, indexed):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("MAGNETAR_PREBAKED_DIR", raising=False)
    Path("transcripts.sfi" if indexed else "transcripts.fa").touch()
    Path("empty.fq").touch()
    with pytest.raises(ValueError, match="empty primary" if indexed else "indexed transcriptome"):
        worker.quantify(tmp_path, {}, 16, quant_fastq=Path("empty.fq"))
