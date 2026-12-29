"""Regression tests for Wave 2 zone rotation, 1-GPU H100/G4 shard fallback, and quota cooldown (v0.2.70)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from examples.colo829 import benchmark, worker
from magnetar.placement import PlacementPool, StockoutLedger


def test_rotate_zones_for_shard_spreads_six_shards_evenly_across_zones():
    args = SimpleNamespace(
        project="proj",
        subnet="home-sub",
        h100_subnet="central-sub",
        zone="us-east1-b",
        accelerator="auto",
        preferred_gpu="G4",
        pipeline_profile="ultra",
        g4_provisioning="flex_start",
        h100_provisioning="flex_start",
        internal_ssh=True,
    )
    home_first = []
    central_first = []
    for i in range(6):
        sites = benchmark.gcp_sites_for_stage(f"call_phase_shard_{i:02d}", args)
        assert [s.region for s in sites] == ["us-east1", "us-central1"]
        home_first.append(sites[0].zones[0])
        central_first.append(sites[1].zones[0])
        # A100-only overflow zone us-central1-f always stays last
        assert sites[1].zones[-1] == "us-central1-f"

    assert home_first == ["us-east1-b", "us-east1-c", "us-east1-d", "us-east1-b", "us-east1-c", "us-east1-d"]
    assert central_first == [
        "us-central1-a",
        "us-central1-b",
        "us-central1-c",
        "us-central1-a",
        "us-central1-b",
        "us-central1-c",
    ]


def test_call_phase_shard_unlocks_1gpu_g4_and_h100_fallbacks_with_safe_caller_plans():
    args = SimpleNamespace(
        project="proj",
        subnet="home-sub",
        h100_subnet="central-sub",
        zone="us-east1-b",
        accelerator="auto",
        preferred_gpu="G4",
        pipeline_profile="ultra",
        g4_provisioning="flex_start",
        h100_provisioning="flex_start",
        internal_ssh=True,
    )
    prof = benchmark.fast_stage_profile("call_phase_shard_00", preferred_gpu="G4", pipeline_profile="ultra")
    cands, _ = benchmark.resolve_gcp_candidates(
        prof,
        benchmark.gcp_sites_for_stage("call_phase_shard_00", args),
        max_per_family=benchmark.stage_max_per_family("call_phase_shard_00", "ultra"),
    )
    top3 = [(c.offering.name, c.site.region) for c in cands[:3]]
    assert top3 == [
        ("g4-standard-96", "us-east1"),
        ("g4-standard-96", "us-central1"),
        ("a3-highgpu-2g", "us-central1"),
    ]
    machines = {c.offering.name for c in cands}
    assert {"g4-standard-48", "a3-highgpu-1g", "g2-standard-48", "a2-highgpu-4g"} <= machines
    assert "g4-standard-192" not in machines

    # Verify worker caller_plan handles 1xH100 (a3-highgpu-1g) and 1xG4 (g4-standard-48) sharded cleanly
    h100_1g = worker.caller_plan("deepsomatic", 1, 234, 1, gpu="H100", cpus=26, sharded=True, cpu_threads_cap=17)
    assert h100_1g["streams_per_gpu"] == 2
    assert h100_1g["container_gib"] == 190
    assert h100_1g["cpu_threads_per_stream"] == 8

    g4_1g = worker.caller_plan("deepsomatic", 1, 180, 1, gpu="G4", cpus=48, sharded=True, cpu_threads_cap=32)
    assert g4_1g["streams_per_gpu"] == 2
    assert g4_1g["container_gib"] == 136

    a100_2g = worker.caller_plan("deepvariant", 2, 340, 1, gpu="A100-80GB", cpus=24, sharded=True)
    assert a100_2g["cpu_threads_per_stream"] == 10
    assert a100_2g["container_gib"] == 276

    # Non-sharded 1xH100 remains rejected
    with pytest.raises(ValueError, match="Unsupported COLO829 caller shape"):
        worker.caller_plan("deepsomatic", 1, 234, 2, gpu="H100", cpus=26, sharded=False)


def test_quota_insert_rejection_uses_short_cooldown_instead_of_30min_blacklist(tmp_path):
    ledger = StockoutLedger(ttl_seconds=1800.0)
    cand_a100 = {"provider": "gcp", "project": "p", "region": "us-east1", "machine": "a2-highgpu-4g", "gpu": "A100", "gpu_count": 4, "provisioning": "on_demand"}
    cand_l4 = {"provider": "gcp", "project": "p", "region": "us-east1", "machine": "g2-standard-48", "gpu": "L4", "gpu_count": 4, "provisioning": "on_demand"}

    def _plan(c):
        return {
            "ok": True,
            "candidates": [c],
            "worker": {
                "detached": False,
                "reuse": False,
                "on_finish": "delete",
                "lifetime": {"survives_launcher_loss": True, "termination_action": "DELETE"},
            },
        }

    pool = PlacementPool(
        [(object(), _plan(cand_a100)), (object(), _plan(cand_l4))],
        tmp_path / "placement.jsonl",
        stockout_ledger=ledger,
    )
    pool._last_candidate = cand_a100
    pool.remaining.pop(0)

    exc = RuntimeError("ProvisioningError: Quota 'NVIDIA_A100_GPUS' exceeded. Limit: 16.0 in region us-east1.")
    assert pool.retry_placement(exc) is True
    assert ledger.is_stocked_out(cand_a100) is True
    # Entry expires after 60s cooldown rather than persisting for 1800s
    with ledger._lock:
        _seen, ttl = ledger._entries[ledger._key(cand_a100)]
    assert ttl == 60.0
