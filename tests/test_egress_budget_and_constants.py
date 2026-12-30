"""Tests for configurable CloudExecutionPolicy, 3-tier CrossRegionEgressBudget, and constants hygiene (#327)."""

from __future__ import annotations

import json
from argparse import Namespace
from types import SimpleNamespace

import pytest

from magnetar import (
    DEFAULT_CROSS_REGION_OUTPUT_BYTES,
    DEFAULT_CROSS_REGION_RATE_USD_PER_GIB,
    DEFAULT_MAX_CROSS_REGION_RUN_BYTES,
    GCP_BOOT_DISK_HOURLY_USD,
    GCP_FAMILY_ZONES,
    GCP_HOURLY_USD,
    GCP_REGION_ZONES,
    GRCH37_CONTIG_LENGTHS,
    GRCH38_CONTIG_LENGTHS,
    MAX_CROSS_REGION_STAGE_BYTES,
    CloudExecutionPolicy,
    CrossRegionEgressBudget,
    scheduler,
)
from magnetar import genomics_interpretation as gi
from magnetar.cloud_pipeline import pins, remote, runner, worker
from magnetar.locality import Flow, Locality, Route, Site
from magnetar.placement import PlacementPool

GIB = 1 << 30


def test_cloud_execution_policy_derived_caps_and_env_overrides():
    default = CloudExecutionPolicy()
    assert default.max_cross_region_stage_bytes == MAX_CROSS_REGION_STAGE_BYTES == 256 * GIB
    assert default.cross_region_output_allowance_bytes == DEFAULT_CROSS_REGION_OUTPUT_BYTES == 10 * GIB
    assert default.effective_max_stage_total_bytes == 266 * GIB
    assert default.effective_max_stage_usd == 5.32
    assert default.max_cross_region_run_bytes == DEFAULT_MAX_CROSS_REGION_RUN_BYTES == 512 * GIB
    assert default.effective_max_run_usd == 10.24

    custom = CloudExecutionPolicy.from_env(
        env={
            "MAGNETAR_MAX_CROSS_REGION_STAGE_GIB": "100",
            "MAGNETAR_MAX_CROSS_REGION_RUN_GIB": "300",
            "MAGNETAR_CROSS_REGION_RATE_USD_PER_GIB": "0.05",
        }
    )
    assert custom.max_cross_region_stage_bytes == 100 * GIB
    assert custom.max_cross_region_run_bytes == 300 * GIB
    assert custom.effective_max_stage_usd == 5.5
    assert custom.effective_max_run_usd == 15.0

    # Explicit CLI override takes precedence over env var.
    overridden = CloudExecutionPolicy.from_env(
        env={"MAGNETAR_MAX_CROSS_REGION_RUN_GIB": "300"},
        max_cross_region_run_gib=128.0,
    )
    assert overridden.max_cross_region_run_bytes == 128 * GIB
    assert overridden.effective_max_run_usd == 2.56

    with pytest.raises(ValueError, match="nonnegative"):
        CloudExecutionPolicy.from_env(env={"MAGNETAR_MAX_CROSS_REGION_RUN_GIB": "-5"})


def test_cross_region_egress_budget_three_tier_graceful_degradation():
    policy = CloudExecutionPolicy(
        max_cross_region_stage_bytes=80 * GIB,
        cross_region_output_allowance_bytes=10 * GIB,
        max_cross_region_run_bytes=100 * GIB,
        cross_region_rate_usd_per_gib=0.02,
        soft_pressure_ratio=0.70,
        home_only_ratio=0.95,
    )
    budget = CrossRegionEgressBudget(policy)
    assert budget.tier == "normal"

    # Tier 1 (<70%): compact shards reserve cleanly across cumulative stages.
    d1, tok1 = budget.reserve("shard_00", 35 * GIB, 0.70, has_home_fallback=True, estimated_compute_benefit_usd=2.25)
    assert d1.allowed and tok1 is not None and budget.tier == "normal"
    d2, tok2 = budget.reserve("shard_01", 35 * GIB, 0.70, has_home_fallback=True, estimated_compute_benefit_usd=2.25)
    assert d2.allowed and tok2 is not None and budget.tier == "conserve"

    # Tier 2 (70%-95%, 30 GiB remaining): bulky (>50% remaining = >15 GiB) or low-benefit stage degrades to home.
    bulky = budget.evaluate("rank_unified", 20 * GIB, 0.40, has_home_fallback=True, estimated_compute_benefit_usd=1.0)
    assert not bulky.allowed and bulky.tier == "conserve" and "headroom" in bulky.reason

    low_benefit = budget.evaluate("rank_unified", 10 * GIB, 0.20, has_home_fallback=True, estimated_compute_benefit_usd=0.10)
    assert not low_benefit.allowed and low_benefit.tier == "conserve" and "compute benefit" in low_benefit.reason

    # Compact high-value shard (<=50% remaining, high compute benefit) still succeeds in Tier 2.
    d3, tok3 = budget.reserve("shard_02", 14 * GIB, 0.28, has_home_fallback=True, estimated_compute_benefit_usd=2.25)
    assert d3.allowed and tok3 is not None

    # Push into Tier 3 (>=95%: 95 GiB / 100 GiB).
    d4, tok4 = budget.reserve("shard_03", 11 * GIB, 0.22, has_home_fallback=False, estimated_compute_benefit_usd=2.25)
    assert d4.allowed and tok4 is not None and budget.tier == "home_only"

    # Tier 3 (>=95%): stage with home fallback gracefully degrades to home instead of spending last headroom.
    d5, tok5 = budget.reserve("shard_04", 2 * GIB, 0.04, has_home_fallback=True, estimated_compute_benefit_usd=2.25)
    assert not d5.allowed and tok5 is None and d5.tier == "home_only" and "home region" in d5.reason

    # Local zero-egress transfer is always allowed even in home_only tier.
    local_d = budget.evaluate("shard_04", 0, 0.0, has_home_fallback=True)
    assert local_d.allowed and local_d.reason == "local data"

    # Remote-only stage (no home fallback) exceeding the hard 100% cap fails loudly.
    over_d = budget.evaluate("shard_05", 10 * GIB, 0.20, has_home_fallback=False)
    assert not over_d.allowed and "no home-region fallback" in over_d.reason

    # Pre-allocation stockout release returns egress headroom cleanly.
    assert budget.release(tok4) is True
    assert budget.tier == "conserve"
    summary = budget.summary()
    assert summary["used_bytes"] == 84 * GIB
    assert len(summary["degradations"]) == 1


def _fake_pool_plan(region: str, zone: str, machine: str, gpu: str = "G4", gpus: int = 2) -> dict:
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
                "zone": zone,
                "machine": machine,
                "gpu": gpu,
                "gpu_count": gpus,
                "vcpus": 96,
                "memory_gb": 360,
                "boot_type": "hyperdisk-balanced",
                "boot_gb": 1000,
                "provisioning": "flex_start",
            }
        ],
    }


def test_placement_pool_gracefully_degrades_to_home_when_run_egress_budget_fills(tmp_path, monkeypatch):
    quota = pytest.importorskip("runplz.quota")
    rp = pytest.importorskip("runplz", minversion="5.10.0")

    home = Site("gcp", "us-east1")
    remote_site = Site("gcp", "us-central1")
    policy = CloudExecutionPolicy(
        max_cross_region_stage_bytes=60 * GIB,
        cross_region_output_allowance_bytes=10 * GIB,
        max_cross_region_run_bytes=70 * GIB,
        cross_region_rate_usd_per_gib=DEFAULT_CROSS_REGION_RATE_USD_PER_GIB,
    )
    egress = CrossRegionEgressBudget(policy)
    locality = Locality(
        (home, remote_site),
        (Route(home, remote_site, 0.02), Route(remote_site, home, 0.02)),
        policy.effective_max_stage_total_bytes,
        policy.effective_max_stage_usd,
    )
    launched: list[tuple[str, str]] = []

    def make_pool(stage_name: str, *, include_home: bool = True) -> PlacementPool:
        choices = []
        if include_home:
            home_plan = _fake_pool_plan("us-east1", "us-east1-b", "g4-standard-96")
            choices.append((SimpleNamespace(spawn=lambda *a, s=stage_name, **kw: launched.append((s, "us-east1"))), home_plan))
        rem_plan = _fake_pool_plan("us-central1", "us-central1-b", "g4-standard-96")
        choices.append((SimpleNamespace(spawn=lambda *a, s=stage_name, **kw: launched.append((s, "us-central1"))), rem_plan))
        return PlacementPool(
            choices,
            tmp_path / f"{stage_name}.jsonl",
            locality=locality,
            flows=lambda b: (Flow(home, b["size"]), Flow(home, 10 * GIB, "write")),
            egress_budget=egress,
            stage_name=stage_name,
            estimated_spillover_benefit_usd=2.25,
        )

    # First shard: home exhausted -> spills cleanly to us-central1 (claims 60 GiB of 70 GiB = 85.7%, Tier 2).
    monkeypatch.setattr(quota, "snapshot", lambda cand: cand["region"])
    monkeypatch.setattr(quota, "assess", lambda cand, snap, **kw: {"status": "fits" if snap == "us-central1" else "exhausted"})
    p0 = make_pool("call_phase_shard_00")
    p0.spawn({"size": 50 * GIB})
    assert launched == [("call_phase_shard_00", "us-central1")]
    # Normal completion releases compute reservation only; spent cross-region egress remains accounted for!
    p0.release_reservation()
    assert egress.summary()["used_bytes"] == 60 * GIB

    # Second shard: only 10 GiB remains, so 60 GiB remote transfer degrades cleanly to home (us-east1)!
    monkeypatch.setattr(quota, "assess", lambda cand, snap, **kw: {"status": "fits"})
    p1 = make_pool("call_phase_shard_01")
    p1.spawn({"size": 50 * GIB})
    assert launched[-1] == ("call_phase_shard_01", "us-east1")
    events_p1 = [json.loads(line)["event"] for line in (tmp_path / "call_phase_shard_01.jsonl").read_text().splitlines()]
    assert any("degrading to home region" in ev for ev in events_p1)

    # Remote-only stage (no home fallback) past the hard cap fails early and loudly before quota calls.
    p_remote_only = make_pool("call_phase_shard_02", include_home=False)
    with pytest.raises(RuntimeError, match="cross-region egress budget"):
        p_remote_only.spawn({"size": 50 * GIB})

    # Pre-allocation stockout DOES release the reserved egress bytes cleanly.
    p0_stockout = make_pool("call_phase_shard_03")
    fresh_egress = CrossRegionEgressBudget(policy)
    p0_stockout.egress_budget = fresh_egress
    monkeypatch.setattr(quota, "assess", lambda cand, snap, **kw: {"status": "fits" if snap == "us-central1" else "exhausted"})
    p0_stockout.spawn({"size": 20 * GIB})
    assert fresh_egress.summary()["used_bytes"] == 30 * GIB
    p0_stockout.retry_placement(rp.CapacityExhausted("stockout", attempts=1, waited_seconds=0))
    assert fresh_egress.summary()["used_bytes"] == 0


def test_host_memory_reserve_gib_derives_cleanly_across_machine_sizes():
    assert worker.host_memory_reserve_gib(180, sharded=True) == 44
    assert worker.host_memory_reserve_gib(192, sharded=True) == 44
    assert worker.host_memory_reserve_gib(234, sharded=True) == 44
    assert worker.host_memory_reserve_gib(360, sharded=True) == 64
    assert worker.host_memory_reserve_gib(416, sharded=False) == 64
    assert worker.host_memory_reserve_gib(128, sharded=True) == 32
    assert worker.host_memory_reserve_gib(64, sharded=True) == 16
    with pytest.raises(ValueError, match="positive"):
        worker.host_memory_reserve_gib(0)


def test_constants_single_source_of_truth_and_removed_legacy_names():
    # Runner SHAPES derives hourly pricing directly from public GCP_HOURLY_USD.
    assert GCP_BOOT_DISK_HOURLY_USD == 0.24
    assert "us-east1" in GCP_REGION_ZONES
    assert "g4-standard" in GCP_FAMILY_ZONES
    for machine, (_cpu, _ram, _gpu, _n, hourly) in runner.SHAPES.items():
        assert hourly == GCP_HOURLY_USD[machine], machine

    # Scheduler chromosome balancing reuses sharding.GRCH38_CONTIG_LENGTHS / GRCH37_CONTIG_LENGTHS.
    grch38_shards = scheduler.balance_chromosomes_into_shards(4, genome_build="GRCh38")
    assert {c for shard in grch38_shards for c in shard} == set(GRCH38_CONTIG_LENGTHS)
    grch37_shards = scheduler.balance_chromosomes_into_shards(4, genome_build="GRCh37")
    assert {c for shard in grch37_shards for c in shard} == set(GRCH37_CONTIG_LENGTHS)

    # New clear names exist; old opaque/dead constants are gone.
    assert pins.MAX_EVIDENCE_PAYLOAD_BYTES == 8 * GIB
    assert not hasattr(pins, "MAX_BYTES")
    assert worker.PARABRICKS_IMAGE.startswith("nvcr.io/nvidia/clara/clara-parabricks:")
    assert worker.PARABRICKS_IMAGE_DIGEST.startswith("sha256:")
    assert not hasattr(worker, "IMAGE")
    assert not hasattr(worker, "IMAGE_DIGEST")
    assert not hasattr(worker, "HOST_RESERVE_GIB")
    assert not hasattr(runner, "REMOTE_LIMIT")
    assert not hasattr(runner, "MEASURED_IMAGE")
    assert not hasattr(runner, "MEASURED_PEAK_GIB")
    assert not hasattr(gi, "_SBS96_INDEX")
    assert not hasattr(scheduler, "_GRCH38_CHROM_LENGTHS")
    assert not hasattr(scheduler, "_GRCH37_CHROM_LENGTHS")


def test_max_cross_region_gib_cli_option_and_remote_forwarding():
    run_args = runner.build_parser().parse_args(["plan", "--directory", ".", "--max-cross-region-gib", "250"])
    assert run_args.max_cross_region_gib == 250.0

    launch_args = remote.build_parser().parse_args([
        "--manifest", "m.yaml",
        "--project", "p",
        "--subnet", "s",
        "--storage", "gs://b/p",
        "--max-cross-region-gib", "250",
    ])
    assert launch_args.max_cross_region_gib == 250.0
    cmd = remote.build_cloud_workflow_command(launch_args)
    assert "--max-cross-region-gib 250.0" in cmd

    # Default omits flag so CloudExecutionPolicy env/default governs cleanly.
    default_args = Namespace(
        mode="full", manifest="m.yaml", project="p", subnet="s", storage="gs://b/p",
        zone="us-east1-b", pipeline_profile="auto", accelerator="auto", limit_usd=200.0,
        prior_usd=0.0, provisioning="auto", somatic_shards=None, remote_subnet=None,
        scratch_storage=None, baked_env=None, native_image=None, native_image_id=None,
        fixture_receipt=None, rna_antigen_subset=False, retain_rna_subset=False,
        subset_contigs=None, worker_ssh="internal", max_cross_region_gib=None,
    )
    assert "--max-cross-region-gib" not in remote.build_cloud_workflow_command(default_args)
