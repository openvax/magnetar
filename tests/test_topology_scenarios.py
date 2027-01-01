# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Layer 2 tests: canonical clinical, stockout, quota, budget, egress, and CLI planning scenarios."""

from __future__ import annotations

import pytest

from magnetar.cloud_pipeline import remote, runner, sharding
from magnetar.topology import (
    BudgetExceededError,
    DatasetProfile,
    NoFeasibleTopologyError,
    TopologyObjective,
    default_gcp_capacity_snapshot,
    evaluate_topology_candidate,
    format_topology_plan_table,
    plan_optimal_topology,
)


def _colo829_dataset() -> DatasetProfile:
    return DatasetProfile(
        normal_dna_gib=55.0,
        tumor_dna_gib=55.0,
        rna_gib=13_592_276_300 / (1 << 30),
        assay_kind="hifi_wgs",
    )


def test_chr20_smoke_picks_single_shard_single_align():
    """Tiny chr20 smoke run (~2 GiB) must NOT spawn 6 GPU shards."""
    chr20_only = {"chr20": sharding.GRCH38_CONTIG_LENGTHS["chr20"]}
    ds = DatasetProfile(
        normal_dna_gib=55.0,
        tumor_dna_gib=55.0,
        rna_gib=23.0,
        genome_fraction=chr20_only["chr20"] / sum(sharding.GRCH38_CONTIG_LENGTHS.values()),
        contig_lengths=chr20_only,
        contig_weights={"chr20": 6.44},
    )
    cap = default_gcp_capacity_snapshot()
    plan = plan_optimal_topology(ds, cap, TopologyObjective(mode="balanced", allow_wave1_chunking=True))
    assert plan.wave1_chunks_per_dna == 1
    assert plan.wave2_shards == 1
    assert plan.selected.total_vms == 5  # 3 W1 + 1 W2 + 1 W3
    assert plan.estimated_cost_usd < 8.0


def test_wes_picks_single_shard_not_six_gpus():
    """Typical paired WES (4 + 4 GiB) stays at S=1 in cost & balanced; deep WES (8 + 8 GiB) stays <=3 (never 6)."""
    ds_typical = DatasetProfile(
        normal_dna_gib=4.0,
        tumor_dna_gib=4.0,
        rna_gib=4.0,
        assay_kind="wes",
    )
    ds_deep = DatasetProfile(
        normal_dna_gib=8.0,
        tumor_dna_gib=8.0,
        rna_gib=6.0,
        assay_kind="wes",
    )
    cap = default_gcp_capacity_snapshot()
    for mode in ("cost", "balanced"):
        plan = plan_optimal_topology(ds_typical, cap, TopologyObjective(mode=mode, allow_wave1_chunking=True))
        assert plan.wave1_chunks_per_dna == 1
        assert plan.wave2_shards <= 2, (mode, plan.selected)
        if mode == "cost":
            assert plan.wave2_shards == 1
        assert plan.estimated_cost_usd < 8.0

    p_deep_cost = plan_optimal_topology(ds_deep, cap, TopologyObjective(mode="cost", allow_wave1_chunking=True))
    p_deep_bal = plan_optimal_topology(ds_deep, cap, TopologyObjective(mode="balanced", allow_wave1_chunking=True))
    assert p_deep_cost.wave2_shards == 1
    assert p_deep_bal.wave2_shards <= 3
    assert p_deep_bal.estimated_cost_usd < 10.0


def test_colo829_40x_abundant_blackwell_modes():
    """On COLO829 40x WGS with abundant Blackwells, cost <= balanced <= speed in cost and speed <= balanced <= cost in wall."""
    ds = _colo829_dataset()
    cap = default_gcp_capacity_snapshot(
        available_overrides={
            ("us-east1", "n2d-standard-224"): 8,
            ("us-central1", "g4-standard-96"): 8,
            ("us-central1", "g4-standard-48"): 4,
        }
    )
    p_cost = plan_optimal_topology(ds, cap, TopologyObjective(mode="cost", allow_wave1_chunking=True))
    p_bal = plan_optimal_topology(ds, cap, TopologyObjective(mode="balanced", allow_wave1_chunking=True))
    p_spd = plan_optimal_topology(ds, cap, TopologyObjective(mode="speed", allow_wave1_chunking=True))

    assert p_cost.estimated_cost_usd <= p_bal.estimated_cost_usd <= p_spd.estimated_cost_usd
    assert p_spd.estimated_wall_minutes <= p_bal.estimated_wall_minutes <= p_cost.estimated_wall_minutes
    # Balanced uses Blackwell G4-96 and breaks <60m under ~$36.
    assert any(a.machine_type == "g4-standard-96" for a in p_bal.selected.wave2_assignments)
    assert p_bal.estimated_wall_minutes < 58.0
    assert p_bal.estimated_cost_usd < 36.0
    # Speed & balanced with Wave 1 chunking hit the ~47.7m RNA critical-path floor (<50m), beating cost mode (~69m).
    assert p_spd.wave1_chunks_per_dna >= 2
    assert p_spd.estimated_wall_minutes < 50.0
    assert p_spd.estimated_wall_minutes <= p_bal.estimated_wall_minutes < p_cost.estimated_wall_minutes


def test_partial_blackwell_stockout_beats_r27b_mixed_spillover():
    """Exact r27b stockout: with 4 G4-96 free, planner picks 4x G4-96 instead of spilling to 2x G4-96 + 4x 2-H100."""
    ds = _colo829_dataset()
    cap = default_gcp_capacity_snapshot(
        available_overrides={
            ("us-central1", "g4-standard-96"): 4,
            ("us-central1", "g4-standard-48"): 2,
            ("us-central1", "a3-highgpu-2g"): 6,
        }
    )
    plan = plan_optimal_topology(ds, cap, TopologyObjective(mode="balanced"))
    assert plan.wave2_shards == 4
    assert len(plan.selected.wave2_assignments) == 1
    assert plan.selected.wave2_assignments[0].machine_type == "g4-standard-96"
    assert plan.selected.wave2_assignments[0].shard_count == 4

    # Confirm 4x G4-96 strictly dominates the hardcoded 6-shard r27b mixed spillover on BOTH wall and cost!
    by_key = {(o.region, o.offering.name): o for o in cap.offerings}
    mixed_r27b = evaluate_topology_candidate(
        ds,
        wave1_cap=by_key[("us-east1", "n2d-standard-224")],
        wave1_chunks_per_dna=1,
        wave2_caps_and_counts=(
            (by_key[("us-central1", "g4-standard-96")], 2),
            (by_key[("us-central1", "a3-highgpu-2g")], 4),
        ),
        wave3_cap=by_key[("us-central1", "g4-standard-48")],
        objective=TopologyObjective(mode="balanced"),
        capacity=cap,
    )
    assert plan.estimated_wall_minutes < mixed_r27b.wall_minutes
    assert plan.estimated_cost_usd < mixed_r27b.expected_cost_usd - 5.0


def test_single_region_g4_stockout_spills_to_alternate_g4_region_before_h100():
    """Exact r29 stockout: when us-central1 G4=0 but us-east5 G4=6, pick us-east5 G4 over us-central1 H100."""
    ds = _colo829_dataset()
    cap = default_gcp_capacity_snapshot(
        home_region="us-east1",
        remote_regions=("us-central1", "us-east5"),
        available_overrides={
            ("us-central1", "g4-standard-96"): 0,
            ("us-central1", "g4-standard-48"): 0,
            ("us-central1", "a3-highgpu-2g"): 6,
            ("us-central1", "a3-highgpu-1g"): 4,
            ("us-east5", "g4-standard-96"): 6,
            ("us-east5", "g4-standard-48"): 4,
        },
    )
    plan = plan_optimal_topology(ds, cap, TopologyObjective(mode="balanced"))
    assert all(a.region == "us-east5" and a.machine_type == "g4-standard-96" for a in plan.selected.wave2_assignments)
    assert plan.selected.wave3_region == "us-east5"
    assert plan.selected.wave3_machine == "g4-standard-48"


def test_global_g4_stockout_falls_back_cleanly_to_h100_within_quota():
    """When G4 is unavailable everywhere, falls back cleanly to a3-highgpu-2g respecting regional GPU quota."""
    ds = _colo829_dataset()
    cap = default_gcp_capacity_snapshot(
        available_overrides={
            ("us-east1", "g4-standard-96"): 0,
            ("us-east1", "g4-standard-48"): 0,
            ("us-central1", "g4-standard-96"): 0,
            ("us-central1", "g4-standard-48"): 0,
            ("us-central1", "a3-highgpu-2g"): 8,
            ("us-central1", "a3-highgpu-1g"): 4,
            ("us-east1", "g2-standard-32"): 0,
            ("us-central1", "g2-standard-32"): 0,
        },
        regional_gpu_limits={("us-central1", "H100"): 12},
    )
    plan = plan_optimal_topology(ds, cap, TopologyObjective(mode="balanced"))
    used_h100 = sum(a.shard_count * a.gpu_count for a in plan.selected.wave2_assignments if a.gpu == "H100")
    assert used_h100 <= 12
    assert all(a.gpu == "H100" for a in plan.selected.wave2_assignments)


def test_deep_120x_wgs_scales_up_without_timeout():
    """Deep 120x WGS (160 + 160 GiB DNA) scales up both N_align and S to avoid timeout or 10x slowdown."""
    ds = DatasetProfile(
        normal_dna_gib=160.0,
        tumor_dna_gib=160.0,
        rna_gib=13_592_276_300 / (1 << 30),  # Hold RNA constant as DNA depth triples.
        assay_kind="hifi_wgs",
    )
    cap = default_gcp_capacity_snapshot(
        available_overrides={
            ("us-east1", "n2d-standard-224"): 10,
            ("us-central1", "g4-standard-96"): 12,
            ("us-central1", "g4-standard-48"): 4,
        }
    )
    plan = plan_optimal_topology(
        ds,
        cap,
        TopologyObjective(mode="balanced", allow_wave1_chunking=True, max_total_vms=24),
    )
    assert plan.wave1_chunks_per_dna >= 2
    assert plan.wave2_shards >= 6
    assert plan.estimated_wall_minutes < 95.0
    assert plan.selected.total_vms <= 24


def test_tight_budget_steps_down_pareto_and_impossible_budget_raises_budget_exceeded():
    """Tight --limit-usd degrades along Pareto frontier; impossible budget raises BudgetExceededError loudly."""
    ds = _colo829_dataset()
    cap = default_gcp_capacity_snapshot()
    # Unconstrained speed plan vs tight budget
    p_unconstrained = plan_optimal_topology(ds, cap, TopologyObjective(mode="speed", allow_wave1_chunking=True))
    tight_limit = round(p_unconstrained.pareto_frontier[0].worst_case_cost_usd + 1.0, 2)
    p_tight = plan_optimal_topology(
        ds,
        cap,
        TopologyObjective(mode="speed", budget_limit_usd=tight_limit, allow_wave1_chunking=True),
    )
    assert p_tight.worst_case_cost_usd <= tight_limit + 1e-6

    with pytest.raises(BudgetExceededError) as exc_info:
        plan_optimal_topology(ds, cap, TopologyObjective(mode="balanced", budget_limit_usd=5.0))
    assert exc_info.value.budget_limit_usd == 5.0
    assert exc_info.value.min_feasible_cost_usd > 5.0


def test_cpu_quota_caps_wave1_alignment_chunks_and_serializes_gracefully():
    """Regional vCPU cap prevents Wave 1 over-chunking and never crashes when only 2 n2d-224 slots exist."""
    ds = _colo829_dataset()
    cap = default_gcp_capacity_snapshot(
        regional_vcpu_limits={"us-east1": 512},  # fits at most 2x n2d-224 or 4x n2d-128
    )
    plan = plan_optimal_topology(ds, cap, TopologyObjective(mode="speed", allow_wave1_chunking=True))
    w1_vcpus = (
        (plan.wave1_chunks_per_dna * 2 + 1)
        * next(o.offering.vcpus for o in cap.offerings if o.region == "us-east1" and o.offering.name == plan.selected.wave1_machine)
    )
    if plan.wave1_chunks_per_dna > 1:
        assert w1_vcpus <= 512


def test_strict_egress_cap_prevents_cross_region_spillover():
    """A tight max_cross_region_gib keeps Wave 2/3 in the home region rather than violating egress."""
    ds = _colo829_dataset()
    cap = default_gcp_capacity_snapshot(
        available_overrides={
            ("us-east1", "g4-standard-96"): 4,
            ("us-east1", "g4-standard-48"): 2,
            ("us-central1", "g4-standard-96"): 6,
        },
        forecast_wait_overrides={
            ("us-east1", "g4-standard-96"): 1.0,
            ("us-east1", "g4-standard-48"): 1.0,
        },
    )
    plan = plan_optimal_topology(ds, cap, TopologyObjective(mode="balanced", max_cross_region_gib=5.0))
    assert plan.selected.egress_gib <= 5.0
    assert all(a.region == "us-east1" for a in plan.selected.wave2_assignments)
    assert plan.selected.wave3_region == "us-east1"


def test_rna_heavy_cohort_does_not_overspend_on_wave2_gpus():
    """When RNA alignment dominates the critical path (120 GiB RNA vs 10 GiB DNA), don't waste 6 GPUs on Wave 2."""
    ds = DatasetProfile(
        normal_dna_gib=10.0,
        tumor_dna_gib=10.0,
        rna_gib=120.0,
        assay_kind="hifi_wgs",
    )
    cap = default_gcp_capacity_snapshot()
    with pytest.raises(NoFeasibleTopologyError, match="timeout"):
        plan_optimal_topology(ds, cap, TopologyObjective(mode="balanced", wave1_timeout_minutes=240.0))
    plan = plan_optimal_topology(ds, cap, TopologyObjective(mode="balanced", wave1_timeout_minutes=360.0))
    assert plan.selected.bottleneck_wave == "wave1_rna"
    assert plan.wave2_shards == 1


def test_explicit_user_somatic_shards_override_and_target_minutes():
    """Explicit fixed_wave2_shards overrides dynamic S; target_minutes picks cheapest Pareto plan meeting target."""
    ds = _colo829_dataset()
    cap = default_gcp_capacity_snapshot()
    pinned = plan_optimal_topology(ds, cap, TopologyObjective(mode="balanced", fixed_wave2_shards=3))
    assert pinned.wave2_shards == 3
    assert "fixed_wave2_shards:3" in pinned.guardrails_applied

    targeted = plan_optimal_topology(ds, cap, TopologyObjective(mode="balanced", target_minutes=55.0))
    assert targeted.estimated_wall_minutes <= 55.0 or any("unachievable" in g for g in targeted.guardrails_applied)


def test_resolve_execution_profile_backward_compat_and_dynamic_dispatch():
    """Static resolve_execution_profile('auto') keeps ('ultra', 6); passing sizes/capacity adapts dynamically."""
    assert runner.resolve_execution_profile("auto") == ("ultra", 6)
    assert runner.resolve_execution_profile("auto", somatic_shards=4) == ("ultra", 4)
    assert runner.resolve_execution_profile("auto", subset_contigs="chr20") == ("ultra", 1)

    # Small WES sizes -> dynamically shrinks shards below 6!
    prof_wes, shards_wes = runner.resolve_execution_profile(
        "auto",
        input_sizes_bytes={"normal": 8 << 30, "tumor": 8 << 30, "rna": 6 << 30},
        optimize="cost",
    )
    assert prof_wes == "ultra"
    assert shards_wes == 1

    # Partial Blackwell stockout (4 G4-96) -> dynamically picks S=4!
    cap_4g4 = default_gcp_capacity_snapshot(
        available_overrides={("us-central1", "g4-standard-96"): 4, ("us-central1", "a3-highgpu-2g"): 6}
    )
    prof_4, shards_4 = runner.resolve_execution_profile(
        "auto",
        input_sizes_bytes={"normal": 55 << 30, "tumor": 55 << 30, "rna": 13_592_276_300},
        capacity=cap_4g4,
        optimize="balanced",
    )
    assert prof_4 == "ultra"
    assert shards_4 == 4


def test_cli_parsers_accept_and_forward_optimize_flag():
    """--optimize {speed,balanced,cost} parses on cloud run & launch, forwards to remote cmd, and formats cleanly."""
    r_args = runner.build_parser().parse_args(["plan", "--directory", ".", "--optimize", "cost"])
    assert r_args.optimize == "cost"

    l_args = remote.build_parser().parse_args(
        [
            "--manifest", "benchmarks/colo829-gdc-v49.yaml",
            "--project", "p",
            "--subnet", "s",
            "--storage", "gs://b/p",
            "--optimize", "speed",
        ]
    )
    assert l_args.optimize == "speed"
    cmd = remote.build_cloud_workflow_command(l_args)
    assert "--optimize speed" in cmd

    # Default balanced omits redundant --optimize flag to keep remote command concise.
    l_def = remote.build_parser().parse_args(
        ["--manifest", "benchmarks/colo829-gdc-v49.yaml", "--project", "p", "--subnet", "s", "--storage", "gs://b/p"]
    )
    assert l_def.optimize == "balanced"
    assert "--optimize" not in remote.build_cloud_workflow_command(l_def)

    plan = plan_optimal_topology(_colo829_dataset(), default_gcp_capacity_snapshot())
    rendered = format_topology_plan_table(plan)
    assert "Topology plan (balanced):" in rendered
    assert "Pareto frontier:" in rendered
    assert "*" in rendered
