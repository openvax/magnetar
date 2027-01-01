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

"""Layer 3 tests: 1,000-trial Monte Carlo, discrete-event drift simulator, and adversarial blowup proofing."""

from __future__ import annotations

import math
import random
from dataclasses import replace

import pytest

from magnetar.cloud import MachineOfferingSpec, gcp_machine_catalog
from magnetar.cloud_pipeline import sharding
from magnetar.topology import (
    BudgetExceededError,
    CandidatePlanSummary,
    CapacitySnapshot,
    DatasetProfile,
    NoFeasibleTopologyError,
    OptimizeMode,
    RegionOfferingCapacity,
    TopologyObjective,
    default_gcp_capacity_snapshot,
    extract_pareto_frontier,
    plan_optimal_topology,
    roofline_call_phase_shard_minutes,
    select_from_pareto_frontier,
)


def _simulate_cloud_execution(
    plan: CandidatePlanSummary,
    dataset: DatasetProfile,
    *,
    rng: random.Random,
    align_drift: float,
    call_drift: float,
    rank_drift: float,
    midrun_g4_stockout: bool,
    dead_boot_shard: bool,
) -> tuple[float, float]:
    """Pure-Python discrete-event simulator injecting model error, stragglers, and mid-run stockouts.

    Returns
    -------
    tuple[float, float]
        ``(simulated_actual_wall_minutes, simulated_actual_cost_usd)``.
    """
    catalog = {spec.name: spec for spec in gcp_machine_catalog()}

    # Wave 1: actual runtime with throughput drift (boot 2.2m + teardown 1.0m stays fixed).
    w1_dna_comp = max(0.5, (plan.wave1_dna_minutes - 2.2) * align_drift)
    w1_rna_comp = max(0.5, (plan.wave1_rna_minutes - 2.2) * align_drift) if dataset.effective_rna_gib > 0 else 0.0
    w1_dna_wall = 2.2 + w1_dna_comp
    w1_rna_wall = (2.2 + w1_rna_comp) if dataset.effective_rna_gib > 0 else 0.0
    w1_scale = (w1_dna_wall + 1.0) / max(plan.wave1_dna_minutes + 1.0, 1.0)
    w1_cost = plan.wave1_cost_usd * w1_scale

    # Wave 2: simulate each shard with straggler noise, optional mid-run G4->H100 stockout, and dead-boot retry.
    shards = sharding.whole_chromosome_shards(
        plan.wave2_shards,
        contig_lengths=dict(dataset.contig_lengths),
        contig_weights=dict(dataset.contig_weights),
    )
    tot_w = sum(s.estimated_weight for s in shards) or 1.0
    fracs = sorted((s.estimated_weight / tot_w for s in shards), reverse=True)

    slot_specs: list[tuple[str, MachineOfferingSpec, bool]] = []
    for assign in plan.wave2_assignments:
        for _ in range(assign.shard_count):
            mtype = assign.machine_type
            # Inject sudden mid-run stockout on half of planned G4-96 slots -> failover to a3-highgpu-2g.
            if midrun_g4_stockout and mtype == "g4-standard-96" and rng.random() < 0.5:
                mtype = "a3-highgpu-2g"
            slot_specs.append((assign.region, catalog[mtype], assign.region != "us-east1"))

    w2_max_wall = 0.0
    w2_cost = 0.0
    for idx, (frac, (_reg, spec, is_cross)) in enumerate(zip(fracs, slot_specs, strict=True)):
        straggler = 1.0 + rng.uniform(-0.15, 0.30)
        est = roofline_call_phase_shard_minutes(
            offering=spec,
            normal_shard_gib=dataset.effective_normal_gib * frac,
            tumor_shard_gib=dataset.effective_tumor_gib * frac,
            cross_region=is_cross,
            prewarmed=(w1_dna_wall >= 10.0),
            wgs_format=dataset.wgs_format,
        )
        sh_compute = est["compute_m"] * call_drift * straggler
        extra_boot = 3.0 if (dead_boot_shard and idx == 0) else 0.0
        sh_wall = est["boot_m"] + extra_boot + sh_compute
        sh_billed = 2.2 + extra_boot + sh_compute + 1.0
        w2_max_wall = max(w2_max_wall, sh_wall)
        w2_cost += (sh_billed / 60.0) * (float(spec.hourly_usd or 0.0) + 0.24)

    # Wave 3: actual runtime with rank_drift.
    w3_wall = 1.5 + max(1.0, (plan.wave3_minutes - 1.5) * rank_drift)
    w3_scale = (w3_wall + 1.0) / max(plan.wave3_minutes + 1.0, 1.0)
    w3_cost = plan.wave3_cost_usd * w3_scale

    wall = max(w1_dna_wall + w2_max_wall, w1_rna_wall) + w3_wall
    ctrl_cost = ((wall + 6.0) / 60.0) * 0.1573
    total_cost = w1_cost + w2_cost + w3_cost + plan.egress_cost_usd + ctrl_cost
    return wall, total_cost


def test_monte_carlo_1000_synthetic_worlds_zero_blowups():
    """Across 1,000 randomized synthetic workloads/stockouts/prices, enforce Pareto optimality and hard bounds."""
    rng = random.Random(20270101)
    modes: tuple[OptimizeMode, ...] = ("cost", "balanced", "speed")
    feasible_trials = 0

    for trial in range(1000):
        # Log-uniform DNA sizes from 0.8 GiB (tiny panel/smoke) to 250 GiB (deep WGS), RNA 0.5-90 GiB.
        dna_gib = math.exp(rng.uniform(math.log(0.8), math.log(250.0)))
        rna_gib = math.exp(rng.uniform(math.log(0.5), math.log(90.0))) if rng.random() > 0.15 else 0.0
        assay = "wes" if dna_gib < 14.0 else rng.choice(("hifi_wgs", "ont_wgs", "illumina_wgs"))
        n_contigs = rng.choice((1, 2, 6, 24, 24, 24))
        contigs = dict(list(sharding.GRCH38_CONTIG_LENGTHS.items())[:n_contigs])
        weights = {c: sharding.CALIBRATED_FUSED_SHARD_WEIGHTS[c] for c in contigs}

        ds = DatasetProfile(
            normal_dna_gib=round(dna_gib, 2),
            tumor_dna_gib=round(dna_gib * rng.uniform(0.85, 1.15), 2),
            rna_gib=round(rna_gib, 2),
            assay_kind=assay,
            contig_lengths=contigs,
            contig_weights=weights,
        )

        # Random availability, stockouts, Flex-Start waits, and pricing shocks (0.5x..2.5x).
        avail_ovr = {
            ("us-east1", "n2d-standard-224"): rng.randint(1, 10),
            ("us-east1", "c3-standard-176-lssd"): rng.randint(0, 6),
            ("us-east1", "n2d-standard-128"): rng.randint(2, 10),
            ("us-east1", "g4-standard-96"): rng.choice((0, 0, 0, 2, 4, 6)),
            ("us-east1", "g4-standard-48"): rng.choice((0, 0, 2, 4)),
            ("us-central1", "g4-standard-96"): rng.choice((0, 0, 2, 4, 6, 8, 12)),
            ("us-central1", "g4-standard-48"): rng.choice((0, 2, 4)),
            ("us-central1", "a3-highgpu-2g"): rng.choice((0, 2, 4, 6, 8)),
            ("us-central1", "a3-highgpu-1g"): rng.choice((0, 2, 4)),
            ("us-central1", "g2-standard-32"): rng.randint(1, 8),
        }
        wait_ovr = {
            ("us-east1", "g4-standard-96"): rng.choice((0.5, 2.0, 35.0)),
            ("us-central1", "g4-standard-96"): rng.choice((0.5, 1.0, 5.0, 20.0)),
            ("us-central1", "a3-highgpu-2g"): rng.choice((0.5, 2.0, 8.0)),
        }
        price_mult = rng.uniform(0.6, 2.2)
        cap = default_gcp_capacity_snapshot(
            available_overrides=avail_ovr,
            forecast_wait_overrides=wait_ovr,
            hourly_usd_overrides={
                "g4-standard-96": round(9.0 * price_mult, 2),
                "a3-highgpu-2g": round(14.0 * rng.uniform(0.7, 2.0), 2),
            },
        )
        mode = modes[trial % 3]
        limit_usd = rng.choice((None, None, 25.0, 60.0, 150.0))
        max_egress = rng.choice((512.0, 512.0, 100.0, 25.0))
        obj = TopologyObjective(
            mode=mode,
            budget_limit_usd=limit_usd,
            max_cross_region_gib=max_egress,
            allow_wave1_chunking=(trial % 2 == 0),
            wave1_timeout_minutes=240.0,
            wave2_timeout_minutes=120.0,
            wave3_timeout_minutes=180.0,
        )

        try:
            plan = plan_optimal_topology(ds, cap, obj)
        except (BudgetExceededError, NoFeasibleTopologyError):
            continue

        feasible_trials += 1
        sel = plan.selected
        frontier = plan.pareto_frontier
        assert sel in frontier, f"Trial {trial}: selected plan is not on Pareto frontier"

        # 1. Strict non-domination check against entire Pareto frontier
        for other in frontier:
            assert not (
                other.expected_cost_usd < sel.expected_cost_usd - 1e-6
                and other.wall_minutes < sel.wall_minutes - 1e-6
            )

        # 2. Hard anti-blowup bounds (far tighter than 10x!)
        min_cost = min(c.expected_cost_usd for c in frontier)
        min_wall = min(c.wall_minutes for c in frontier)
        if "envelope_relaxed_to_pareto" not in plan.guardrails_applied:
            assert sel.expected_cost_usd <= obj.resolved_max_cost_inflation() * min_cost + 0.05
            assert sel.wall_minutes <= obj.resolved_max_wall_slowdown() * min_wall + 0.05
        else:
            # Even when extreme pricing/speed spreads relax the tight envelope, NEVER anywhere near 10x!
            assert sel.expected_cost_usd <= 5.0 * min_cost + 1.0
            assert sel.wall_minutes <= 5.0 * min_wall + 1.0

        # 3. Hard operational caps
        assert 1 <= sel.wave1_chunks_per_dna <= obj.max_wave1_chunks_per_assay
        assert 1 <= sel.wave2_shards <= min(obj.max_wave2_shards, len(contigs))
        assert sel.total_vms <= obj.max_total_vms
        assert sel.egress_gib <= max_egress + 1e-6
        if limit_usd is not None:
            assert sel.worst_case_cost_usd <= limit_usd + 1e-6

    assert feasible_trials >= 650, f"Expected >=650 feasible Monte Carlo trials, got {feasible_trials}"


def test_monotonicity_across_budget_capacity_and_dataset_scale():
    """Tightening budget never increases cost; shrinking Blackwells never exceeds quota; growing DNA grows shards."""
    ds = DatasetProfile(normal_dna_gib=55.0, tumor_dna_gib=55.0, rna_gib=23.0)
    cap = default_gcp_capacity_snapshot(
        available_overrides={("us-east1", "n2d-standard-224"): 8, ("us-central1", "g4-standard-96"): 8}
    )

    # 1. Budget monotonicity
    prev_cost = math.inf
    for lim in (200.0, 60.0, 40.0, 35.0):
        p = plan_optimal_topology(ds, cap, TopologyObjective(mode="speed", budget_limit_usd=lim, allow_wave1_chunking=True))
        assert p.estimated_cost_usd <= prev_cost + 1e-6
        assert p.worst_case_cost_usd <= lim + 1e-6
        prev_cost = p.estimated_cost_usd

    # 2. Capacity adherence as Blackwells shrink 8 -> 4 -> 2 -> 0
    for avail_g4 in (8, 4, 2, 0):
        c_sub = default_gcp_capacity_snapshot(available_overrides={("us-central1", "g4-standard-96"): avail_g4})
        p = plan_optimal_topology(ds, c_sub, TopologyObjective(mode="balanced"))
        planned_g4 = sum(
            a.shard_count for a in p.selected.wave2_assignments if a.region == "us-central1" and a.machine_type == "g4-standard-96"
        )
        assert planned_g4 <= avail_g4

    # 3. Dataset scale monotonicity (2 GiB -> 20 GiB -> 60 GiB -> 160 GiB):
    # With DNA-only (no RNA critical-path cap), Wave 2 shards scale monotonically with dataset size;
    # with RNA + Wave 1 chunking enabled, total VMs and cost scale monotonically without runaway.
    cap_big = default_gcp_capacity_snapshot(
        available_overrides={("us-east1", "n2d-standard-224"): 10, ("us-central1", "g4-standard-96"): 12}
    )
    shard_seq_dna = []
    vm_seq_full = []
    for gib in (2.0, 20.0, 60.0, 160.0):
        d_dna = DatasetProfile(normal_dna_gib=gib, tumor_dna_gib=gib, rna_gib=0.0)
        p_dna = plan_optimal_topology(d_dna, cap_big, TopologyObjective(mode="balanced", allow_wave1_chunking=False))
        shard_seq_dna.append(p_dna.wave2_shards)
        d_full = DatasetProfile(normal_dna_gib=gib, tumor_dna_gib=gib, rna_gib=min(25.0, gib * 0.4))
        p_full = plan_optimal_topology(d_full, cap_big, TopologyObjective(mode="balanced", allow_wave1_chunking=True))
        vm_seq_full.append(p_full.selected.total_vms)
    assert shard_seq_dna[0] <= shard_seq_dna[1] <= shard_seq_dna[2] <= shard_seq_dna[3]
    assert shard_seq_dna[0] == 1 and shard_seq_dna[-1] >= 6
    assert vm_seq_full[0] <= vm_seq_full[1] <= vm_seq_full[2] <= vm_seq_full[3]


def test_discrete_event_drift_simulator_under_50pct_model_error_and_midrun_stockouts():
    """Under +/-50% throughput error, 30% mid-run G4 stockouts, and dead-boot retries, 99th-pct regret stays <2.0x."""
    rng = random.Random(424242)
    wall_regrets: list[float] = []
    cost_regrets: list[float] = []

    for _ in range(200):
        dna_gib = math.exp(rng.uniform(math.log(6.0), math.log(140.0)))
        rna_gib = math.exp(rng.uniform(math.log(3.0), math.log(40.0)))
        ds = DatasetProfile(normal_dna_gib=round(dna_gib, 1), tumor_dna_gib=round(dna_gib, 1), rna_gib=round(rna_gib, 1))
        cap = default_gcp_capacity_snapshot(
            available_overrides={
                ("us-east1", "n2d-standard-224"): 8,
                ("us-central1", "g4-standard-96"): rng.choice((4, 6, 8)),
                ("us-central1", "a3-highgpu-2g"): 8,
            }
        )
        plan = plan_optimal_topology(
            ds,
            cap,
            TopologyObjective(mode="balanced", allow_wave1_chunking=True, wave1_timeout_minutes=180.0),
        )
        # Adversarial world: +/-50% systematic throughput drift, 30% mid-run G4 stockout, 15% dead-boot retry!
        align_drift = rng.uniform(0.55, 1.50)
        call_drift = rng.uniform(0.55, 1.50)
        rank_drift = rng.uniform(0.60, 1.50)
        midrun_stockout = rng.random() < 0.30
        dead_boot = rng.random() < 0.15

        sim_seed = rng.randint(0, 1_000_000)
        actual_wall, actual_cost = _simulate_cloud_execution(
            plan.selected,
            ds,
            rng=random.Random(sim_seed),
            align_drift=align_drift,
            call_drift=call_drift,
            rank_drift=rank_drift,
            midrun_g4_stockout=midrun_stockout,
            dead_boot_shard=dead_boot,
        )

        # Evaluate hindsight oracle across every Pareto candidate under the exact same realized world!
        oracle_walls = []
        oracle_costs = []
        for cand in plan.pareto_frontier:
            cw, cc = _simulate_cloud_execution(
                cand,
                ds,
                rng=random.Random(sim_seed),
                align_drift=align_drift,
                call_drift=call_drift,
                rank_drift=rank_drift,
                midrun_g4_stockout=midrun_stockout,
                dead_boot_shard=dead_boot,
            )
            oracle_walls.append(cw)
            oracle_costs.append(cc)

        wall_regrets.append(actual_wall / min(oracle_walls))
        cost_regrets.append(actual_cost / min(oracle_costs))

    wall_regrets.sort()
    cost_regrets.sort()
    p99_wall = wall_regrets[int(0.99 * len(wall_regrets))]
    p99_cost = cost_regrets[int(0.99 * len(cost_regrets))]
    assert p99_wall < 2.0, f"99th-pct simulated wall regret too high: {p99_wall:.2f}x"
    assert p99_cost < 2.1, f"99th-pct simulated cost regret too high: {p99_cost:.2f}x"
    assert max(wall_regrets) < 2.5
    assert max(cost_regrets) < 2.4


def test_degenerate_and_adversarial_inputs_fail_loudly_or_clamp_safely():
    """Malformed, NaN/inf, absurdly huge, zero-capacity, and unpriced inputs fail loudly with clear errors."""
    with pytest.raises(ValueError):
        DatasetProfile(normal_dna_gib=math.nan, tumor_dna_gib=50.0)
    with pytest.raises(ValueError):
        DatasetProfile(normal_dna_gib=math.inf, tumor_dna_gib=50.0)
    with pytest.raises(ValueError):
        DatasetProfile(normal_dna_gib=-5.0, tumor_dna_gib=50.0)
    with pytest.raises(ValueError):
        DatasetProfile(normal_dna_gib=0.0, tumor_dna_gib=0.0, rna_gib=0.0)
    with pytest.raises(ValueError):
        DatasetProfile(normal_dna_gib=100_000.0, tumor_dna_gib=100_000.0)  # >50 TiB typo guard
    with pytest.raises(ValueError):
        DatasetProfile(normal_dna_gib=10.0, tumor_dna_gib=10.0, contig_lengths={})
    with pytest.raises(ValueError):
        DatasetProfile(normal_dna_gib=10.0, tumor_dna_gib=10.0, genome_fraction=1.5)
    with pytest.raises(ValueError):
        TopologyObjective(mode="balanced", max_wave2_shards=0)
    with pytest.raises(ValueError):
        TopologyObjective(mode="balanced", budget_limit_usd=-1.0)
    with pytest.raises(ValueError):
        RegionOfferingCapacity(
            region="us-central1",
            offering=MachineOfferingSpec("mystery-gpu", 16, 64, gpu="G4", gpu_count=1, hourly_usd=None),
            available_instances=4,
        )

    ds = DatasetProfile(normal_dna_gib=55.0, tumor_dna_gib=55.0, rna_gib=23.0)
    # Zero GPUs anywhere -> NoFeasibleTopologyError
    zero_gpu_cap = default_gcp_capacity_snapshot(
        available_overrides={
            ("us-east1", "g4-standard-96"): 0,
            ("us-east1", "g4-standard-48"): 0,
            ("us-east1", "g2-standard-32"): 0,
            ("us-central1", "g4-standard-96"): 0,
            ("us-central1", "g4-standard-48"): 0,
            ("us-central1", "a3-highgpu-2g"): 0,
            ("us-central1", "a3-highgpu-1g"): 0,
            ("us-central1", "g2-standard-32"): 0,
        }
    )
    with pytest.raises(NoFeasibleTopologyError):
        plan_optimal_topology(ds, zero_gpu_cap)

    # Zero home CPUs -> NoFeasibleTopologyError
    zero_cpu_cap = CapacitySnapshot(
        offerings=tuple(o for o in default_gcp_capacity_snapshot().offerings if o.offering.gpu is not None)
    )
    with pytest.raises(NoFeasibleTopologyError):
        plan_optimal_topology(ds, zero_cpu_cap)

    # Fallback unknown sizes refuse multi-VM Wave 1 chunking and record guardrail!
    ds_fallback = DatasetProfile(normal_dna_gib=55.0, tumor_dna_gib=55.0, rna_gib=23.0, size_source="fallback_default")
    p_fb = plan_optimal_topology(
        ds_fallback,
        default_gcp_capacity_snapshot(available_overrides={("us-east1", "n2d-standard-224"): 8}),
        TopologyObjective(mode="speed", allow_wave1_chunking=True),
    )
    assert p_fb.wave1_chunks_per_dna == 1
    assert "size_source:fallback_default" in p_fb.guardrails_applied

    # Direct Pareto extractor & selector sanity check with synthetic dominated candidates.
    base = p_fb.selected
    dominated = replace(
        base,
        expected_cost_usd=base.expected_cost_usd + 10.0,
        wall_minutes=base.wall_minutes + 10.0,
    )
    pf = extract_pareto_frontier([dominated, base])
    assert pf == (base,)
    picked, _ = select_from_pareto_frontier(pf, TopologyObjective(mode="balanced"))
    assert picked == base
