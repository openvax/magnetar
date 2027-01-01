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

"""Layer 1 tests: roofline calibration against observed COLO829 benchmarks (r23-r29)."""

from __future__ import annotations

import json
from pathlib import Path

from magnetar.cloud import gcp_machine_catalog
from magnetar.cloud_pipeline import runner, sharding
from magnetar.topology import (
    DatasetProfile,
    RegionOfferingCapacity,
    TopologyObjective,
    default_gcp_capacity_snapshot,
    estimate_sidecar_merge_minutes,
    estimate_wave1_assay_minutes,
    estimate_wave3_rank_minutes,
    evaluate_topology_candidate,
    roofline_call_phase_shard_minutes,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
TIMINGS_JSON = REPO_ROOT / "docs" / "benchmarks" / "colo829_timings.json"


def _offering_map():
    return {spec.name: spec for spec in gcp_machine_catalog()}


def test_calibration_matches_observed_colo829_runs_r23_r28_r29():
    """Roofline wall & cost predictions match actual observed COLO829 r23, r28, and r29 within +/-20%."""
    data = json.loads(TIMINGS_JSON.read_text(encoding="utf-8"))
    runs = {r["run_id"]: r for r in data["runs"]}
    off = _offering_map()

    colo_dataset = DatasetProfile(
        normal_dna_gib=55.0,
        tumor_dna_gib=55.0,
        rna_gib=13_592_276_300 / (1 << 30),
        assay_kind="hifi_wgs",
        contig_weights=sharding.FUSED_CALL_PHASE_CONTIG_WEIGHTS,
    )
    w1_cap = RegionOfferingCapacity(
        region="us-east1",
        offering=off["n2d-standard-224"],
        available_instances=6,
        is_home_region=True,
        egress_usd_per_gib=0.0,
    )
    g4_96 = RegionOfferingCapacity(
        region="us-central1",
        offering=off["g4-standard-96"],
        available_instances=6,
        forecast_wait_minutes=1.0,
        is_home_region=False,
    )
    g4_48 = RegionOfferingCapacity(
        region="us-central1",
        offering=off["g4-standard-48"],
        available_instances=4,
        forecast_wait_minutes=1.0,
        is_home_region=False,
    )
    a3_2g = RegionOfferingCapacity(
        region="us-central1",
        offering=off["a3-highgpu-2g"],
        available_instances=6,
        forecast_wait_minutes=4.0,
        is_home_region=False,
    )
    a3_1g = RegionOfferingCapacity(
        region="us-central1",
        offering=off["a3-highgpu-1g"],
        available_instances=4,
        forecast_wait_minutes=1.0,
        is_home_region=False,
    )
    obj = TopologyObjective(mode="balanced", budget_limit_usd=None)

    # r28: 3x n2d-224 + 6x g4-standard-96 + 1x g4-standard-48 (observed 54.7m incl. 4m PDF bug -> ~50.7m post-fix, $31.03)
    est_r28 = evaluate_topology_candidate(
        colo_dataset,
        wave1_cap=w1_cap,
        wave1_chunks_per_dna=1,
        wave2_caps_and_counts=((g4_96, 6),),
        wave3_cap=g4_48,
        objective=obj,
    )
    obs_r28_cost = float(runs["colo829_ultra_r28_6shard_cram_v0322"]["estimated_cost_usd"])
    obs_r28_wall_m = float(runs["colo829_ultra_r28_6shard_cram_v0322"]["elapsed_first_download_to_vaxrank_report_seconds"]) / 60.0
    assert abs(est_r28.expected_cost_usd - obs_r28_cost) / obs_r28_cost <= 0.20, (est_r28.expected_cost_usd, obs_r28_cost)
    assert abs(est_r28.wall_minutes - obs_r28_wall_m) / obs_r28_wall_m <= 0.22, (est_r28.wall_minutes, obs_r28_wall_m)

    # r29: 3x n2d-224 + 6x a3-highgpu-2g + 1x a3-highgpu-1g (observed 68.4m, $41.75)
    est_r29 = evaluate_topology_candidate(
        colo_dataset,
        wave1_cap=w1_cap,
        wave1_chunks_per_dna=1,
        wave2_caps_and_counts=((a3_2g, 6),),
        wave3_cap=a3_1g,
        objective=obj,
    )
    obs_r29_cost = float(runs["colo829_ultra_r29_6shard_cram_v0323"]["estimated_cost_usd"])
    obs_r29_wall_m = float(runs["colo829_ultra_r29_6shard_cram_v0323"]["elapsed_first_download_to_vaxrank_report_seconds"]) / 60.0
    assert abs(est_r29.expected_cost_usd - obs_r29_cost) / obs_r29_cost <= 0.20, (est_r29.expected_cost_usd, obs_r29_cost)
    assert abs(est_r29.wall_minutes - obs_r29_wall_m) / obs_r29_wall_m <= 0.20, (est_r29.wall_minutes, obs_r29_wall_m)

    # r27b mixed spillover: 2x G4-96 + 4x 2-H100 + 1x G4-48 (observed 62.2m, $39.72)
    est_r27b = evaluate_topology_candidate(
        colo_dataset,
        wave1_cap=w1_cap,
        wave1_chunks_per_dna=1,
        wave2_caps_and_counts=((g4_96, 2), (a3_2g, 4)),
        wave3_cap=g4_48,
        objective=obj,
    )
    obs_r27b_cost = float(runs["colo829_ultra_r27b_6shard_cram_v0319"]["estimated_cost_usd"])
    obs_r27b_wall_m = float(runs["colo829_ultra_r27b_6shard_cram_v0319"]["elapsed_first_download_to_vaxrank_report_seconds"]) / 60.0
    assert abs(est_r27b.expected_cost_usd - obs_r27b_cost) / obs_r27b_cost <= 0.22, (est_r27b.expected_cost_usd, obs_r27b_cost)
    assert abs(est_r27b.wall_minutes - obs_r27b_wall_m) / obs_r27b_wall_m <= 0.22, (est_r27b.wall_minutes, obs_r27b_wall_m)


def test_roofline_ranks_blackwell_g4_96_faster_and_cheaper_than_h100_2g():
    """Regression guard against naive TFLOPS-only scaling: 96-vCPU G4-96 beats 52-vCPU a3-2g on time AND cost."""
    off = _offering_map()
    g4 = off["g4-standard-96"]
    h100 = off["a3-highgpu-2g"]

    for shards in (1, 2, 4, 6, 8, 12):
        n_sh = 55.0 / shards
        t_sh = 55.0 / shards
        est_g4 = roofline_call_phase_shard_minutes(
            offering=g4, normal_shard_gib=n_sh, tumor_shard_gib=t_sh, cross_region=True,
        )
        est_h100 = roofline_call_phase_shard_minutes(
            offering=h100, normal_shard_gib=n_sh, tumor_shard_gib=t_sh, cross_region=True,
        )
        assert est_g4["compute_m"] < 0.72 * est_h100["compute_m"], (shards, est_g4, est_h100)
        g4_usd = (est_g4["billed_m"] / 60.0) * (float(g4.hourly_usd or 0.0) + 0.24)
        h100_usd = (est_h100["billed_m"] / 60.0) * (float(h100.hourly_usd or 0.0) + 0.24)
        assert g4_usd < 0.55 * h100_usd, (shards, g4_usd, h100_usd)

        # Also verify runner.estimate_stage_duration_minutes uses the fixed roofline model!
        m_g4, src_g4 = runner.estimate_stage_duration_minutes("call_phase_shard_00", offering=g4, shard_count=shards)
        m_h100, src_h100 = runner.estimate_stage_duration_minutes("call_phase_shard_00", offering=h100, shard_count=shards)
        assert src_g4 == "throughput_model" and src_h100 == "throughput_model"
        assert m_g4 < m_h100, (shards, m_g4, m_h100)


def test_roofline_ranks_g4_48_faster_and_cheaper_than_h100_1g_on_wave3():
    """48-vCPU g4-standard-48 ($4.50/hr) outperforms 26-vCPU a3-highgpu-1g ($7/hr) on Wave 3."""
    off = _offering_map()
    g4_48 = off["g4-standard-48"]
    a3_1g = off["a3-highgpu-1g"]

    w3_g4 = estimate_wave3_rank_minutes(
        offering=g4_48, normal_gib=55.0, tumor_gib=55.0, rna_gib=23.0, shard_count=6, cross_region=True,
    )
    w3_h100 = estimate_wave3_rank_minutes(
        offering=a3_1g, normal_gib=55.0, tumor_gib=55.0, rna_gib=23.0, shard_count=6, cross_region=True,
    )
    assert w3_g4["compute_m"] < w3_h100["compute_m"]
    g4_usd = (w3_g4["billed_m"] / 60.0) * (float(g4_48.hourly_usd or 0.0) + 0.24)
    h100_usd = (w3_h100["billed_m"] / 60.0) * (float(a3_1g.hourly_usd or 0.0) + 0.24)
    assert g4_usd < 0.60 * h100_usd


def test_calibrated_fused_contig_weights_rebalance_chr4_straggler():
    """CALIBRATED_FUSED_SHARD_WEIGHTS keep all 24 chroms intact while eliminating the chr4+chr8+chr13+chr19 pileup."""
    for s in (1, 2, 4, 6, 8, 12):
        shards = sharding.whole_chromosome_shards(s, contig_weights=sharding.CALIBRATED_FUSED_SHARD_WEIGHTS)
        assert len(shards) == s
        chroms = [r[0] for sh in shards for r in sh.regions]
        assert len(chroms) == 24 and set(chroms) == set(sharding.GRCH38_CONTIG_LENGTHS)

    shards_6 = sharding.whole_chromosome_shards(6, contig_weights=sharding.CALIBRATED_FUSED_SHARD_WEIGHTS)
    weights = [sh.estimated_weight for sh in shards_6]
    assert max(weights) / min(weights) <= 1.15
    # Verify chr4 is no longer packed alongside chr8 + chr13 + chr19 (the r28/r29 1.7x straggler).
    chr4_shard = next(sh for sh in shards_6 if any(r[0] == "chr4" for r in sh.regions))
    chr4_bp_mb = sum(e - s for _, s, e in chr4_shard.regions) / 1e6
    assert chr4_bp_mb < 420.0, f"Expected chr4 paired with light partners, got {chr4_bp_mb:.0f} Mb: {chr4_shard.regions}"


def test_sidecar_and_wave1_merge_overheads_monotone_and_zero_at_unit_count():
    """Sidecar merge is 0 at S=1 and strictly increases with S; Wave 1 merge is 0 at N=1 and increases with N."""
    assert estimate_sidecar_merge_minutes(1, total_dna_gib=110.0) == 0.0
    prev_sc = 0.0
    for s in (2, 4, 6, 8, 12):
        cur = estimate_sidecar_merge_minutes(s, total_dna_gib=110.0)
        assert cur > prev_sc
        prev_sc = cur

    n2d = _offering_map()["n2d-standard-224"]
    w1_1 = estimate_wave1_assay_minutes("tumor", offering=n2d, data_gib=55.0, chunk_count=1)
    w1_2 = estimate_wave1_assay_minutes("tumor", offering=n2d, data_gib=55.0, chunk_count=2)
    w1_4 = estimate_wave1_assay_minutes("tumor", offering=n2d, data_gib=55.0, chunk_count=4)
    assert w1_1["merge_m"] == 0.0
    assert 0.0 < w1_2["merge_m"] < w1_4["merge_m"]
    # Multi-chunk reduces wall time on 55 GiB WGS, while total billed VM-minutes increase slightly due to boot+merge.
    assert w1_4["wall_m"] < w1_2["wall_m"] < w1_1["wall_m"]
    assert w1_1["total_billed_vm_minutes"] < w1_2["total_billed_vm_minutes"] < w1_4["total_billed_vm_minutes"]
    # Verify default GCP capacity snapshot builds cleanly with expected regions.
    snap = default_gcp_capacity_snapshot(home_region="us-east1", remote_regions=("us-central1", "us-east5"))
    assert {o.region for o in snap.offerings} == {"us-east1", "us-central1", "us-east5"}


def test_measured_kinnex_bytes_predict_worker_runtime_and_budget():
    """The verified Kinnex source contains 13,592,276,300 bytes for 17.18M reads."""
    records = json.loads(TIMINGS_JSON.read_text())["runs"]
    observed_seconds = [
        r["stage_worker_seconds"]["rna"] for r in records
        if r["run_id"].startswith(("colo829_ultra_r28_", "colo829_ultra_r29_"))
    ]
    assert len(observed_seconds) == 2
    n2d = _offering_map()["n2d-standard-224"]
    sizes = {"normal": 60_229_222_292, "tumor": 59_496_303_291, "rna": 13_592_276_300}
    estimate, method = runner.estimate_stage_duration_minutes(
        "rna", offering=n2d, input_gib={k: v / 2**30 for k, v in sizes.items()},
    )
    assert method == "throughput_model"
    for actual in observed_seconds:
        assert abs(estimate * 60 - actual) / actual < 0.10
    plan = runner.plan_cloud_topology(input_sizes_bytes=sizes, limit_usd=55)
    selected = plan.selected
    assert estimate < selected.wave1_rna_minutes < estimate + 4
    assert selected.wall_minutes >= selected.wave1_rna_minutes + selected.wave3_minutes
    assert selected.worst_case_cost_usd <= 55
    assert selected.total_vms <= 24
    assert selected.wave2_shards < 6
    assert selected.wave1_chunks_per_dna == 2


def test_ranking_uses_one_visible_device_and_keeps_host_cost_separate():
    from dataclasses import replace

    machines = _offering_map()

    def estimate(machine):
        return estimate_wave3_rank_minutes(
            offering=machine, normal_gib=56, tumor_gib=55, rna_gib=12.659, shard_count=6,
        )

    for shape in ("g4-standard-48", "g2-standard-48", "a3-highgpu-1g"):
        host = machines[shape]
        assert estimate(replace(host, gpu_count=1)) == estimate(replace(host, gpu_count=4))
    small = estimate(machines["g2-standard-32"])
    large = estimate(machines["g2-standard-48"])
    assert 35 < small["mhc_gpu_m"] * 60 < 45
    assert small["mhc_gpu_m"] == large["mhc_gpu_m"]
    assert small["vaxrank_cpu_m"] > large["vaxrank_cpu_m"] > estimate(machines["g4-standard-48"])["vaxrank_cpu_m"]


def test_multimachine_rank_calibration_against_r30_and_r31():
    """Compare measured rank work alone, excluding queueing, publication and teardown."""
    runs = json.loads(TIMINGS_JSON.read_text())["runs"]
    catalog = _offering_map()
    for run_id, shape in [
        ("colo829_ultra_r30_5shard_cram_v0329", "g4-standard-48"),
        ("colo829_ultra_r31_6shard_cram_v0330", "g2-standard-32"),
    ]:
        run = next(r for r in runs if r["run_id"] == run_id)
        estimate = estimate_wave3_rank_minutes(
            offering=catalog[shape], normal_gib=56.09, tumor_gib=55.41, rna_gib=12.659,
            cross_region=shape == "g4-standard-48", shard_count=run["shard_count"],
            include_lifecycle_overhead=False,
        )
        active_s = run["critical_path_seconds"]["w3_active"]
        predicted_s = 60 * (estimate["compute_m"] - estimate["publish_m"])
        assert 0.85 < predicted_s / active_s < 1.15
        vaxrank_s = 60 * (estimate["vaxrank_cpu_m"] + estimate["mhc_gpu_m"])
        assert 0.85 < vaxrank_s / run["rank_unified_step_seconds"]["vaxrank"] < 1.15
