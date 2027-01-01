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

"""Phase 2 tests for live preflight capacity bridging, multi-region G4 failover,
24-chromosome CRAM emission/assembly parity, and Wave 2 JIT re-packing.
"""

from __future__ import annotations

import json
import random
import shutil
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from magnetar.cloud import (
    GcpSite,
    gcp_machine_catalog,
    parse_gcp_remote_subnets,
    preflight_gcp_placements,
    resolve_gcp_candidates,
)
from magnetar.cloud_pipeline import remote, runner, sharding, worker
from magnetar.locality import Flow, Locality, Route, Site
from magnetar.manifest import AssayInput, PatientManifest
from magnetar.placement import PlacementPool, StockoutLedger
from magnetar.topology import (
    BudgetExceededError,
    DatasetProfile,
    NoFeasibleTopologyError,
    TopologyObjective,
    capacity_snapshot_from_preflight,
    default_gcp_capacity_snapshot,
    plan_optimal_topology,
    replan_wave2_from_chrom_crams,
    roofline_call_phase_shard_minutes,
)
from magnetar.ultra_dag import UltraDagConfig, build_fused_ultra_workflow
from magnetar.workflow import BackendRuntimeConfig


def _sample_chrom_bytes(total_gib_each: float = 15.5) -> tuple[dict[str, int], dict[str, int]]:
    """Return realistic per-chromosome CRAM byte sizes proportional to GRCh38 contig lengths."""
    total_bp = float(sum(sharding.GRCH38_CONTIG_LENGTHS.values()))
    total_bytes = total_gib_each * float(1 << 30)
    normal = {
        c: max(10_000_000, int(total_bytes * (length / total_bp)))
        for c, length in sharding.GRCH38_CONTIG_LENGTHS.items()
    }
    # Slightly heavier chr4 / chr8 / chr10 in tumor to reflect copy-number/repeat variation.
    tumor = {
        c: int(nb * (1.15 if c in ("chr4", "chr8", "chr10") else 1.0))
        for c, nb in normal.items()
    }
    return normal, tumor


def _make_manifest() -> PatientManifest:
    return PatientManifest(
        patient_id="PT_PHASE2",
        cancer_type="SKCM",
        assays=(
            AssayInput(
                assay_id="normal_hifi",
                role="normal",
                assay_type="wgs",
                platform="pacbio_hifi",
                ubam="gs://demo/normal.ubam",
            ),
            AssayInput(
                assay_id="tumor_hifi",
                role="tumor",
                assay_type="wgs",
                platform="pacbio_hifi",
                ubam="gs://demo/tumor.ubam",
            ),
            AssayInput(
                assay_id="tumor_rna",
                role="tumor",
                assay_type="bulk_rna",
                platform="pacbio_hifi",
                ubam="gs://demo/rna.ubam",
            ),
        ),
    )


# ---------------------------------------------------------------------------
# Suite 2A — Live Preflight -> CapacitySnapshot Bridge
# ---------------------------------------------------------------------------


def test_capacity_snapshot_from_preflight_parses_quotas_forecasts_and_stockouts():
    sites = [
        GcpSite(project="p", region="us-east1", zones=("us-east1-b", "us-east1-d"), subnet="s1", is_home=True),
        GcpSite(
            project="p",
            region="us-central1",
            zones=("us-central1-a", "us-central1-b", "us-central1-c", "us-central1-f"),
            subnet="s2",
            is_home=False,
        ),
    ]
    preflight = {
        "ok": True,
        "regional_quotas": {
            "us-east1": {
                "CPUS": {"limit": 1200, "usage": 0},
                "N2D_CPUS": {"limit": 900, "usage": 0},  # fits 4 x n2d-standard-224
                "PREEMPTIBLE_NVIDIA_RTX_PRO_6000_GPUS": {"limit": 0, "usage": 0},
                "NVIDIA_L4_GPUS": {"limit": 8, "usage": 0},
            },
            "us-central1": {
                "CPUS": {"limit": 1200, "usage": 0},
                "PREEMPTIBLE_NVIDIA_RTX_PRO_6000_GPUS": {"limit": 8, "usage": 0},  # max 4 x g4-standard-96
                "PREEMPTIBLE_NVIDIA_H100_GPUS": {"limit": 16, "usage": 0},
            },
        },
        "forecasts": {
            "us-east1/g4-standard-96:flex_start": {
                "region": "us-east1",
                "machine": "g4-standard-96",
                "provisioning": "flex_start",
                "all_unlisted": False,
                "all_slow": True,
                "dry": True,
                "fast_zones": [],
                "slow_zones": ["us-east1-b", "us-east1-d"],
            },
            "us-central1/g4-standard-96:flex_start": {
                "region": "us-central1",
                "machine": "g4-standard-96",
                "provisioning": "flex_start",
                "all_unlisted": False,
                "all_slow": False,
                "dry": False,
                "fast_zones": ["us-central1-b", "us-central1-c"],
                "slow_zones": [],
            },
        },
        "seeded_stockouts": [
            {"region": "us-east1", "machine": "g4-standard-96", "provisioning": "flex_start", "reason": "slow"},
        ],
        "stages": {},
    }
    ledger = StockoutLedger()
    ledger.mark_stockout(
        {
            "provider": "gcp",
            "region": "us-central1",
            "machine": "a3-highgpu-2g",
            "gpu": "H100",
            "gpu_count": 2,
            "provisioning": "flex_start",
        }
    )

    cap = capacity_snapshot_from_preflight(preflight, sites, stockout_ledger=ledger)
    by_key = {(o.region, o.offering.name): o for o in cap.offerings}

    assert cap.home_region == "us-east1"
    assert cap.max_instances_for(by_key[("us-east1", "n2d-standard-224")]) == 4
    assert cap.max_instances_for(by_key[("us-east1", "g4-standard-96")]) == 0
    assert cap.max_instances_for(by_key[("us-central1", "g4-standard-96")]) == 4
    assert by_key[("us-central1", "g4-standard-96")].forecast_wait_minutes == 0.5
    assert cap.max_instances_for(by_key[("us-central1", "a3-highgpu-2g")]) == 0

    dataset = DatasetProfile(normal_dna_gib=55.0, tumor_dna_gib=55.0, rna_gib=13_592_276_300 / (1 << 30))
    plan = plan_optimal_topology(dataset, cap, TopologyObjective(mode="balanced"))
    assert plan.wave2_shards == 4
    assert plan.selected.wave2_assignments[0].machine_type == "g4-standard-96"
    assert plan.selected.wave2_assignments[0].region == "us-central1"


def test_capacity_snapshot_from_preflight_bridges_live_preflight_gcp_placements_output(tmp_path: Path):
    """Real preflight_gcp_placements() output includes regional_quotas and feeds capacity_snapshot_from_preflight()."""
    stages = {
        "normal": {"depends_on": []},
        "call_phase_shard_00": {"depends_on": ["normal"]},
    }

    def _make_plan(region: str, zone: str, machine: str, *, gpu: str | None = None, gpu_count: int = 0, provisioning: str = "on_demand") -> dict:
        return {
            "ok": True,
            "worker": {
                "detached": False,
                "reuse": False,
                "on_finish": "delete",
                "lifetime": {"termination_action": "DELETE", "survives_launcher_loss": True},
            },
            "candidates": [
                {
                    "provider": "gcp",
                    "project": "demo",
                    "region": region,
                    "zone": zone,
                    "machine": machine,
                    "gpu": gpu,
                    "gpu_count": gpu_count,
                    "boot_type": "pd-ssd",
                    "boot_gb": 1000,
                    "provisioning": provisioning,
                }
            ],
        }

    s_home = Site("gcp", "us-east1")
    s_c1 = Site("gcp", "us-central1")
    s_e5 = Site("gcp", "us-east5")
    loc = Locality(
        (s_home, s_c1, s_e5),
        (Route(s_home, s_c1, 0.02), Route(s_c1, s_home, 0.02), Route(s_home, s_e5, 0.02), Route(s_e5, s_home, 0.02)),
        256 << 30,
        20.0,
    )

    functions = {
        "normal": PlacementPool(
            [(lambda *a, **kw: None, _make_plan("us-east1", "us-east1-b", "n2d-standard-224"))],
            tmp_path / "normal.jsonl",
            discover=False,
        ),
        "call_phase_shard_00": PlacementPool(
            [
                (
                    lambda *a, **kw: None,
                    _make_plan("us-central1", "us-central1-b", "g4-standard-96", gpu="G4", gpu_count=2, provisioning="flex_start"),
                ),
                (
                    lambda *a, **kw: None,
                    _make_plan("us-east5", "us-east5-a", "g4-standard-96", gpu="G4", gpu_count=2, provisioning="flex_start"),
                ),
            ],
            tmp_path / "shard0.jsonl",
            locality=loc,
            flows=lambda _b: [Flow(s_home, 1 << 30)],
            discover=False,
        ),
    }

    def fake_snapshot(cand):
        reg = cand["region"]
        if reg == "us-east1":
            return {
                "regional_quotas": {
                    "CPUS": {"limit": 1000, "usage": 100},
                    "N2D_CPUS": {"limit": 800, "usage": 0},
                    "PREEMPTIBLE_NVIDIA_RTX_PRO_6000_GPUS": {"limit": 0, "usage": 0},
                }
            }
        if reg == "us-central1":
            return {
                "regional_quotas": {
                    "CPUS": {"limit": 1000, "usage": 0},
                    "PREEMPTIBLE_NVIDIA_RTX_PRO_6000_GPUS": {"limit": 12, "usage": 0},
                }
            }
        return {
            "regional_quotas": {
                "CPUS": {"limit": 1000, "usage": 0},
                "PREEMPTIBLE_NVIDIA_RTX_PRO_6000_GPUS": {"limit": 12, "usage": 0},
            }
        }

    def fake_assess(cand, snap, max_age=300):
        return {"status": "fits", "checks": [{"metric": "CPUS", "requested": 96, "headroom": 900}]}

    def fake_order_zones(scope, group, record=None):
        for c in group:
            if record is not None:
                if c["region"] == "us-central1":
                    record("catalog listed, forecast wait over 30 min", zone=c["zone"])
                else:
                    record("catalog listed, forecast wait within 30 min", zone=c["zone"])
        return list(group)

    ledger = StockoutLedger()
    report = preflight_gcp_placements(
        stages,
        functions,
        check_forecasts=True,
        stockout_ledger=ledger,
        snapshot_fn=fake_snapshot,
        assess_fn=fake_assess,
        order_zones_fn=fake_order_zones,
    )
    assert report["ok"] is True
    assert "us-central1" in report["regional_quotas"]
    assert "us-east5" in report["regional_quotas"]
    assert any(s["region"] == "us-central1" and s["machine"] == "g4-standard-96" for s in report["seeded_stockouts"])

    sites = [
        GcpSite(project="demo", region="us-east1", zones=("us-east1-b", "us-east1-d"), subnet="s1", is_home=True),
        GcpSite(project="demo", region="us-central1", zones=("us-central1-b", "us-central1-c"), subnet="s2", is_home=False),
        GcpSite(project="demo", region="us-east5", zones=("us-east5-a", "us-east5-b"), subnet="s3", is_home=False),
    ]
    cap = capacity_snapshot_from_preflight(report, sites, stockout_ledger=ledger)
    dataset = DatasetProfile(normal_dna_gib=55.0, tumor_dna_gib=55.0, rna_gib=23.0)
    plan = plan_optimal_topology(dataset, cap, TopologyObjective(mode="balanced"))
    assert plan.selected.wave2_assignments[0].region == "us-east5"
    assert plan.selected.wave2_assignments[0].machine_type == "g4-standard-96"


def test_capacity_snapshot_from_preflight_us_central1_dry_shifts_to_us_east5_g4():
    args = SimpleNamespace(
        project="demo",
        zone="us-east1-b",
        subnet="home-sub",
        remote_subnet="regions/us-central1/subnetworks/c1,regions/us-east5/subnetworks/e5",
        pipeline_profile="ultra",
        accelerator="auto",
        provisioning="auto",
        optimize="balanced",
        limit_usd=100.0,
        prior_usd=0.0,
        wgs_format="cram",
        somatic_shards=None,
    )
    preflight = {
        "ok": True,
        "regional_quotas": {
            "us-east1": {"CPUS": {"limit": 1200, "usage": 0}, "N2D_CPUS": {"limit": 1000, "usage": 0}},
            "us-central1": {"CPUS": {"limit": 1200, "usage": 0}, "PREEMPTIBLE_NVIDIA_H100_GPUS": {"limit": 12, "usage": 0}},
            "us-east5": {"CPUS": {"limit": 1200, "usage": 0}, "PREEMPTIBLE_NVIDIA_RTX_PRO_6000_GPUS": {"limit": 12, "usage": 0}},
        },
        "forecasts": {
            "us-east1/g4-standard-96:flex_start": {"region": "us-east1", "machine": "g4-standard-96", "dry": True, "all_slow": True},
            "us-central1/g4-standard-96:flex_start": {"region": "us-central1", "machine": "g4-standard-96", "dry": True, "all_slow": True},
            "us-east5/g4-standard-96:flex_start": {"region": "us-east5", "machine": "g4-standard-96", "dry": False, "fast_zones": ["us-east5-a"]},
        },
        "seeded_stockouts": [
            {"region": "us-east1", "machine": "g4-standard-96"},
            {"region": "us-central1", "machine": "g4-standard-96"},
        ],
        "stages": {},
    }
    live_plan = runner.replan_topology_from_live_preflight(
        preflight,
        args,
        input_sizes_bytes={"normal": 55 << 30, "tumor": 55 << 30, "rna": 23 << 30},
    )
    assert live_plan.selected.wave2_assignments[0].region == "us-east5"
    assert live_plan.selected.wave2_assignments[0].machine_type == "g4-standard-96"
    assert live_plan.estimated_cost_usd < 35.0


def test_capacity_snapshot_from_preflight_live_ledger_overrides_and_proven_family():
    sites = [
        {"region": "us-east1", "is_home": True, "zones": ("us-east1-b",)},
        {"region": "us-central1", "is_home": False, "zones": ("us-central1-a", "us-central1-b", "us-central1-c")},
    ]
    ledger = StockoutLedger()
    ledger.mark_stockout(
        {
            "provider": "gcp",
            "region": "us-central1",
            "machine": "g4-standard-96",
            "gpu": "G4",
            "gpu_count": 2,
            "provisioning": "flex_start",
        }
    )
    ledger.mark_available(
        {
            "provider": "gcp",
            "region": "us-central1",
            "zone": "us-central1-a",
            "machine": "a3-highgpu-2g",
            "gpu": "H100",
            "gpu_count": 2,
            "provisioning": "flex_start",
        }
    )
    preflight = {
        "forecasts": {
            "us-central1/a3-highgpu-2g:flex_start": {
                "region": "us-central1",
                "machine": "a3-highgpu-2g",
                "fast_zones": ["us-central1-a"],
                "slow_zones": ["us-central1-c"],
            }
        }
    }
    cap = capacity_snapshot_from_preflight(preflight, sites, stockout_ledger=ledger)
    by_key = {(o.region, o.offering.name): o for o in cap.offerings}
    assert by_key[("us-central1", "g4-standard-96")].available_instances == 0
    assert by_key[("us-central1", "a3-highgpu-2g")].forecast_wait_minutes == 0.5


def test_capacity_snapshot_from_preflight_excludes_unsupported_region_shapes_and_stage_shortfalls():
    sites = [
        GcpSite(project="p", region="us-east1", zones=("us-east1-b", "us-east1-d"), subnet="s1", is_home=True),
    ]
    preflight = {
        "stages": {
            "call_phase_shard_00": {
                "candidates": [
                    {"region": "us-east1", "machine": "g2-standard-32", "fits_quota": False},
                ]
            }
        }
    }
    cap = capacity_snapshot_from_preflight(preflight, sites)
    by_key = {(o.region, o.offering.name): o for o in cap.offerings}
    # a3-highgpu-2g is not offered in us-east1 and must not be fabricated.
    assert ("us-east1", "a3-highgpu-2g") not in by_key
    # Stage quota failure zeros availability.
    assert by_key[("us-east1", "g2-standard-32")].available_instances == 0


def test_capacity_snapshot_from_preflight_handles_preemptible_vs_ondemand_gpu_quotas():
    sites = [
        GcpSite(
            project="p",
            region="us-central1",
            zones=("us-central1-a", "us-central1-b", "us-central1-c"),
            subnet="s",
            is_home=True,
            provisioning_by_gpu={"G4": "flex_start", "L4": "on_demand"},
        )
    ]
    preflight = {
        "regional_quotas": {
            "us-central1": {
                "NVIDIA_RTX_PRO_6000_GPUS": {"limit": 0, "usage": 0},
                "PREEMPTIBLE_NVIDIA_RTX_PRO_6000_GPUS": {"limit": 10, "usage": 0},
                "NVIDIA_L4_GPUS": {"limit": 8, "usage": 0},
                "PREEMPTIBLE_NVIDIA_L4_GPUS": {"limit": 0, "usage": 0},
            }
        }
    }
    cap = capacity_snapshot_from_preflight(preflight, sites)
    by_key = {(o.region, o.offering.name): o for o in cap.offerings}
    assert cap.max_instances_for(by_key[("us-central1", "g4-standard-96")]) == 5
    assert cap.max_instances_for(by_key[("us-central1", "g2-standard-32")]) == 6  # capped by default 6, quota 8


def test_capacity_snapshot_from_preflight_rejects_empty_sites_and_bad_defaults():
    with pytest.raises(ValueError, match="sites must be non-empty"):
        capacity_snapshot_from_preflight({}, [])
    with pytest.raises(ValueError, match="default_instances_per_offering"):
        capacity_snapshot_from_preflight(
            {},
            [GcpSite(project="p", region="us-east1", zones=("us-east1-b",), subnet="s")],
            default_instances_per_offering=0,
        )


# ---------------------------------------------------------------------------
# Suite 2B — Multi-Region --remote-subnet Parsing, Validation & Site Ordering
# ---------------------------------------------------------------------------


def test_parse_gcp_remote_subnets_single_comma_list_and_dedupe():
    assert parse_gcp_remote_subnets(None) == ()
    assert parse_gcp_remote_subnets("") == ()
    assert parse_gcp_remote_subnets("regions/us-central1/subnetworks/s1") == (
        "regions/us-central1/subnetworks/s1",
    )
    assert parse_gcp_remote_subnets(
        "regions/us-central1/subnetworks/s1, regions/us-east5/subnetworks/s2, regions/us-central1/subnetworks/s1"
    ) == (
        "regions/us-central1/subnetworks/s1",
        "regions/us-east5/subnetworks/s2",
    )
    assert parse_gcp_remote_subnets(
        ["regions/us-central1/subnetworks/s1", "regions/us-east5/subnetworks/s2"]
    ) == (
        "regions/us-central1/subnetworks/s1",
        "regions/us-east5/subnetworks/s2",
    )
    with pytest.raises(ValueError, match="Empty remote subnet"):
        parse_gcp_remote_subnets("regions/us-central1/subnetworks/s1,,regions/us-east5/subnetworks/s2")
    with pytest.raises(ValueError, match="Conflicting remote subnets"):
        parse_gcp_remote_subnets(
            "regions/us-central1/subnetworks/s1,regions/us-central1/subnetworks/s2"
        )


def test_cli_remote_subnet_accepts_single_comma_and_repeated_flags():
    for parser, prefix in (
        (remote.build_parser(), []),
        (runner.build_parser(), ["plan", "--directory", "/tmp/d"]),
    ):
        base = [
            *prefix,
            "--manifest",
            "m.yaml",
            "--project",
            "p",
            "--subnet",
            "s",
            "--storage",
            "gs://b/r",
        ]
        ns_single = parser.parse_args([*base, "--remote-subnet", "regions/us-central1/subnetworks/c1"])
        # Backward compatibility: single flag remains a plain str.
        assert isinstance(ns_single.remote_subnet, str)
        assert ns_single.remote_subnet == "regions/us-central1/subnetworks/c1"
        assert ns_single.emit_per_chrom_cram is False

        ns_repeat = parser.parse_args(
            [
                *base,
                "--remote-subnet",
                "regions/us-central1/subnetworks/c1",
                "--remote-subnet",
                "regions/us-east5/subnetworks/e5",
                "--emit-per-chrom-cram",
            ]
        )
        assert parse_gcp_remote_subnets(ns_repeat.remote_subnet) == (
            "regions/us-central1/subnetworks/c1",
            "regions/us-east5/subnetworks/e5",
        )
        assert ns_repeat.emit_per_chrom_cram is True

        ns_comma = parser.parse_args(
            [*base, "--remote-subnet", "regions/us-central1/subnetworks/c1,regions/us-east5/subnetworks/e5"]
        )
        assert parse_gcp_remote_subnets(ns_comma.remote_subnet) == (
            "regions/us-central1/subnetworks/c1",
            "regions/us-east5/subnetworks/e5",
        )


def test_remote_build_workflow_command_forwards_multiple_subnets_and_per_chrom_flag():
    args_multi = remote.build_parser().parse_args(
        [
            "--manifest",
            "gs://b/m.yaml",
            "--project",
            "p",
            "--subnet",
            "home-sub",
            "--storage",
            "gs://b/out",
            "--remote-subnet",
            "regions/us-central1/subnetworks/c1",
            "--remote-subnet",
            "regions/us-east5/subnetworks/e5",
            "--emit-per-chrom-cram",
        ]
    )
    cmd = remote.build_cloud_workflow_command(args_multi)
    assert "--remote-subnet regions/us-central1/subnetworks/c1" in cmd
    assert "--remote-subnet regions/us-east5/subnetworks/e5" in cmd
    assert "--emit-per-chrom-cram" in cmd


@pytest.mark.parametrize("family", ["G4", "auto"])
def test_ultra_regional_gpu_choices_for_matched_benchmarks(tmp_path, family):
    args = remote.build_parser().parse_args([
        "--manifest", "gs://b/m.yaml", "--project", "demo-project",
        "--subnet", "regions/us-east1/subnetworks/home",
        "--remote-subnet", "regions/us-central1/subnetworks/secondary",
        "--storage", "gs://b/run", "--pipeline-profile", "ultra",
        "--wave1-chunks", "2", "--somatic-shards", "5", "--accelerator", family,
    ])
    controller, _ = remote.build_controller_spec(args)
    assert f"--accelerator {family}" in controller.workflow_command
    assert "--remote-subnet regions/us-central1/subnetworks/secondary" in controller.workflow_command
    spec = runner.build(tmp_path, runner.ultra_roles(5, wave1_chunks=2), args, {"run_id": "pinned-g4"})
    for stage in spec.stages:
        role = stage.stage_id
        sites = runner.gcp_sites_for_stage(role, args)
        if role != "rank_unified" and not role.startswith("call_phase_shard_"):
            assert [site.region for site in sites] == ["us-east1"]
            continue
        candidates, _ = resolve_gcp_candidates(
            stage.resources, sites, max_per_family=runner.stage_max_per_family(role, "ultra"),
        )
        assert {c.site.region for c in candidates} == {"us-east1", "us-central1"}
        gpus = {c.offering.gpu for c in candidates}
        if family == "G4":
            assert gpus == {"G4"}
            expected = "g4-standard-48" if role == "rank_unified" else "g4-standard-96"
            assert candidates[0].offering.name == expected
        else:
            assert "G4" in gpus and len(gpus) > 1


def test_gcp_sites_for_stage_multi_region_and_preferred_region_ordering():
    args = SimpleNamespace(
        project="demo",
        zone="us-east1-b",
        subnet="home-sub",
        remote_subnet="regions/us-central1/subnetworks/c1,regions/us-east5/subnetworks/e5",
        pipeline_profile="ultra",
        accelerator="auto",
        provisioning="auto",
        preferred_remote_region=None,
    )
    default_sites = runner.gcp_sites_for_stage("call_phase_shard_00", args)
    assert [s.region for s in default_sites] == ["us-east1", "us-central1", "us-east5"]

    # Preferring us-east5 places us-east5 ahead of us-central1 AND ranks us-east5 G4 ahead of us-central1 G4.
    pref_sites = runner.gcp_sites_for_stage("call_phase_shard_00", args, preferred_region="us-east5")
    assert [s.region for s in pref_sites] == ["us-east1", "us-east5", "us-central1"]
    prof = runner.fast_stage_profile("call_phase_shard_00", preferred_gpu="G4", pipeline_profile="ultra")
    resolved, _ = resolve_gcp_candidates(prof, pref_sites, max_per_family=2)
    remote_g4 = [c for c in resolved if c.offering.name == "g4-standard-96" and not c.site.is_home]
    assert [c.site.region for c in remote_g4[:2]] == ["us-east5", "us-central1"]


def test_remote_main_validates_every_declared_remote_subnet(monkeypatch):
    seen_calls: list[tuple[str, str, str, str]] = []

    def fake_validate(project, region, subnet, *, role="--subnet", **_kw):
        seen_calls.append((project, region, subnet, role))
        if region == "us-east5":
            raise ValueError("us-east5 subnet missing")
        return subnet

    monkeypatch.setattr(remote, "validate_gcp_subnet", fake_validate)
    with pytest.raises(SystemExit):
        remote.main(
            [
                "--manifest",
                "gs://b/m.yaml",
                "--project",
                "demo-p",
                "--zone",
                "us-east1-b",
                "--subnet",
                "home-sub",
                "--remote-subnet",
                "regions/us-central1/subnetworks/c1",
                "--remote-subnet",
                "regions/us-east5/subnetworks/bad-e5",
                "--storage",
                "gs://b/out",
            ]
        )
    assert [c[1] for c in seen_calls] == ["us-east1", "us-central1", "us-east5"]


def test_gcp_sites_for_stage_skips_remote_matching_home_region_and_h100_pin():
    args = SimpleNamespace(
        project="demo",
        zone="us-east1-b",
        subnet="home-sub",
        remote_subnet="regions/us-east1/subnetworks/home-sub,regions/us-central1/subnetworks/c1,regions/us-east5/subnetworks/e5",
        pipeline_profile="ultra",
        accelerator="H100",
        provisioning="auto",
    )
    sites = runner.gcp_sites_for_stage("call_phase_shard_00", args)
    assert [s.region for s in sites] == ["us-central1", "us-east5"]
    assert all(not s.is_home for s in sites)


def test_replan_topology_from_live_preflight_adapts_shard_count_under_partial_g4_quota():
    args = SimpleNamespace(
        project="demo",
        zone="us-east1-b",
        subnet="home-sub",
        remote_subnet="regions/us-central1/subnetworks/c1",
        pipeline_profile="ultra",
        accelerator="auto",
        provisioning="auto",
        optimize="balanced",
        limit_usd=100.0,
        prior_usd=0.0,
        wgs_format="cram",
        somatic_shards=None,
    )
    preflight = {
        "ok": True,
        "regional_quotas": {
            "us-east1": {"CPUS": {"limit": 1200, "usage": 0}, "N2D_CPUS": {"limit": 1000, "usage": 0}},
            "us-central1": {
                "CPUS": {"limit": 1200, "usage": 0},
                "PREEMPTIBLE_NVIDIA_RTX_PRO_6000_GPUS": {"limit": 8, "usage": 0},
                "PREEMPTIBLE_NVIDIA_H100_GPUS": {"limit": 16, "usage": 0},
            },
        },
        "seeded_stockouts": [{"region": "us-east1", "machine": "g4-standard-96"}],
        "forecasts": {},
        "stages": {},
    }
    plan = runner.replan_topology_from_live_preflight(
        preflight,
        args,
        input_sizes_bytes={"normal": 55 << 30, "tumor": 55 << 30, "rna": 13_592_276_300},
    )
    assert plan.wave2_shards == 4
    assert plan.selected.wave2_assignments == (plan.selected.wave2_assignments[0],)
    assert plan.selected.wave2_assignments[0].machine_type == "g4-standard-96"


# ---------------------------------------------------------------------------
# Suite 2C — 24-Chromosome CRAM Emission, DAG Wiring & Real samtools Parity
# ---------------------------------------------------------------------------


def test_per_chromosome_emit_specs_covers_all_24_grch38_contigs():
    specs = sharding.per_chromosome_emit_specs()
    assert len(specs) == 24
    assert [sid for sid, _ in specs] == list(sharding.GRCH38_CONTIG_LENGTHS.keys())
    for sid, regs in specs:
        assert regs == [(sid, 0, sharding.GRCH38_CONTIG_LENGTHS[sid])]
    with pytest.raises(ValueError, match="non-empty"):
        sharding.per_chromosome_emit_specs({})
    with pytest.raises(ValueError, match="Invalid contig length"):
        sharding.per_chromosome_emit_specs({"chr1": 0})


@pytest.mark.parametrize("shard_count", [1, 4, 6])
@pytest.mark.parametrize("backend", ["gcp", "slurm", "local"])
def test_ultra_dag_emit_per_chrom_cram_wires_24_chroms_across_backends(shard_count: int, backend: str):
    manifest = _make_manifest()
    wf = build_fused_ultra_workflow(
        manifest,
        runtime=BackendRuntimeConfig(backend=backend),
        config=UltraDagConfig(shard_count=shard_count, emit_per_chrom_cram=True),
    )
    by_id = {s.stage_id: s for s in wf.stages}
    fmt = "bam" if backend == "local" else "cram"
    idx = "bai" if fmt == "bam" else "crai"

    assert wf.metadata["emit_per_chrom_cram"] is True
    # Wave 1 normal & tumor each emit 24 chromosome files + 24 indexes = 48 outputs.
    for role in ("normal", "tumor"):
        emit_specs = json.loads(by_id[role].params["emit_chr_shards_json"])
        assert len(emit_specs) == 24
        assert len(by_id[role].outputs) == 48
        assert f"{role}_chr1.{fmt}" in by_id[role].outputs
        assert f"{role}_chrY.{fmt}.{idx}" in by_id[role].outputs

    # Every call_phase_shard consumes exact disjoint per-chrom inputs covering all 24 contigs.
    seen_norm_chroms: list[str] = []
    for i in range(shard_count):
        st = by_id[f"call_phase_shard_{i:02d}"]
        regs = json.loads(st.params["shard_regions_json"])
        chroms = [r[0] for r in regs]
        for c in chroms:
            assert f"normal_{c}.{fmt}" in st.inputs
            assert f"normal_{c}.{fmt}.{idx}" in st.inputs
            assert f"tumor_{c}.{fmt}" in st.inputs
            assert f"tumor_{c}.{fmt}.{idx}" in st.inputs
            seen_norm_chroms.append(c)
    assert len(seen_norm_chroms) == 24
    assert set(seen_norm_chroms) == set(sharding.GRCH38_CONTIG_LENGTHS.keys())


def test_runner_build_emit_per_chrom_cram_wires_stage_params_and_inputs(tmp_path: Path):
    args = SimpleNamespace(
        mode="plan",
        pipeline_profile="ultra",
        accelerator="auto",
        project="demo",
        zone="us-east1-b",
        subnet="home-sub",
        remote_subnet="regions/us-central1/subnetworks/c1",
        storage="gs://demo/out",
        scratch_storage=None,
        wgs_format="cram",
        subset_contigs=None,
        emit_per_chrom_cram=True,
        image="ubuntu:24.04",
    )
    spec = runner.build(tmp_path, runner.ultra_roles(4), args, {"run_id": "r-test"})
    by_id = {s.stage_id: s for s in spec.stages}
    assert len(json.loads(by_id["normal"].params["emit_chr_shards_json"])) == 24
    assert len(by_id["normal"].outputs) == 48
    shard0 = by_id["call_phase_shard_00"]
    chroms0 = [r[0] for r in json.loads(shard0.params["shard_regions_json"])]
    assert f"normal_{chroms0[0]}.cram" in shard0.inputs
    assert f"tumor_{chroms0[0]}.cram.crai" in shard0.inputs


def _create_synthetic_multi_chrom_bam(tmp_path: Path) -> tuple[Path, Path, dict[str, int]]:
    """Build a small real reference FASTA + indexed coordinate-sorted BAM with MM/ML & split reads."""
    contigs = {"chr1": 600, "chr2": 500, "chr3": 450, "chr4": 400, "chr20": 350, "chrX": 300}
    ref = tmp_path / "ref.fa"
    motifs = ["ACGTACGTCA", "TGCATGCATG", "CCGGAATTCC", "GCTAGCTAGC", "TTAACCTTGG", "AACCGGTTAA"]
    fa_lines: list[str] = []
    for idx, (chrom, length) in enumerate(contigs.items()):
        seq = (motifs[idx % len(motifs)] * ((length // 10) + 1))[:length]
        fa_lines.append(f">{chrom}\n{seq}\n")
    ref.write_text("".join(fa_lines), encoding="utf-8")
    subprocess.run(["samtools", "faidx", str(ref)], check=True)

    sam_lines = ["@HD\tVN:1.6\tSO:coordinate\n"]
    for chrom, length in contigs.items():
        sam_lines.append(f"@SQ\tSN:{chrom}\tLN:{length}\n")
    sam_lines.append("@RG\tID:rg1\tSM:SAMPLE\n")

    read_seq = "A" * 40
    read_qual = "I" * 40
    for c_idx, (chrom, length) in enumerate(contigs.items()):
        seq_ref = (motifs[c_idx % len(motifs)] * ((length // 10) + 1))[:length]
        for r_i in range(4):
            pos = 20 + r_i * 50
            seq = seq_ref[pos - 1 : pos - 1 + 40]
            qname = f"read_{chrom}_{r_i}"
            # Primary alignment with MM/ML methylation tags.
            sam_lines.append(
                f"{qname}\t0\t{chrom}\t{pos}\t60\t40M\t*\t0\t0\t{seq}\t{read_qual}\tRG:Z:rg1\tMM:Z:C+m?,0,2;\tML:B:C,210,180\n"
            )
            if r_i == 0:
                # Add a supplementary split alignment (0x800) to verify non-primary preservation too.
                sam_lines.append(
                    f"{qname}\t2048\t{chrom}\t{pos + 120}\t45\t20S20M\t*\t0\t0\t{seq}\t{read_qual}\tRG:Z:rg1\tSA:Z:{chrom},{pos},+,40M,60,0;\n"
                )
    # Add 2 unmapped primary reads to verify reconciliation accounting.
    sam_lines.append(f"unmapped_0\t4\t*\t0\t0\t*\t*\t0\t0\t{read_seq}\t{read_qual}\tRG:Z:rg1\n")
    sam_lines.append(f"unmapped_1\t4\t*\t0\t0\t*\t*\t0\t0\t{read_seq}\t{read_qual}\tRG:Z:rg1\n")

    sam_path = tmp_path / "src.sam"
    bam_path = tmp_path / "src.bam"
    sam_path.write_text("".join(sam_lines), encoding="utf-8")
    subprocess.run(["samtools", "sort", "-o", str(bam_path), str(sam_path)], check=True)
    subprocess.run(["samtools", "index", str(bam_path)], check=True)
    return ref, bam_path, contigs


def _extract_sam_signature(aln_path: Path, ref_path: Path) -> list[tuple[str, str, str, str, str, str, str]]:
    """Return sorted exact alignment tuples including MM/ML tags for bit-exact parity assertions."""
    proc = subprocess.run(
        ["samtools", "view", "-T", str(ref_path), str(aln_path)],
        check=True,
        capture_output=True,
        text=True,
    )
    rows: list[tuple[str, str, str, str, str, str, str]] = []
    for line in proc.stdout.splitlines():
        parts = line.split("\t")
        tags = sorted(t for t in parts[11:] if t.startswith(("MM:", "ML:", "SA:")))
        rows.append((parts[0], parts[1], parts[2], parts[3], parts[4], parts[5], "|".join(tags)))
    rows.sort()
    return rows


@pytest.mark.skipif(shutil.which("samtools") is None, reason="samtools required for real CRAM parity test")
def test_real_samtools_per_chrom_cram_emit_and_assemble_exact_parity(tmp_path: Path):
    """Emit per-chrom CRAM v3.1, reconcile counts, and JIT-assemble into S=2 and S=3 shards with 100% parity."""
    ref, src_bam, contigs = _create_synthetic_multi_chrom_bam(tmp_path)
    specs = sharding.per_chromosome_emit_specs(contigs)

    # Emit 1 CRAM v3.1 per chromosome just like Wave 1 worker.align(emit_chr_shards=...).
    emit_dir = tmp_path / "wave1_crams"
    emit_dir.mkdir()
    shard_outputs: dict[str, Path] = {}
    for sid, regs in specs:
        bed = tmp_path / f"{sid}.bed"
        bed.write_text("".join(f"{c}\t{s}\t{e}\n" for c, s, e in regs), encoding="utf-8")
        cram = emit_dir / f"normal_{sid}.cram"
        crai = emit_dir / f"normal_{sid}.cram.crai"
        subprocess.run(
            [
                "samtools",
                "merge",
                "--write-index",
                "-L",
                str(bed),
                "-O",
                "cram,version=3.1",
                "--reference",
                str(ref),
                "-o",
                f"{cram}##idx##{crai}",
                str(src_bam),
            ],
            check=True,
        )
        assert cram.is_file() and crai.is_file()
        shard_outputs[sid] = cram

    # Reconcile primary read counts across all 6 emitted per-chromosome CRAMs (24 mapped + 2 unmapped = 26 primary).
    rec = worker.reconcile_chr_shard_alignments(
        [src_bam],
        shard_outputs,
        specs,
        expected_input_primary=26,
        ext="cram",
        reference_fasta=ref,
        threads=2,
    )
    assert rec["reconciled"] is True
    assert rec["input_primary_total"] == 26
    assert rec["excluded_unmapped_primary"] == 2
    assert rec["sharded_primary_total"] == 24
    assert sum(rec["shard_primary_counts"].values()) == 24

    expected_mapped_sig = [row for row in _extract_sam_signature(src_bam, ref) if row[2] != "*"]

    # Now re-pack those exact per-chromosome CRAMs dynamically into S=2 AND S=3 shards via assemble_shard_input_bam().
    for target_s in (2, 3):
        packed = sharding.whole_chromosome_shards(target_s, contig_lengths=contigs)
        collected_sig: list[tuple[str, str, str, str, str, str, str]] = []
        for sh in packed:
            wdir = tmp_path / f"jit_s{target_s}_{sh.shard_id}"
            wdir.mkdir()
            chroms = [r[0] for r in sh.regions]
            for c in chroms:
                shutil.copyfile(emit_dir / f"normal_{c}.cram", wdir / f"normal_{c}.cram")
                shutil.copyfile(emit_dir / f"normal_{c}.cram.crai", wdir / f"normal_{c}.cram.crai")
            assembled = worker.assemble_shard_input_bam(
                "normal",
                shard_id=sh.shard_id,
                chroms=chroms,
                work_dir=wdir,
                reference_fasta=ref,
                decode_threads=2,
            )
            assert assembled.is_file()
            assert (wdir / "normal.bam.bai").is_file()
            subprocess.run(["samtools", "quickcheck", "-v", str(assembled)], check=True)
            collected_sig.extend(_extract_sam_signature(assembled, ref))
        collected_sig.sort()
        assert collected_sig == expected_mapped_sig


def test_assemble_shard_input_bam_fails_loudly_on_missing_chromosome(tmp_path: Path):
    (tmp_path / "normal_chr1.cram").write_bytes(b"CRAM")
    with pytest.raises(FileNotFoundError, match="chr2"):
        worker.assemble_shard_input_bam(
            "normal",
            shard_id="shard_00",
            chroms=["chr1", "chr2"],
            work_dir=tmp_path,
            reference_fasta=tmp_path / "ref.fa",
        )


@pytest.mark.skipif(shutil.which("samtools") is None, reason="samtools required for real BAM/CRAM assembly test")
def test_assemble_shard_input_bam_supports_single_chrom_cram_and_multi_chrom_bam(tmp_path: Path):
    ref, src_bam, _contigs = _create_synthetic_multi_chrom_bam(tmp_path)
    # 1. Single-chromosome CRAM fast path
    w_one = tmp_path / "one_cram"
    w_one.mkdir()
    subprocess.run(
        [
            "samtools",
            "view",
            "-C",
            "-T",
            str(ref),
            "-o",
            str(w_one / "normal_chr20.cram"),
            str(src_bam),
            "chr20",
        ],
        check=True,
    )
    out_one = worker.assemble_shard_input_bam(
        "normal",
        shard_id="shard_00",
        chroms=["chr20"],
        work_dir=w_one,
        reference_fasta=ref,
        decode_threads=2,
        samtools_view_flags=("-u",),
    )
    assert out_one.is_file() and (w_one / "normal.bam.bai").is_file()
    assert len(_extract_sam_signature(out_one, ref)) == 5  # 4 primary + 1 supplementary

    # 2. Multi-chromosome BAM merge path
    w_multi = tmp_path / "multi_bam"
    w_multi.mkdir()
    for c in ("chr1", "chr2"):
        subprocess.run(["samtools", "view", "-b", "-o", str(w_multi / f"tumor_{c}.bam"), str(src_bam), c], check=True)
    out_multi = worker.assemble_shard_input_bam(
        "tumor",
        shard_id="shard_01",
        chroms=["chr1", "chr2"],
        work_dir=w_multi,
        reference_fasta=ref,
        decode_threads=2,
    )
    assert out_multi.is_file() and (w_multi / "tumor.bam.bai").is_file()
    assert len(_extract_sam_signature(out_multi, ref)) == 10


# ---------------------------------------------------------------------------
# Suite 2D — Wave 2 JIT Re-Packing & 200-Trial Mid-Run Stockout Drift Simulator
# ---------------------------------------------------------------------------


def test_replan_wave2_from_chrom_crams_adapts_to_mid_wave1_g4_shrink():
    """Mid-Wave-1 stockout shrinking us-central1 G4 from 6->4 triggers JIT S=4 packing with 0 Wave 1 re-alignment."""
    normal_b, tumor_b = _sample_chrom_bytes(15.5)
    live_cap = default_gcp_capacity_snapshot(
        home_region="us-east1",
        remote_regions=("us-central1",),
        available_overrides={("us-central1", "g4-standard-96"): 4, ("us-central1", "a3-highgpu-2g"): 6},
    )
    plan, packed = replan_wave2_from_chrom_crams(
        normal_b,
        tumor_b,
        capacity=live_cap,
        objective=TopologyObjective(mode="balanced", prior_spend_usd=14.5),
        rna_gib=23.0,
        remaining_rna_minutes=6.0,
    )
    assert plan.wave2_shards == 4
    assert len(packed) == 4
    assert plan.selected.wave1_cost_usd == 0.0
    assert plan.selected.wave1_dna_minutes == 0.0
    assert plan.selected.wave2_assignments[0].machine_type == "g4-standard-96"
    assert plan.selected.wave2_assignments[0].shard_count == 4
    assert "jit_wave2_replan_from_chrom_crams" in plan.guardrails_applied
    # Exact disjoint 24-chromosome partition with zero gaps/overlaps.
    covered = [r[0] for sh in packed for r in sh.regions]
    assert len(covered) == 24
    assert set(covered) == set(sharding.GRCH38_CONTIG_LENGTHS.keys())


def test_replan_wave2_from_chrom_crams_shifts_region_to_us_east5_on_central_stockout():
    normal_b, tumor_b = _sample_chrom_bytes(15.5)
    live_cap = default_gcp_capacity_snapshot(
        home_region="us-east1",
        remote_regions=("us-central1", "us-east5"),
        available_overrides={
            ("us-central1", "g4-standard-96"): 0,
            ("us-central1", "a3-highgpu-2g"): 6,
            ("us-east5", "g4-standard-96"): 6,
            ("us-east5", "g4-standard-48"): 4,
        },
    )
    plan, packed = replan_wave2_from_chrom_crams(
        normal_b,
        tumor_b,
        capacity=live_cap,
        objective=TopologyObjective(mode="balanced", prior_spend_usd=14.5),
        rna_gib=23.0,
    )
    assert plan.selected.wave2_assignments[0].region == "us-east5"
    assert plan.selected.wave2_assignments[0].machine_type == "g4-standard-96"
    assert len(packed) == plan.wave2_shards


def test_replan_wave2_from_chrom_crams_respects_remaining_rna_overlap_and_prior_budget():
    normal_b, tumor_b = _sample_chrom_bytes(15.5)
    live_cap = default_gcp_capacity_snapshot(
        home_region="us-east1",
        remote_regions=("us-central1",),
        available_overrides={("us-central1", "g4-standard-96"): 8},
    )
    # When RNA still has 22 min left, finishing Wave 2 in 9 min instead of 15 min saves 0 wall minutes!
    plan_rna_bound, _ = replan_wave2_from_chrom_crams(
        normal_b,
        tumor_b,
        capacity=live_cap,
        objective=TopologyObjective(mode="balanced", prior_spend_usd=14.0),
        rna_gib=23.0,
        remaining_rna_minutes=22.0,
    )
    plan_dna_bound, _ = replan_wave2_from_chrom_crams(
        normal_b,
        tumor_b,
        capacity=live_cap,
        objective=TopologyObjective(mode="balanced", prior_spend_usd=14.0),
        rna_gib=23.0,
        remaining_rna_minutes=0.0,
    )
    assert plan_rna_bound.wave2_shards <= plan_dna_bound.wave2_shards
    assert plan_rna_bound.selected.bottleneck_wave == "wave1_rna"

    # Impossible budget after sunk Wave 1 spend raises BudgetExceededError cleanly.
    with pytest.raises(BudgetExceededError):
        replan_wave2_from_chrom_crams(
            normal_b,
            tumor_b,
            capacity=live_cap,
            objective=TopologyObjective(mode="balanced", prior_spend_usd=14.0, budget_limit_usd=16.0),
            rna_gib=23.0,
        )


def test_replan_wave2_from_chrom_crams_validates_malformed_inputs():
    cap = default_gcp_capacity_snapshot()
    with pytest.raises(ValueError, match="at least one contig"):
        replan_wave2_from_chrom_crams({}, {}, capacity=cap)
    with pytest.raises(ValueError, match="Negative chromosome byte"):
        replan_wave2_from_chrom_crams({"chr1": -10}, {"chr1": 10}, capacity=cap)
    with pytest.raises(ValueError, match="must be positive"):
        replan_wave2_from_chrom_crams({"chr1": 0}, {"chr1": 0}, capacity=cap)
    no_gpu_cap = default_gcp_capacity_snapshot(
        home_region="us-east1",
        remote_regions=(),
        available_overrides={
            ("us-east1", "g4-standard-96"): 0,
            ("us-east1", "g4-standard-48"): 0,
            ("us-east1", "g2-standard-32"): 0,
        },
    )
    with pytest.raises(NoFeasibleTopologyError):
        replan_wave2_from_chrom_crams({"chr20": 500_000_000}, {"chr20": 500_000_000}, capacity=no_gpu_cap)


def test_phase2_jit_drift_simulator_drops_midrun_stockout_cost_regret_below_1_4x():
    """200-trial adversarial drift simulator: Phase 2 JIT Wave 2 re-packing keeps p99 cost regret < 1.40x
    under 35% mid-run G4 stockouts + +/-40% throughput drift + dead-boot retries, beating static spillover!
    """
    rng = random.Random(20270101)
    catalog = {s.name: s for s in gcp_machine_catalog()}
    normal_b, tumor_b = _sample_chrom_bytes(15.5)
    dataset = DatasetProfile(normal_dna_gib=53.5, tumor_dna_gib=53.5, rna_gib=23.0)

    def _sim_wave2_actual(
        shards: int,
        machine: str,
        cross_region: bool,
        *,
        drift_ds: float,
        dead_boot_shard: int,
        jit_concat: bool,
    ) -> tuple[float, float]:
        spec = catalog[machine]
        hourly = float(spec.hourly_usd or 9.0) + 0.24
        packed = sharding.whole_chromosome_shards(shards, contig_weights=sharding.CALIBRATED_FUSED_SHARD_WEIGHTS)
        tot_w = sum(s.estimated_weight for s in packed)
        max_w = 0.0
        cost = 0.0
        for idx, sh in enumerate(packed):
            frac = sh.estimated_weight / tot_w
            est = roofline_call_phase_shard_minutes(
                offering=spec,
                normal_shard_gib=53.5 * frac,
                tumor_shard_gib=53.5 * frac,
                cross_region=cross_region,
                prewarmed=True,
                wgs_format="cram",
            )
            concat_m = (0.08 + 0.025 * max(0, len(sh.regions) - 1)) if jit_concat else 0.0
            extra_boot = 2.4 if idx == dead_boot_shard else 0.0
            actual_compute = est["compute_m"] * drift_ds + concat_m
            wall_i = est["boot_m"] + extra_boot + actual_compute
            billed_i = 2.2 + extra_boot + actual_compute + 1.0
            max_w = max(max_w, wall_i)
            cost += (billed_i / 60.0) * hourly
        return max_w, cost

    jit_cost_regrets: list[float] = []
    jit_wall_regrets: list[float] = []
    static_costs: list[float] = []
    jit_costs: list[float] = []
    static_walls: list[float] = []
    jit_walls: list[float] = []

    for _ in range(200):
        # At t=0, us-central1 looks abundant (6x G4-96) + us-east5 backup (6x G4-96).
        t0_cap = default_gcp_capacity_snapshot(
            home_region="us-east1",
            remote_regions=("us-central1", "us-east5"),
            available_overrides={
                ("us-central1", "g4-standard-96"): 6,
                ("us-east5", "g4-standard-96"): 6,
                ("us-central1", "a3-highgpu-2g"): 6,
            },
        )
        static_plan = plan_optimal_topology(dataset, t0_cap, TopologyObjective(mode="balanced"))

        # Inject reality drift + 35% mid-Wave-1 G4 stockout in us-central1!
        drift_ds = rng.uniform(0.65, 1.40)
        dead_boot = rng.randrange(static_plan.wave2_shards) if rng.random() < 0.25 else -1
        shock = rng.random()
        if shock < 0.20:
            # Partial stockout in us-central1 (drops 6 -> 4) & us-east5 busy (0)
            c1_g4, e5_g4 = 4, 0
        elif shock < 0.35:
            # Full us-central1 G4 stockout, us-east5 G4 healthy (6)
            c1_g4, e5_g4 = 0, 6
        else:
            c1_g4, e5_g4 = 6, 6

        # Static plan locked to S=6 in us-central1 must spill missing shards onto a3-highgpu-2g!
        if c1_g4 >= static_plan.wave2_shards:
            st_w2_m, st_w2_usd = _sim_wave2_actual(
                static_plan.wave2_shards, "g4-standard-96", True, drift_ds=drift_ds, dead_boot_shard=dead_boot, jit_concat=False
            )
        else:
            # Static S=6 spills onto H100s for the unfulfilled slots (like r27b/r29).
            h100_m, h100_usd = _sim_wave2_actual(
                static_plan.wave2_shards, "a3-highgpu-2g", True, drift_ds=drift_ds, dead_boot_shard=dead_boot, jit_concat=False
            )
            _, g4_usd = _sim_wave2_actual(
                static_plan.wave2_shards, "g4-standard-96", True, drift_ds=drift_ds, dead_boot_shard=dead_boot, jit_concat=False
            )
            frac_g4 = c1_g4 / static_plan.wave2_shards
            st_w2_m = h100_m
            st_w2_usd = frac_g4 * g4_usd + (1.0 - frac_g4) * h100_usd

        # Phase 2 JIT replanner observes live (c1_g4, e5_g4) at t = Wave 1 end and re-packs 24 chrom CRAMs!
        t1_cap = default_gcp_capacity_snapshot(
            home_region="us-east1",
            remote_regions=("us-central1", "us-east5"),
            available_overrides={
                ("us-central1", "g4-standard-96"): c1_g4,
                ("us-east5", "g4-standard-96"): e5_g4,
                ("us-central1", "a3-highgpu-2g"): 6,
            },
        )
        jit_plan, _ = replan_wave2_from_chrom_crams(
            normal_b,
            tumor_b,
            capacity=t1_cap,
            objective=TopologyObjective(mode="balanced", prior_spend_usd=14.5),
            rna_gib=23.0,
        )
        jit_mach = jit_plan.selected.wave2_assignments[0].machine_type
        jit_w2_m, jit_w2_usd = _sim_wave2_actual(
            jit_plan.wave2_shards,
            jit_mach,
            True,
            drift_ds=drift_ds,
            dead_boot_shard=(dead_boot % jit_plan.wave2_shards if dead_boot >= 0 else -1),
            jit_concat=True,
        )

        # Hindsight oracle over actual drifted durations & live capacity at t1.
        w1_fixed_usd = 14.5
        w3_fixed_usd = 1.6
        w1_fixed_m = 24.0
        w3_fixed_m = 12.0
        oracle_costs: list[float] = []
        oracle_walls: list[float] = []
        max_g4 = max(c1_g4, e5_g4)
        for s_opt in (2, 4, 6):
            if max_g4 >= s_opt:
                om, oc = _sim_wave2_actual(s_opt, "g4-standard-96", True, drift_ds=drift_ds, dead_boot_shard=-1, jit_concat=True)
                oracle_walls.append(w1_fixed_m + om + w3_fixed_m)
                oracle_costs.append(w1_fixed_usd + oc + w3_fixed_usd)
            om_h, oc_h = _sim_wave2_actual(s_opt, "a3-highgpu-2g", True, drift_ds=drift_ds, dead_boot_shard=-1, jit_concat=True)
            oracle_walls.append(w1_fixed_m + om_h + w3_fixed_m)
            oracle_costs.append(w1_fixed_usd + oc_h + w3_fixed_usd)

        jit_total_cost = w1_fixed_usd + jit_w2_usd + w3_fixed_usd
        jit_total_wall = w1_fixed_m + jit_w2_m + w3_fixed_m
        static_total_cost = w1_fixed_usd + st_w2_usd + w3_fixed_usd
        static_total_wall = w1_fixed_m + st_w2_m + w3_fixed_m

        static_costs.append(static_total_cost)
        jit_costs.append(jit_total_cost)
        static_walls.append(static_total_wall)
        jit_walls.append(jit_total_wall)
        jit_cost_regrets.append(jit_total_cost / min(oracle_costs))
        jit_wall_regrets.append(jit_total_wall / min(oracle_walls))

    jit_cost_regrets.sort()
    jit_wall_regrets.sort()
    p99_cost_regret = jit_cost_regrets[int(0.99 * len(jit_cost_regrets))]
    p99_wall_regret = jit_wall_regrets[int(0.99 * len(jit_wall_regrets))]

    assert p99_cost_regret < 1.40, f"Phase 2 JIT p99 cost regret too high: {p99_cost_regret:.3f}x"
    assert p99_wall_regret < 1.45, f"Phase 2 JIT p99 wall regret too high: {p99_wall_regret:.3f}x"
    assert sum(jit_costs) < sum(static_costs), "Phase 2 JIT re-packing must beat static spillover cost"
    assert sum(jit_walls) < sum(static_walls), "Phase 2 JIT re-packing must beat static spillover wall time"


def delivered_workflow(root, chunks=2, fmt="cram"):
    args = runner.build_parser().parse_args([
        "plan", "--directory", str(root), "--pipeline-profile", "ultra", "--emit-per-chrom-cram",
        "--remote-subnet", "regions/us-central1/subnetworks/c1",
        "--remote-subnet", "regions/us-east5/subnetworks/e5",
    ])
    args.storage = "gs://demo/results"
    args.project = "demo"
    args.subnet = "home"
    args.wgs_format = fmt
    args.stream_reads = True
    sizes = {"normal": 55 << 30, "tumor": 55 << 30, "rna": 13_592_276_300}
    data = {
        role: {"uri": f"gs://demo/{role}", "version": "1", "size": size}
        for role, size in {**sizes, "ref": 3 << 30, "gtf": 50 << 20}.items()
    }
    initial = runner.plan_cloud_topology(
        input_sizes_bytes=sizes, fixed_wave1_chunks=chunks, fixed_wave2_shards=6,
    )
    roles = runner.ultra_roles(6, wave1_chunks=chunks)
    meta = {"run_id": "r-jit"}
    initial_spec = runner.build(root, roles, args, meta)
    stages = {s.stage_id: s.to_dict() for s in initial_spec.stages}
    delivery = runner.Delivery(root, runner.handoffs(stages, initial_spec, args), stages, False)
    normal, tumor = _sample_chrom_bytes(15.5 if fmt == "cram" else 55)
    for role in runner.wave1_dna_roles(chunks):
        for name in stages[role]["outputs"]:
            delivery.artifacts[name] = {"size": 150, "version": "1"}
        for chrom, size in (normal if role.startswith("normal") else tumor).items():
            delivery.artifacts[f"{role}_{chrom}.{fmt}"]["size"] = size // chunks
    runner.save_cloud_budget(root, roles, args, sizes, ())
    return {
        "root": root, "args": args, "data": data, "delivery": delivery, "functions": dict.fromkeys(roles),
        "meta": meta, "patient": None, "live_plan": initial, "started": time.monotonic() - 23 * 60, "verified_sizes": sizes,
        "stockout_ledger": StockoutLedger(), "reservations": None, "egress_budget": None, "execution_policy": None,
    }


def gpu_check(stages, functions, **kwargs):
    assert set(stages) == set(functions)
    assert all(runner.is_call_phase_shard(k) or k == "rank_unified" for k in stages)
    return {
        "ok": True,
        "regional_quotas": {
            "us-east1": {"CPUS": 500, "PREEMPTIBLE_NVIDIA_RTX_PRO_6000_GPUS": 0},
            "us-central1": {"CPUS": 900, "PREEMPTIBLE_NVIDIA_RTX_PRO_6000_GPUS": 0},
            "us-east5": {"CPUS": 900, "PREEMPTIBLE_NVIDIA_RTX_PRO_6000_GPUS": 8},
        },
        "seeded_stockouts": [
            {"region": region, "machine": machine}
            for region in ("us-east1", "us-central1")
            for machine in ("g4-standard-96", "g4-standard-48", "g4-standard-192")
        ],
    }


@pytest.mark.parametrize("chunks,fmt,pin", [(1, "cram", None), (2, "cram", None), (4, "bam", 3)])
def test_after_dna_delivery_rebuilds_actual_runplz_inputs_and_ranking_map(tmp_path, monkeypatch, chunks, fmt, pin):
    request = delivered_workflow(tmp_path, chunks, fmt)
    request["args"].somatic_shards = pin
    delivery = request["delivery"]
    monkeypatch.setattr(runner, "preflight_gcp_placements", gpu_check)
    additions, bindings, _ = runner.extend_cloud_workflow(set(runner.wave1_dna_roles(chunks)), **request)
    plan = json.loads((tmp_path / "topology-plan-wave2.json").read_text())["selected"]
    assert plan["wave2_assignments"][0]["region"] == "us-east5"
    assert plan["wave2_shards"] == (pin or 4)
    assert len(additions) == plan["wave2_shards"] + 1
    assert set(additions) == set(bindings)
    assert not (set(additions) & set(runner.wave1_dna_roles(chunks)))
    mapped = json.loads(additions["rank_unified"]["params"]["shard_chrom_map_json"])
    seen = []
    for key, stage in additions.items():
        if key == "rank_unified":
            continue
        chroms = [r[0] for r in json.loads(stage["params"]["shard_regions_json"])]
        seen.extend(chroms)
        assert all(mapped[c] == stage["params"]["shard_id"] for c in chroms)
        names = delivery.inputs(key, None)
        assert {f"{role}_{chrom}.{fmt}" for role in runner.wave1_dna_roles(chunks) for chrom in chroms} == {
            name for name in names if name.endswith(f".{fmt}")
        }
    assert sorted(seen) == sorted(sharding.GRCH38_CONTIG_LENGTHS)
    assert json.loads((tmp_path / "budget.json").read_text())["cost_model"]["shard_count"] == plan["wave2_shards"]


@pytest.mark.parametrize("bad", [None, 0, -1, True, "10"])
def test_incomplete_chromosome_receipts_block_dispatch(tmp_path, monkeypatch, bad):
    request = delivered_workflow(tmp_path)
    item = request["delivery"].artifacts["tumor_chunk_1_chrY.cram"]
    item["size"] = bad
    monkeypatch.setattr(runner, "preflight_gcp_placements", gpu_check)
    with pytest.raises(ValueError, match="tumor_chunk_1_chrY"):
        runner.extend_cloud_workflow(set(), **request)
    assert not (tmp_path / "jobs_wave2").exists()


def test_wave2_refresh_refuses_insufficient_remaining_budget(tmp_path, monkeypatch):
    request = delivered_workflow(tmp_path)
    request["args"].limit_usd = 20
    monkeypatch.setattr(runner, "preflight_gcp_placements", gpu_check)
    with pytest.raises(BudgetExceededError):
        runner.extend_cloud_workflow(set(), **request)
    assert not (tmp_path / "jobs_wave2").exists()


@pytest.mark.parametrize("fail_at", [1, 2])
def test_failed_capacity_refresh_never_swaps_delivery_graph(tmp_path, monkeypatch, fail_at):
    request = delivered_workflow(tmp_path)
    delivery = request["delivery"]
    old_plans = delivery.plans
    attempts = []

    def check(stages, functions, **kwargs):
        attempts.append(len(stages))
        if len(attempts) == fail_at:
            return {"ok": False, "errors": ["quota exhausted"]}
        return gpu_check(stages, functions, **kwargs)

    monkeypatch.setattr(runner, "preflight_gcp_placements", check)
    with pytest.raises(RuntimeError, match="quota exhausted"):
        runner.extend_cloud_workflow(set(), **request)
    assert attempts == [7, 5][:fail_at]
    assert delivery.plans is old_plans
    assert not (tmp_path / "topology-plan-wave2.json").exists()


@pytest.mark.parametrize(
    "elapsed,rna_done,count,shape",
    [(9, False, 5, "g4-standard-48"), (23, False, 4, "g4-standard-96"), (9, True, 4, "g4-standard-96")],
)
def test_measured_replan_accounts_for_remaining_rna_work(tmp_path, elapsed, rna_done, count, shape):
    request = delivered_workflow(tmp_path)
    args = request["args"]
    capacity = runner.cloud_capacity(gpu_check({}, {}), args, request["stockout_ledger"])
    plan, packed = runner.plan_delivered_chromosomes(
        args, request["delivery"], runner.wave1_dna_roles(2), capacity, request["live_plan"],
        elapsed_minutes=elapsed, rna_done=rna_done,
        prior_budget=json.loads((tmp_path / "budget.json").read_text()),
    )
    assert len(packed) == plan.wave2_shards == count
    assert plan.selected.wave2_assignments[0].machine_type == shape
    assert plan.selected.wave1_rna_minutes == pytest.approx(
        0 if rna_done else request["live_plan"].selected.wave1_rna_minutes - elapsed
    )


@pytest.mark.parametrize("jit", [False, True])
@pytest.mark.parametrize("rank_available", [False, True])
def test_plans_use_only_the_shapes_offered_to_their_respective_stage(jit, rank_available):
    site = GcpSite(project="p", region="us-central1", zones=("us-central1-b",), subnet="s", is_home=True)
    caller = {"region": site.region, "machine": "g4-standard-96", "fits_quota": True}
    rank = dict(caller, machine="a3-highgpu-1g")
    stages = {
        "call_phase_shard_00": {"candidates": [caller, dict(caller, machine="g4-standard-192")]},
        "call_phase_shard_01": {"candidates": [caller]},
        "rank_unified": {"candidates": [rank] if rank_available else []},
    }
    cap = capacity_snapshot_from_preflight({"stages": stages}, [site])
    objective = TopologyObjective(mode="speed", fixed_wave2_shards=2)

    def plan():
        if jit:
            return replan_wave2_from_chrom_crams(*_sample_chrom_bytes(), capacity=cap, objective=objective)[0]
        return plan_optimal_topology(DatasetProfile(56, 55, 12.66), cap, objective)

    if not rank_available:
        with pytest.raises(NoFeasibleTopologyError, match="Wave 3 ranking"):
            plan()
        return
    selected = plan().selected
    assert selected.wave2_shards == 2
    assert {group.machine_type for group in selected.wave2_assignments} == {caller["machine"]}
    assert selected.wave3_machine == rank["machine"]
