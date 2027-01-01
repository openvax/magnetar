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

"""Tests for automatic scheduler I/O policies, slimmed cloud CLI, dynamic regions, and failover hardening."""

from __future__ import annotations

import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from magnetar.cloud import (
    check_gcs_soft_delete,
    default_zones_for_region,
    region_from_subnet,
    region_from_zone,
)
from magnetar.cloud_pipeline import remote as cloud_remote
from magnetar.cloud_pipeline import runner as cloud_runner
from magnetar.placement import PlacementPool, PrewarmController, StockoutLedger


def test_auto_io_policies_wgs_format_composite_parts_and_stream_reads():
    assert cloud_runner.choose_wgs_handoff_format(local=False, pipeline_profile="ultra") == "cram"
    assert cloud_runner.choose_wgs_handoff_format(local=False, pipeline_profile="fast") == "cram"
    assert cloud_runner.choose_wgs_handoff_format(local=False, pipeline_profile="legacy") == "bam"
    assert cloud_runner.choose_wgs_handoff_format(local=True) == "bam"
    assert cloud_runner.choose_wgs_handoff_format(local=False, override="bam") == "bam"
    with pytest.raises(ValueError, match="Unsupported wgs_format"):
        cloud_runner.choose_wgs_handoff_format(local=False, override="fastq")

    assert cloud_runner.choose_gcs_composite_parts(local=False, scratch_soft_delete_seconds=0) == 16
    assert cloud_runner.choose_gcs_composite_parts(local=False, scratch_soft_delete_seconds=604800) == 0
    assert cloud_runner.choose_gcs_composite_parts(local=False, scratch_soft_delete_seconds=None) == 0
    assert cloud_runner.choose_gcs_composite_parts(local=True, scratch_soft_delete_seconds=0) == 0

    all_crc = {r: {"crc32c": "abc=="} for r in cloud_runner.ALIGN}
    missing_crc = {"normal": {"crc32c": "abc=="}, "tumor": {"crc32c": "def=="}, "rna": {}}
    assert cloud_runner.should_stream_reads(local=False, subset_contigs=(), sources=all_crc) is True
    assert cloud_runner.should_stream_reads(local=False, subset_contigs=(), sources=missing_crc) is False
    assert cloud_runner.should_stream_reads(local=False, subset_contigs=("chr20",), sources=all_crc) is False
    assert cloud_runner.should_stream_reads(local=True, subset_contigs=(), sources=None) is True


def test_check_gcs_soft_delete_fails_safe_on_errors_and_unparseable_output(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(subprocess, "check_output", lambda *a, **kw: "0\n")
    assert check_gcs_soft_delete("gs://scratch-bucket/prefix") == 0

    monkeypatch.setattr(subprocess, "check_output", lambda *a, **kw: "604800\n")
    assert check_gcs_soft_delete("gs://retained-bucket/prefix") == 604800

    # Empty or non-digit gcloud output returns None (never silently assumes 0s soft-delete!).
    monkeypatch.setattr(subprocess, "check_output", lambda *a, **kw: "\n")
    assert check_gcs_soft_delete("gs://mystery-bucket/prefix") is None

    def _raise_iam(*_a, **_kw):
        raise subprocess.CalledProcessError(1, ["gcloud"], stderr="PERMISSION_DENIED")

    monkeypatch.setattr(subprocess, "check_output", _raise_iam)
    assert check_gcs_soft_delete("gs://restricted-bucket/prefix") is None

    def _raise_timeout(*_a, **_kw):
        raise subprocess.TimeoutExpired(["gcloud"], 30)

    monkeypatch.setattr(subprocess, "check_output", _raise_timeout)
    assert check_gcs_soft_delete("gs://slow-bucket/prefix") is None

    with pytest.raises(ValueError, match="gs://"):
        check_gcs_soft_delete("/local/path")
    with pytest.raises(ValueError, match="Missing GCS bucket"):
        check_gcs_soft_delete("gs:///missing")


def test_budget_zero_limit_disables_cap_and_max_limit_guard_still_applies():
    roles = cloud_runner.ultra_roles(6)
    uncapped = cloud_runner.budget(roles, "auto", 0, 0, pipeline_profile="ultra")
    assert uncapped["limit_usd"] is None
    assert uncapped["planned_upper_usd"] > 0

    with pytest.raises(ValueError, match="Invalid spending limit"):
        cloud_runner.budget(roles, "auto", 0, 999, pipeline_profile="ultra")

    custom_cap = cloud_runner.budget(roles, "auto", 0, 300, pipeline_profile="ultra", max_limit_usd=500.0)
    assert custom_cap["limit_usd"] == 300

    # #323: 6-shard ultra expected cost tracks real ~$25-35 GCP spend instead of timeout x worst-fallback ($136.88),
    # and scales dynamically with dataset size, subset contigs, shard parallelism, machine specs, format, and empirical rates.
    cap100 = cloud_runner.budget(roles, "auto", 0, 100, allow_remote=True, pipeline_profile="ultra")
    assert 20.0 <= cap100["expected_usd"] <= 35.0
    assert cap100["expected_usd"] < cap100["planned_expected_usd"] < cap100["planned_upper_usd"]
    assert cap100["planned_expected_usd"] <= 45.0
    with pytest.raises(ValueError, match="exceeds limit"):
        cloud_runner.budget(roles, "auto", 0, 15, allow_remote=True, pipeline_profile="ultra")

    # 1. Dataset size scaling: 2x deeper WGS/RNA raises expected runtime and cost monotonically.
    small_cap = cloud_runner.budget(
        roles, "auto", 0, 200, allow_remote=True, pipeline_profile="ultra",
        input_sizes_bytes={"normal": 20 << 30, "tumor": 20 << 30, "rna": 10 << 30},
    )
    deep_cap = cloud_runner.budget(
        roles, "auto", 0, 200, allow_remote=True, pipeline_profile="ultra",
        input_sizes_bytes={"normal": 110 << 30, "tumor": 110 << 30, "rna": 46 << 30},
    )
    assert small_cap["expected_usd"] < cap100["expected_usd"] < deep_cap["expected_usd"]
    assert deep_cap["expected_stage_minutes"]["normal"] > cap100["expected_stage_minutes"]["normal"] > small_cap["expected_stage_minutes"]["normal"]

    # 2. Subset contigs (chr20 = ~2.1% of GRCh38) scales both compute and egress sharply downward.
    chr20_cap = cloud_runner.budget(
        cloud_runner.ultra_roles(1), "auto", 0, 100, allow_remote=True, pipeline_profile="ultra",
        subset_contigs=("chr20",),
    )
    assert 0.015 <= chr20_cap["cost_model"]["genome_fraction"] <= 0.03
    assert chr20_cap["expected_usd"] < 8.0

    # 3. Shard parallelism (12 shards vs 6 shards) reduces per-shard expected duration.
    cap12 = cloud_runner.budget(cloud_runner.ultra_roles(12), "auto", 0, 100, allow_remote=True, pipeline_profile="ultra")
    assert cap12["expected_stage_minutes"]["call_phase_shard_00"] < cap100["expected_stage_minutes"]["call_phase_shard_00"]

    # 4. Machine capability scaling: 2x G4 Blackwell is faster per shard than 4x T4.
    t4_cap = cloud_runner.budget(roles, "T4", 0, 200, allow_remote=True, pipeline_profile="ultra")
    assert t4_cap["expected_stage_minutes"]["call_phase_shard_00"] > cap100["expected_stage_minutes"]["call_phase_shard_00"]

    # 5. CRAM v3.1 vs BAM scales cross-region handoff egress (~3.6x).
    bam_cap = cloud_runner.budget(roles, "auto", 0, 100, allow_remote=True, pipeline_profile="ultra", wgs_format="bam")
    assert bam_cap["cost_model"]["cross_region_egress_gib"] > 3.0 * cap100["cost_model"]["cross_region_egress_gib"]
    assert bam_cap["storage_and_network_usd"] > cap100["storage_and_network_usd"]

    # 6. Empirical progress/timing overrides take precedence over analytical throughput estimates.
    emp_cap = cloud_runner.budget(
        roles, "auto", 0, 100, allow_remote=True, pipeline_profile="ultra",
        empirical_durations={"normal": 900.0, "call_phase_shard": 300.0},
    )
    assert emp_cap["expected_stage_minutes"]["normal"] == 15.0
    assert emp_cap["cost_model"]["stages"]["normal"]["source"] == "empirical"
    assert emp_cap["expected_stage_minutes"]["call_phase_shard_00"] == 5.0
    assert emp_cap["cost_model"]["stages"]["call_phase_shard_00"]["source"] == "empirical"


def test_dynamic_region_resolution_provisioning_and_cram_locality(tmp_path: Path):
    assert region_from_zone("us-west1-b") == "us-west1"
    assert region_from_zone("invalid", default="us-east1") == "us-east1"
    assert region_from_subnet("projects/p/regions/europe-west4/subnetworks/priv") == "europe-west4"
    assert region_from_subnet("private-us-central1") == "us-central1"
    assert default_zones_for_region("us-east1", primary_zone="us-east1-d")[0] == "us-east1-d"

    assert cloud_runner.resolve_provisioning_policy("auto") == {"G4": "flex_start", "H100": "flex_start"}
    assert cloud_runner.resolve_provisioning_policy("spot")["H100"] == "spot"
    with pytest.raises(ValueError, match="Unsupported provisioning"):
        cloud_runner.resolve_provisioning_policy("preemptible_weird")

    args = SimpleNamespace(
        project="demo-proj",
        zone="us-west1-b",
        subnet="projects/demo-proj/regions/us-west1/subnetworks/priv",
        remote_subnet="projects/demo-proj/regions/us-central1/subnetworks/gpu",
        pipeline_profile="ultra",
        accelerator="auto",
        provisioning="spot",
        internal_ssh=True,
    )
    sites = cloud_runner.gcp_sites_for_stage("call_phase_shard_00", args)
    assert len(sites) == 2
    assert sites[0].region == "us-west1"
    assert sites[0].subnet == "priv"
    assert sites[1].region == "us-central1"
    assert sites[1].subnet == "gpu"
    assert sites[1].provisioning_for("H100") == "spot"

    # CRAM v3.1 locality transfer estimate is dramatically smaller than BAM.
    spec = cloud_runner.build(
        tmp_path,
        cloud_runner.ultra_roles(6),
        SimpleNamespace(
            mode="plan",
            project="demo-proj",
            subnet="priv",
            storage="gs://b/out",
            zone="us-east1-b",
            accelerator="auto",
            pipeline_profile="ultra",
            remote_subnet="priv-central",
        ),
        {"run_id": "locality-cram-test"},
    )
    data = {
        "normal": {"size": 58 << 30},
        "tumor": {"size": 55 << 30},
        "ref": {"size": 3 << 30},
    }
    loc_cram = cloud_runner.plan_cloud_locality(spec, data)
    loc_bam = cloud_runner.plan_cloud_locality(spec, data, wgs_format="bam")
    assert loc_cram["total_transfer_usd"] < loc_bam["total_transfer_usd"]


def test_remote_launcher_upfront_validation_and_relative_local_manifest_staging(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    parser = cloud_remote.build_parser()
    base = [
        "--manifest", "benchmarks/colo829-gdc-v49.yaml",
        "--project", "demo-proj",
        "--subnet", "priv",
        "--storage", "gs://demo-bucket/runs",
    ]
    for bad_args, err_pat in (
        ([*base, "--scratch-storage", "/local/scratch"], "--scratch-storage must be a gs://"),
        ([*base, "--native-image", "img-only"], "Specify both --native-image and --native-image-id"),
        ([*base, "--baked-env", "gs://b/e.yaml", "--native-image", "img", "--native-image-id", "123"], "Use --baked-env"),
        ([*base, "--accelerator", "H100"], "--accelerator H100 requires --remote-subnet"),
        ([*base, "--accelerator", "L4", "--remote-subnet", "priv-c"], "--remote-subnet requires"),
        ([*base, "--pipeline-profile", "legacy", "--accelerator", "G4", "--remote-subnet", "priv-c"],
         "--remote-subnet requires"),
    ):
        with pytest.raises(ValueError, match=err_pat):
            cloud_remote.build_controller_spec(parser.parse_args(bad_args))

    # Relative local custom manifest outside repo is automatically staged to GCS.
    custom = tmp_path / "custom_patient.yaml"
    custom.write_text("patient_id: PT_CUSTOM\nassays: []\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    spec, uploads = cloud_remote.build_controller_spec(
        parser.parse_args([
            "--manifest", "custom_patient.yaml",
            "--project", "demo-proj",
            "--subnet", "priv",
            "--storage", "gs://demo-bucket/runs",
        ])
    )
    assert any(src == custom.resolve() and dst.endswith("/inputs/manifest.yaml") for src, dst in uploads)
    assert "manifest.yaml" in spec.gcs_input_files
    assert '"$MAGNETAR_CONTROLLER_RUN_DIR/inputs/manifest.yaml"' in spec.workflow_command


def test_bind_without_stream_reads_attribute_and_cram_defaults(tmp_path: Path):
    pytest.importorskip("runplz", minversion="5.10.0")
    # Regression test: calling bind() with a minimal Namespace lacking stream_reads/wgs_format must not NameError.
    for label, subset in (("full", None), ("chr20", "chr20")):
        root = tmp_path / label
        root.mkdir()
        args = SimpleNamespace(
            mode="plan",
            project="demo-proj",
            subnet="priv-east",
            storage="gs://demo-bucket/out",
            zone="us-east1-b",
            accelerator="auto",
            pipeline_profile="ultra",
            subset_contigs=subset,
        )
        roles = cloud_runner.ultra_roles(1 if subset else 6)
        spec = cloud_runner.build(root, roles, args, {"run_id": f"bind-{label}"})
        stages = {s.stage_id: s.to_dict() for s in spec.stages}
        links = cloud_runner.handoffs(stages, spec, args)
        data = {
            k: {"uri": f"gs://demo-bucket/{k}", "version": "1", "size": 1000, "crc32c": "aaaa=="}
            for k in (*cloud_runner.ALIGN, "ref", "gtf")
        }
        cloud_runner.prepare_code(root / "code")
        normal_stage = spec.stage_map()["normal"]
        cloud_runner.bind(root / "code", spec, normal_stage, args, data, links)
        job_src = (root / "code" / "job_normal.py").read_text(encoding="utf-8")
        assert "'wgs_format': 'cram'" in job_src
        expected_stream = "'stream_reads': False" if subset else "'stream_reads': True"
        assert expected_stream in job_src


def test_placement_pool_survives_transient_quota_snapshot_error_and_falls_over(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from runplz import quota as rp_quota

    def _plan(region: str, machine: str) -> dict:
        return {
            "ok": True,
            "worker": {
                "detached": False,
                "reuse": False,
                "on_finish": "delete",
                "lifetime": {"termination_action": "DELETE", "survives_launcher_loss": True, "worker_lifetime_seconds": 600},
            },
            "candidates": [
                {
                    "provider": "gcp",
                    "project": "demo-proj",
                    "region": region,
                    "zone": f"{region}-b",
                    "machine": machine,
                    "gpu": "H100",
                    "gpu_count": 2,
                    "vcpus": 52,
                    "memory_gb": 468,
                    "boot_type": "pd-ssd",
                    "boot_gb": 1000,
                    "provisioning": "flex_start",
                }
            ],
        }

    spawned: list[str] = []

    class _FakeFn:
        def __init__(self, label: str):
            self.label = label

        def spawn(self, *args, retries=0):
            spawned.append(self.label)
            return f"handle:{self.label}"

    pool = PlacementPool(
        [(_FakeFn("r1"), _plan("us-east1", "g4-standard-96")), (_FakeFn("r2"), _plan("us-central1", "a3-highgpu-2g"))],
        tmp_path / "placements.jsonl",
        allow_multi_provider=True,
        allow_flex_start=True,
    )

    def _flaky_snapshot(candidate, **_kw):
        if candidate["region"] == "us-east1":
            raise TimeoutError("regions describe timed out")
        return {"regional_quotas": {"CPUS": {"limit": 1000, "usage": 0}}}

    monkeypatch.setattr(rp_quota, "snapshot", _flaky_snapshot)
    monkeypatch.setattr(rp_quota, "assess", lambda *_a, **_kw: {"status": "fits", "checks": []})

    handle = pool.spawn()
    assert handle == "handle:r2"
    assert spawned == ["r2"]
    events = (tmp_path / "placements.jsonl").read_text(encoding="utf-8")
    assert "quota snapshot error" in events


def test_prewarm_controller_fails_over_on_synchronous_pool_warm_stockout(tmp_path: Path):
    class _StockoutError(RuntimeError):
        worker_created = False

    def _plan(machine: str, gpu: str) -> dict:
        return {
            "ok": True,
            "worker": {
                "detached": False,
                "reuse": False,
                "on_finish": "delete",
                "lifetime": {"termination_action": "DELETE", "survives_launcher_loss": True, "worker_lifetime_seconds": 600},
            },
            "candidates": [
                {
                    "provider": "gcp",
                    "project": "demo-proj",
                    "region": "us-east1",
                    "zone": "us-east1-b",
                    "machine": machine,
                    "gpu": gpu,
                    "gpu_count": 2,
                    "vcpus": 48,
                    "memory_gb": 192,
                    "boot_type": "pd-ssd",
                    "boot_gb": 1000,
                    "provisioning": "flex_start",
                }
            ],
        }

    warm_calls: list[str] = []

    class _FakePool:
        def warm(self, fn):
            warm_calls.append(fn.label)
            if fn.label == "primary":
                raise _StockoutError("ZONE_RESOURCE_POOL_EXHAUSTED")
            return SimpleNamespace(add_done_callback=lambda cb: None)

    class _FakeFn:
        def __init__(self, label: str, worker_pool):
            self.label = label
            self.app = SimpleNamespace(worker_pool=worker_pool)

    fake_pool = _FakePool()
    fn1 = _FakeFn("primary", fake_pool)
    fn2 = _FakeFn("fallback", fake_pool)
    ppool = PlacementPool(
        [(fn1, _plan("g4-standard-96", "G4")), (fn2, _plan("a3-highgpu-2g", "H100"))],
        tmp_path / "p.jsonl",
        allow_flex_start=True,
    )
    ledger = StockoutLedger()
    ctrl = PrewarmController(
        None,
        {"normal": (("shard_00", fn1),)},
        stockout_ledger=ledger,
        placement_pools={"shard_00": ppool},
    )
    started = ctrl.on_publication("normal", fields={"uploaded_bytes": 10 << 20})
    assert len(started) == 1
    assert warm_calls == ["primary", "fallback"]
    assert ledger.is_stocked_out(_plan("g4-standard-96", "G4")["candidates"][0]) is True
    assert ctrl.summary()["attempted"][0]["machine"] == "a3-highgpu-2g"
