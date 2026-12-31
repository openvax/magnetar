"""Tests for runplz 5.14 capability scheduling, DAG cut-minimization, live telemetry, and sharding."""

from __future__ import annotations

import itertools
import os
import shutil
import subprocess
import time
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

import pytest

from magnetar import Pipeline
from magnetar.cloud_pipeline import pins as evidence
from magnetar.cloud_pipeline import runner as benchmark
from magnetar.cloud_pipeline import sharding, worker
from magnetar.dispatch import PlacementTrace, dispatch_ready, observe_run
from magnetar.locality import Route, Site
from magnetar.matching import capability_rank_key, match_workflow, plan_dag_locality
from magnetar.operations import read_decisions, render_status, telemetry_alerts
from magnetar.placement import PlacementPool, PrewarmController, expand_accelerator_plans
from magnetar.providers import order_zones, safe_to_delete_network

rp = pytest.importorskip("runplz", minversion="5.14.0")
inv = pytest.importorskip("runplz.inventory")
quota = pytest.importorskip("runplz.quota")
readiness = pytest.importorskip("runplz.readiness")


def test_capability_matching_ranks_cpu_bound_gpu_shapes_by_cores_and_flops(tmp_path):
    """Flexible scheduling over cores, FLOPS, VRAM, and vCPU/GPU ratio without GPU SKU pinning."""
    wf = (
        Pipeline("cap", output_uri=str(tmp_path))
        .stage(
            "somatic",
            tool="deepsomatic",
            cpu=48,
            ram_gb=300,
            vram_gb=24,
            min_gpus=2,
            command=("echo", "call"),
            params={
                "bottleneck": "cpu_bound",
                "min_cuda_cc": "8.0",
                "min_gpu_tflops": "400",
                "min_vcpu_per_gpu": "24",
                "require_independent_expiry": "true",
            },
        )
        .build()
    )
    scope_gce = inv.Scope("gcp", "demo", "us-central1", ("us-central1-b",))
    gce_catalog = {
        **scope_gce.observation("catalog", 600),
        "status": "observed",
        "provisioning": "flex_start",
        "worker_lifetime_seconds": 7200,
        "machines": ["a3-highgpu-2g", "g4-standard-192", "a2-highgpu-4g"],
        "offerings": [
            {
                "zone": "us-central1-b", "machine": "a3-highgpu-2g", "vcpus": 52, "memory_gb": 468,
                "gpu_bundled": True, "gpu": "H100", "gpu_count": 2, "gpu_memory_gb": 80,
            },
            {
                "zone": "us-central1-b", "machine": "g4-standard-192", "vcpus": 192, "memory_gb": 720,
                "gpu_bundled": True, "gpu": "G4", "gpu_count": 4, "gpu_memory_gb": 96,
            },
            {
                "zone": "us-central1-b", "machine": "a2-highgpu-4g", "vcpus": 48, "memory_gb": 340,
                "gpu_bundled": True, "gpu": "A100-40GB", "gpu_count": 4, "gpu_memory_gb": 40,
            },
        ],
    }
    scope_aws = inv.Scope("aws", "123456789012", "us-east-1", ("us-east-1a",))
    aws_catalog = {
        **scope_aws.observation("catalog", 600),
        "status": "observed",
        "provisioning": "spot",
        "machines": ["p5.48xlarge"],
        "offerings": [
            {
                "zone": "us-east-1a", "machine": "p5.48xlarge", "vcpus": 192, "memory_gb": 2048,
                "gpu_bundled": True, "gpu": "H100", "gpu_count": 8, "gpu_memory_gb": 80,
            },
        ],
    }

    report = match_workflow(wf, [gce_catalog, aws_catalog], home="gcp/us-central1")["somatic"]
    # g4-standard-192 (192 vCPUs, 48 vCPU/GPU) ranks ahead of a3-highgpu-2g (52 vCPUs) for cpu_bound somatic.
    assert [m["machine"] for m in report["matches"]] == ["g4-standard-192", "a3-highgpu-2g"]
    excluded = {e["machine"]: e["reason"] for e in report["excluded"]}
    assert excluded["a2-highgpu-4g"] == "insufficient vCPU-to-GPU ratio"
    assert "launcher loss" in excluded["p5.48xlarge"]


def test_plan_dag_locality_prefers_streaming_raw_dna_to_gpu_region_and_fails_closed(tmp_path):
    """Whole-DAG cut-minimization chooses raw DNA streaming (~113 GiB) over intermediate BAM egress (~130 GiB)."""
    args = Namespace(
        mode="plan", project="p", subnet="s", storage="gs://b/r", zone="us-east1-b", accelerator="auto",
    )
    roles = (*benchmark.ALIGN, "germline", "somatic", "phase", "evidence", "rank")
    spec = benchmark.build(tmp_path, roles, args, {"run_id": "colo"})
    data = {
        "normal": {"size": 58 << 30},
        "tumor": {"size": 55 << 30},
        "rna": {"size": 8 << 30},
        "ref": {"size": 3 << 30},
    }
    plan = benchmark.plan_cloud_locality(spec, data, max_usd=5.32)
    # Streaming normal+tumor raw uBAMs into us-central1 keeps germline/somatic/phase local there ($0 BAM egress),
    # while RNA, evidence, and rank remain in us-east1.
    assert plan["selected_regions"]["normal"] == "gcp/us-central1"
    assert plan["selected_regions"]["tumor"] == "gcp/us-central1"
    assert plan["selected_regions"]["germline"] == "gcp/us-central1"
    assert plan["selected_regions"]["somatic"] == "gcp/us-central1"
    assert plan["selected_regions"]["phase"] == "gcp/us-central1"
    assert plan["selected_regions"]["rna"] == "gcp/us-east1"
    assert plan["selected_regions"]["rank"] == "gcp/us-east1"
    assert plan["total_transfer_usd"] < 2.75

    # Missing route pricing must fail closed instead of guessing transfer costs.
    with pytest.raises(RuntimeError, match="transfer price"):
        plan_dag_locality(
            spec,
            home="gcp/us-east1",
            candidate_regions={"somatic": ("gcp/us-central1",)},
            edge_bytes={("normal", "somatic"): 60 << 30},
            routes=(),
            max_usd=10.0,
        )


def test_placement_pool_capability_ranking_and_readiness_gate(tmp_path, monkeypatch):
    """PlacementPool enforces runplz 5.12 readiness receipts and ranks targets by capability_rank_key."""
    cfg_ok = rp.GcpConfig(
        project="proj",
        zone="us-central1-b",
        subnet="private",
        no_address=True,
        readiness=readiness.Profile(software="colo829-v2", return_path=True, ttl_seconds=600),
    )
    good_receipt = readiness.Receipt(readiness.scope_key(cfg_ok), time.time(), (("return_path", True),))
    cfg_ready = rp.GcpConfig(
        project="proj",
        zone="us-central1-b",
        subnet="private",
        no_address=True,
        readiness=cfg_ok.readiness,
        readiness_receipt=good_receipt,
    )
    cfg_stale = rp.GcpConfig(
        project="proj",
        zone="us-central1-b",
        subnet="private",
        no_address=True,
        readiness=cfg_ok.readiness,
        readiness_receipt=readiness.Receipt(readiness.scope_key(cfg_ok), 1.0, (("return_path", True),)),
    )

    def make_choice(machine, vcpus, gpu, gpu_count, cfg):
        plan = {
            "ok": True,
            "worker": {
                "on_finish": "delete",
                "detached": False,
                "reuse": False,
                "lifetime": {"termination_action": "DELETE", "survives_launcher_loss": True},
            },
            "candidates": [{
                "provider": "gcp",
                "project": "proj",
                "region": "us-central1",
                "zone": "us-central1-b",
                "machine": machine,
                "vcpus": vcpus,
                "memory_gb": vcpus * 4,
                "gpu": gpu,
                "gpu_count": gpu_count,
                "boot_type": "pd-ssd",
                "boot_gb": 1000,
                "provisioning": "on_demand",
            }],
        }
        launched = []
        fn = SimpleNamespace(
            app=SimpleNamespace(gcp_config=cfg),
            spawn=lambda *a, **kw: launched.append(machine) or machine,
        )
        return (fn, plan), launched

    choice_stale_big, launched_stale = make_choice("g4-standard-192", 192, "G4", 4, cfg_stale)
    choice_ready_h100, launched_h100 = make_choice("a3-highgpu-2g", 52, "H100", 2, cfg_ready)

    monkeypatch.setattr(quota, "snapshot", lambda c: {})
    monkeypatch.setattr(quota, "assess", lambda *a, **kw: {"status": "fits"})

    pool = PlacementPool(
        [choice_ready_h100, choice_stale_big],
        tmp_path / "placements.jsonl",
        rank_key=lambda c, _: capability_rank_key(c, bottleneck="cpu_bound"),
        check_readiness=True,
    )
    # g4-standard-192 sorts first by cpu_bound rank_key, gets rejected by stale readiness,
    # and PlacementPool safely falls through to ready a3-highgpu-2g.
    assert pool.spawn() == "a3-highgpu-2g"
    assert not launched_stale
    assert launched_h100 == ["a3-highgpu-2g"]
    log_text = (tmp_path / "placements.jsonl").read_text()
    assert "readiness stale" in log_text and "readiness ready" in log_text


def test_attachment_coverage_and_network_dependency_safety(monkeypatch):
    """runplz 5.11 attachment_coverage and network.dependencies fail closed on shared VMs."""
    scope = inv.Scope("gcp", "demo", "us-east1", ("us-east1-c",))
    candidate = {
        "provider": "gcp", "project": "demo", "zone": "us-east1-c", "region": "us-east1",
        "machine": "n1-highmem-96", "gpu": "T4", "gpu_count": 4,
        "accelerator": "type=nvidia-tesla-t4,count=4", "provisioning": "on_demand",
    }

    def snap(s, machines):
        return {
            **s.observation("catalog", 600),
            "status": "observed",
            "offerings": [{
                "zone": "us-east1-c", "machine": "n1-highmem-96", "attached": [],
                "attachment_coverage": "complete", "zonal_device_status": "observed",
            }],
        }

    reasons = []
    monkeypatch.setattr(inv, "snapshot", snap)
    order_zones(scope, [candidate], record=lambda msg, **kw: reasons.append(msg))
    assert reasons == ["catalog attachment unsupported, no forecast"]

    now = time.time()
    unsafe_shared = {
        "observed_at": now, "ttl_seconds": 60, "status": "observed",
        "observed_vms": 4, "nat_mappings": 4, "unknowns": [],
    }
    ok, why = safe_to_delete_network(unsafe_shared)
    assert not ok and any("observed_vms=4" in r for r in why)

    unsafe_unknown = {
        "observed_at": now, "ttl_seconds": 60, "status": "partial",
        "observed_vms": 0, "nat_mappings": 0, "unknowns": ["shared_projects_unavailable"],
    }
    ok, why = safe_to_delete_network(unsafe_unknown)
    assert not ok and any("shared_projects_unavailable" in r for r in why)

    safe_empty = {
        "observed_at": now, "ttl_seconds": 60, "status": "observed",
        "observed_vms": 0, "nat_mappings": 0, "unknowns": [],
    }
    assert safe_to_delete_network(safe_empty) == (True, ())


def test_live_telemetry_observations_stream_into_decisions_and_dashboard(tmp_path):
    """runplz 5.13 handle.observations(cursor) streams live telemetry and upload progress."""
    now = time.time()
    obs_batches = [
        {
            "status": "active",
            "cursor": 2,
            "events": [
                {
                    "kind": "sample", "task": "deepsomatic", "observed_at": now,
                    "observed": {"cpu_percent": 94.5, "gpu_percent": 68.0, "ram_bytes": 120 << 30},
                },
                {
                    "kind": "publication", "observed_at": now + 1,
                    "uploaded_bytes": 4 << 30, "upload_seconds": 5.2, "retries": 0,
                },
            ],
        },
        {"status": "finished", "cursor": 2, "events": []},
    ]

    class ObservedHandle:
        def __init__(self):
            self.calls = 0

        def done(self):
            return self.calls >= 1

        def result(self):
            return {"ok": True}

        def observations(self, cursor=0):
            idx = min(self.calls, len(obs_batches) - 1)
            self.calls += 1
            batch = obs_batches[idx]
            return {**batch, "events": [] if cursor >= batch["cursor"] else batch["events"]}

    stages = {"somatic": {"stage_id": "somatic", "resources": {"min_cpu": 96, "min_memory_gb": 360}}}
    observe_run(dispatch_ready, stages, {"somatic": SimpleNamespace(spawn=ObservedHandle)}, None, 1, tmp_path, "r1")
    decisions = read_decisions(tmp_path / "decisions.jsonl", "r1", {"somatic"})
    by_kind = {d["decision"]: d for d in decisions}
    assert "telemetry" in by_kind
    assert by_kind["telemetry"]["cpu_percent"] == 94.5
    assert by_kind["telemetry"]["gpu_percent"] == 68.0
    assert "publication" in by_kind
    assert by_kind["publication"]["uploaded_bytes"] == 4 << 30

    html = render_status(
        {
            "run_id": "r1", "state": "completed", "elapsed_s": 12.0, "last_event": None,
            "stages": [{"stage": "somatic", "state": "completed", "done": 1, "total": 1, "cached": 0, "elapsed_s": 12.0, "start_s": 0.0}],
            "decisions": decisions,
        },
        dashboard=True,
    )
    assert "94.5 % CPU" in html and "68.0 % GPU" in html and "4.00 GiB uploaded" in html
    _ = PlacementTrace  # keep direct import exercised


def test_subchromosome_somatic_shards_exact_full_wgs_coverage_and_coding_first():
    """Shards split chr4/chr10/chr1/chr2/chrY and cover 100% of GRCh38 primary contigs with zero gaps/overlaps."""
    shards = sharding.somatic_shards(6)
    assert len(shards) == 6
    all_regions = [r for shard in shards for r in shard.regions]
    # Verify chr4 was split across multiple sub-intervals.
    chr4_intervals = [r for r in all_regions if r[0] == "chr4"]
    assert len(chr4_intervals) == 4
    # Exact disjoint union must reconstruct every contig 0..length with zero overlap.
    by_chrom: dict[str, list[tuple[int, int]]] = {}
    for chrom, s, e in all_regions:
        by_chrom.setdefault(chrom, []).append((s, e))
    assert set(by_chrom) == set(sharding.GRCH38_CONTIG_LENGTHS)
    for chrom, length in sharding.GRCH38_CONTIG_LENGTHS.items():
        spans = sorted(by_chrom[chrom])
        assert spans[0][0] == 0 and spans[-1][1] == length
        for (_, prev_e), (next_s, _) in itertools.pairwise(spans):
            assert prev_e == next_s

    # Coding-first mode: priority shard + non-coding complement also form an exact disjoint partition.
    coding = (("chr1", 1_000_000, 1_050_000), ("chr4", 50_000_000, 50_100_000), ("chr17", 7_660_000, 7_690_000))
    cf_shards = sharding.somatic_shards(6, coding_intervals=coding, coding_first=True)
    assert cf_shards[0].is_coding_priority and cf_shards[0].shard_id == "shard_00_coding"
    assert len(cf_shards) == 6
    cf_by_chrom: dict[str, list[tuple[int, int]]] = {}
    for shard in cf_shards:
        for chrom, s, e in shard.regions:
            cf_by_chrom.setdefault(chrom, []).append((s, e))
    for chrom, length in sharding.GRCH38_CONTIG_LENGTHS.items():
        spans = sorted(cf_by_chrom[chrom])
        assert spans[0][0] == 0 and spans[-1][1] == length
        for (_, prev_e), (next_s, _) in itertools.pairwise(spans):
            assert prev_e == next_s


def test_g4_blackwell_caller_plan_and_sharded_pbrun():
    """g4-standard-192 (4x RTX PRO 6000, 192 vCPUs) and BED-sharded pbrun produce valid plans."""
    plan = worker.caller_plan("deepsomatic", 4, 720, gpu="G4", cpus=192)
    assert plan["gpu_model"] == "G4"
    assert plan["streams_per_gpu"] == 2
    assert plan["producer_threads"] >= 128
    assert plan["container_gib"] == 560
    cmd = worker.pbrun("deepsomatic", 4, host_gib=720, gpu="G4", cpus=192, interval_bed="shard_00.bed")
    assert cmd[cmd.index("--interval-file") + 1] == "/work/shard_00.bed"
    assert "-L" not in cmd
    assert cmd.count("--interval-file") == 1
    assert evidence.LATEST_PINS["vaxrank"] == "4.4.0"
    assert evidence.LATEST_PINS["isovar"] == "2.41.2"
    assert evidence.LATEST_PINS["topiary"] == "6.71.2"
    assert evidence.LATEST_PINS["mhctools"] == "4.55.1"
    assert evidence.LATEST_PINS["mhcflurry"] == "2.5.46"
    assert evidence.LATEST_PINS["varcode"] == "15.21.15"
    assert evidence.LATEST_PINS["orfdata"] == "0.89.1"
    assert evidence.LATEST_PINS["pyensembl"] == "2.48.10"


@pytest.mark.skipif(shutil.which("samtools") is None, reason="samtools not installed")
def test_bai_range_bam_slicer_recovers_exact_reads_across_bgzf_blocks(tmp_path):
    """BAI-guided BGZF byte slicing extracts exact alignments for target regions without corrupting boundaries."""
    sam_lines = ["@HD\tVN:1.6\tSO:coordinate", "@SQ\tSN:chr1\tLN:500000", "@SQ\tSN:chr2\tLN:500000"]
    seq = "ACGT" * 250  # 1000 bp reads to force multiple BGZF blocks
    qual = "I" * 1000
    for chrom in ("chr1", "chr2"):
        for idx in range(200):
            pos = 1 + idx * 2000
            sam_lines.append(f"r_{chrom}_{idx}\t0\t{chrom}\t{pos}\t60\t1000M\t*\t0\t0\t{seq}\t{qual}")
    bam = tmp_path / "full.bam"
    subprocess.run(["samtools", "view", "-bo", str(bam), "-"], input="\n".join(sam_lines) + "\n", text=True, check=True)
    subprocess.run(["samtools", "index", str(bam)], check=True)

    full_bytes = bam.read_bytes()
    bai_bytes = (tmp_path / "full.bam.bai").read_bytes()
    regions = (("chr2", 100_000, 200_000),)
    sliced = tmp_path / "sliced.bam"
    stats = sharding.slice_bam_by_bai(
        lambda off, ln: full_bytes[off : off + ln], len(full_bytes), bai_bytes, regions, sliced,
    )
    assert stats["fetched_bytes"] < stats["source_bytes"]
    subprocess.run(["samtools", "quickcheck", "-v", str(sliced)], check=True)
    subprocess.run(["samtools", "index", str(sliced)], check=True)
    expected = subprocess.check_output(["samtools", "view", str(bam), "chr2:100001-200000"], text=True).splitlines()
    actual = subprocess.check_output(["samtools", "view", str(sliced), "chr2:100001-200000"], text=True).splitlines()
    assert len(expected) > 20
    assert actual == expected
    _ = Route, Site


def test_resource_profile_and_rendered_script_support_runplz_515_accelerator(tmp_path):
    """ResourceProfile & Pipeline.stage() serialize and render native runplz 5.15 Accelerator(...)."""
    import ast

    from magnetar.workflow import ResourceProfile, WorkflowSpec

    wf = (
        Pipeline("accel", output_uri=str(tmp_path), backend="slurm", gpu=True)
        .stage(
            "train",
            tool="deepsomatic",
            cpu=16,
            ram_gb=64,
            vram_gb=48,
            min_gpus=2,
            accelerator_kind="gpu",
            accelerator_runtimes=("cuda", "rocm"),
            accelerator_features=("bf16",),
            command=("echo", "train"),
        )
        .build()
    )
    stage = wf.stage_map()["train"]
    assert stage.resources.uses_accelerator_spec and stage.resources.uses_gpu
    assert "accel=gpu[cuda|rocm]>=48Gx2[bf16]" in wf.render_summary()
    reloaded = WorkflowSpec.from_dict(wf.to_dict())
    assert reloaded.stage_map()["train"].resources == stage.resources

    opts = stage.resources.runplz_options()
    assert "gpu" not in opts and "min_gpu_memory" not in opts and "min_gpus" not in opts
    assert opts["accelerator"] == rp.Accelerator(
        kind="gpu", runtimes=("cuda", "rocm"), min_memory_gb=48, count=2, features=("bf16",),
    )

    script = wf.render_runplz()
    ast.parse(script)
    assert "from runplz import Accelerator," in script
    assert "accelerator=Accelerator(kind='gpu', runtimes=('cuda', 'rocm'), min_memory_gb=48, count=2, features=('bf16',))" in script

    with pytest.raises(ValueError, match="named gpu"):
        ResourceProfile(gpu="H100", accelerator_features=("bf16",))
    with pytest.raises(ValueError, match="CUDA-only"):
        ResourceProfile(accelerator_runtimes=("rocm",), min_cuda_cc=(8, 0))


def test_live_runplz_515_capability_resolution_gce_g4_and_multi_backend_slurm(tmp_path, monkeypatch):
    """Live offline runplz 5.15 Accelerator resolution across GCE (incl. G4), EC2, and Slurm ROCm/TPU."""
    import json

    # 1. Live COLO829 G4 realization via benchmark.bind() with zero mocks.
    g4_root = tmp_path / "g4"
    g4_root.mkdir()
    args = Namespace(
        mode="plan",
        project="example",
        subnet="private",
        storage="gs://example/results",
        zone="us-east1-b",
        accelerator="G4",
    )
    roles = (*benchmark.ALIGN, "germline", "somatic", "phase", "evidence", "rank")
    spec = benchmark.build(g4_root, roles, args, {"run_id": "g4demo"})
    stages = {s.stage_id: s.to_dict() for s in spec.stages}
    plans = benchmark.handoffs(stages, spec, args)
    data = {k: {"uri": "gs://example/data", "version": "123", "size": 19} for k in (*benchmark.ALIGN, "ref", "gtf")}
    benchmark.prepare_code(g4_root / "code")
    for role in ("germline", "somatic"):
        stage = spec.stage_map()[role]
        benchmark.bind(g4_root / "code", spec, stage, args, data, plans)
        plan = json.loads((g4_root / f"{role}.plan.json").read_text())
        first = plan["candidates"][0]
        assert first["gpu"] == "G4"
        assert first["boot_type"] == "hyperdisk-balanced"
        assert first["nic_type"] == "GVNIC"
        assert first["minimum_driver_major"] == 580
        assert first["machine"] == "g4-standard-192"

    # 2. One capability-annotated function expanded across GCE, EC2, and Slurm (ROCm + TPU).
    from runplz import Accelerator, App, AwsConfig, Device, GcpConfig, Image, SlurmConfig

    app = App(
        "cap-demo",
        gcp_config=GcpConfig(project="example", zone="us-central1-b", boot_disk_type="hyperdisk-balanced"),
        aws_config=AwsConfig(region="us-east-1"),
        slurm_config=SlurmConfig(
            runtime="apptainer",
            devices=(
                Device("gpu:mi300x", "rocm", memory_gb=192, count=4, features=("bf16", "fp8")),
            ),
        ),
    )

    @app.function(
        image=Image.from_registry("ubuntu:24.04"),
        min_cpu=32,
        min_memory=128,
        accelerator=Accelerator(
            kind="gpu",
            runtimes=("cuda", "rocm"),
            min_memory_gb=48,
            count=2,
            features=("bf16",),
        ),
    )
    def call_somatic():
        return "ok"

    choices, _excluded = expand_accelerator_plans(
        call_somatic,
        [
            ("gcp", {"repo_root": tmp_path}, {"spot": True}),
            ("slurm", {"repo_root": tmp_path}),
            ("aws", {"repo_root": tmp_path}, {"spot": True}),
        ],
        worker_lifetime_seconds=3600,
    )
    by_backend = {plan["worker"]["backend"]: (fn, plan) for fn, plan in choices}
    assert {"gcp", "slurm"}.issubset(by_backend)
    gcp_devices = {d["name"] for d in by_backend["gcp"][1]["worker"]["devices"]}
    assert "G4" in gcp_devices and "H100" in gcp_devices and "T4" not in gcp_devices
    assert by_backend["slurm"][1]["worker"]["devices"][0]["runtime"] == "rocm"
    assert by_backend["slurm"][1]["worker"]["accelerator_source"] == "site"

    # PlacementPool accepts multi-provider capability plans (including Slurm ROCm) and logs resolved devices.
    launched = []
    slurm_fn, slurm_plan = by_backend["slurm"]
    gcp_fn, gcp_plan = by_backend["gcp"]
    monkeypatch.setattr(quota, "snapshot", lambda c: {})
    monkeypatch.setattr(quota, "assess", lambda *a, **kw: {"status": "exhausted"})
    pool = PlacementPool(
        [
            (gcp_fn, gcp_plan),
            (SimpleNamespace(app=slurm_fn.app, spawn=lambda *a, **kw: launched.append("slurm-rocm") or "slurm-rocm"), slurm_plan),
        ],
        tmp_path / "cap.placements.jsonl",
        allow_multi_provider=True,
        allow_capability_fallback=True,
    )
    assert pool.spawn() == "slurm-rocm"
    assert launched == ["slurm-rocm"]
    log_text = (tmp_path / "cap.placements.jsonl").read_text()
    assert "accelerator resolved (catalog)" in log_text and "accelerator resolved (site)" in log_text

    # Unsupported configuration fails cleanly before dispatch (e.g. ROCm requested on GCE).
    rocm_only = call_somatic.with_options(
        accelerator=Accelerator(kind="gpu", runtimes=("rocm",), min_memory_gb=48, count=2),
    )
    _, bad_excluded = expand_accelerator_plans(rocm_only, [("gcp", {"repo_root": tmp_path})])
    assert bad_excluded and "No matching gcp accelerator" in bad_excluded[0]["error"]

    # Non-GPU Slurm TPU/XLA device matching in match_workflow + empirical ranking key.
    tpu_wf = (
        Pipeline("tpu", output_uri=str(tmp_path))
        .stage(
            "embed",
            tool="vaxrank",
            cpu=8,
            ram_gb=32,
            min_gpus=2,
            accelerator_kind="tpu",
            accelerator_runtimes=("xla",),
            accelerator_features=("bf16",),
            command=("echo", "embed"),
        )
        .build()
    )
    slurm_scope = inv.Scope("slurm", "hpc", "cluster", ("hpc-a",))
    slurm_catalog = {
        **slurm_scope.observation("catalog", 600),
        "status": "observed",
        "provisioning": "on_demand",
        "machines": ["tpu-node", "gpu-node"],
        "offerings": [
            {
                "zone": "hpc-a", "machine": "tpu-node", "vcpus": 64, "memory_gb": 256,
                "devices": [{"name": "v5e", "kind": "tpu", "runtime": "xla", "memory_gb": 16, "count": 4, "features": ["bf16"]}],
            },
            {
                "zone": "hpc-a", "machine": "gpu-node", "vcpus": 64, "memory_gb": 256,
                "devices": [{"name": "mi300x", "kind": "gpu", "runtime": "rocm", "memory_gb": 192, "count": 4, "features": ["bf16"]}],
            },
        ],
    }
    matched = match_workflow(tpu_wf, [slurm_catalog], home="slurm/cluster")["embed"]
    assert [m["machine"] for m in matched["matches"]] == ["tpu-node"]
    assert "kind" in matched["excluded"][0]["reason"]

    # Empirical ranking prefers faster measured performance (runplz 5.16 Workload estimates).
    fast_measured = {"vcpus": 52, "memory_gb": 468, "gpu": "H100", "gpu_count": 2, "performance": {"status": "estimated", "median_seconds": 420.0}}
    slow_measured = {"vcpus": 192, "memory_gb": 720, "gpu": "G4", "gpu_count": 4, "performance": {"status": "estimated", "median_seconds": 610.0}}
    unmeasured = {"vcpus": 192, "memory_gb": 720, "gpu": "G4", "gpu_count": 4, "performance": {"status": "unknown"}}
    assert sorted([unmeasured, slow_measured, fast_measured], key=lambda c: capability_rank_key(c, bottleneck="empirical")) == [
        fast_measured, slow_measured, unmeasured,
    ]
    assert benchmark.stage_accelerator("somatic").min_cuda_cc == (8, 0)


def test_runplz_516_workload_and_fast_profile_sharded_dag_realization(tmp_path):
    """End-to-end offline realization of fast profile: 6-way G4 sharded DeepSomatic, NVMe, Workload, NativeEnvironment."""
    import ast
    import json

    from magnetar.workflow import WorkflowSpec

    # 1. Pipeline.stage() + rendered script emit runplz 5.16 Workload(...) cleanly.
    wl_wf = (
        Pipeline("wl", output_uri=str(tmp_path), backend="gcp", gpu=True)
        .stage(
            "call",
            tool="deepsomatic",
            cpu=96,
            ram_gb=360,
            gpu="G4",
            min_gpus=2,
            workload_key="colo829.somatic_shard.v2",
            workload_units=6,
            workload_unit="shard",
            command=("echo", "call"),
        )
        .build()
    )
    stage = wl_wf.stage_map()["call"]
    assert WorkflowSpec.from_dict(wl_wf.to_dict()).stage_map()["call"].resources == stage.resources
    opts = stage.resources.runplz_options()
    assert opts["workload"] == rp.Workload("colo829.somatic_shard.v2", units=6, unit="shard")
    rendered = wl_wf.render_runplz()
    ast.parse(rendered)
    assert "Workload" in rendered
    assert "workload=Workload(key='colo829.somatic_shard.v2', units=6, unit='shard')" in rendered

    # 2. Full fast-profile 6-shard COLO829 DAG realizes live with runplz 5.16.0 (zero mocks).
    root = tmp_path / "fast_g4"
    root.mkdir()
    roles = benchmark.fast_roles(6)
    assert len([r for r in roles if benchmark.is_somatic_shard(r)]) == 6
    assert "somatic_gather" in roles and "rank_unified" in roles and "evidence" not in roles

    args = Namespace(
        mode="plan",
        project="example",
        subnet="private",
        storage="gs://example/results",
        zone="us-east1-b",
        accelerator="G4",
        pipeline_profile="fast",
        somatic_shards=6,
        coding_first_shard=False,
        gcs_composite_parts=8,
        native_image="magnetar-colo829-v2",
        native_image_id="987654321012345",
        native_python="/opt/magnetar-venv/bin/python",
    )
    cap = benchmark.budget(roles, "G4", 0, 200, pipeline_profile="fast")
    assert cap["planned_upper_usd"] < 200
    spec = benchmark.build(root, roles, args, {"run_id": "fastdemo"})
    assert spec.runtime.max_workers >= 9
    assert spec.stage_map()["normal"].params["shape"] == "c3-standard-176-lssd"
    assert spec.stage_map()["tumor"].params["shape"] == "c3-standard-176-lssd"
    assert spec.stage_map()["rna"].params["shape"] == "c3-standard-88-lssd"
    assert spec.stage_map()["phase"].params["shape"] == "c3-standard-176-lssd"
    # Wave 1 C3_CPUS total (176 + 176 + 88 = 440) fits within the 500 regional C3_CPUS quota.
    wave1_c3 = sum(spec.stage_map()[r].resources.desired_cpu or 0 for r in ("normal", "tumor", "rna"))
    assert wave1_c3 == 440
    assert wave1_c3 <= 500
    assert spec.stage_map()["somatic_shard_00"].params["shape"] == "g4-standard-96"
    assert spec.stage_map()["somatic_shard_00"].resources.workload_key == "magnetar.somatic_shard.v2"
    assert spec.stage_map()["rank_unified"].depends_on == ("somatic_gather", "phase", "rna")

    stages = {s.stage_id: s.to_dict() for s in spec.stages}
    links = benchmark.handoffs(stages, spec, args)
    # Fast profile includes sv.vcf.gz(.tbi) by default, so incomplete phased-only early checkpoint is omitted (#221).
    assert "sv.vcf.gz" in spec.stage_map()["rank_unified"].inputs
    assert "checkpoint" not in links["phase"]
    assert all(benchmark.is_temp_role(f"somatic_shard_{i:02d}") for i in range(6))

    data = {k: {"uri": "gs://example/data", "version": "123", "size": 19} for k in (*benchmark.ALIGN, "ref", "gtf")}
    benchmark.prepare_code(root / "code")
    assert "runplz==5.30.1" in (root / "code/pyproject.toml").read_text()
    for s in spec.stages:
        benchmark.bind_stage(root / "code", spec, s, args, data, links, stages)
    shard_plan = json.loads((root / "somatic_shard_00.plan.json").read_text())
    first = shard_plan["candidates"][0]
    assert first["machine"] == "g4-standard-96"
    assert first["gpu"] == "G4" and first["gpu_count"] == 2
    assert first["boot_type"] == "hyperdisk-balanced"
    assert first["provisioning"] == "flex_start"
    assert {c["zone"] for c in shard_plan["candidates"]} == {"us-east1-b", "us-east1-d"}
    assert first["native_image_id"] == "987654321012345"
    assert first["performance"]["workload"] == "magnetar.somatic_shard.v2"
    assert first["estimate"]["duration_source"] in ("unknown", "history")
    assert first["estimate"]["hourly_usd"]["boot"] is not None
    # runplz 5.19 tracks CPU-only workloads and c3-standard-176-lssd bundled scratch & GVNIC.
    normal_plan = json.loads((root / "normal.plan.json").read_text())
    normal_first = normal_plan["candidates"][0]
    assert normal_first["machine"] == "c3-standard-176-lssd"
    assert normal_first["bundled_ssd"] is True and normal_first["local_ssd_gb"] == 12000
    assert normal_first["nic_type"] == "GVNIC"
    assert normal_first["performance"]["workload"] == "magnetar.normal.v2"
    assert normal_first["performance"]["kind"] == "cpu"
    phase_plan = json.loads((root / "phase.plan.json").read_text())
    assert "checkpoint" not in phase_plan

    # Whole-DAG locality works on the 6-shard fast DAG too:
    # - With automatic CRAM v3.1 handoffs (~0.32x raw uBAM), keeping aligners in us-east1 and transferring
    #   compact CRAM shards (~36 GiB) beats streaming raw 113 GiB uBAMs across regions.
    # - With legacy BAM handoffs (~1.15x raw uBAM), streaming raw DNA to us-central1 is cheaper.
    sizes = {"normal": {"size": 58 << 30}, "tumor": {"size": 55 << 30}, "rna": {"size": 8 << 30}, "ref": {"size": 3 << 30}}
    loc_cram = benchmark.plan_cloud_locality(spec, sizes)
    assert loc_cram["selected_regions"]["normal"] == "gcp/us-east1"
    assert loc_cram["selected_regions"]["somatic_shard_00"] == "gcp/us-central1"
    assert loc_cram["selected_regions"]["somatic_gather"] == "gcp/us-east1"
    assert loc_cram["selected_regions"]["rank_unified"] == "gcp/us-east1"
    loc_bam = benchmark.plan_cloud_locality(spec, sizes, wgs_format="bam")
    assert loc_bam["selected_regions"]["normal"] == "gcp/us-central1"
    assert loc_cram["total_transfer_usd"] < loc_bam["total_transfer_usd"]

    # G4 nvidia-smi -L line matching handles Blackwell RTX PRO 6000 naming.
    assert worker._gpu_line_matches("GPU 0: NVIDIA RTX PRO 6000 Blackwell Server Edition (UUID: GPU-abc)", "G4")
    assert not worker._gpu_line_matches("GPU 0: Tesla T4 (UUID: GPU-xyz)", "G4")

    # Scheduler automatically ranks capability-matched remote Blackwell/H100 ahead of slower home L4s
    # while keeping CPU alignment stages home beside the storage bucket (no manual colocation flag).
    auto_args = Namespace(
        mode="plan",
        project="example",
        subnet="home-subnet",
        remote_subnet="central-subnet",
        storage="gs://example/results",
        zone="us-east1-b",
        accelerator="auto",
        preferred_gpu="G4",
        pipeline_profile="ultra",
        somatic_shards=6,
    )
    shard_prof = benchmark.fast_stage_profile("call_phase_shard_00", preferred_gpu="G4", pipeline_profile="ultra")
    shard_cands, _ = benchmark.resolve_gcp_candidates(
        shard_prof,
        benchmark.gcp_sites_for_stage("call_phase_shard_00", auto_args),
        max_per_family=benchmark.stage_max_per_family("call_phase_shard_00", "ultra"),
    )
    top_shard = [(c.offering.name, c.site.region) for c in shard_cands[:3]]
    assert top_shard == [
        ("g4-standard-96", "us-east1"),
        ("g4-standard-96", "us-central1"),
        ("a3-highgpu-2g", "us-central1"),
    ]
    normal_sites = benchmark.gcp_sites_for_stage("normal", auto_args)
    assert [s.region for s in normal_sites] == ["us-east1"]

    # prepare_nvme_scratch safely returns None when no GCE Local NVMe symlinks exist.
    assert worker.prepare_nvme_scratch(dev_dir=tmp_path / "no-nvme") is None
    # prebake.sh passes bash syntax check.
    prebake = benchmark.HERE / "prebake.sh"
    subprocess.run(["bash", "-n", str(prebake)], check=True)


def test_telemetry_bottleneck_alerts_in_cli_and_html():
    """Live observations surface CPU-saturated GPU, GPU idle, and slow upload alerts."""
    decisions = [
        {
            "at": "2026-12-20T15:00:00+00:00", "stage": "somatic", "decision": "telemetry",
            "reason": "deepsomatic", "cpu_percent": 96.4, "gpu_percent": 14.2,
        },
        {
            "at": "2026-12-20T15:05:00+00:00", "stage": "rank", "decision": "telemetry",
            "reason": "rank_unified", "cpu_percent": 6.5, "gpu_percent": 0.1,
        },
        {
            "at": "2026-12-20T15:10:00+00:00", "stage": "normal", "decision": "publication",
            "reason": "live upload progress", "uploaded_bytes": 2 << 30, "elapsed_s": 80.0, "retries": 3,
        },
    ]
    alerts = telemetry_alerts(decisions)
    kinds = {(a["stage"], a["kind"]) for a in alerts}
    assert kinds == {
        ("somatic", "cpu_saturated_gpu"),
        ("rank", "gpu_idle"),
        ("normal", "slow_upload"),
        ("normal", "upload_retries"),
    }
    status_data = {
        "run_id": "alert-demo", "state": "running", "elapsed_s": 600.0, "last_event": None,
        "stages": [
            {"stage": s, "state": "submitted", "done": 0, "total": 1, "cached": 0, "elapsed_s": 100.0, "start_s": 0.0}
            for s in ("normal", "somatic", "rank")
        ],
        "decisions": decisions,
        "alerts": alerts,
    }
    cli_text = render_status(status_data, dashboard=False)
    assert "Bottleneck alerts" in cli_text
    assert "CPU-saturated GPU (96.4% CPU, 14.2% GPU)" in cli_text
    assert "GPU idle (0.1% GPU, 6.5% CPU)" in cli_text
    assert "Slow upload (25.6 MiB/s" in cli_text
    html = render_status(status_data, dashboard=True)
    assert 'class="alerts"' in html and "CPU-saturated GPU" in html and "Slow upload" in html


@pytest.mark.skipif(
    shutil.which("samtools") is None,
    reason="samtools required for end-to-end sharded worker runtime test",
)
def test_sharded_fast_worker_runtime_slice_gather_and_rank_unified(tmp_path, monkeypatch):
    """Execute slice_shard_bams -> gather_somatic_shards -> rank_unified locally."""
    import gzip
    import json
    import random
    from pathlib import Path

    # 1. Build real indexed synthetic normal & tumor BAMs across chr1 and chr2 (random bases -> multiple BGZF blocks).

    fixture_dir = tmp_path / "fixture"
    fixture_dir.mkdir()
    sam_lines = ["@HD\tVN:1.6\tSO:coordinate", "@SQ\tSN:chr1\tLN:500000", "@SQ\tSN:chr2\tLN:500000"]
    rng = random.Random(42)
    qual = "I" * 1000
    for chrom in ("chr1", "chr2"):
        for idx in range(120):
            pos = 1 + idx * 4000
            seq = "".join(rng.choices("ACGT", k=1000))
            sam_lines.append(f"r_{chrom}_{idx}\t0\t{chrom}\t{pos}\t60\t1000M\t*\t0\t0\t{seq}\t{qual}")
    sam_payload = "\n".join(sam_lines) + "\n"
    bindings = {}
    for prefix in ("normal", "tumor"):
        bam = fixture_dir / f"{prefix}.bam"
        subprocess.run(["samtools", "view", "-bo", str(bam), "-"], input=sam_payload, text=True, check=True)
        subprocess.run(["samtools", "index", str(bam)], check=True)
        for name in (f"{prefix}.bam", f"{prefix}.bam.bai"):
            p = fixture_dir / name
            bindings[name] = {"local": str(p), "size": p.stat().st_size}

    monkeypatch.setattr(worker, "BASE", fixture_dir)
    monkeypatch.syspath_prepend(str(benchmark.HERE))
    slice_dir = tmp_path / "slice_work"
    slice_dir.mkdir()
    stats = worker.slice_shard_bams(bindings, [("chr2", 0, 500_000)], slice_dir, cpus=4)
    assert stats["normal.bam"]["fetched_bytes"] < stats["normal.bam"]["source_bytes"]
    assert (slice_dir / "normal.bam.bai").is_file() and (slice_dir / "tumor.bam.bai").is_file()
    sliced_reads = subprocess.check_output(["samtools", "view", str(slice_dir / "tumor.bam"), "chr2"], text=True).splitlines()
    assert len(sliced_reads) == 120

    # 2. Run gather_somatic_shards across two disjoint shard VCFs (real bcftools/tabix if present,
    #    or stdlib VCF emulation of bcftools so the full gather + fingerprint path executes everywhere).
    vcf_header = (
        "##fileformat=VCFv4.2\n"
        "##FILTER=<ID=PASS,Description=\"Pass\">\n"
        "##FILTER=<ID=LOWQ,Description=\"Low quality\">\n"
        "##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\">\n"
        "##contig=<ID=chr1,length=300000>\n"
        "##contig=<ID=chr2,length=300000>\n"
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tTUMOR\tNORMAL\n"
    )
    shard_dir = tmp_path / "shards"
    shard_dir.mkdir()
    s0 = shard_dir / "shard_00.vcf.gz"
    s1 = shard_dir / "shard_01.vcf.gz"
    has_bcftools = shutil.which("bcftools") is not None and shutil.which("tabix") is not None
    with gzip.open(s0, "wt") as handle:
        handle.write(vcf_header + "chr2\t500\t.\tA\tG\t50\tPASS\t.\tGT\t0/1\t0/0\nchr2\t900\t.\tC\tT\t10\tLOWQ\t.\tGT\t0/1\t0/0\n")
    with gzip.open(s1, "wt") as handle:
        handle.write(vcf_header + "chr1\t100\t.\tG\tA\t60\tPASS\t.\tGT\t0/1\t0/0\n")

    gather_work = tmp_path / "gather_work"
    gather_out = tmp_path / "gather_out"
    gather_work.mkdir()
    gather_out.mkdir()
    monkeypatch.chdir(gather_work)
    def _read_gz_text(path):
        with gzip.open(path, "rt") as handle:
            return handle.read()

    if has_bcftools:
        for src in (s0, s1):
            subprocess.run(["bcftools", "view", "-Oz", "-o", str(src)], input=_read_gz_text(src), text=True, check=True)
            subprocess.run(["tabix", "-p", "vcf", str(src)], check=True)
        gathered_count = worker.gather_somatic_shards([str(s0), str(s1)], gather_out, cpus=4)
        records = subprocess.check_output(["bcftools", "view", "-H", str(gather_out / "somatic.vcf.gz")], text=True).splitlines()
    else:
        def fake_bcftools_run(*argv, **options):
            cmd = [str(x) for x in argv]
            if cmd[:2] == ["bcftools", "concat"]:
                out_p = Path(cmd[cmd.index("-o") + 1])
                in_vcfs = cmd[cmd.index("-o") + 2 :]
                body = [line for p in in_vcfs for line in _read_gz_text(p).splitlines(keepends=True) if not line.startswith("#")]
                with gzip.open(out_p, "wt") as out_h:
                    out_h.write(vcf_header + "".join(body))
            elif cmd[:2] == ["bcftools", "sort"]:
                out_p = Path(cmd[cmd.index("-o") + 1])
                in_p = Path(cmd[-1])
                body = [line for line in _read_gz_text(in_p).splitlines(keepends=True) if not line.startswith("#")]
                body.sort(key=lambda r: (r.split("\t")[0], int(r.split("\t")[1])))
                with gzip.open(out_p, "wt") as out_h:
                    out_h.write(vcf_header + "".join(body))
            elif cmd[:2] == ["bcftools", "view"]:
                if "-o" in cmd:
                    out_p = Path(cmd[cmd.index("-o") + 1])
                    in_p = Path(cmd[-1])
                    only_pass = "-f" in cmd and "PASS" in cmd
                    body = [
                        line for line in _read_gz_text(in_p).splitlines(keepends=True)
                        if not line.startswith("#") and (not only_pass or line.split("\t")[6] == "PASS")
                    ]
                    with gzip.open(out_p, "wt") as out_h:
                        out_h.write(vcf_header + "".join(body))
            elif cmd[0] == "tabix":
                Path(cmd[-1] + ".tbi").write_bytes(b"TBI")

        def fake_check_output(cmd, **kw):
            if cmd[:3] == ["bcftools", "index", "-n"]:
                rows = [line for line in _read_gz_text(cmd[-1]).splitlines() if not line.startswith("#")]
                return f"{len(rows)}\n".encode()
            return subprocess.check_output(cmd, **kw)

        with monkeypatch.context() as ctx:
            ctx.setattr(worker, "run", fake_bcftools_run)
            ctx.setattr(worker.subprocess, "check_output", fake_check_output)
            gathered_count = worker.gather_somatic_shards([str(s0), str(s1)], gather_out, cpus=4)
        records = [line for line in _read_gz_text(gather_out / "somatic.vcf.gz").splitlines() if not line.startswith("#")]

    assert gathered_count == 2
    fp = json.loads((gather_out / "somatic-fingerprint.json").read_text())
    assert fp["count"] == 2 and len(fp["records_sha256"]) == 64
    assert [r.split("\t")[0] for r in records] == ["chr1", "chr2"]

    # 3. Execute worker.rank_unified locally (real audit_table + gzip + Sleuth hook; mocked vaxrank CLI).
    rank_work = tmp_path / "rank_work"
    rank_out = tmp_path / "rank_out"
    rank_work.mkdir()
    rank_out.mkdir()
    monkeypatch.chdir(rank_work)
    shutil.copy(gather_out / "somatic.vcf.gz", rank_work / "somatic.vcf.gz")
    (rank_work / "somatic.vcf.gz.tbi").write_bytes(b"TBI")
    shutil.copy(gather_out / "somatic.vcf.gz", rank_work / "phased.vcf.gz")
    (rank_work / "phased.vcf.gz.tbi").write_bytes(b"TBI")
    (rank_work / "genes.gtf").write_text(
        'chr1\ttest\ttranscript\t50\t200\t.\t+\t.\tgene_id "G1.1"; gene_name "BRAF"; transcript_id "T1.1";\n'
        'chr1\ttest\texon\t50\t200\t.\t+\t.\tgene_id "G1.1"; gene_name "BRAF"; transcript_id "T1.1";\n'
        'chr1\ttest\tCDS\t50\t200\t.\t+\t.\tgene_id "G1.1"; gene_name "BRAF"; transcript_id "T1.1";\n'
    )
    (rank_work / "expression.tsv").write_text("gene_id\tgene_symbol\ttpm\nG1\tBRAF\t50.0\n")

    invocations = []
    real_run = worker.run

    def fake_rank_run(*argv, **options):
        if argv and str(argv[0]) == worker.sys.executable:
            args_str = [str(x) for x in argv]
            invocations.append(args_str)
            out_dir = Path(args_str[args_str.index("--output-csv") + 1]).parent
            (out_dir / "ranked.csv").write_text("gene,amino_acids\nBRAF,XAELLLLHGGAQLX\n")
            if "--external-input" not in args_str:
                assert "--output-dir" in args_str
                (out_dir / "isovar.csv").write_text(
                    "protein_sequence,predicted_effect_mutant_protein_sequence\nXAELLLLHGGAQLX,XAELLLLHGGAQLX\n"
                )
                with gzip.open(out_dir / "epitopes.tsv.gz", "wt") as gz:
                    gz.write("peptide\tcontext\nAELLLLHGGAQL\tctx\n")
            else:
                assert "--output-dir" not in args_str
            return
        real_run(*argv, **options)

    import magnetar.sleuth as sleuth_mod

    if not has_bcftools:
        def fake_filter(out_dir):
            shutil.copy(rank_work / "somatic.vcf.gz", out_dir / "coding.vcf.gz")
            (out_dir / "germline-context.vcf").write_text(vcf_header)

        monkeypatch.setattr(worker, "filter_for_evidence", fake_filter)
    monkeypatch.setattr(worker, "run", fake_rank_run)
    monkeypatch.setattr(sleuth_mod, "run_holistic_sleuth", lambda **kw: SimpleNamespace(verdict="PASS"))
    rows = worker.rank_unified(
        rank_out,
        {
            "cpus": 24,
            "allow_failed_correctness_gates": True,
            "patient": {
                "patient_id": "PT_DEMO",
                "cancer_type": "LUAD",
                "hla_alleles": ["HLA-A*02:01", "HLA-B*07:02"],
            },
        },
        {},
    )
    assert rows == 1
    assert len(invocations) == 1
    assert "--num-workers" in invocations[0] and invocations[0][invocations[0].index("--num-workers") + 1] == "12"
    assert "--output-patient-id" in invocations[0] and invocations[0][invocations[0].index("--output-patient-id") + 1] == "PT_DEMO"
    assert "--mhc-alleles" in invocations[0] and invocations[0][invocations[0].index("--mhc-alleles") + 1] == "HLA-A*02:01,HLA-B*07:02"
    assert "--tumor-purity" not in invocations[0]
    from magnetar.yaml_io import read_yaml

    audit = read_yaml(rank_out / "audit.yaml")
    assert audit["early"] == "PASS" and audit["final"] == "PASS"
    assert audit["vaxrank/epitopes.tsv"]["rows"] == 1
    assert audit["vaxrank/ranked.csv"]["rows"] == 1


def test_runplz_520_prewarm_and_521_baked_environment(tmp_path, monkeypatch):
    """PlacementTrace + PrewarmController triggers pool.warm once on upload; BakedEnvironment loads into bind()."""
    import json

    # 1. PrewarmController warms Wave 2 once on Wave 1 publication and handles concurrency caps safely.
    warmed_calls = []

    class FakePool:
        def warm(self, fn):
            if fn == "capped_fn":
                raise ValueError("Worker warm-up limit reached")
            warmed_calls.append(fn)
            return f"future:{fn}"

    recorded = []
    ctrl = PrewarmController(
        FakePool(),
        {"normal": [("germline", "dv_fn"), ("somatic_shard_00", "capped_fn")]},
        record=lambda stage, action, reason: recorded.append((stage, action, reason)),
    )
    decisions = []
    trace = PlacementTrace(
        lambda stage, decision, reason, **kw: decisions.append((stage, decision, reason)),
        {"normal": {}},
        on_publication=ctrl.on_publication,
    )
    pub_event = {"kind": "publication", "observed_at": time.time(), "uploaded_bytes": 1 << 30, "upload_seconds": 4.0}
    trace.observation("normal", None, pub_event)
    # Second upload tick must NOT warm germline a second time.
    trace.observation("normal", None, pub_event)
    assert warmed_calls == ["dv_fn"]
    assert ("germline", "prewarm", "triggered by normal publication") in recorded
    assert ("somatic_shard_00", "prewarm skipped", "Worker warm-up limit reached") in recorded

    # 2. bake_native_worker_image saves runplz 5.21 BakedEnvironment JSON and bind() loads it via --baked-env.
    fake_baked = readiness.BakedEnvironment(
        image_project="example",
        native_environment=readiness.NativeEnvironment(
            image="magnetar-colo829-521",
            image_id="555444333222111",
            python="/opt/magnetar-venv/bin/python",
            imports=benchmark.PREBAKED_IMPORTS,
        ),
        readiness_receipt=readiness.Receipt("scope-hash", time.time(), (("return_path", True),)),
    )
    captured_bake = {}

    def fake_bake(cfg, **kw):
        captured_bake.update(kw)
        return fake_baked

    monkeypatch.setattr(readiness, "bake_native_environment", fake_bake)
    baked_json = tmp_path / "baked-environment.json"
    result = benchmark.bake_native_worker_image(
        rp.GcpConfig(project="example", zone="us-east1-b"),
        image="magnetar-colo829-521",
        output_path=baked_json,
        ref_gcs_uri="gs://example/ref.fa",
        vaxrank_pip_spec="git+https://github.com/openvax/vaxrank.git@testsha",
    )
    assert result == fake_baked
    assert "REF_GCS_URI" in captured_bake["setup"]
    assert "MAGNETAR_BAKE_ASSET_DIR" in captured_bake["setup"]
    assert "bootstrap.sh" in captured_bake["setup"] and "linux-64.txt" in captured_bake["setup"] and "sa_stream_fix.c" in captured_bake["setup"]
    assert "parakeet" in captured_bake["imports"]
    assert "VAXRANK_PIP_SPEC" in captured_bake["setup"] and "python3-venv" in captured_bake["setup"]
    assert captured_bake["imports"] == benchmark.PREBAKED_IMPORTS

    # Pre-baked worker activation sets PATH + reference/model cache env vars for non-login SSH.
    fake_tools = tmp_path / "opt-tools"
    fake_venv = tmp_path / "opt-venv"
    fake_prebaked = tmp_path / "opt-prebaked"
    (fake_tools / "tools" / "bin").mkdir(parents=True)
    (fake_venv / "bin").mkdir(parents=True)
    (fake_prebaked / "cache" / "pyensembl").mkdir(parents=True)
    (fake_prebaked / "cache" / "mhcflurry").mkdir(parents=True)
    monkeypatch.delenv("MAGNETAR_PREBAKED_DIR", raising=False)
    monkeypatch.delenv("PYENSEMBL_CACHE_DIR", raising=False)
    monkeypatch.delenv("MHCFLURRY_DATA_DIR", raising=False)
    worker._activate_prebaked_environment(tools_dir=fake_tools, venv_dir=fake_venv, prebaked_dir=fake_prebaked)
    assert os.environ["PATH"].startswith(str(fake_tools / "tools" / "bin"))
    assert os.environ["MAGNETAR_PREBAKED_DIR"] == str(fake_prebaked)
    assert os.environ["PYENSEMBL_CACHE_DIR"] == str(fake_prebaked / "cache" / "pyensembl")
    assert os.environ["MHCFLURRY_DATA_DIR"] == str(fake_prebaked / "cache" / "mhcflurry")

    reloaded = benchmark.load_baked_environment(baked_json)
    assert reloaded == fake_baked

    root = tmp_path / "baked_plan"
    root.mkdir()
    roles = benchmark.fast_roles(1)
    args = Namespace(
        mode="plan",
        project="example",
        subnet="private",
        storage="gs://example/results",
        zone="us-east1-b",
        accelerator="G4",
        pipeline_profile="fast",
        baked_env=baked_json,
    )
    spec = benchmark.build(root, roles, args, {"run_id": "bakeddemo"})
    stages = {s.stage_id: s.to_dict() for s in spec.stages}
    links = benchmark.handoffs(stages, spec, args)
    data = {k: {"uri": "gs://example/data", "version": "123", "size": 19} for k in (*benchmark.ALIGN, "ref", "gtf")}
    benchmark.prepare_code(root / "code")
    benchmark.bind_stage(root / "code", spec, spec.stage_map()["somatic"], args, data, links, stages)
    somatic_plan = json.loads((root / "somatic.plan.json").read_text())
    assert somatic_plan["candidates"][0]["native_image_id"] == "555444333222111"


def test_property_driven_gpu_equivalence_and_auto_placement_pool(tmp_path):
    """Scheduler reasons over VRAM, Tensor Cores, TFLOPS, RAM, vCPUs, and soft preferred_gpu."""
    import json

    from magnetar.cloud import GcpSite, resolve_gcp_candidates
    from magnetar.matching import evaluate_property_equivalence
    from magnetar.workflow import ResourceProfile, WorkflowSpec

    # 1. ResourceProfile serializes/deserializes all property-based fields cleanly.
    prof = ResourceProfile(
        min_cpu=48,
        desired_cpu=96,
        min_memory_gb=340,
        desired_memory_gb=360,
        min_gpus=2,
        desired_gpus=2,
        min_gpu_memory_gb=16,
        desired_gpu_memory_gb=80,
        min_total_vram_gb=64,
        min_tensor_cores=640,
        min_tensor_core_gen=2,
        min_gpu_tflops=250.0,
        min_vcpu_per_gpu=12.0,
        max_hourly_usd=16.0,
        preferred_gpu="G4",
        bottleneck="cpu_bound",
    )
    assert ResourceProfile.from_dict(prof.to_dict()) == prof
    wf = (
        Pipeline("equiv", output_uri=str(tmp_path), backend="gcp", gpu=True)
        .stage(
            "somatic",
            tool="deepsomatic",
            cpu=48,
            desired_cpu=96,
            ram_gb=340,
            desired_ram_gb=360,
            vram_gb=16,
            desired_vram_gb=80,
            min_gpus=2,
            min_total_vram_gb=64,
            min_tensor_cores=640,
            min_tensor_core_gen=2,
            min_gpu_tflops=250.0,
            min_vcpu_per_gpu=12.0,
            max_hourly_usd=16.0,
            preferred_gpu="G4",
            bottleneck="cpu_bound",
            command=("echo", "call"),
        )
        .build()
    )
    assert WorkflowSpec.from_dict(wf.to_dict()).stage_map()["somatic"].resources.preferred_gpu == "G4"

    # 2. resolve_gcp_candidates discovers G4 + property-equivalent L4/A100/T4 (+ remote H100) without hardcoded lists.
    home = GcpSite("example", "us-east1", ("us-east1-b", "us-east1-c", "us-east1-d"), "home", is_home=True)
    remote = GcpSite("example", "us-central1", ("us-central1-a", "us-central1-b", "us-central1-c"), "remote", is_home=False)
    cands, excluded = resolve_gcp_candidates(prof, [home, remote])
    machines = [c.offering.name for c in cands]
    assert machines[0] == "g4-standard-96"
    assert cands[0].equivalence["preferred_match"] is True
    assert set(machines) >= {"g4-standard-96", "g2-standard-96", "a2-highgpu-4g", "n1-highmem-64", "a3-highgpu-2g"}
    # Oversized/expensive offerings are excluded with explicit property reasons.
    assert any(e["machine"] == "a2-highgpu-8g" and "hourly rate" in e["reason"] for e in excluded)
    assert any(e["machine"] == "g4-standard-48" and "RAM 180 GiB < min 340 GiB" in e["reason"] for e in excluded)

    # Raising min_tensor_core_gen to 3 (Ampere+) and min_total_vram_gb to 128 excludes T4 automatically.
    ampere_prof = ResourceProfile(
        min_cpu=48,
        desired_cpu=96,
        min_memory_gb=340,
        min_gpus=2,
        min_gpu_memory_gb=24,
        min_total_vram_gb=128,
        min_tensor_core_gen=3,
        max_hourly_usd=16.0,
        preferred_gpu="A100",
        bottleneck="cpu_bound",
    )
    amp_cands, amp_excl = resolve_gcp_candidates(ampere_prof, [home])
    assert [c.offering.gpu for c in amp_cands] == ["G4", "L4", "A100"] or "T4" not in [c.offering.gpu for c in amp_cands]
    assert all(c.offering.gpu != "T4" for c in amp_cands)
    assert any(e["gpu"] == "T4" and ("VRAM" in e["reason"] or "tensor core gen" in e["reason"]) for e in amp_excl)
    # Equivalence summary explains why an equivalent GPU qualifies relative to preferred_gpu.
    l4_equiv = evaluate_property_equivalence(
        ampere_prof,
        {"machine": "g2-standard-96", "vcpus": 96, "memory_gb": 384, "gpu": "L4", "gpu_count": 8, "gpu_memory_gb": 24, "hourly_usd": 8.01},
    )
    assert l4_equiv["eligible"] and not l4_equiv["preferred_match"]
    assert "equivalent to A100" in l4_equiv["summary"]

    # 3. COLO829 fast profile with --accelerator auto --preferred-gpu G4 compiles full multi-GPU PlacementPools live!
    rp = pytest.importorskip("runplz")
    assert rp.__version__
    root = tmp_path / "auto_fast"
    root.mkdir()
    roles = benchmark.fast_roles(6)
    cap = benchmark.budget(roles, "auto", 0, 200, pipeline_profile="fast", preferred_gpu="G4")
    assert cap["planned_upper_usd"] < 200
    args = Namespace(
        mode="plan",
        project="example",
        subnet="private",
        storage="gs://example/results",
        zone="us-east1-b",
        accelerator="auto",
        preferred_gpu="G4",
        pipeline_profile="fast",
        somatic_shards=6,
        coding_first_shard=False,
        g4_provisioning="flex_start",
        h100_provisioning="flex_start",
    )
    spec = benchmark.build(root, roles, args, {"run_id": "autofast"})
    stages = {s.stage_id: s.to_dict() for s in spec.stages}
    links = benchmark.handoffs(stages, spec, args)
    data = {k: {"uri": "gs://example/data", "version": "123", "size": 19} for k in (*benchmark.ALIGN, "ref", "gtf")}
    benchmark.prepare_code(root / "code")
    shard_pool = benchmark.bind_stage(root / "code", spec, spec.stage_map()["somatic_shard_00"], args, data, links, stages)
    assert isinstance(shard_pool, PlacementPool)
    pool_machines = [plan["candidates"][0]["machine"] for _, plan in shard_pool.remaining]
    assert pool_machines[0] == "g4-standard-96"
    assert {"g4-standard-96", "g2-standard-96", "a2-highgpu-4g", "n1-highmem-64"}.issubset(set(pool_machines))
    # Every plan carries its structured equivalence proof for live/replay inspection.
    g4_plan = json.loads((root / "somatic_shard_00_us-east1_g4-standard-96.plan.json").read_text())
    assert g4_plan["equivalence"]["preferred_match"] is True
    assert g4_plan["candidates"][0]["provisioning"] == "flex_start"
    l4_plan = json.loads((root / "somatic_shard_00_us-east1_g2-standard-96.plan.json").read_text())
    assert "equivalent to G4" in l4_plan["equivalence"]["summary"]
    assert l4_plan["candidates"][0]["provisioning"] == "on_demand"


def test_unified_gdc_grch38_and_gencode_v49_bundle_consistency(tmp_path, monkeypatch):
    """All magnetar tools share GDC GRCh38.d1.vd1 (decoys+viruses) + GENCODE v49 (Ensembl 115)."""
    from magnetar.manifest import load_patient_manifest
    from magnetar.registry import REFERENCE_BUNDLES, TOOL_RESOURCE_URLS

    bundle = REFERENCE_BUNDLES["GRCh38"]
    assert bundle["bundle_id"] == "GRCh38.d1.vd1_gencode.v49"
    assert bundle["ensembl_release"] == 115
    assert "gencode.v49" in TOOL_RESOURCE_URLS["gencode_human_gtf_grch38"]
    assert "gencode.v49" in TOOL_RESOURCE_URLS["gencode_human_transcripts_grch38"]
    assert "gencode.v49" in TOOL_RESOURCE_URLS["ensembl_human_cdna_grch38"]
    assert "254f697d-310d-4d7d-a27b-27fbf767a834" in TOOL_RESOURCE_URLS["grch38_fasta"]

    # Benchmark manifest loads unified genome, GTF, and transcriptome URIs cleanly.
    manifest = load_patient_manifest(Path(__file__).resolve().parents[1] / "benchmarks" / "colo829-gdc-v49.yaml")
    assert manifest.reference_fasta == bundle["reference_fasta"]
    assert manifest.annotation_gtf == bundle["annotation_gtf"]
    assert manifest.transcriptome_fasta == bundle["transcriptome_fasta"]

    # worker.reference() preserves decoys & viral contigs on no-alt genomes like GRCh38.d1.vd1.
    if shutil.which("samtools"):
        work = tmp_path / "ref_test"
        work.mkdir()
        src_fa = work / "gdc_mini.fa"
        src_fa.write_text(
            ">chr1\n" + "ACGT" * 50 + "\n"
            ">chrEBV\n" + "TGCA" * 40 + "\n"
            ">chrUn_JTFH01000001v1_decoy\n" + "GGCC" * 30 + "\n"
            ">HPV16_NC_001526\n" + "AATT" * 30 + "\n",
            encoding="utf-8",
        )
        monkeypatch.setattr(worker, "BASE", work)
        monkeypatch.delenv("MAGNETAR_PREBAKED_DIR", raising=False)
        monkeypatch.chdir(work)
        worker.reference({"ref": {"local": "gdc_mini.fa", "size": src_fa.stat().st_size}}, tiny=False)
        contigs = [line.split("\t")[0] for line in (work / "ref.fa.fai").read_text().splitlines()]
        assert contigs == ["chr1", "chrEBV", "chrUn_JTFH01000001v1_decoy", "HPV16_NC_001526"]

        # worker.annotation() validates GTF contigs against ref.fa.fai and fails closed on mismatch.
        (work / "genes.gtf").write_text(
            'chr1\tHAVANA\ttranscript\t1\t100\t.\t+\t.\tgene_id "ENSG00000000001.1"; transcript_id "ENST00000000001.1"; gene_name "TEST";\n'
            'chr1\tHAVANA\texon\t1\t40\t.\t+\t.\tgene_id "ENSG00000000001.1"; transcript_id "ENST00000000001.1";\n'
            'chr1\tHAVANA\texon\t60\t100\t.\t+\t.\tgene_id "ENSG00000000001.1"; transcript_id "ENST00000000001.1";\n'
            'chr1\tHAVANA\tCDS\t10\t90\t.\t+\t0\tgene_id "ENSG00000000001.1"; transcript_id "ENST00000000001.1";\n',
            encoding="utf-8",
        )
        genes = worker.annotation()
        assert genes["ENST00000000001.1"] == ("ENSG00000000001", "TEST")

        (work / "genes.gtf").write_text(
            'chr99\tHAVANA\ttranscript\t1\t100\t.\t+\t.\tgene_id "ENSG00000000002.1"; transcript_id "ENST00000000002.1";\n',
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="missing from reference FASTA"):
            worker.annotation()
