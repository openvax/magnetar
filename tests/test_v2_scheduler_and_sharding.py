"""Tests for runplz 5.14 capability scheduling, DAG cut-minimization, live telemetry, and sharding."""

from __future__ import annotations

import itertools
import shutil
import subprocess
import time
from argparse import Namespace
from types import SimpleNamespace

import pytest

from examples.colo829 import benchmark, evidence, sharding, worker
from magnetar import Pipeline
from magnetar.dispatch import PlacementTrace, dispatch_ready, observe_run
from magnetar.locality import Route, Site
from magnetar.matching import capability_rank_key, match_workflow, plan_dag_locality
from magnetar.operations import read_decisions, render_status
from magnetar.placement import PlacementPool, expand_accelerator_plans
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
    plan = benchmark.plan_colo829_locality(spec, data, max_usd=5.32)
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
    assert cmd[cmd.index("-L") + 1] == "shard_00.bed"
    assert cmd.count("-L") == 1
    assert evidence.LATEST_PINS["vaxrank"] == "3.139.7"
    assert evidence.LATEST_PINS["isovar"] == "2.17.0"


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
    slurm_scope = inv.Scope("slurm", "hpc", "unc", ("unc-a",))
    slurm_catalog = {
        **slurm_scope.observation("catalog", 600),
        "status": "observed",
        "provisioning": "on_demand",
        "machines": ["tpu-node", "gpu-node"],
        "offerings": [
            {
                "zone": "unc-a", "machine": "tpu-node", "vcpus": 64, "memory_gb": 256,
                "devices": [{"name": "v5e", "kind": "tpu", "runtime": "xla", "memory_gb": 16, "count": 4, "features": ["bf16"]}],
            },
            {
                "zone": "unc-a", "machine": "gpu-node", "vcpus": 64, "memory_gb": 256,
                "devices": [{"name": "mi300x", "kind": "gpu", "runtime": "rocm", "memory_gb": 192, "count": 4, "features": ["bf16"]}],
            },
        ],
    }
    matched = match_workflow(tpu_wf, [slurm_catalog], home="slurm/unc")["embed"]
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
    assert spec.stage_map()["rna"].params["shape"] == "c3-standard-176-lssd"
    assert spec.stage_map()["phase"].params["shape"] == "c3-standard-176-lssd"
    assert spec.stage_map()["somatic_shard_00"].params["shape"] == "g4-standard-96"
    assert spec.stage_map()["somatic_shard_00"].resources.workload_key == "colo829.somatic_shard.v2"
    assert spec.stage_map()["rank_unified"].depends_on == ("somatic_gather", "phase", "rna")

    stages = {s.stage_id: s.to_dict() for s in spec.stages}
    links = benchmark.handoffs(stages, spec, args)
    assert links["phase"]["checkpoint"]["consumer"] == "rank_unified"
    assert all(benchmark.is_temp_role(f"somatic_shard_{i:02d}") for i in range(6))

    data = {k: {"uri": "gs://example/data", "version": "123", "size": 19} for k in (*benchmark.ALIGN, "ref", "gtf")}
    benchmark.prepare_code(root / "code")
    assert "runplz==5.16.0" in (root / "code/pyproject.toml").read_text()
    for s in spec.stages:
        benchmark.bind_stage(root / "code", spec, s, args, data, links, stages)
    shard_plan = json.loads((root / "somatic_shard_00.plan.json").read_text())
    first = shard_plan["candidates"][0]
    assert first["machine"] == "g4-standard-96"
    assert first["gpu"] == "G4" and first["gpu_count"] == 2
    assert first["boot_type"] == "hyperdisk-balanced"
    assert first["native_image_id"] == "987654321012345"
    assert first["performance"]["workload"] == "colo829.somatic_shard.v2"
    assert first["estimate"]["duration_source"] in ("unknown", "history")
    phase_plan = json.loads((root / "phase.plan.json").read_text())
    assert phase_plan["checkpoint"]["consumer"] == "rank_unified"

    # Whole-DAG locality works on the 6-shard fast DAG too.
    loc = benchmark.plan_colo829_locality(
        spec,
        {"normal": {"size": 58 << 30}, "tumor": {"size": 55 << 30}, "rna": {"size": 8 << 30}, "ref": {"size": 3 << 30}},
    )
    assert loc["selected_regions"]["normal"] == "gcp/us-central1"
    assert loc["selected_regions"]["somatic_shard_00"] == "gcp/us-central1"
    # Gathering the 6 tiny shard VCFs at home avoids double-paying egress for final write + rank_unified read.
    assert loc["selected_regions"]["somatic_gather"] == "gcp/us-east1"
    assert loc["selected_regions"]["rank_unified"] == "gcp/us-east1"

    # G4 nvidia-smi -L line matching handles Blackwell RTX PRO 6000 naming.
    assert worker._gpu_line_matches("GPU 0: NVIDIA RTX PRO 6000 Blackwell Server Edition (UUID: GPU-abc)", "G4")
    assert not worker._gpu_line_matches("GPU 0: Tesla T4 (UUID: GPU-xyz)", "G4")

    # --colocate-dna-region places DNA alignments, germline, somatic shards, and phase in us-central1.
    coloc_root = tmp_path / "fast_coloc"
    coloc_root.mkdir()
    coloc_args = Namespace(
        mode="plan",
        project="example",
        subnet="home-subnet",
        h100_subnet="central-subnet",
        storage="gs://example/results",
        zone="us-east1-b",
        accelerator="G4",
        pipeline_profile="fast",
        somatic_shards=6,
        colocate_dna_region=True,
    )
    coloc_spec = benchmark.build(coloc_root, roles, coloc_args, {"run_id": "colocdemo"})
    coloc_stages = {s.stage_id: s.to_dict() for s in coloc_spec.stages}
    coloc_links = benchmark.handoffs(coloc_stages, coloc_spec, coloc_args)
    benchmark.prepare_code(coloc_root / "code")
    for s in coloc_spec.stages:
        benchmark.bind_stage(coloc_root / "code", coloc_spec, s, coloc_args, data, coloc_links, coloc_stages)
    for role in ("normal", "tumor", "germline", "somatic_shard_00", "phase"):
        plan = json.loads((coloc_root / f"{role}.plan.json").read_text())
        assert plan["candidates"][0]["region"] == "us-central1"
        assert plan["regional_transfer"]["colocated_dna"] is True
    for role in ("rna", "somatic_gather", "rank_unified"):
        plan = json.loads((coloc_root / f"{role}.plan.json").read_text())
        assert plan["candidates"][0]["region"] == "us-east1"

    # prepare_nvme_scratch safely returns None when no GCE Local NVMe symlinks exist.
    assert worker.prepare_nvme_scratch(dev_dir=tmp_path / "no-nvme") is None
    # prebake.sh passes bash syntax check.
    prebake = benchmark.HERE / "prebake.sh"
    subprocess.run(["bash", "-n", str(prebake)], check=True)
