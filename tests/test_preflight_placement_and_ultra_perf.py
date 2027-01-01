"""Tests for Wave 2 (#202, #204): pre-flight GCP quota/forecast checks, worker probe canary,
RNA sort memory & oarfish thread control, redundant shard checkpoint removal, and --scratch-storage.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from magnetar import (
    PREFLIGHT_PLACEMENT_SCHEMA,
    PlacementPool,
    StockoutLedger,
    compute_stage_waves,
    preflight_gcp_placements,
)
from magnetar.cloud_pipeline import remote as launch_remote
from magnetar.cloud_pipeline import runner as benchmark
from magnetar.cloud_pipeline import worker


def _sha256_prefixed(path: Path) -> str:
    return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()


def _make_gcp_plan(
    *,
    machine: str,
    region: str = "us-east1",
    zones: tuple[str, ...] = ("us-east1-b", "us-east1-d"),
    gpu: str | None = None,
    gpu_count: int = 0,
    vcpus: int = 48,
    memory_gb: int = 192,
    provisioning: str = "on_demand",
    boot_type: str = "pd-ssd",
) -> dict:
    return {
        "ok": True,
        "worker": {
            "detached": False,
            "on_finish": "delete",
            "reuse": False,
            "lifetime": {
                "survives_launcher_loss": True,
                "termination_action": "DELETE",
                "worker_lifetime_seconds": 2700,
            },
        },
        "candidates": [
            {
                "provider": "gcp",
                "project": "demo-proj",
                "region": region,
                "zone": z,
                "machine": machine,
                "gpu": gpu,
                "gpu_count": gpu_count,
                "boot_type": boot_type,
                "boot_gb": 1000,
                "provisioning": provisioning,
                "vcpus": vcpus,
                "memory_gb": memory_gb,
                "worker_lifetime_seconds": 2700,
            }
            for z in zones
        ],
    }


def test_preflight_gcp_placements_seeds_dry_flex_start_and_fails_on_quota_shortfall(tmp_path: Path):
    """#202: preflight verifies wave quotas, deduplicates Flex-Start probes, seeds StockoutLedger, and fails early."""
    stages = {
        "normal": {"depends_on": []},
        "tumor": {"depends_on": []},
        "rna": {"depends_on": []},
        "call_phase_shard_00": {"depends_on": ["normal", "tumor"]},
        "call_phase_shard_01": {"depends_on": ["normal", "tumor"]},
        "call_phase_shard_02": {"depends_on": ["normal", "tumor"]},
        "call_phase_shard_03": {"depends_on": ["normal", "tumor"]},
        "call_phase_shard_04": {"depends_on": ["normal", "tumor"]},
        "call_phase_shard_05": {"depends_on": ["normal", "tumor"]},
        "rank_unified": {"depends_on": [f"call_phase_shard_{i:02d}" for i in range(6)] + ["rna"]},
    }
    assert compute_stage_waves(stages) == [
        ["normal", "rna", "tumor"],
        [f"call_phase_shard_{i:02d}" for i in range(6)],
        ["rank_unified"],
    ]

    cpu_plan = _make_gcp_plan(machine="n2d-standard-224", vcpus=224, memory_gb=896, provisioning="on_demand")
    g4_plan = _make_gcp_plan(
        machine="g4-standard-96", gpu="G4", gpu_count=2, vcpus=96, memory_gb=360,
        provisioning="flex_start", boot_type="hyperdisk-balanced",
    )
    l4_plan = _make_gcp_plan(
        machine="g2-standard-48", gpu="L4", gpu_count=4, vcpus=48, memory_gb=192, provisioning="on_demand",
    )
    rank_plan = _make_gcp_plan(
        machine="g2-standard-24", gpu="L4", gpu_count=2, vcpus=24, memory_gb=96, provisioning="on_demand",
    )

    ledger = StockoutLedger(ttl_seconds=600.0)
    functions: dict[str, object] = {}
    for sid in ("normal", "tumor", "rna"):
        functions[sid] = PlacementPool([(SimpleNamespace(name=sid), cpu_plan)], tmp_path / f"{sid}.jsonl")
    for i in range(6):
        sid = f"call_phase_shard_{i:02d}"
        functions[sid] = PlacementPool(
            [(SimpleNamespace(name=f"{sid}_g4"), g4_plan), (SimpleNamespace(name=f"{sid}_l4"), l4_plan)],
            tmp_path / f"{sid}.jsonl",
            stockout_ledger=ledger,
        )
    functions["rank_unified"] = PlacementPool([(SimpleNamespace(name="rank"), rank_plan)], tmp_path / "rank.jsonl")

    snap_calls: list[str] = []

    def _fake_snapshot(cand: dict) -> dict:
        snap_calls.append(f"{cand['project']}/{cand['region']}")
        return {
            "regional_quotas": {
                "N2D_CPUS": {"limit": 5000, "usage": 0},
                "NVIDIA_L4_GPUS": {"limit": 32, "usage": 0},
                "CPUS": {"limit": 1000, "usage": 0},
            }
        }

    def _fake_assess(cand: dict, snap: dict, max_age: int = 60) -> dict:
        if cand["machine"] == "g4-standard-96":
            return {
                "status": "unknown",
                "checks": [
                    {"metric": "PREEMPTIBLE_NVIDIA_RTX_PRO_6000_GPUS", "requested": 2, "headroom": None},
                    {"metric": "HDB_TOTAL_GB", "requested": 1000, "headroom": None},
                ],
            }
        if cand["machine"] == "g2-standard-48":
            return {
                "status": "fits",
                "checks": [{"metric": "NVIDIA_L4_GPUS", "requested": 4, "headroom": 32}],
            }
        if cand["machine"] == "g2-standard-24":
            return {
                "status": "fits",
                "checks": [{"metric": "NVIDIA_L4_GPUS", "requested": 2, "headroom": 32}],
            }
        return {
            "status": "fits",
            "checks": [{"metric": "N2D_CPUS", "requested": 224, "headroom": 5000}],
        }

    probe_calls: list[str] = []

    def _fake_order_zones(scope, group, *, record=None):
        probe_calls.append(f"{scope.region}/{group[0]['machine']}")
        for c in group:
            if record:
                record("catalog listed, Flex-start over 30 min or unknown", zone=c["zone"], provisioning=c["provisioning"])
        return list(group)

    report = preflight_gcp_placements(
        stages,
        functions,
        check_forecasts=True,
        stockout_ledger=ledger,
        snapshot_fn=_fake_snapshot,
        assess_fn=_fake_assess,
        order_zones_fn=_fake_order_zones,
    )
    assert report["schema"] == PREFLIGHT_PLACEMENT_SCHEMA
    assert report["ok"] is True
    assert report["errors"] == []
    # Deduplicated: 1 regional quota snapshot + 1 Flex-Start probe across all 6 shards!
    assert snap_calls == ["demo-proj/us-east1"]
    assert probe_calls == ["us-east1/g4-standard-96"]
    # Dry G4 Flex-Start seeded into StockoutLedger because g2-standard-48 on-demand fallback fits all 6 shards!
    assert ledger.is_stocked_out(g4_plan["candidates"][0])
    assert not ledger.is_stocked_out(l4_plan["candidates"][0])
    assert len(report["seeded_stockouts"]) == 1
    assert report["seeded_stockouts"][0]["machine"] == "g4-standard-96"
    assert "us-east1/g2-standard-48:on_demand" in report["waves"][1]["concurrent_single_family_fits"]

    # Negative case: regional quota exhausted for all candidates -> preflight fails BEFORE Wave 1!
    def _exhausted_assess(cand: dict, snap: dict, max_age: int = 60) -> dict:
        if cand["gpu"]:
            return {
                "status": "exhausted",
                "checks": [{"metric": "NVIDIA_L4_GPUS", "requested": cand["gpu_count"], "headroom": 0}],
            }
        return {"status": "fits", "checks": [{"metric": "N2D_CPUS", "requested": 224, "headroom": 5000}]}

    bad_ledger = StockoutLedger(ttl_seconds=600.0)
    bad_report = preflight_gcp_placements(
        stages,
        functions,
        check_forecasts=True,
        stockout_ledger=bad_ledger,
        snapshot_fn=_fake_snapshot,
        assess_fn=_exhausted_assess,
        order_zones_fn=_fake_order_zones,
    )
    assert bad_report["ok"] is False
    assert any("call_phase_shard_00" in err for err in bad_report["errors"])
    assert bad_report["seeded_stockouts"] == []


def test_worker_probe_canary_verifies_bundle_native_tools_and_pins_and_fails_loudly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """#202: probe canary validates bundle-identity, native htslib binaries, coding.bed, tools, and pins."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for tool in ("samtools", "minimap2", "bcftools", "tabix", "hiphase", "severus", "pbfusion", "oarfish"):
        p = bin_dir / tool
        p.write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
        p.chmod(0o755)
    for ntool in worker.PROBE_NATIVE_HTSLIB_TOOLS:
        p = bin_dir / ntool
        p.write_text("#!/usr/bin/env bash\necho htslib\n", encoding="utf-8")
        p.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}:/usr/bin:/bin")

    baked = tmp_path / "prebaked"
    baked.mkdir()
    ref_fa = baked / "ref.fa"
    ref_fai = baked / "ref.fa.fai"
    mmi_hifi = baked / "ref.map-hifi.mmi"
    mmi_rna = baked / "ref.splice-hq.mmi"
    gtf = baked / "genes.gtf"
    genes_bin = baked / "genes.bin"
    coding_bed = baked / "coding.bed"

    ref_fa.write_text(">chr1\nACGTACGTACGT\n", encoding="utf-8")
    ref_fai.write_text("chr1\t12\t6\t12\t13\n", encoding="utf-8")
    mmi_hifi.write_bytes(b"HIFI_MMI")
    mmi_rna.write_bytes(b"RNA_MMI")
    gtf.write_text('chr1\ttest\tCDS\t1\t9\t.\t+\t0\tgene_id "G1";\n', encoding="utf-8")
    genes_bin.write_bytes(b"PBF_CACHE")
    coding_bed.write_text("chr1\t0\t34\n", encoding="utf-8")

    ref_sha = _sha256_prefixed(ref_fa)
    gtf_sha = _sha256_prefixed(gtf)
    (baked / "coding-bed-identity.json").write_text(
        json.dumps(
            {
                "schema": "magnetar.coding_bed.v1",
                "ref_sha256": ref_sha,
                "gtf_sha256": gtf_sha,
                "bed_sha256": _sha256_prefixed(coding_bed),
                "pad_bp": 25,
                "intervals": 1,
            }
        ),
        encoding="utf-8",
    )
    (baked / "bundle-identity.json").write_text(
        json.dumps(
            {
                "schema": worker.PREBAKED_BUNDLE_SCHEMA,
                "ref": {
                    "uri": "gs://refs/ref.fa",
                    "version": "1",
                    "source_size": ref_fa.stat().st_size,
                    "size": ref_fa.stat().st_size,
                    "sha256": ref_sha,
                    "fai_sha256": _sha256_prefixed(ref_fai),
                    "contig_transform": "no_alt_intact",
                },
                "indexes": {
                    "map-hifi": {"file": "ref.map-hifi.mmi", "size": mmi_hifi.stat().st_size, "ref_sha256": ref_sha},
                    "splice:hq": {"file": "ref.splice-hq.mmi", "size": mmi_rna.stat().st_size, "ref_sha256": ref_sha},
                },
                "gtf": {
                    "uri": "gs://refs/genes.gtf",
                    "version": "2",
                    "size": gtf.stat().st_size,
                    "sha256": gtf_sha,
                },
                "pbfusion_cache": {"file": "genes.bin", "size": genes_bin.stat().st_size, "gtf_sha256": gtf_sha},
            }
        ),
        encoding="utf-8",
    )

    inputs = {
        "ref": {"uri": "gs://refs/ref.fa", "version": "1", "size": ref_fa.stat().st_size},
        "gtf": {"uri": "gs://refs/genes.gtf", "version": "2", "size": gtf.stat().st_size},
    }
    pins = {"vaxrank": "3.147.0", "isovar": "2.28.1"}
    out = tmp_path / "probe_out"
    out.mkdir()
    report = worker.run_worker_probe_canary(
        out,
        inputs,
        {"pins": pins},
        prebaked_dir=baked,
        check_storage=False,
        installed_versions=pins,
    )
    assert report["schema"] == worker.PROBE_CANARY_SCHEMA
    assert report["ok"] is True
    assert report["prebaked_checks"]["coding_bed_verified"] is True
    assert all(m == "htslib" for m in report["native_modes"].values())
    assert json.loads((out / "probe-report.json").read_text())["ok"] is True

    # Tamper coding.bed + break a pin -> must raise loudly and persist ok=False report.
    coding_bed.write_text("chr1\t0\t999999\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Worker probe canary failed"):
        worker.run_worker_probe_canary(
            out,
            inputs,
            {"pins": pins},
            prebaked_dir=baked,
            check_storage=False,
            installed_versions={"vaxrank": "3.0.0", "isovar": "2.28.1"},
        )
    failed_report = json.loads((out / "probe-report.json").read_text())
    assert failed_report["ok"] is False
    assert any("coding.bed" in e for e in failed_report["errors"])
    assert any("vaxrank" in e for e in failed_report["errors"])


def test_ultra_perf_sort_mem_oarfish_threads_no_redundant_shard_checkpoint_and_scratch_storage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """#204: RNA sort_mem scaling, configurable oarfish threads, no redundant shard checkpoint, --scratch-storage."""
    # 1. RNA sort memory scales safely on 128/224-vCPU hosts while DNA stays 8G/4G/2G.
    assert worker.align_sort_memory("rna", 224, tiny=False) == "3G"
    assert worker.align_sort_memory("rna", 128, tiny=False) == "2G"
    assert worker.align_sort_memory("rna", 64, tiny=False) == "1G"
    assert worker.align_sort_memory("normal", 224, tiny=False) == "8G"
    assert worker.align_sort_memory("normal", 128, tiny=False) == "4G"
    assert worker.align_sort_memory("rna", 224, tiny=True) == "2G"

    # 2. Oarfish uses NUMA-safe 24-thread default on 224 vCPU (#204 item 4) and supports explicit/env overrides capped at host cpus.
    monkeypatch.delenv("MAGNETAR_OARFISH_THREADS", raising=False)
    cmd_default = worker.build_rna_quant_command(tmp_path, 224)
    assert cmd_default[cmd_default.index("--threads") + 1] == "24"
    cmd_explicit = worker.build_rna_quant_command(tmp_path, 224, threads=48)
    assert cmd_explicit[cmd_explicit.index("--threads") + 1] == "48"
    monkeypatch.setenv("MAGNETAR_OARFISH_THREADS", "32")
    cmd_env = worker.build_rna_quant_command(tmp_path, 224)
    assert cmd_env[cmd_env.index("--threads") + 1] == "32"
    cmd_cap = worker.build_rna_quant_command(tmp_path, 16)
    assert cmd_cap[cmd_cap.index("--threads") + 1] == "16"
    with pytest.raises(ValueError, match=">= 1"):
        worker.build_rna_quant_command(tmp_path, 64, threads=0)

    # 3. Ultra build with separate --scratch-storage routes transient handoffs to scratch bucket while
    #    keeping retained results on --storage, and skips redundant shard_checkpoint uploads!
    args = SimpleNamespace(
        mode="plan",
        project="demo-proj",
        zone="us-east1-b",
        subnet="private-east",
        storage="gs://protected-results-bucket/colo829",
        scratch_storage="gs://zero-softdelete-scratch/colo829",
        image="magnetar-smoke:local",
        accelerator="auto",
        preferred_gpu="G4",
        pipeline_profile="ultra",
        somatic_shards=6,
        coding_first_shard=False,
        coding_bed=None,
        coding_intervals=None,
        remote_subnet=None,
        h100_provisioning="flex_start",
        g4_provisioning="flex_start",
        colocate_dna_region=False,
        gpu_align=False,
        gpu_align_chunks=1,
        use_gds=False,
        wgs_format="cram",
        overlap_hiphase=True,
        recover_translocations=True,
        rna_antigen_subset=True,
        retain_rna_subset=False,
        include_sv_fusion_candidates=True,
        personal_normal_refine=False,
        pangenome_gfa=None,
        stream_reads=True,
        internal_ssh=True,
        deepvariant_max_partitions=2,
        deepvariant_t4_cpus=None,
        baked_env=None,
        native_image=None,
        native_image_id=None,
        gcs_composite_parts=8,
    )
    meta = {"run_id": "2026-12-24-test-ultra-204"}
    roles = benchmark.ultra_roles(6)
    spec = benchmark.build(tmp_path, roles, args, meta)
    assert spec.runtime.handoff_root == "gs://zero-softdelete-scratch/colo829/scratch"
    assert benchmark.result_prefix(spec, args, "rank_unified") == (
        "gs://protected-results-bucket/colo829/2026-12-24-test-ultra-204/rank_unified"
    )
    stages = {s.stage_id: s.to_dict() for s in spec.stages}
    links = benchmark.handoffs(stages, spec, args)
    # Transient normal/tumor/shard handoffs land in scratch bucket; no redundant shard_checkpoint when
    # rank_unified requires sv/cn_bins/transloc in addition to small variants!
    assert links["normal"]["prefix"].startswith("gs://zero-softdelete-scratch/colo829/scratch/")
    for i in range(6):
        assert "checkpoint" not in links[f"call_phase_shard_{i:02d}"]

    # launch_remote forwards --scratch-storage cleanly (composite parts are auto-decided from scratch soft-delete).
    lr_args = launch_remote.build_parser().parse_args([
        "--manifest", "patient.yaml",
        "--project", "demo-proj",
        "--subnet", "private-east",
        "--storage", "gs://protected-results-bucket/patient",
        "--scratch-storage", "gs://zero-softdelete-scratch/patient",
    ])
    lr_cmd = launch_remote.build_cloud_workflow_command(lr_args)
    assert "--scratch-storage gs://zero-softdelete-scratch/patient" in lr_cmd
    assert "--gcs-composite-parts" not in lr_cmd


def test_forecast_overlap_preserves_candidate_order_and_skips_exhausted_shapes(tmp_path):
    from threading import Barrier

    machines = ["g4-standard-96", "g4-standard-48", "g4-standard-192"]
    stages = {f"call_phase_shard_{i:02d}": {"depends_on": []} for i in range(2)}
    functions = {}
    for i, sid in enumerate(stages):
        zones = ("us-central1-b", "us-central1-c")
        plans = [
            _make_gcp_plan(
                machine=m, region="us-central1", zones=zones if i == 0 else zones[::-1],
                gpu="G4", gpu_count=g, provisioning="flex_start",
            )
            for m, g in zip(machines, (2, 1, 4), strict=True)
        ]
        functions[sid] = PlacementPool([(SimpleNamespace(name=sid), p) for p in plans], tmp_path / f"{sid}.jsonl")
    barrier = Barrier(2, timeout=10)
    probes = []

    def order(scope, group, *, record):
        name = group[0]["machine"]
        probes.append(name)
        assert name in machines[:2]
        barrier.wait()
        if name == machines[1]:
            raise OSError("forecast unavailable")
        for c in group:
            record("catalog listed, Flex-start over 30 min or unknown", zone=c["zone"])
        return list(group)

    report = preflight_gcp_placements(
        stages, functions, snapshot_fn=lambda cand: {},
        assess_fn=lambda cand, snap, **kw: {"status": "fits" if cand["gpu_count"] < 4 else "exhausted"},
        order_zones_fn=order,
    )
    assert sorted(probes) == sorted(machines[:2])
    forecasts = list(report["forecasts"].values())
    assert [f["machine"] for f in forecasts] == machines[:2]
    assert "forecast unavailable" in forecasts[1]["error"]
    for sid in stages:
        stage = report["stages"][sid]
        assert stage["viable_count"] == 2
        assert stage["non_dry_viable_count"] == 1
        assert [c["dry_forecast"] for c in stage["candidates"]] == [True, False, False]


def test_prefer_topology_per_shard_for_prewarm_and_dispatch_with_fallback(tmp_path):
    from magnetar.topology import ShardPlacementPlan

    machines = ["g4-standard-96", "g4-standard-48", "g2-standard-48"]
    functions = {}
    for sid in ["rank_unified", "call_phase_shard_01", "call_phase_shard_00"]:
        plans = [
            _make_gcp_plan(machine=m, gpu=gpu, gpu_count=g)
            for m, gpu, g in zip(machines, ["G4", "G4", "L4"], [2, 1, 4], strict=True)
        ]
        functions[sid] = PlacementPool(
            [(SimpleNamespace(name=m), p) for m, p in zip(machines, plans, strict=True)],
            tmp_path / f"{sid}.jsonl", rank_key=lambda c, p: machines.index(c["machine"]),
        )
    selection = SimpleNamespace(
        wave2_assignments=(
            ShardPlacementPlan("us-east1", machines[1], "G4", 1, 48, 1, 4.74),
            ShardPlacementPlan("us-east1", machines[0], "G4", 2, 96, 1, 9.24),
        ),
        wave3_region="us-east1", wave3_machine=machines[2],
    )
    original = {sid: list(pool.remaining) for sid, pool in functions.items()}
    benchmark.prefer_topology_placements(functions, selection)
    for sid, i in [("call_phase_shard_00", 1), ("call_phase_shard_01", 0), ("rank_unified", 2)]:
        pool = functions[sid]
        expected = [machines[i], *[m for m in machines if m != machines[i]]]
        assert [fn.name for fn, _ in pool.remaining] == expected
        dispatch = sorted(original[sid], key=lambda item: pool.rank_key(item[1]["candidates"][0], item[1]))
        assert [fn.name for fn, _ in dispatch] == expected
