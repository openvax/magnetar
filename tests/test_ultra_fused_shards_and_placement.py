"""Tests for ultra fused whole-chromosome shards, StockoutLedger, Reservations, and forecast-aware placement."""

from __future__ import annotations

import gzip
import json
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
from runplz import CapacityExhausted, quota

from magnetar.cloud import GcpSite, resolve_gcp_candidates
from magnetar.cloud_pipeline import remote as launch_remote
from magnetar.cloud_pipeline import runner as benchmark
from magnetar.cloud_pipeline import sharding, worker
from magnetar.handoff import plan_handoff
from magnetar.placement import PlacementPool, StockoutLedger, _only_unreported_cloud_quota_metrics
from magnetar.tumor_profiler import DepthBin, extract_depth_bins_from_idxstats_and_vcf


def _fake_plan(
    *,
    machine: str,
    region: str = "us-east1",
    zones: tuple[str, ...] = ("us-east1-b", "us-east1-d"),
    gpu: str | None = "G4",
    gpu_count: int = 2,
    vcpus: int = 96,
    memory_gb: int = 360,
    provisioning: str = "flex_start",
    boot_type: str = "hyperdisk-balanced",
) -> dict:
    return {
        "ok": True,
        "worker": {
            "detached": False,
            "on_finish": "delete",
            "reuse": False,
            "lifetime": {
                "termination_action": "DELETE",
                "worker_lifetime_seconds": 2700,
                "survives_launcher_loss": True,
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
                "gpu_bundled": True,
                "vcpus": vcpus,
                "memory_gb": memory_gb,
                "boot_type": boot_type,
                "boot_gb": 1000,
                "local_ssd_gb": 0,
                "provisioning": provisioning,
                "worker_lifetime_seconds": 2700,
            }
            for z in zones
        ],
    }


class _DummyFn:
    def __init__(self, label: str, *, fail_stockout: bool = False):
        self.label = label
        self.fail_stockout = fail_stockout
        self.spawn_calls = 0
        self.app = SimpleNamespace(gcp_config=SimpleNamespace(zone="us-east1-b", fallback_zones=("us-east1-d",)))

    def spawn(self, *args, retries=0):
        self.spawn_calls += 1
        if self.fail_stockout:
            raise CapacityExhausted("stocked out", attempts=1, waited_seconds=0)
        return f"future:{self.label}"


def test_cloud_quotas_v2_only_metrics_unblock_g4_and_h100():
    snapshot = {"regional_quotas": {"CPUS": {"limit": 5000, "usage": 0}}}
    for metric in ("PREEMPTIBLE_NVIDIA_RTX_PRO_6000_GPUS", "PREEMPTIBLE_NVIDIA_H100_GPUS", "NVIDIA_H200_GPUS", "NVIDIA_None_GPUS"):
        assessment = {
            "status": "unknown",
            "checks": [
                {"metric": "CPUS", "headroom": 5000, "requested": 52},
                {"metric": metric, "headroom": None, "requested": 2},
            ],
        }
        assert _only_unreported_cloud_quota_metrics(assessment, snapshot) == [metric]

    # Genuine quota exhaustion on a known metric must still block.
    exhausted = {
        "status": "unknown",
        "checks": [
            {"metric": "CPUS", "headroom": 16, "requested": 52},
            {"metric": "PREEMPTIBLE_NVIDIA_H100_GPUS", "headroom": None, "requested": 2},
        ],
    }
    assert _only_unreported_cloud_quota_metrics(exhausted, snapshot) == []


def test_stockout_ledger_defers_across_sibling_pools_and_preserves_last_resort(tmp_path: Path, monkeypatch):
    ledger = StockoutLedger(ttl_seconds=600.0)
    plan_a = _fake_plan(machine="a2-highgpu-4g", gpu="A100", gpu_count=4, vcpus=48, memory_gb=340, provisioning="on_demand", boot_type="pd-ssd")
    plan_b = _fake_plan(machine="g2-standard-96", gpu="L4", gpu_count=8, vcpus=96, memory_gb=384, provisioning="on_demand", boot_type="pd-ssd")

    fake_snap = {"regional_quotas": {"CPUS": {"limit": 5000, "usage": 0}, "NVIDIA_A100_GPUS": {"limit": 16, "usage": 0}, "NVIDIA_L4_GPUS": {"limit": 32, "usage": 0}}}
    monkeypatch.setattr(quota, "snapshot", lambda cand, **kw: fake_snap)
    monkeypatch.setattr(quota, "assess", lambda cand, snap, **kw: {"status": "fits", "checks": []})

    fn_a1 = _DummyFn("a1", fail_stockout=True)
    fn_b1 = _DummyFn("b1", fail_stockout=False)
    pool1 = PlacementPool([(fn_a1, plan_a), (fn_b1, plan_b)], tmp_path / "p1.jsonl", stockout_ledger=ledger)
    with pytest.raises(CapacityExhausted) as exc:
        pool1.spawn()
    assert pool1.retry_placement(exc.value) is True
    assert ledger.is_stocked_out(plan_a["candidates"][0]) is True
    assert pool1.spawn() == "future:b1"

    # Sibling pool2 immediately skips A100 (in StockoutLedger) and picks L4 on first try!
    fn_a2 = _DummyFn("a2", fail_stockout=False)
    fn_b2 = _DummyFn("b2", fail_stockout=True)
    pool2 = PlacementPool([(fn_a2, plan_a), (fn_b2, plan_b)], tmp_path / "p2.jsonl", stockout_ledger=ledger)
    with pytest.raises(CapacityExhausted) as exc2:
        pool2.spawn()
    assert fn_b2.spawn_calls == 1
    assert fn_a2.spawn_calls == 0
    # Deferred A100 was preserved in self.remaining, so retry_placement still tries it as last resort!
    assert pool2.retry_placement(exc2.value) is True
    assert pool2.spawn() == "future:a2"
    assert fn_a2.spawn_calls == 1


def test_demote_slow_flex_start_skips_dry_pool_and_marks_ledger(tmp_path: Path, monkeypatch):
    ledger = StockoutLedger(ttl_seconds=600.0)
    plan_slow = _fake_plan(machine="g4-standard-96", region="us-east1", provisioning="flex_start")
    plan_fast = _fake_plan(machine="g2-standard-96", region="us-east1", gpu="L4", gpu_count=8, provisioning="on_demand", boot_type="pd-ssd")

    fake_snap = {"regional_quotas": {"CPUS": {"limit": 5000, "usage": 0}}}
    monkeypatch.setattr(quota, "snapshot", lambda cand, **kw: fake_snap)
    monkeypatch.setattr(quota, "assess", lambda cand, snap, **kw: {"status": "fits", "checks": []})

    def _fake_arrange(self, fn, plan, args):
        out = dict(plan)
        if plan["candidates"][0]["provisioning"] == "flex_start":
            out["_flex_start_slow"] = True
        return out

    monkeypatch.setattr(PlacementPool, "arrange", _fake_arrange)

    fn_slow = _DummyFn("g4_slow")
    fn_fast = _DummyFn("l4_fast")
    pool = PlacementPool(
        [(fn_slow, plan_slow), (fn_fast, plan_fast)],
        tmp_path / "demote.jsonl",
        discover=True,
        stockout_ledger=ledger,
        demote_slow_flex_start=True,
    )
    assert pool.spawn() == "future:l4_fast"
    assert fn_slow.spawn_calls == 0
    assert fn_fast.spawn_calls == 1
    assert ledger.is_stocked_out(plan_slow["candidates"][0]) is True


def test_arrange_trims_slow_flex_start_fallback_zones(tmp_path: Path, monkeypatch):
    from dataclasses import dataclass

    import magnetar.providers as providers_mod

    @dataclass(frozen=True)
    class _Cfg:
        zone: str
        fallback_zones: tuple[str, ...]

    # Preferred multi-GPU Blackwell (2x G4) keeps one alternate listed zone (e.g. c or f,
    # rotated across sibling shards) at 45s wait before falling back to 52-vCPU a3-highgpu-2g.
    plan_g4 = _fake_plan(
        machine="g4-standard-96",
        gpu="G4",
        gpu_count=2,
        region="us-central1",
        zones=("us-central1-b", "us-central1-c", "us-central1-f"),
        provisioning="flex_start",
    )

    class _PlanFn:
        def __init__(self, base_plan, zone, fallback_zones):
            self._base_plan = base_plan
            self.app = SimpleNamespace(gcp_config=_Cfg(zone, fallback_zones))

        def plan(self, backend, *, worker_lifetime_seconds=None):
            zones = (self.app.gcp_config.zone, *self.app.gcp_config.fallback_zones)
            cands = [c for c in self._base_plan["candidates"] if c["zone"] in zones]
            return {"ok": True, "candidates": cands, "worker": self._base_plan["worker"]}

    def _fake_order_zones(scope, group, *, locality=None, flows=(), record=None):
        if record:
            record("catalog listed, Flex-start within 30 min", zone="us-central1-b", provisioning="flex_start")
            record("catalog listed, Flex-start over 30 min or unknown", zone="us-central1-c", provisioning="flex_start")
            record("catalog listed, Flex-start over 30 min or unknown", zone="us-central1-f", provisioning="flex_start")
        return list(group)

    monkeypatch.setattr(providers_mod, "order_zones", _fake_order_zones)
    fn_g4 = _PlanFn(plan_g4, "us-central1-b", ("us-central1-c", "us-central1-f"))
    pool_g4 = PlacementPool([(fn_g4, plan_g4)], tmp_path / "trim_g4.jsonl", discover=True, demote_slow_flex_start=True)
    out_g4 = pool_g4.arrange(fn_g4, plan_g4, ())
    assert [c["zone"] for c in out_g4["candidates"]] == ["us-central1-b", "us-central1-c"]
    assert fn_g4.app.gcp_config.zone == "us-central1-b"
    assert fn_g4.app.gcp_config.fallback_zones == ("us-central1-c",)
    assert out_g4["_flex_start_slow"] is False

    # Non-G4 (e.g. a3-highgpu-2g) and single-GPU G4 (g4-standard-48) still trim all slow fallback zones.
    for machine, gpu, gcount in (("a3-highgpu-2g", "H100", 2), ("g4-standard-48", "G4", 1)):
        plan_other = _fake_plan(
            machine=machine,
            gpu=gpu,
            gpu_count=gcount,
            region="us-central1",
            zones=("us-central1-b", "us-central1-c", "us-central1-f"),
            provisioning="flex_start",
        )
        fn_other = _PlanFn(plan_other, "us-central1-b", ("us-central1-c", "us-central1-f"))
        pool_other = PlacementPool(
            [(fn_other, plan_other)], tmp_path / f"trim_{machine}.jsonl", discover=True, demote_slow_flex_start=True
        )
        out_other = pool_other.arrange(fn_other, plan_other, ())
        assert [c["zone"] for c in out_other["candidates"]] == ["us-central1-b"]
        assert fn_other.app.gcp_config.fallback_zones == ()
        assert out_other["_flex_start_slow"] is False


def test_shared_reservations_prevent_gpu_family_oversubscription(tmp_path: Path, monkeypatch):
    reservations = quota.Reservations()
    plan_a100 = _fake_plan(machine="a2-highgpu-4g", gpu="A100", gpu_count=4, vcpus=48, memory_gb=340, provisioning="on_demand", boot_type="pd-ssd")
    plan_l4 = _fake_plan(machine="g2-standard-96", gpu="L4", gpu_count=8, vcpus=96, memory_gb=384, provisioning="on_demand", boot_type="pd-ssd")

    # Simulate 4 A100s and 16 L4s available in region.
    def _fake_assess(cand, data, *, pending=(), max_age=300):
        pending_a100 = sum(c["gpu_count"] for c in pending if c.get("gpu") == "A100")
        pending_l4 = sum(c["gpu_count"] for c in pending if c.get("gpu") == "L4")
        if cand["gpu"] == "A100":
            fits = pending_a100 + cand["gpu_count"] <= 4
            return {"status": "fits" if fits else "exhausted", "checks": []}
        fits = pending_l4 + cand["gpu_count"] <= 16
        return {"status": "fits" if fits else "exhausted", "checks": []}

    monkeypatch.setattr(quota, "snapshot", lambda cand, **kw: {"regional_quotas": {"CPUS": {"limit": 5000, "usage": 0}}})
    monkeypatch.setattr(quota, "assess", _fake_assess)

    p1 = PlacementPool([(_DummyFn("a1"), plan_a100), (_DummyFn("l1"), plan_l4)], tmp_path / "r1.jsonl", reservations=reservations)
    p2 = PlacementPool([(_DummyFn("a2"), plan_a100), (_DummyFn("l2"), plan_l4)], tmp_path / "r2.jsonl", reservations=reservations)

    # First shard takes the 4 A100s; second shard sees 0 A100 left and falls back to L4 cleanly.
    assert p1.spawn() == "future:a1"
    assert p2.spawn() == "future:l2"
    assert len(reservations.pending()) == 2

    # Releasing p1 frees the 4 A100s again.
    p1.release_reservation()
    p3 = PlacementPool([(_DummyFn("a3"), plan_a100), (_DummyFn("l3"), plan_l4)], tmp_path / "r3.jsonl", reservations=reservations)
    assert p3.spawn() == "future:a3"


def test_whole_chromosome_shards_complete_disjoint_and_unsplit():
    for num_shards in (4, 6):
        shards = sharding.whole_chromosome_shards(num_shards)
        assert len(shards) == num_shards
        seen_chroms: list[str] = []
        bp_totals: list[int] = []
        for s in shards:
            assert s.regions
            bp = 0
            for chrom, start, end in s.regions:
                assert start == 0
                assert end == sharding.GRCH38_CONTIG_LENGTHS[chrom]
                seen_chroms.append(chrom)
                bp += end - start
            bp_totals.append(bp)
        assert len(seen_chroms) == len(sharding.GRCH38_CONTIG_LENGTHS) == 24
        assert set(seen_chroms) == set(sharding.GRCH38_CONTIG_LENGTHS)
        # Base-pair balanced shards avoid the legacy 3.3x chr4 outlier skew.
        assert max(bp_totals) / min(bp_totals) < 1.10
        # Heaviest shard is dispatched first (shard_00).
        weights = [s.estimated_weight for s in shards]
        assert weights == sorted(weights, reverse=True)


def test_rank_unified_timeout_and_auto_overlap_defaults():
    prof = benchmark.fast_stage_profile("rank_unified", pipeline_profile="ultra")
    assert prof.timeout_seconds == 75 * 60
    assert benchmark.allocations("T4", pipeline_profile="ultra")["rank_unified"] == ("n1-highmem-32", 75)
    assert benchmark.allocations("L4", pipeline_profile="ultra")["rank_unified"] == ("g2-standard-24", 75)


def test_sharded_deepvariant_and_deepsomatic_pbrun_and_caller_plan():
    for gpu, n, cpus, ram in (
        ("G4", 2, 96, 360),
        ("H100", 2, 52, 468),
        ("A100", 4, 48, 340),
        ("L4", 8, 96, 384),
        ("T4", 4, 64, 416),
    ):
        dv_plan = worker.caller_plan("deepvariant", n, ram, 1, gpu=gpu, cpus=cpus, sharded=True)
        assert dv_plan["partitions"] == 1
        assert dv_plan["sharded"] is True
        dv_cmd = worker.pbrun(
            "deepvariant", n, host_gib=ram, max_partitions=1, gpu=gpu, cpus=cpus,
            interval_chroms=["chr1", "chr22"], sharded=True,
        )
        assert "--run-partition" not in dv_cmd
        assert dv_cmd[-4:] == ["-L", "chr1", "-L", "chr22"]
        ds_cmd = worker.pbrun(
            "deepsomatic", n, host_gib=ram, max_partitions=1, gpu=gpu, cpus=cpus,
            interval_chroms=["chr1", "chr22"], sharded=True,
        )
        assert ds_cmd[-4:] == ["-L", "chr1", "-L", "chr22"]


def test_ultra_profile_build_budget_rna_224_and_1to1_shard_handoffs(tmp_path: Path):
    roles = benchmark.ultra_roles(6)
    assert roles == (
        "normal", "tumor", "rna",
        "call_phase_shard_00", "call_phase_shard_01", "call_phase_shard_02",
        "call_phase_shard_03", "call_phase_shard_04", "call_phase_shard_05",
        "rank_unified",
    )
    cap = benchmark.budget(
        roles, "auto", 0.0, 200.0, allow_remote=True, pipeline_profile="ultra", preferred_gpu="G4",
    )
    assert cap["planned_upper_usd"] < 165.0

    # Verify RNA resolves to n2d-standard-224 (224 vCPUs, 0 C3_CPUS).
    rna_prof = benchmark.fast_stage_profile("rna", pipeline_profile="ultra")
    home_site = GcpSite(project="p", region="us-east1", zones=("us-east1-b", "us-east1-c", "us-east1-d"), subnet="s")
    rna_cands, _ = resolve_gcp_candidates(rna_prof, [home_site])
    assert rna_cands[0].offering.name == "n2d-standard-224"

    args = SimpleNamespace(
        mode="plan",
        pipeline_profile="ultra",
        accelerator="auto",
        preferred_gpu="G4",
        project="demo-proj",
        zone="us-east1-b",
        subnet="priv-sub",
        storage="gs://demo-bucket/prefix",
        remote_subnet="central-sub",
        g4_provisioning="flex_start",
        h100_provisioning="flex_start",
        colocate_dna_region=False,
        gpu_align=False,
        internal_ssh=True,
        image="ubuntu:24.04",
    )
    spec = benchmark.build(tmp_path, roles, args, {"run_id": "ultra-test-01"})
    stage_map = {s.stage_id: s for s in spec.stages}
    assert len(stage_map["normal"].outputs) == 12
    assert len(stage_map["tumor"].outputs) == 12
    assert "emit_chr_shards_json" in stage_map["normal"].params

    # Exact 1-to-1 shard input wiring via plan_handoff (each shard pulls ONLY its own 4 CRAM/CRAI files).
    stages_dict = {s.stage_id: s.to_dict() for s in spec.stages}
    plans = plan_handoff(stages_dict, spec.runtime.handoff_root, "ultra-test-01")
    for idx in range(6):
        role = f"call_phase_shard_{idx:02d}"
        sid = f"shard_{idx:02d}"
        assert sorted(stage_map[role].inputs) == sorted([
            f"normal_{sid}.cram", f"normal_{sid}.cram.crai", f"tumor_{sid}.cram", f"tumor_{sid}.cram.crai",
        ])
        assert sorted(plans["normal"]["files"][role]["None"]) == [f"normal_{sid}.cram", f"normal_{sid}.cram.crai"]
        assert sorted(plans["tumor"]["files"][role]["None"]) == [f"tumor_{sid}.cram", f"tumor_{sid}.cram.crai"]

    # rank_unified publishes all 4 canonical gathered VCFs (+ .tbi) alongside Vaxrank tables.
    rank_out = set(stage_map["rank_unified"].outputs.values())
    for expected_vcf in ("germline.vcf.gz", "somatic.vcf.gz", "phased.vcf.gz", "sv.vcf.gz"):
        assert expected_vcf in rank_out
        assert expected_vcf + ".tbi" in rank_out


def test_launch_remote_accepts_ultra_profile():
    parser = launch_remote.build_parser()
    args = parser.parse_args([
        "--manifest", "patient.yaml",
        "--project", "p", "--subnet", "s", "--storage", "gs://b/p",
        "--pipeline-profile", "ultra", "--somatic-shards", "6",
    ])
    cmd = launch_remote.build_cloud_workflow_command(args)
    assert "--pipeline-profile ultra" in cmd
    assert "--somatic-shards 6" in cmd


@pytest.mark.skipif(not (shutil.which("samtools") and shutil.which("bcftools") and shutil.which("tabix")), reason="requires samtools/bcftools/tabix")
def test_local_chr_shard_merge_gather_and_chrom_filtered_bins(tmp_path: Path, monkeypatch):
    # 1. Create two indexed multi-chromosome BAM parts and verify parallel samtools merge -L produces disjoint shards.
    header = "@HD\tVN:1.6\tSO:coordinate\n@SQ\tSN:chr1\tLN:5000\n@SQ\tSN:chr2\tLN:5000\n"
    for p_idx, pos_base in ((0, 100), (1, 300)):
        sam = header
        for c_idx, chrom in enumerate(("chr1", "chr2")):
            for r_idx in range(3):
                sam += f"r_{p_idx}_{c_idx}_{r_idx}\t0\t{chrom}\t{pos_base + r_idx * 10}\t60\t20M\t*\t0\t0\t{'A' * 20}\t{'I' * 20}\n"
        part = tmp_path / f"part{p_idx}.bam"
        subprocess.run(["samtools", "view", "-bo", str(part), "-"], input=sam, text=True, check=True)
        subprocess.run(["samtools", "index", str(part)], check=True)

    out_dir = tmp_path / "out"
    out_dir.mkdir()
    for sid, chrom in (("shard_00", "chr1"), ("shard_01", "chr2")):
        bed = tmp_path / f"shard_{sid}.bed"
        bed.write_text(f"{chrom}\t0\t5000\n")
        sbam = out_dir / f"tumor_{sid}.bam"
        sbai = out_dir / f"tumor_{sid}.bam.bai"
        subprocess.run(
            ["samtools", "merge", "--write-index", "-L", str(bed), "-l", "1", "-o", f"{sbam}##idx##{sbai}", str(tmp_path / "part0.bam"), str(tmp_path / "part1.bam")],
            check=True,
        )
        assert sbai.is_file()
        cnt = int(subprocess.check_output(["samtools", "view", "-c", "-F", "0x900", str(sbam)]))
        assert cnt == 6

    # Verify chroms filter in extract_depth_bins_from_idxstats_and_vcf works cleanly.
    bins_chr1 = extract_depth_bins_from_idxstats_and_vcf(
        tumor_bam=out_dir / "tumor_shard_00.bam",
        normal_bam=out_dir / "tumor_shard_00.bam",
        bin_size_bp=5000,
        chroms=["chr1"],
    )
    assert all(isinstance(b, DepthBin) and b.chrom == "chr1" for b in bins_chr1)
    assert len(bins_chr1) >= 1

    # 2. Verify _gather_ultra_shards handles 2 whole-chromosome shards across all 4 VCF families (including duplicate SV IDs).
    work_dir = tmp_path / "gather_work"
    work_dir.mkdir()
    gather_out = tmp_path / "gather_out"
    gather_out.mkdir()
    vcf_hdr = (
        "##fileformat=VCFv4.2\n"
        "##contig=<ID=chr1,length=5000>\n"
        "##contig=<ID=chr2,length=5000>\n"
        '##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">\n'
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tCOLO829\n"
    )
    for kind in ("germline", "somatic", "phased", "sv"):
        for sid, chrom in (("shard_00", "chr1"), ("shard_01", "chr2")):
            raw_vcf = work_dir / f"{kind}_{sid}.vcf"
            vid = "severus_0" if kind == "sv" else f"{kind}_{chrom}_1"
            raw_vcf.write_text(vcf_hdr + f"{chrom}\t150\t{vid}\tA\tG\t50\tPASS\t.\tGT\t0/1\n")
            gz_vcf = work_dir / f"{kind}_{sid}.vcf.gz"
            subprocess.run(["bcftools", "view", "-Oz", "-o", str(gz_vcf), str(raw_vcf)], check=True)
            subprocess.run(["tabix", "-p", "vcf", str(gz_vcf)], check=True)
            raw_vcf.unlink()

    monkeypatch.chdir(work_dir)
    small_counts = worker.gather_ultra_small_variant_shards(gather_out, cpus=4)
    sv_cnt, sv_stats = worker.gather_ultra_sv_and_translocations(
        gather_out, cpus=4, recover_translocations=False, shard_chrom_map={"chr1": "shard_00", "chr2": "shard_01"}
    )
    assert small_counts == {"germline": 2, "somatic": 2, "phased": 2}
    assert sv_cnt == 2
    assert sv_stats is not None and sv_stats["cross_shard_bnd_scope"] == "shard_only_cross_shard_unrecovered"
    for kind in ("germline", "somatic", "phased", "sv"):
        assert (gather_out / f"{kind}.vcf.gz").is_file()
        assert (gather_out / f"{kind}.vcf.gz.tbi").is_file()
        assert (work_dir / f"{kind}.vcf.gz").is_file()
    fp = json.loads((gather_out / "somatic-fingerprint.json").read_text())
    assert fp["count"] == 2
    with gzip.open(gather_out / "somatic.vcf.gz", "rt") as fh:
        data_rows = [line for line in fh if not line.startswith("#")]
    assert len(data_rows) == 2


def test_ensure_sa_stream_fix_recompiles_when_prebaked_lacks_print_mode(tmp_path: Path, monkeypatch):
    prebaked_dir = tmp_path / "prebaked"
    prebaked_dir.mkdir()
    stale = prebaked_dir / "sa_stream_fix"
    stale.write_text("#!/bin/sh\necho 'Unknown option: --print-mode' >&2\nexit 2\n")
    stale.chmod(0o755)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(shutil, "which", lambda name: str(stale) if name == "sa_stream_fix" else None)

    recompiled = tmp_path / "sa_stream_fix_new"
    recompiled.write_text("#!/bin/sh\necho sam-text\n")
    recompiled.chmod(0o755)
    called: list[Path] = []

    def _fake_build(src, dst, **kw):
        called.append(Path(src))
        return recompiled, "sam-text"

    monkeypatch.setattr(worker, "build_native_htslib_binary", _fake_build)
    resolved = worker.ensure_sa_stream_fix()
    assert resolved == recompiled
    assert len(called) == 1


def test_fetch_handoff_retries_transient_errors(tmp_path: Path, monkeypatch):
    import hashlib
    import sys

    from magnetar.handoff import fetch_handoff

    payload = b"hello handoff"
    digest = "sha256:" + hashlib.sha256(payload).hexdigest()
    attempts = {"n": 0}

    class _FakeResult:
        verified_digest = digest

    class _FakeRef:
        def materialize(self, path: Path, verify_digest=True):
            attempts["n"] += 1
            if attempts["n"] < 3:
                raise ConnectionError("transient DNS blip")
            path.write_bytes(payload)
            return _FakeResult()

    fake_storage = SimpleNamespace(ref=lambda *a, **kw: _FakeRef())
    monkeypatch.setitem(sys.modules, "runplz.storage", fake_storage)
    monkeypatch.setattr("time.sleep", lambda _s: None)

    out = fetch_handoff(
        {"a.bin": {"uri": "gs://b/a.bin", "sha256": digest, "size": len(payload), "version": "1"}},
        tmp_path,
    )
    assert attempts["n"] == 3
    assert Path(out["a.bin"]).read_bytes() == payload


def test_call_phase_shard_links_relative_for_docker_bind_mount(tmp_path: Path, monkeypatch):
    """Shard BAM/BAI symlinks must be relative so Docker (-v $cwd:/work) never sees dangling host paths."""
    import os

    work = tmp_path / "work"
    out = tmp_path / "out"
    work.mkdir()
    out.mkdir()
    monkeypatch.chdir(work)
    for name in (
        "normal_shard_00.bam",
        "normal_shard_00.bam.bai",
        "tumor_shard_00.bam",
        "tumor_shard_00.bam.bai",
    ):
        (work / name).write_bytes(b"stub")

    observed_links: dict[str, str] = {}

    def _fake_call(*args, **kwargs):
        for dst in ("normal.bam", "normal.bam.bai", "tumor.bam", "tumor.bam.bai"):
            p = work / dst
            if p.is_symlink():
                observed_links[dst] = os.readlink(p)
        raise RuntimeError("stop after link check")

    monkeypatch.setattr(worker, "call", _fake_call)
    config = {
        "shard_id": "shard_00",
        "shard_regions": [("chr4", 0, 190214555)],
        "devices": 2,
        "cpus": 32,
        "tiny": False,
        "host_gib": 128,
        "gpu": "G4",
    }
    with pytest.raises(RuntimeError, match="stop after link check"):
        worker.call_phase_shard(out, config, {})

    assert observed_links == {
        "normal.bam": "normal_shard_00.bam",
        "normal.bam.bai": "normal_shard_00.bam.bai",
        "tumor.bam": "tumor_shard_00.bam",
        "tumor.bam.bai": "tumor_shard_00.bam.bai",
    }
    assert all(not Path(target).is_absolute() for target in observed_links.values())


def test_g2_standard_excludes_unsupported_us_central1_f_zone():
    from magnetar.cloud import gcp_machine_catalog

    g2 = next(spec for spec in gcp_machine_catalog() if spec.name == "g2-standard-96")
    zones = g2.supported_zones("us-central1", ("us-central1-a", "us-central1-b", "us-central1-c", "us-central1-f"))
    assert zones == ("us-central1-a", "us-central1-b", "us-central1-c")
    assert "us-central1-f" not in zones
    east = g2.supported_zones("us-east1", ("us-east1-b", "us-east1-c", "us-east1-d"))
    assert east == ("us-east1-b", "us-east1-c", "us-east1-d")


def test_placement_pool_retries_on_precreate_zone_validation_but_not_worker_failure(tmp_path: Path):
    from magnetar.placement import PlacementPool, StockoutLedger

    def _plan(machine: str, zone: str) -> dict:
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
                    "project": "p",
                    "region": "us-central1",
                    "zone": zone,
                    "machine": machine,
                    "gpu": "L4" if machine.startswith("g2-") else "T4",
                    "gpu_count": 8 if machine.startswith("g2-") else 4,
                    "boot_type": "pd-ssd",
                    "boot_gb": 1000,
                    "provisioning": "on_demand",
                }
            ],
        }

    ledger = StockoutLedger()
    c1 = _plan("g2-standard-96", "us-central1-f")
    c2 = _plan("n1-highmem-64", "us-central1-b")
    pool = PlacementPool([(object(), c2)], tmp_path / "placements.jsonl", stockout_ledger=ledger)
    pool.selected = "g2-standard-96"
    pool._last_candidate = c1["candidates"][0]

    zone_err = RuntimeError("Machine type with name 'g2-standard-96' does not exist in zone 'us-central1-f'.")
    assert pool.retry_placement(zone_err) is True
    assert ledger.is_stocked_out(c1["candidates"][0]) is True

    # Real worker failure must never advance the pool.
    worker_err = RuntimeError("subprocess CalledProcessError exit 255")
    assert pool.retry_placement(worker_err) is False


def test_ultra_sub_hour_shard_balance_no_t4_and_block_fastq_demux():
    import io
    import queue

    # 1. Whole-chromosome fused shards must be tightly length-balanced (no 3.6x chr4 skew).
    shards = sharding.whole_chromosome_shards(6)
    mb_sizes = [sum(e - s for _, s, e in sh.regions) / 1e6 for sh in shards]
    assert max(mb_sizes) / min(mb_sizes) < 1.15

    # 2. Ultra profile excludes slow T4 for call_phase_shard & rank_unified and allows remote rank_unified.
    home = GcpSite(project="p", region="us-east1", zones=("us-east1-b", "us-east1-c"), subnet="s", is_home=True)
    rem = GcpSite(project="p", region="us-central1", zones=("us-central1-a", "us-central1-b"), subnet="r", is_home=False)
    for role in ("call_phase_shard_00", "rank_unified"):
        prof = benchmark.fast_stage_profile(role, pipeline_profile="ultra")
        assert prof.min_tensor_core_gen == 3
        cands, _ = resolve_gcp_candidates(prof, [home, rem])
        assert cands and all(c.offering.gpu != "T4" for c in cands)
    args = SimpleNamespace(
        project="p", zone="us-east1-b", subnet="s", remote_subnet="r",
        pipeline_profile="ultra", accelerator="auto", internal_ssh=True,
    )
    assert len(benchmark.gcp_sites_for_stage("rank_unified", args)) == 2
    # Capability-first GPU ranking puts home G4 -> remote G4 ahead of degraded L4 fallback,
    # and pre-baked native candidates cap ssh_ready_wait_seconds at 300s (not runplz's 1800s default).
    cands_rank, _ = resolve_gcp_candidates(
        benchmark.fast_stage_profile("rank_unified", preferred_gpu="G4", pipeline_profile="ultra"),
        benchmark.gcp_sites_for_stage("rank_unified", args),
        max_per_family=benchmark.stage_max_per_family("rank_unified", "ultra"),
    )
    assert [(c.offering.name, c.site.region) for c in cands_rank[:2]] == [
        ("g4-standard-48", "us-east1"),
        ("g4-standard-48", "us-central1"),
    ]
    # When G4 is unavailable, right-sized 1xL4 (g2-standard-32, 32 vCPU / 128 GiB) must rank ahead
    # of scarce multi-GPU 4xL4/8xL4 hosts for single-GPU rank_unified.
    l4_cands = [c for c in cands_rank if c.offering.gpu == "L4"]
    assert [(c.offering.name, c.site.region) for c in l4_cands[:2]] == [
        ("g2-standard-32", "us-east1"),
        ("g2-standard-32", "us-central1"),
    ]
    assert l4_cands[0].offering.hourly_usd == pytest.approx(2.25)
    cfg_prebaked = cands_rank[0].gcp_config_kwargs(
        timeout_seconds=2700, native_image="img-v4", native_image_id="123456"
    )
    assert cfg_prebaked["ssh_ready_wait_seconds"] == 300
    cfg_plain = cands_rank[0].gcp_config_kwargs(timeout_seconds=2700)
    assert "ssh_ready_wait_seconds" not in cfg_plain
    fast_args = SimpleNamespace(
        project="p", zone="us-east1-b", subnet="s", remote_subnet="r",
        pipeline_profile="fast", accelerator="auto", internal_ssh=True,
    )
    assert len(benchmark.gcp_sites_for_stage("rank_unified", fast_args)) == 1

    # 3. Oarfish caps default threads at 24 on dual-socket high-core hosts (NUMA-safe, #204); ramdisk only activates for high-RAM RNA.
    qcmd = worker.build_rna_quant_command(Path("."), 224)
    assert qcmd[qcmd.index("--threads") + 1] == "24"
    assert worker.prepare_ramdisk_scratch(256, role="rna") is None
    assert worker.prepare_ramdisk_scratch(896, role="normal") is None

    # 4. Block-buffered FASTQ demux preserves exact records across arbitrary tiny chunk boundaries.
    recs = [f"@r{i}\nACGTACGT\n+\nIIIIIIII\n".encode() for i in range(11)]
    qs = [queue.Queue() for _ in range(3)]
    n = worker.demux_fastq_stream(io.BytesIO(b"".join(recs)), qs, batch_records=2, chunk_bytes=17)
    assert n == 11
    collected = []
    for q in qs:
        while not q.empty():
            collected.append(q.get())
    assert sorted(b"".join(collected).splitlines()) == sorted(b"".join(recs).splitlines())


def test_ultra_cram_and_remote_rank_unified_bind_stage_end_to_end(tmp_path: Path):
    """Verify ultra + --wgs-format cram + --recover-translocations binds cleanly across us-east1 & us-central1."""
    args = SimpleNamespace(
        mode="plan",
        pipeline_profile="ultra",
        reuse_rna_reads=True,
        accelerator="auto",
        preferred_gpu="G4",
        project="demo-proj",
        zone="us-east1-b",
        subnet="priv-sub",
        storage="gs://demo-bucket/prefix",
        remote_subnet="central-sub",
        g4_provisioning="flex_start",
        h100_provisioning="flex_start",
        colocate_dna_region=False,
        gpu_align=False,
        wgs_format="cram",
        recover_translocations=True,
        overlap_hiphase=True,
        internal_ssh=True,
        image="ubuntu:24.04",
    )
    roles = benchmark.ultra_roles(6)
    spec = benchmark.build(tmp_path, roles, args, {"run_id": "ultra-cram-bind"})
    stages = {s.stage_id: s.to_dict() for s in spec.stages}
    links = benchmark.handoffs(stages, spec, args)
    data = {
        "ref": {"uri": "gs://demo-bucket/ref.fa", "version": "1", "size": 3 << 30, "crc32c": "AAAA"},
        "gtf": {"uri": "gs://demo-bucket/genes.gtf", "version": "1", "size": 2 << 30, "crc32c": "BBBB"},
        "normal": {"uri": "gs://demo-bucket/n.bam", "version": "1", "size": 58 << 30, "crc32c": "CCCC"},
        "tumor": {"uri": "gs://demo-bucket/t.bam", "version": "1", "size": 55 << 30, "crc32c": "DDDD"},
        "rna": {"uri": "gs://demo-bucket/r.bam", "version": "1", "size": 11 << 30, "crc32c": "EEEE"},
    }
    code_dir = tmp_path / "code"
    benchmark.prepare_code(code_dir)
    rna = next(s for s in spec.stages if s.stage_id == "rna")
    assert rna.params["reuse_rna_reads"] == "true"
    assert all("reuse_rna_reads" not in s.params for s in spec.stages if s.stage_id != "rna")
    benchmark.bind(code_dir, spec, rna, args, data, links)
    assert "'reuse_rna_reads': True" in (code_dir / "job_rna.py").read_text()
    for s in spec.stages:
        if s.stage_id in ("call_phase_shard_00", "rank_unified"):
            benchmark.bind_stage(code_dir, spec, s, args, data, links, stages)
    # Verify both call_phase_shard_00 (CRAM inputs) and rank_unified have valid us-central1 remote plans.
    remote_shard_plans = list(tmp_path.glob("call_phase_shard_00_us-central1_*.plan.json"))
    assert remote_shard_plans
    shard_plan = json.loads(remote_shard_plans[0].read_text())
    assert "normal_shard_00.cram" in shard_plan["regional_transfer"]["files"]
    remote_rank_plans = list(tmp_path.glob("rank_unified_us-central1_*.plan.json"))
    assert remote_rank_plans
    rank_plan = json.loads(remote_rank_plans[0].read_text())
    assert "rna.bam" in rank_plan["regional_transfer"]["files"]
    assert "gtf" in rank_plan["regional_transfer"]["files"]
    # A stale base package must fail before submitting a native ranking worker,
    # even if Vaxrank and the rest of the ranking libraries already match.
    from magnetar.cloud_pipeline import pins

    args.native_image = "test-image"
    args.native_image_id = "123456789"
    args.baked_bundle_identity = {"ranking_packages": pins.LATEST_PINS | pins.WORKER_BASE_PINS | {"parakeet": "2.3.0"}}
    rank = next(s for s in spec.stages if s.stage_id == "rank_unified")
    with pytest.raises(ValueError, match="pin mismatch.*parakeet"):
        benchmark.bind(code_dir, spec, rank, args, data, links)


@pytest.mark.skipif(not (shutil.which("samtools") and shutil.which("minimap2")), reason="requires samtools and minimap2")
@pytest.mark.parametrize("out_format", ("bam", "cram"))
def test_ultra_chr_shard_align_bam_and_cram_primary_counts(tmp_path: Path, monkeypatch, out_format: str):
    """Regression test for #155: ultra chr-sharded align works cleanly for both BAM and CRAM v3.1."""
    fix_dir = tmp_path / "fixture"
    fix_dir.mkdir()
    benchmark.fixture(fix_dir)
    subprocess.run(["samtools", "faidx", str(fix_dir / "ref.fa")], check=True)
    work = tmp_path / f"work_{out_format}"
    out = tmp_path / f"out_{out_format}"
    work.mkdir()
    out.mkdir()
    shutil.copy(fix_dir / "ref.fa", work / "ref.fa")
    shutil.copy(fix_dir / "ref.fa.fai", work / "ref.fa.fai")
    shutil.copy(fix_dir / "normal.bam", work / "input.bam")
    monkeypatch.chdir(work)
    count = worker.align(
        "normal",
        out,
        4,
        True,
        emit_chr_shards=[("shard_00", [("chr1", 0, 20000)])],
        out_format=out_format,
    )
    assert count == 8
    idx_ext = "crai" if out_format == "cram" else "bai"
    assert (out / f"normal_shard_00.{out_format}").is_file()
    assert (out / f"normal_shard_00.{out_format}.{idx_ext}").is_file()
    shard_counts = json.loads((out / "normal.shard-counts.json").read_text())
    assert shard_counts["reconciled"] is True
    assert shard_counts["shard_primary_counts"] == {"shard_00": 8}

