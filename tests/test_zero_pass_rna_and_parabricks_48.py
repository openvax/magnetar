"""Regression tests for zero-pass streaming RNA SA fix, Parabricks 4.8 GPU minimap2, shard.bed path, and transfer_usd."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from magnetar import Pipeline
from magnetar.cloud_pipeline import runner as benchmark
from magnetar.cloud_pipeline import worker
from magnetar.operations import submission_status

REPO_ROOT = Path(__file__).resolve().parent.parent
SA_STREAM_FIX_C = REPO_ROOT / "magnetar" / "cloud_pipeline" / "sa_stream_fix.c"


def test_sa_stream_fix_c_compiles_and_matches_fusion_input_semantics(tmp_path: Path):
    cc = shutil.which("gcc") or shutil.which("cc")
    if cc is None:
        pytest.skip("No C compiler installed in test environment")

    binary = tmp_path / "sa_stream_fix"
    subprocess.run([cc, "-std=c99", "-O3", "-Wall", "-Wextra", "-Werror", str(SA_STREAM_FIX_C), "-o", str(binary)], check=True)

    sam_lines = (
        "@HD\tVN:1.6\tSO:unsorted",
        "@SQ\tSN:chr1\tLN:10000",
        "@SQ\tSN:chr2\tLN:10000",
        # 1. Normal non-split read (zero-copy fast path)
        "r1\t0\tchr1\t100\t60\t10=\t*\t0\t0\tACGTACGTAC\tIIIIIIIIII\tNM:i:0\tRG:Z:g1",
        # 2. Valid 2-segment split read where minimap2 abbreviated SA CIGAR with M
        "r2\t0\tchr1\t200\t60\t5=5S\t*\t0\t0\tACGTACGTAC\tIIIIIIIIII\tNM:i:0\tRG:Z:g1\tSA:Z:chr2,500,+,5S5M,55,1;",
        "r2\t2048\tchr2\t500\t55\t5S4=1X\t*\t0\t0\tACGTACGTAC\tIIIIIIIIII\tNM:i:1\tRG:Z:g1\tSA:Z:chr1,200,+,5M5S,60,0;",
        # 3. Orphan/missing peer split read -> excluded from fusion stream, preserved in canonical & collated streams
        "r3\t0\tchr1\t300\t60\t5=5S\t*\t0\t0\tACGTACGTAC\tIIIIIIIIII\tNM:i:0\tRG:Z:g1\tSA:Z:chr2,999,+,5S5M,55,1;",
        # 4. Read with same QNAME under different RG should be grouped independently
        "r4\t0\tchr1\t400\t60\t5=5S\t*\t0\t0\tACGTACGTAC\tIIIIIIIIII\tNM:i:0\tRG:Z:g2\tSA:Z:chr2,600,-,5S5M,50,0;",
        "r4\t2064\tchr2\t600\t50\t5S5=\t*\t0\t0\tACGTACGTAC\tIIIIIIIIII\tNM:i:0\tRG:Z:g2\tSA:Z:chr1,400,+,5M5S,60,0;",
    )
    sam = "\n".join(sam_lines) + "\n"
    fus = tmp_path / "fusion.sam"
    col = tmp_path / "collated.sam"
    met = tmp_path / "metrics.json"
    proc = subprocess.run(
        [str(binary), "--fusion-out", str(fus), "--collated-out", str(col), "--metrics-out", str(met)],
        input=sam,
        text=True,
        capture_output=True,
        check=True,
    )
    # Canonical stdout and collated stream remain byte-for-byte identical to original minimap2 output.
    assert proc.stdout == sam
    assert col.read_text(encoding="utf-8") == sam

    ftxt = fus.read_text(encoding="utf-8")
    assert "r1\t" in ftxt
    assert "SA:Z:chr2,500,+,5S4=1X,55,1;" in ftxt
    assert "SA:Z:chr1,200,+,5=5S,60,0;" in ftxt
    assert "SA:Z:chr2,600,-,5S5=,50,0;" in ftxt
    assert "SA:Z:chr1,400,+,5=5S,60,0;" in ftxt
    assert "r3\t" not in ftxt

    metrics = json.loads(met.read_text(encoding="utf-8"))
    assert metrics == {
        "records": 6,
        "split_records": 5,
        "accepted_groups": 2,
        "excluded_groups": 1,
        "excluded_records": 1,
        "updated_records": 4,
    }


def test_deepsomatic_shard_bed_uses_absolute_container_work_path():
    # Regression test for r5 failure & #144: Parabricks 4.8 DeepSomatic reserves -L for
    # coordinates and requires --interval-file with an absolute /work/... BED path.
    cmd = worker.pbrun(
        "deepsomatic",
        4,
        tiny=False,
        host_gib=416,
        gpu="T4",
        cpus=64,
        interval_bed=Path("shard.bed"),
    )
    idx = cmd.index("--interval-file")
    assert cmd[idx + 1] == "/work/shard.bed"
    assert "-L" not in cmd


def test_parabricks_48_gpu_minimap2_dna_and_rna_commands(tmp_path: Path, monkeypatch):
    assert worker.PARABRICKS_IMAGE == "nvcr.io/nvidia/clara/clara-parabricks:4.8.0-1"
    monkeypatch.chdir(tmp_path)
    (tmp_path / "junctions.bed").write_text("chr1\t10\t20\tj0\t0\t+\n", encoding="utf-8")

    dna_cmd = worker.pbrun_minimap2("tumor", 2, 48, in_fq=Path("input.fq"), index_mmi=Path("ref.map-hifi.mmi"))
    assert dna_cmd[:2] == ["pbrun", "minimap2"]
    assert "--preset" in dna_cmd and dna_cmd[dna_cmd.index("--preset") + 1] == "map-hifi"
    assert "--seeding-chaining-on-gpu" in dna_cmd and dna_cmd[dna_cmd.index("--seeding-chaining-on-gpu") + 1] == "auto"
    assert "--eqx" in dna_cmd and "--md" in dna_cmd
    assert "--gpusort" in dna_cmd and "--gpuwrite" in dna_cmd
    assert "--in-fq" in dna_cmd and dna_cmd[dna_cmd.index("--in-fq") + 1] == "/work/input.fq"
    assert "-y" in dna_cmd
    assert "--tmp-dir" in dna_cmd and dna_cmd[dna_cmd.index("--tmp-dir") + 1] == "/work/pb_tmp"
    assert "--index" in dna_cmd and dna_cmd[dna_cmd.index("--index") + 1] == "/work/ref.map-hifi.mmi"
    assert "-uf" not in dna_cmd

    rna_cmd = worker.pbrun_minimap2("rna", 1, 48, in_bam=Path("input.bam"), index_mmi=Path("ref.splice-hq.mmi"))
    assert rna_cmd[rna_cmd.index("--preset") + 1] == "splice:hq"
    assert "--in-bam" in rna_cmd and rna_cmd[rna_cmd.index("--in-bam") + 1] == "/work/input.bam"
    assert "-uf" in rna_cmd
    assert "--junc-bed" in rna_cmd and rna_cmd[rna_cmd.index("--junc-bed") + 1] == "/work/junctions.bed"

    # Benchmark fast_stage_profile supports gpu_align=True cleanly across Wave 1 roles (with local_nvme_gb=None for Flex-Start safety).
    rna_gpu_prof = benchmark.fast_stage_profile("rna", preferred_gpu="G4", gpu_align=True)
    assert rna_gpu_prof.uses_gpu is True and rna_gpu_prof.min_gpu_memory_gb == 24 and rna_gpu_prof.local_nvme_gb is None
    rna_cpu_prof = benchmark.fast_stage_profile("rna", preferred_gpu="G4", gpu_align=False)
    assert rna_cpu_prof.timeout_seconds == 75 * 60


def test_operations_transfer_usd_does_not_double_count_repeated_poll_events(tmp_path: Path):
    wf = (
        Pipeline("xfer", output_uri=str(tmp_path), backend="gcp", gpu=True)
        .stage("somatic_shard_00", tool="deepsomatic", cpu=48, ram_gb=180, gpu="G4", command=("echo", "call"))
        .build()
    )
    run_id = "xfer-test-01"
    wf.metadata["run_id"] = run_id
    (tmp_path / "events.jsonl").write_text(
        json.dumps({"run_id": run_id, "stage": None, "shard": None, "state": "started", "at": "2026-12-21T21:00:00+00:00", "elapsed_s": 0.0}) + "\n"
        + json.dumps({"run_id": run_id, "stage": "somatic_shard_00", "shard": None, "state": "submitted", "at": "2026-12-21T21:00:05+00:00", "elapsed_s": 5.0}) + "\n",
        encoding="utf-8",
    )
    # Emit 10 repeated placement_wait/request polls with transfer_usd=2.50 + 2 allocated events -> must NOT sum to $30!
    decisions = [
        {"run_id": run_id, "at": "2026-12-21T21:00:00+00:00", "decision": "start"},
        *[
            {
                "run_id": run_id,
                "at": f"2026-12-21T21:00:{10 + i:02d}+00:00",
                "stage": "somatic_shard_00",
                "decision": "request",
                "reason": "placement poll",
                "transfer_usd": 2.50,
            }
            for i in range(10)
        ],
        {
            "run_id": run_id,
            "at": "2026-12-21T21:01:00+00:00",
            "stage": "somatic_shard_00",
            "decision": "allocated",
            "reason": "worker allocated",
            "machine": "g4-standard-48",
            "transfer_usd": 2.50,
        },
        {
            "run_id": run_id,
            "at": "2026-12-21T21:02:00+00:00",
            "stage": "somatic_shard_00",
            "decision": "allocated",
            "reason": "worker heartbeat",
            "machine": "g4-standard-48",
            "transfer_usd": 2.50,
        },
    ]
    (tmp_path / "decisions.jsonl").write_text("".join(json.dumps(r) + "\n" for r in decisions), encoding="utf-8")
    (tmp_path / "budget.json").write_text(json.dumps({"limit_usd": 200.0, "prior_usd": 0.0}), encoding="utf-8")

    st = submission_status(wf, tmp_path)
    assert st["budget"] is not None
    assert st["budget"]["transfer_usd"] == pytest.approx(2.50)


def test_placement_pool_allows_g4_cloud_quotas_v2_unreported_metrics(tmp_path: Path, monkeypatch):
    from runplz import quota

    from magnetar.placement import PlacementPool

    spawned = []

    class _FakeFn:
        def __init__(self, label):
            self.label = label

        def spawn(self, *args, **kwargs):
            spawned.append(self.label)
            return self.label

    def _plan(machine, gpu, provisioning):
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
                    "region": "us-east1",
                    "zone": "us-east1-b",
                    "machine": machine,
                    "gpu": gpu,
                    "gpu_count": 1 if gpu else 0,
                    "boot_type": "hyperdisk-balanced" if gpu == "G4" else "pd-ssd",
                    "boot_gb": 1000,
                    "provisioning": provisioning,
                }
            ],
        }

    # 1. G4 with valid regional snapshot where ONLY Cloud-Quotas-v2-only metrics have unknown headroom -> allowed!
    pool = PlacementPool([(_FakeFn("g4"), _plan("g4-standard-48", "G4", "flex_start"))], tmp_path / "p1.jsonl")
    monkeypatch.setattr(
        quota,
        "snapshot",
        lambda c: {"regional_quotas": {"INSTANCES": {"limit": 24000, "usage": 1}}, "global_quotas": {}},
    )
    monkeypatch.setattr(
        quota,
        "assess",
        lambda c, snap, **kw: {
            "status": "unknown",
            "checks": [
                {"metric": "INSTANCES", "headroom": 23999, "requested": 1},
                {"metric": "PREEMPTIBLE_NVIDIA_RTX_PRO_6000_GPUS", "headroom": None, "requested": 1},
                {"metric": "HDB_TOTAL_GB", "headroom": None, "requested": 1000},
            ],
        },
    )
    assert pool.spawn() == "g4"
    assert spawned == ["g4"]
    assert "fits (cloud-quotas v2 unreported)" in (tmp_path / "p1.jsonl").read_text(encoding="utf-8")

    # 2. If any standard Compute Engine metric is exhausted alongside G4 Cloud-Quotas-v2 metrics -> STILL blocked!
    pool2 = PlacementPool([(_FakeFn("g4"), _plan("g4-standard-48", "G4", "flex_start"))], tmp_path / "p2.jsonl")
    monkeypatch.setattr(
        quota,
        "assess",
        lambda c, snap, **kw: {
            "status": "unknown",
            "checks": [
                {"metric": "INSTANCES", "headroom": 0, "requested": 1},
                {"metric": "PREEMPTIBLE_NVIDIA_RTX_PRO_6000_GPUS", "headroom": None, "requested": 1},
            ],
        },
    )
    with pytest.raises(RuntimeError, match="headroom"):
        pool2.spawn()

    # 3. If regional_quotas snapshot itself failed (None/empty) -> STILL blocked!
    pool3 = PlacementPool([(_FakeFn("g4"), _plan("g4-standard-48", "G4", "flex_start"))], tmp_path / "p3.jsonl")
    monkeypatch.setattr(quota, "snapshot", lambda c: {"regional_quotas": None, "global_quotas": None})
    monkeypatch.setattr(
        quota,
        "assess",
        lambda c, snap, **kw: {
            "status": "unknown",
            "checks": [{"metric": "PREEMPTIBLE_NVIDIA_RTX_PRO_6000_GPUS", "headroom": None, "requested": 1}],
        },
    )
    with pytest.raises(RuntimeError, match="headroom"):
        pool3.spawn()


def test_gpu_align_auto_mode_appends_cpu_nvme_fallback_strictly_after_gpus(tmp_path: Path):
    from types import SimpleNamespace

    from magnetar.matching import capability_rank_key

    args = SimpleNamespace(
        mode="plan",
        project="example",
        subnet="private",
        storage="gs://example/results",
        zone="us-east1-b",
        pipeline_profile="fast",
        accelerator="auto",
        preferred_gpu="G4",
        g4_provisioning="flex_start",
        h100_provisioning="flex_start",
        somatic_shards=6,
        gpu_align=True,
        stream_reads=True,
        internal_ssh=True,
        image="magnetar-smoke:local",
    )
    roles = benchmark.fast_roles(6)
    cap = benchmark.budget(roles, "auto", 0, 200, allow_remote=False, pipeline_profile="fast", preferred_gpu="G4", gpu_align=True)
    assert cap["planned_upper_usd"] <= 200
    root = tmp_path / "run"
    root.mkdir()
    benchmark.prepare_code(root / "code", stream_reads=True)
    spec = benchmark.build(root, roles, args, {"run_id": "demo-gpu-align"})
    stages = {s.stage_id: s.to_dict() for s in spec.stages}
    links = benchmark.handoffs(stages, spec, args)
    data = {k: {"uri": "gs://example/data", "version": "123", "size": 19} for k in (*benchmark.ALIGN, "ref", "gtf")}
    normal_stage = spec.stage_map()["normal"]
    pool = benchmark.bind_stage(root / "code", spec, normal_stage, args, data, links, stages)
    ranked = sorted(
        [(capability_rank_key(p["candidates"][0], profile=normal_stage.resources), p["candidates"][0]["machine"]) for _, p in pool.remaining]
    )
    machines = [m for _, m in ranked]
    assert machines[0] == "g4-standard-48"
    assert machines[-1] == "c3-standard-176-lssd"
    assert "a2-highgpu-2g" in machines and "g2-standard-32" in machines
    # Fast profile reserves max_gpus=64 so germline + all 6 somatic_shards dispatch concurrently.
    assert spec.runtime.max_gpus == 64


def test_samtools_view_never_uses_library_filter_l_flag_and_collated_cat_preserves_records(tmp_path: Path):
    # Regression for COLO829 r7: `samtools view -b -l 1` filters to library LB:1 (dropping 100% of reads),
    # whereas `-1` sets fast compression level 1.
    worker_src = (REPO_ROOT / "magnetar" / "cloud_pipeline" / "worker.py").read_text(encoding="utf-8")
    assert "samtools view -b -l " not in worker_src
    assert "samtools view -b -1 " in worker_src

    from magnetar.cloud import GcpSite

    assert GcpSite(project="p", region="us-east1", zones=("us-east1-b",), subnet="s").flex_start_wait_seconds == 90

    samtools = shutil.which("samtools")
    cc = shutil.which("gcc") or shutil.which("cc")
    if not (samtools and cc):
        return
    binary = tmp_path / "sa_stream_fix"
    subprocess.run([cc, "-std=c99", "-O3", str(SA_STREAM_FIX_C), "-o", str(binary)], check=True)
    sam = (
        "@HD\tVN:1.6\tSO:unsorted\n"
        "@SQ\tSN:chr1\tLN:10000\n"
        "r1\t0\tchr1\t100\t60\t10=\t*\t0\t0\tACGTACGTAC\tIIIIIIIIII\tNM:i:0\n"
        "r2\t0\tchr1\t200\t60\t10=\t*\t0\t0\tACGTACGTAC\tIIIIIIIIII\tNM:i:0\n"
    )
    for p in range(2):
        script = (
            f"mkfifo {tmp_path}/col_{p} {tmp_path}/fus_{p}\n"
            f"samtools view -b -1 -@ 1 -o {tmp_path}/col_{p}.bam {tmp_path}/col_{p} &\n"
            f"PID_C=$!\n"
            f"samtools sort -l 1 -@ 1 -o {tmp_path}/fus_{p}.bam {tmp_path}/fus_{p} &\n"
            f"PID_F=$!\n"
            f"{binary} --fusion-out {tmp_path}/fus_{p} --collated-out {tmp_path}/col_{p} "
            f"| samtools sort -l 1 -@ 1 -o {tmp_path}/main_{p}.bam -\n"
            f"wait $PID_C $PID_F\n"
        )
        subprocess.run(["bash", "-euo", "pipefail", "-c", script], input=sam.encode(), check=True)
    cat_bam = tmp_path / "collated.bam"
    subprocess.run([samtools, "cat", "-o", str(cat_bam), str(tmp_path / "col_0.bam"), str(tmp_path / "col_1.bam")], check=True)
    subprocess.run([samtools, "quickcheck", "-v", str(cat_bam)], check=True)
    count = int(subprocess.check_output([samtools, "view", "-c", str(cat_bam)], text=True).strip())
    assert count == 4
