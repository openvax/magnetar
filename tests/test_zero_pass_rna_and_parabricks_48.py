"""Regression tests for zero-pass streaming RNA SA fix, Parabricks 4.8 GPU minimap2, shard.bed path, and transfer_usd."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from examples.colo829 import benchmark, worker
from magnetar import Pipeline
from magnetar.operations import submission_status

REPO_ROOT = Path(__file__).resolve().parent.parent
SA_STREAM_FIX_C = REPO_ROOT / "examples" / "colo829" / "sa_stream_fix.c"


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
    # Regression test for r5 failure: pbrun executes inner deepsomatic in a tmp subdir,
    # so relative "-L shard.bed" failed with "Cannot open file shard.bed".
    cmd = worker.pbrun(
        "deepsomatic",
        4,
        tiny=False,
        host_gib=416,
        gpu="T4",
        cpus=64,
        interval_bed=Path("shard.bed"),
    )
    idx = cmd.index("-L")
    assert cmd[idx + 1] == "/work/shard.bed"


def test_parabricks_48_gpu_minimap2_dna_and_rna_commands(tmp_path: Path, monkeypatch):
    assert worker.IMAGE == "nvcr.io/nvidia/clara/clara-parabricks:4.8.0-1"
    monkeypatch.chdir(tmp_path)
    (tmp_path / "junctions.bed").write_text("chr1\t10\t20\tj0\t0\t+\n", encoding="utf-8")

    dna_cmd = worker.pbrun_minimap2("tumor", 2, 48, in_fq=Path("input.fq"), index_mmi=Path("ref.map-hifi.mmi"))
    assert dna_cmd[:2] == ["pbrun", "minimap2"]
    assert "--preset" in dna_cmd and dna_cmd[dna_cmd.index("--preset") + 1] == "map-hifi"
    assert "--seeding-chaining-on-gpu" in dna_cmd and dna_cmd[dna_cmd.index("--seeding-chaining-on-gpu") + 1] == "on"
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
