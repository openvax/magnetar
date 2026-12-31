"""Regression tests for Batch 6 performance, prewarming, streaming, and timing fixes (#158-#165, #175, #178)."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from magnetar.cloud_pipeline import runner as benchmark
from magnetar.cloud_pipeline import worker
from magnetar.handoff import combine_handoff_metrics
from magnetar.placement import open_prewarm_scopes
from magnetar.read_router import compute_global_alignment_stats, save_global_stats
from magnetar.rna_subset import (
    RnaSubsetPolicy,
    build_antigen_locus_rna_subset,
    extract_rna_exceptional_reads,
    is_coordinate_sorted_alignment,
)

# ---------------------------------------------------------------------------
# #158: Early small-variant shard checkpoints + retry/mismatch gating
# ---------------------------------------------------------------------------


def test_shard_small_variant_checkpoint_publish_verify_and_retry_invalidation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from runplz import storage
    from runplz.storage import publication

    sid = "shard_00"
    stage_name = "call_phase_shard_00"
    out_dir = tmp_path / "worker_out"
    out_dir.mkdir()
    for fname in worker.shard_small_variant_files(sid):
        (out_dir / fname).write_bytes(f"payload-{fname}\n".encode())

    prefix = str(tmp_path / "scratch_cp")
    checkpoint = {
        "prefix": prefix,
        "run_id": "run-158",
        "attempt_id": "attempt-aaa",
        "consumer": "rank_unified",
        "shard_id": sid,
        "files": list(worker.shard_small_variant_files(sid)),
    }
    receipt = worker.publish_shard_small_variants(out_dir, sid, checkpoint)
    assert receipt["delivery_ok"] is True
    assert (out_dir / f"shard-checkpoint-{sid}.json").is_file()

    # Delivery accepts the exact attempt_id checkpoint and records verified early files.
    run_root = tmp_path / "driver_root"
    run_root.mkdir()
    plans = {
        stage_name: {
            "prefix": str(tmp_path / "final_stage"),
            "checkpoint": checkpoint,
            "files": {"rank_unified": {"None": list(worker.shard_small_variant_files(sid))}},
        }
    }
    stages = {
        stage_name: {"stage_id": stage_name, "outputs": {f: f for f in worker.shard_small_variant_files(sid)}},
        "rank_unified": {"stage_id": "rank_unified", "depends_on": [stage_name], "outputs": {}},
    }
    delivery = benchmark.Delivery(run_root, plans, stages, local=True)
    assert delivery.try_early_handoff(stage_name, "rank_unified") is True
    assert set(delivery.early_shards[stage_name]) == set(worker.shard_small_variant_files(sid))
    assert (run_root / f"{stage_name}-early.json").is_file()

    # Partial shard checkpoint when rank_unified also requires sv/cn outputs MUST record early_shards
    # without returning True (preventing premature dispatch_ready release into a KeyError in inputs()!).
    plans_full = {
        stage_name: {
            "prefix": str(tmp_path / "final_stage"),
            "checkpoint": checkpoint,
            "files": {
                "rank_unified": {
                    "None": [*worker.shard_small_variant_files(sid), f"sv_{sid}.vcf.gz", f"cn_bins_{sid}.json"],
                }
            },
        }
    }
    delivery_partial = benchmark.Delivery(run_root, plans_full, stages, local=True)
    assert delivery_partial.try_early_handoff(stage_name, "rank_unified") is False
    assert stage_name in delivery_partial.early_shards
    assert not delivery_partial.early_shard_injected

    # Retry invalidation: a stale attempt_id marker MUST NOT satisfy a new attempt!
    plans_retry = {
        stage_name: {
            "prefix": str(tmp_path / "final_stage"),
            "checkpoint": {**checkpoint, "attempt_id": "attempt-bbb"},
            "files": {"rank_unified": {"None": list(worker.shard_small_variant_files(sid))}},
        }
    }
    delivery_retry = benchmark.Delivery(run_root, plans_retry, stages, local=True)
    assert delivery_retry.try_early_handoff(stage_name, "rank_unified") is False

    # Tampering with checkpoint manifest attempt_id raises loudly.
    dest = worker.shard_checkpoint_destination(prefix, sid)
    marker = dest.attempt_root("run-158", "attempt-aaa").join(publication.MANIFEST_FILENAME, kind="file")
    with marker.open() as fh:
        bad_manifest = json.load(fh)
    bad_manifest["attempt_id"] = "tampered"
    tampered_path = tmp_path / "tampered_manifest.json"
    tampered_path.write_text(json.dumps(bad_manifest), encoding="utf-8")
    storage.ref(marker.uri, kind="file").put(tampered_path, overwrite=True)
    with pytest.raises(ValueError, match="Invalid call_phase_shard_00 early checkpoint manifest"):
        delivery.try_early_handoff(stage_name, "rank_unified")


# ---------------------------------------------------------------------------
# #159: Live runplz App.reuse_workers / worker_pool prewarming + final-parent gate
# ---------------------------------------------------------------------------


def test_prewarm_controller_uses_live_app_worker_pool_and_waits_for_final_parent():
    warmed_calls: list[str] = []

    class _FakePool:
        def __init__(self, label: str):
            self.label = label
            self.expired = False

        def warm(self, fn):
            warmed_calls.append(f"{self.label}:{fn.name}")
            return f"future-{fn.name}"

    class _FakeApp:
        def __init__(self, label: str, *, supported: bool = True):
            self.label = label
            self.supported = supported
            self.worker_pool = None
            self.closed_scopes = 0

        def reuse_workers(self, **limits):
            app = self

            class _Scope:
                def __enter__(self):
                    if not app.supported:
                        raise ValueError("Worker reuse requires attached GCE Docker or a NativeEnvironment")
                    app.worker_pool = _FakePool(app.label)
                    return app.worker_pool

                def __exit__(self, *exc):
                    app.worker_pool = None
                    app.closed_scopes += 1

            return _Scope()

    shard_app = _FakeApp("shard")
    rank_app = _FakeApp("rank")
    unsupported_app = _FakeApp("plain", supported=False)

    fn_shard = SimpleNamespace(name="shard_00", app=shard_app)
    fn_rank = SimpleNamespace(name="rank_unified", app=rank_app)
    fn_other = SimpleNamespace(name="other", app=unsupported_app)

    stages = {
        "normal": {"depends_on": []},
        "tumor": {"depends_on": []},
        "rna": {"depends_on": []},
        "call_phase_shard_00": {"depends_on": ["normal", "tumor"]},
        "rank_unified": {"depends_on": ["call_phase_shard_00", "rna"]},
        "other": {"depends_on": ["rna"]},
    }
    functions = {
        "call_phase_shard_00": fn_shard,
        "rank_unified": fn_rank,
        "other": fn_other,
    }

    stack, statuses = open_prewarm_scopes(functions, lifetime_seconds=3600, idle_seconds=300)
    with stack:
        assert statuses["call_phase_shard_00"] == "active"
        assert statuses["rank_unified"] == "active"
        assert statuses["other"].startswith("unsupported:")

        unsupported = {
            k: v.removeprefix("unsupported: ") for k, v in statuses.items() if v.startswith("unsupported:")
        }
        ctrl = benchmark.build_cloud_prewarm_controller(None, stages, functions, unsupported=unsupported)
        assert ctrl is not None

        # When RNA finishes FIRST (40 min early!), rank_unified MUST NOT warm yet!
        assert ctrl.on_publication("rna") == []
        assert "rank:rank_unified" not in warmed_calls
        assert "other" in ctrl.unsupported

        # When normal publishes (1 of 2 parents for shard_00), shard_00 waits for tumor.
        assert ctrl.on_publication("normal") == []
        # When tumor begins publishing (final parent of shard_00), shard_00 warms via shard_app.worker_pool!
        started_shard = ctrl.on_publication("tumor")
        assert [s for s, _ in started_shard] == ["call_phase_shard_00"]
        assert warmed_calls == ["shard:shard_00"]

        # When call_phase_shard_00 begins publishing (final parent of rank_unified), rank_unified warms!
        started_rank = ctrl.on_publication("call_phase_shard_00")
        assert [s for s, _ in started_rank] == ["rank_unified"]
        assert warmed_calls == ["shard:shard_00", "rank:rank_unified"]

        ctrl.record_reuse("rank_unified")
        summary = ctrl.summary()
        assert summary["attempted_count"] == 2
        assert summary["reused_count"] == 1
        assert summary["unsupported_count"] == 1
        assert "rank_unified" in summary["idle_seconds"]

    # Scopes closed cleanly -> worker pools released on exit.
    assert shard_app.worker_pool is None and shard_app.closed_scopes == 1
    assert rank_app.worker_pool is None and rank_app.closed_scopes == 1


# ---------------------------------------------------------------------------
# #160: Streaming chunked GPU alignment (one-ahead queue, <=2 chunks, bidirectional errors)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(shutil.which("samtools") is None, reason="samtools not installed")
def test_streaming_align_gpu_chunked_overlaps_bounds_disk_and_propagates_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    work = tmp_path / "gpu_stream"
    out_dir = tmp_path / "gpu_out"
    work.mkdir()
    out_dir.mkdir()
    monkeypatch.chdir(work)

    # Create a 12-read BAM -> 4 chunks of 3 reads each (including modification tags).
    sam = ["@HD\tVN:1.6\tSO:coordinate", "@SQ\tSN:chr1\tLN:10000"]
    for i in range(12):
        sam.append(f"r_{i:02d}\t0\tchr1\t{100 + i * 20}\t60\t10=\t*\t0\t0\tACGTACGTAC\tIIIIIIIIII\tMM:Z:C+m,0;\tML:B:C,200")
    subprocess.run(["samtools", "view", "-bo", "input.bam", "-"], input=("\n".join(sam) + "\n").encode(), check=True)

    seen_chunks: list[tuple[int, int]] = []
    max_live_fq = 0

    def _fake_consume(idx: int, fq_path: Path) -> Path:
        nonlocal max_live_fq
        live_now = len(list(work.glob("gpu_chunk_*.fq")))
        max_live_fq = max(max_live_fq, live_now)
        fq_lines = fq_path.read_text(encoding="utf-8").splitlines()
        assert len(fq_lines) % 4 == 0
        assert all("MM:Z:C+m,0;" in fq_lines[j] for j in range(0, len(fq_lines), 4))
        seen_chunks.append((idx, len(fq_lines) // 4))
        time.sleep(0.02)
        part_bam = work / f"tumor_gpu_part{idx:03d}.bam"
        part_sam = ["@HD\tVN:1.6\tSO:coordinate", "@SQ\tSN:chr1\tLN:10000"]
        for j in range(0, len(fq_lines), 4):
            qname = fq_lines[j].split("\t")[0].lstrip("@")
            part_sam.append(f"{qname}\t0\tchr1\t{100 + idx * 100 + j}\t60\t10=\t*\t0\t0\t{fq_lines[j+1]}\t{fq_lines[j+3]}\tMM:Z:C+m,0;\tML:B:C,200")
        subprocess.run(
            ["samtools", "view", "-b", "--write-index", "-o", f"{part_bam}##idx##{part_bam}.bai", "-"],
            input=("\n".join(part_sam) + "\n").encode(),
            check=True,
        )
        return part_bam

    aln, idx, total = worker.align_gpu_chunked(
        "tumor",
        out_dir,
        cpus=4,
        devices=1,
        tiny=True,
        num_chunks=4,
        reads_per_chunk=3,
        chunk_consumer=_fake_consume,
    )
    assert total == 12
    assert seen_chunks == [(0, 3), (1, 3), (2, 3), (3, 3)]
    assert aln.is_file() and idx.is_file()
    # All temporary FASTQ chunks cleaned immediately!
    assert list(work.glob("gpu_chunk_*.fq")) == []
    stats = json.loads((out_dir / "tumor.overlap-stats.json").read_text(encoding="utf-8"))
    assert stats["peak_staged_chunks"] <= 2
    assert stats["chunks_processed"] == 4

    # Bidirectional error propagation: consumer crash on chunk 1 aborts producer promptly & cleans chunks!
    subprocess.run(["samtools", "view", "-bo", "input.bam", "-"], input=("\n".join(sam) + "\n").encode(), check=True)

    def _failing_consume(idx: int, fq_path: Path) -> Path:
        if idx == 1:
            raise RuntimeError("GPU_OOM_CHUNK_1")
        return _fake_consume(idx, fq_path)

    with pytest.raises(RuntimeError, match="GPU_OOM_CHUNK_1"):
        worker.align_gpu_chunked(
            "tumor",
            out_dir,
            cpus=4,
            devices=1,
            tiny=True,
            num_chunks=4,
            reads_per_chunk=3,
            chunk_consumer=_failing_consume,
        )
    assert list(work.glob("gpu_chunk_*.fq")) == []


# ---------------------------------------------------------------------------
# #161: Indexed -M -L GPU splitting & residual partition accounting
# ---------------------------------------------------------------------------


def test_align_gpu_uses_indexed_multi_region_split_without_redundant_recount(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    recorded_cmds: list[tuple] = []
    work = tmp_path / "gpu_idx_split"
    out_dir = tmp_path / "gpu_idx_out"
    work.mkdir()
    out_dir.mkdir()
    monkeypatch.chdir(work)
    (work / "ref.fa").write_text(">chr1\n" + "ACGT" * 250 + "\n>chr2\n" + "TGCA" * 250 + "\n", encoding="utf-8")

    if shutil.which("samtools") is None:
        pytest.skip("samtools not installed")
    subprocess.run(["samtools", "faidx", "ref.fa"], check=True)
    sam = (
        "@HD\tVN:1.6\tSO:coordinate\n"
        "@SQ\tSN:chr1\tLN:1000\n"
        "@SQ\tSN:chr2\tLN:1000\n"
        "@SQ\tSN:chrM\tLN:1000\n"
        "r1\t0\tchr1\t10\t60\t20=\t*\t0\t0\t" + "ACGT" * 5 + "\t" + "I" * 20 + "\n"
        "r2\t0\tchr2\t20\t60\t20=\t*\t0\t0\t" + "TGCA" * 5 + "\t" + "I" * 20 + "\n"
        "r_mito\t0\tchrM\t30\t60\t20=\t*\t0\t0\t" + "ACGT" * 5 + "\t" + "I" * 20 + "\n"
        "r_unmap\t4\t*\t0\t0\t*\t*\t0\t0\t" + "ACGT" * 5 + "\t" + "I" * 20 + "\n"
    )
    subprocess.run(
        ["samtools", "view", "-b", "--write-index", "-o", "tumor.bam##idx##tumor.bam.bai", "-"],
        input=sam.encode(),
        check=True,
    )

    orig_run = worker.run

    def _spy_run(*argv, **kw):
        recorded_cmds.append(tuple(str(a) for a in argv))
        return orig_run(*argv, **kw)

    monkeypatch.setattr(worker, "_reset_to_fastq", lambda *a, **kw: 4)
    monkeypatch.setattr(worker, "run_caller", lambda *a, **kw: None)
    monkeypatch.setattr(worker, "run", _spy_run)
    # Prevent input.bam unlink error
    (work / "input.bam").write_bytes(b"placeholder")

    shards = [("shard_00", [("chr1", 0, 1000)]), ("shard_01", [("chr2", 0, 1000)])]
    primary = worker.align_gpu("tumor", out_dir, cpus=4, devices=1, tiny=True, emit_chr_shards=shards)
    assert primary == 4
    view_cmds = [c for c in recorded_cmds if c[:2] == ("samtools", "view") and "-L" in c]
    assert len(view_cmds) == 2
    assert all("-M" in c for c in view_cmds)
    rec = json.loads((out_dir / "tumor.shard-counts.json").read_text(encoding="utf-8"))
    assert rec["indexed_multi_region"] is True
    assert rec["sharded_primary_total"] == 2
    assert rec["excluded_noncanonical_primary"] == 1
    assert rec["excluded_noncanonical_by_contig"] == {"chrM": 1}
    assert rec["excluded_unmapped_primary"] == 1


# ---------------------------------------------------------------------------
# #162: Coordinate-order-preserving RNA subset (skips samtools sort) + exceptional stream
# ---------------------------------------------------------------------------


@pytest.mark.skipif(shutil.which("samtools") is None, reason="samtools not installed")
def test_rna_subset_skips_redundant_sort_on_coordinate_bam_and_extracts_exceptional_reads(tmp_path: Path):
    ref = tmp_path / "ref.fa"
    ref.write_text(">chr1\n" + "ACGT" * 500 + "\n>NC_007605\n" + "ACGT" * 200 + "\n", encoding="utf-8")
    subprocess.run(["samtools", "faidx", str(ref)], check=True)

    sam = (
        "@HD\tVN:1.6\tSO:coordinate\n"
        "@SQ\tSN:chr1\tLN:2000\n"
        "@SQ\tSN:NC_007605\tLN:800\n"
        "r_target\t0\tchr1\t100\t60\t20=\t*\t0\t0\t" + "ACGT" * 5 + "\t" + "I" * 20 + "\n"
        "r_sa\t0\tchr1\t1500\t60\t20=\t*\t0\t0\t" + "ACGT" * 5 + "\t" + "I" * 20 + "\tSA:Z:chr1,100,+,20=,60,0;\n"
        "r_far\t0\tchr1\t1800\t60\t20=\t*\t0\t0\t" + "ACGT" * 5 + "\t" + "I" * 20 + "\n"
        "r_ebv\t0\tNC_007605\t50\t60\t20=\t*\t0\t0\t" + "ACGT" * 5 + "\t" + "I" * 20 + "\n"
        "r_unmap\t4\t*\t0\t0\t*\t*\t0\t0\t" + "ACGT" * 5 + "\t" + "I" * 20 + "\n"
    )
    rna_bam = tmp_path / "rna.bam"
    subprocess.run(
        ["samtools", "view", "-b", "--write-index", "-o", f"{rna_bam}##idx##{rna_bam}.bai", "-"],
        input=sam.encode(),
        check=True,
    )
    assert is_coordinate_sorted_alignment(rna_bam) is True

    # Producer-side exceptional read extraction retains unmapped + viral + SA split reads without resort.
    exc_bam = tmp_path / "rna_exceptional.bam"
    exc_info = extract_rna_exceptional_reads(rna_bam, exc_bam, threads=2)
    assert exc_info["skipped_resort"] is True
    assert exc_info["total_retained_reads"] == 3
    exc_qnames = [ln.split("\t")[0] for ln in subprocess.check_output(["samtools", "view", str(exc_bam)], text=True).splitlines()]
    assert exc_qnames == ["r_sa", "r_ebv", "r_unmap"]

    # Full antigen-locus subset also skips redundant sort on SO:coordinate input.
    expr_tsv = tmp_path / "expression.tsv"
    expr_tsv.write_text("gene_id\ttpm\nENSG00001\t12.5\n", encoding="utf-8")
    som_vcf = tmp_path / "somatic.vcf"
    som_vcf.write_text(
        "##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\nchr1\t110\t.\tA\tG\t60\tPASS\t.\n",
        encoding="utf-8",
    )
    gstats = compute_global_alignment_stats(rna_bam, sample_id="P1")
    gstats_path = save_global_stats(gstats, tmp_path / "rna.gstats.json")
    sub_bam = tmp_path / "rna_subset.bam"
    res = build_antigen_locus_rna_subset(
        rna_bam,
        sub_bam,
        expression_tsv=expr_tsv,
        global_stats=gstats_path,
        policy=RnaSubsetPolicy(somatic_pad_bp=100),
        somatic_vcf=som_vcf,
        threads=2,
    )
    assert res.skipped_resort is True
    assert res.total_retained_reads == 4  # r_target + r_sa + r_ebv + r_unmap (r_far excluded)
    sub_qnames = [ln.split("\t")[0] for ln in subprocess.check_output(["samtools", "view", str(sub_bam)], text=True).splitlines()]
    assert sub_qnames == ["r_target", "r_sa", "r_ebv", "r_unmap"]


# ---------------------------------------------------------------------------
# #163: Reusable validated coding.bed & streamed uncompressed-BCF gather
# ---------------------------------------------------------------------------


def test_coding_bed_reuse_and_streamed_vcf_gather(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    baked = tmp_path / "baked"
    baked.mkdir()
    ref_fa = baked / "ref.fa"
    ref_fai = baked / "ref.fa.fai"
    gtf = baked / "genes.gtf"
    ref_fa.write_text(">chr1\n" + "ACGT" * 250 + "\n", encoding="utf-8")
    ref_fai.write_text("chr1\t1000\t6\t1000\t1001\n", encoding="utf-8")
    gtf.write_text(
        'chr1\tsrc\tCDS\t100\t200\t.\t+\t0\tgene_id "ENSG1"; transcript_id "ENST1";\n'
        'chr1\tsrc\texon\t50\t250\t.\t+\t.\tgene_id "ENSG1"; transcript_id "ENST1";\n',
        encoding="utf-8",
    )

    work = tmp_path / "rank_work"
    work.mkdir()
    monkeypatch.chdir(work)
    shutil.copy(ref_fa, work / "ref.fa")
    shutil.copy(ref_fai, work / "ref.fa.fai")
    shutil.copy(gtf, work / "genes.gtf")

    # 1. Build fresh coding.bed (fast CDS-only pass) -> exact [100-1-25, 200+25] = [74, 225].
    info1 = worker.build_coding_bed_only("genes.gtf", ref_fai="ref.fa.fai", out_bed="coding.bed")
    assert info1["reused"] is False and info1["intervals"] == 1
    assert (work / "coding.bed").read_text(encoding="utf-8") == "chr1\t74\t225\n"

    # 2. Seed matching prebaked coding.bed + coding-bed-identity.json -> reused in O(1)!
    shutil.copy(work / "coding.bed", baked / "coding.bed")
    (baked / "coding-bed-identity.json").write_text(
        json.dumps(
            {
                "schema": "magnetar.coding_bed.v1",
                "ref_sha256": "sha256:" + hashlib.sha256(ref_fa.read_bytes()).hexdigest(),
                "gtf_sha256": "sha256:" + hashlib.sha256(gtf.read_bytes()).hexdigest(),
                "bed_sha256": "sha256:" + hashlib.sha256((baked / "coding.bed").read_bytes()).hexdigest(),
                "pad_bp": 25,
                "intervals": 1,
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("MAGNETAR_PREBAKED_DIR", str(baked))
    (work / "coding.bed").unlink()
    info2 = worker.build_coding_bed_only("genes.gtf", ref_fai="ref.fa.fai", out_bed="coding.bed")
    assert info2["reused"] is True
    assert (work / "coding.bed").is_symlink()

    # 3. Verify _gather_vcf_family invokes streamed uncompressed BCF pipe (no intermediate .vcf.gz temp files).
    seen_scripts: list[str] = []
    monkeypatch.setattr(worker, "script", lambda cmd, *a: seen_scripts.append(cmd))
    monkeypatch.setattr(worker, "run", lambda *a, **kw: None)
    monkeypatch.setattr(worker.subprocess, "check_output", lambda *a, **kw: b"42")
    out_dir = tmp_path / "gather_out"
    out_dir.mkdir()
    (out_dir / "somatic.vcf.gz").write_bytes(b"bgzf")
    (out_dir / "somatic.vcf.gz.tbi").write_bytes(b"tbi")
    timings: dict = {}
    cnt = worker._gather_vcf_family(
        "somatic", ["somatic_shard_00.vcf.gz", "somatic_shard_01.vcf.gz"], out_dir, cpus=8, pass_only=True, timing_out=timings
    )
    assert cnt == 42
    assert len(seen_scripts) == 1
    assert "bcftools concat" in seen_scripts[0] and "-Ou" in seen_scripts[0]
    assert "| bcftools sort -Ou" in seen_scripts[0]
    assert "| bcftools view" in seen_scripts[0] and "-f PASS -Ou" in seen_scripts[0]
    assert "-Oz --write-index=tbi -o" in seen_scripts[0]
    assert "somatic" in timings and timings["somatic"]["records"] == 42

    # 4. Indexed whole-chromosome shards stream directly through bcftools concat -a without bcftools sort!
    seen_scripts.clear()
    s0 = tmp_path / "somatic_shard_00.vcf.gz"
    s1 = tmp_path / "somatic_shard_01.vcf.gz"
    for p in (s0, s1):
        p.write_bytes(b"bgzf")
        Path(f"{p}.tbi").write_bytes(b"tbi")
    cnt_idx = worker._gather_vcf_family("somatic", [str(s0), str(s1)], out_dir, cpus=8, pass_only=True)
    assert cnt_idx == 42
    assert len(seen_scripts) == 1
    assert "bcftools sort" not in seen_scripts[0]
    assert "bcftools concat" in seen_scripts[0] and "--write-index=tbi" in seen_scripts[0]


# ---------------------------------------------------------------------------
# #164: Right-sized rank_unified 1-GPU profile
# ---------------------------------------------------------------------------


def test_rank_unified_profile_requests_one_gpu_with_explicit_cpu_and_ram():
    for profile in ("fast", "ultra"):
        prof = benchmark.fast_stage_profile("rank_unified", preferred_gpu="G4", pipeline_profile=profile)
        assert prof.min_gpus == 1
        assert prof.desired_gpus == 1
        assert prof.min_cpu >= 16 and prof.min_memory_gb >= 64


# ---------------------------------------------------------------------------
# #165: Durable step timings through failure & separate normal/tumor handoff metrics
# ---------------------------------------------------------------------------


def test_step_timing_log_persists_partial_work_and_combine_handoff_metrics_keeps_batches_separate(tmp_path: Path):
    tlog = worker.StepTimingLog(tmp_path / "step-timings.jsonl")
    with tlog.step("gather_small_variants", input_bytes=1024) as st:
        st["output_bytes"] = 512
    with pytest.raises(TimeoutError, match="forced timeout"), tlog.step("vaxrank_all_five", input_bytes=4096):
        raise TimeoutError("forced timeout")

    events = [json.loads(ln) for ln in (tmp_path / "step-timings.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [(e["step"], e["phase"]) for e in events] == [
        ("gather_small_variants", "start"),
        ("gather_small_variants", "end"),
        ("vaxrank_all_five", "start"),
        ("vaxrank_all_five", "error"),
    ]
    assert events[1]["output_bytes"] == 512
    assert "TimeoutError" in events[3]["error"]

    # Overlapping normal + tumor transfers with unequal sizes and missing optional counter on one batch.
    combined = combine_handoff_metrics(
        {
            "normal": {
                "started_at": 100.0,
                "at": 110.0,
                "elapsed_s": 10.0,
                "files": 2,
                "verified_bytes": 1000,
                "bytes_transferred": 1000,
                "retries": 1,
            },
            "tumor": {
                "started_at": 104.0,
                "at": 120.0,
                "elapsed_s": 16.0,
                "files": 2,
                "verified_bytes": 3000,
                # Intentionally omit bytes_transferred to verify missing counter isn't fabricated!
                "retries": 2,
            },
        }
    )
    assert combined["files"] == 4
    assert combined["verified_bytes"] == 4000
    assert combined["wall_elapsed_s"] == pytest.approx(20.0)
    assert combined["cumulative_elapsed_s"] == pytest.approx(26.0)
    assert combined["retries"] == 3
    assert "bytes_transferred" not in combined
    assert combined["batches"]["normal"]["verified_bytes"] == 1000
    assert combined["batches"]["tumor"]["verified_bytes"] == 3000


# ---------------------------------------------------------------------------
# #175: Unified host RAM + tmpfs admission budget
# ---------------------------------------------------------------------------


def test_ramdisk_budget_enforces_unified_ram_and_scratch_admission(tmp_path: Path):
    # 1. Normal 896 GiB RNA host with 820 GiB MemAvailable -> mounts bounded tmpfs within 85% unified budget!
    ok_896 = worker.evaluate_ramdisk_budget(896, role="rna", available_ram_gib=820.0, fallback_free_gib=900.0)
    assert ok_896["use_ramdisk"] is True
    assert 180 <= ok_896["tmpfs_gib"] <= 280
    assert ok_896["tmpfs_gib"] + ok_896["process_ram_budget_gib"] <= int(820.0 * 0.85)

    # 2. Constrained 448 GiB fallback host with only 320 GiB MemAvailable -> falls back to disk BEFORE starting!
    constrained = worker.evaluate_ramdisk_budget(448, role="rna", available_ram_gib=320.0, fallback_free_gib=850.0)
    assert constrained["use_ramdisk"] is False
    assert constrained["tmpfs_gib"] == 0
    assert constrained["scratch_budget_gib"] == 850

    # 3. Existing mount with insufficient free space -> falls back to disk!
    small_mount = worker.evaluate_ramdisk_budget(896, role="rna", available_ram_gib=820.0, mount_free_gib=60.0, fallback_free_gib=700.0)
    assert small_mount["use_ramdisk"] is False

    # 4. Ineligible non-RNA role -> always disk.
    dna_host = worker.evaluate_ramdisk_budget(896, role="tumor", available_ram_gib=820.0, fallback_free_gib=900.0)
    assert dna_host["use_ramdisk"] is False

    # 5. Live /proc/meminfo parser reads MemAvailable cleanly.
    fake_meminfo = tmp_path / "meminfo"
    fake_meminfo.write_text("MemTotal:       939524096 kB\nMemAvailable:   859832320 kB\n", encoding="utf-8")
    assert worker.read_meminfo_available_gib(fake_meminfo) == pytest.approx(820.0, abs=0.1)


# ---------------------------------------------------------------------------
# #178: Window-filtered phased.vcf.gz and no --output-LOH for #102 cross-shard Severus
# ---------------------------------------------------------------------------


@pytest.mark.skipif(shutil.which("samtools") is None, reason="samtools not installed")
def test_translocation_severus_window_filters_phased_vcf_and_omits_output_loh(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    work = tmp_path / "tx_work"
    out_dir = tmp_path / "tx_out"
    work.mkdir()
    out_dir.mkdir()
    monkeypatch.chdir(work)

    sam = (
        "@HD\tVN:1.6\tSO:coordinate\n"
        "@SQ\tSN:chr1\tLN:500000\n"
        "@SQ\tSN:chr2\tLN:500000\n"
        "bnd1\t0\tchr1\t100000\t60\t50=\t*\t0\t0\t" + "A" * 50 + "\t" + "I" * 50 + "\n"
        "bnd1\t2048\tchr2\t250000\t60\t50=\t*\t0\t0\t" + "C" * 50 + "\t" + "I" * 50 + "\n"
    )
    sidecar = work / "tumor_transloc.bam"
    subprocess.run(["samtools", "view", "-bo", str(sidecar), "-"], input=sam.encode(), check=True)
    win_bed = work / "windows.bed"
    n_win = worker.build_sidecar_phasing_windows_bed(sidecar, win_bed, pad_bp=10_000, threads=2)
    assert n_win == 2
    lines = win_bed.read_text(encoding="utf-8").splitlines()
    assert lines == ["chr1\t89999\t110049", "chr2\t239999\t260049"]

    import sys
    from unittest import mock

    win_bed_fb = work / "windows_fb.bed"
    with mock.patch.dict(sys.modules, {"pysam": None}):
        n_win_fb = worker.build_sidecar_phasing_windows_bed(sidecar, win_bed_fb, pad_bp=10_000, threads=2)
    assert n_win_fb == n_win
    assert win_bed_fb.read_text(encoding="utf-8").splitlines() == lines

    # Verify gather_ultra_sv_and_translocations subsets phased.vcf.gz and calls severus WITHOUT --output-LOH!
    (work / "sv_shard_00.vcf.gz").write_bytes(b"sv0")
    (work / "tumor_transloc_shard_00.bam").write_bytes(b"t0")
    (work / "normal_transloc_shard_00.bam").write_bytes(b"n0")
    (out_dir / "phased.vcf.gz").write_bytes(b"phased")

    import magnetar.translocation_recovery as tr

    monkeypatch.setattr(tr, "merge_translocation_sidecar_bams", lambda bams, dst, threads=4: (sidecar, 2))
    monkeypatch.setattr(
        tr,
        "merge_sharded_and_translocation_sv_vcfs",
        lambda *a, **kw: {"total_merged_records": 5, "translocation_records": 1},
    )
    called_cmds: list[tuple[str, ...]] = []

    def _fake_run(*argv, **kw):
        called_cmds.append(tuple(str(x) for x in argv))

    monkeypatch.setattr(worker, "run", _fake_run)
    sv_cnt, _ = worker.gather_ultra_sv_and_translocations(
        out_dir, cpus=8, recover_translocations=True, shard_chrom_map={"chr1": "shard_00"}
    )
    assert sv_cnt == 5
    bcftools_cmds = [c for c in called_cmds if c[0] == "bcftools" and "-R" in c]
    assert len(bcftools_cmds) == 1
    assert "transloc_phasing_windows.bed" in bcftools_cmds[0]
    severus_cmds = [c for c in called_cmds if c[0] == "severus"]
    assert len(severus_cmds) == 1
    assert "--output-LOH" not in severus_cmds[0]
    assert "transloc_phased.vcf.gz" in severus_cmds[0]
    from magnetar.yaml_io import read_yaml

    meta = read_yaml(out_dir / "translocation-recovery.yaml")
    assert meta["phasing_windows"] == 2


def test_open_prewarm_scopes_preserves_bound_lifetime_dispatch_records_reuse_and_launch_remote_flags(tmp_path: Path):
    """v0.2.26: Prewarm scopes preserve >3600s bound worker lifetimes, dispatch records reuse, launch_remote forwards flags."""
    from concurrent.futures import Future

    from magnetar.dispatch import dispatch_ready

    seen_limits: dict[str, dict] = {}

    class _Pool:
        def warm(self, fn):
            return "warmed"

    class _App:
        def __init__(self, label: str, bound_lt: int):
            self.label = label
            self._backend_kwargs = {"worker_lifetime_seconds": bound_lt}
            self.worker_pool = None

        def reuse_workers(self, **limits):
            app = self
            seen_limits[app.label] = dict(limits)

            class _Scope:
                def __enter__(self):
                    app.worker_pool = _Pool()
                    return app.worker_pool

                def __exit__(self, *exc):
                    app.worker_pool = None

            return _Scope()

    app_rna = _App("rna", 4500)
    app_rank = _App("rank", 5400)

    class _Fn:
        def __init__(self, name: str, app):
            self.name = name
            self.app = app

        def spawn(self, *args):
            f: Future = Future()
            f.set_result({"count": 1})
            return f

    fns = {
        "rna": _Fn("rna", app_rna),
        "rank_unified": _Fn("rank_unified", app_rank),
    }
    stages = {
        "rna": {"depends_on": [], "outputs": {}},
        "rank_unified": {"depends_on": ["rna"], "outputs": {}},
    }

    stack, statuses = open_prewarm_scopes(fns, idle_seconds=300)
    with stack:
        assert statuses == {"rna": "active", "rank_unified": "active"}
        assert seen_limits["rna"]["lifetime_seconds"] == 4500
        assert seen_limits["rank"]["lifetime_seconds"] == 5400

        ctrl = benchmark.build_cloud_prewarm_controller(None, stages, fns)
        assert ctrl is not None
        ctrl.on_publication("rna")
        dispatch_ready(
            stages,
            fns,
            cleanup=lambda _k: None,
            max_workers=2,
            on_spawn=lambda k, _s=None: ctrl.record_reuse(k),
        )
        summary = ctrl.summary()
        assert summary["attempted_count"] == 1
        assert summary["reused_count"] == 1

    # launch_remote forwards --retain-rna-subset cleanly and omits removed legacy flags.
    from magnetar.cloud_pipeline import remote as lr

    args = lr.build_parser().parse_args([
        "--manifest", "patient.yaml",
        "--project", "demo-gcp-project",
        "--subnet", "demo-subnet",
        "--storage", "gs://demo-bucket/prefix",
        "--retain-rna-subset",
    ])
    spec, _uploads = lr.build_controller_spec(args)
    assert "--coding-bed" not in spec.workflow_command
    assert "--include-sv-fusion-candidates" not in spec.workflow_command
    assert "--retain-rna-subset" in spec.workflow_command


def test_ultra_dna_align_profiles_support_multi_family_cpu_failover():
    from types import SimpleNamespace

    args = SimpleNamespace(
        project="demo-gcp-project",
        zone="us-east1-b",
        subnet="demo-subnet",
        remote_subnet=None,
        pipeline_profile="ultra",
        preferred_gpu="G4",
        accelerator="auto",
        gpu_align=False,
        g4_provisioning="flex_start",
        h100_provisioning="flex_start",
        internal_ssh=True,
        colocate_dna_region=False,
    )
    for role in ("normal", "tumor"):
        prof = benchmark.fast_stage_profile(role, pipeline_profile="ultra")
        assert prof.local_nvme_gb is None
        cands, _ = benchmark.resolve_gcp_candidates(prof, benchmark.gcp_sites_for_stage(role, args))
        machines = [c.offering.name for c in cands]
        assert "n2d-standard-224" in machines
        assert "c3-standard-176-lssd" in machines
        assert "c3-standard-176" in machines
        assert "n2-standard-128" in machines
        assert len(machines) >= 4


def test_align_gpu_cram_skips_idxstats_and_keeps_chunked_shard_intermediate_bam(tmp_path: Path, monkeypatch):
    work = tmp_path / "work"
    out = tmp_path / "out"
    work.mkdir()
    out.mkdir()
    monkeypatch.chdir(work)
    monkeypatch.delenv("MAGNETAR_PREBAKED_DIR", raising=False)

    seen_chunked_formats: list[str] = []
    seen_runs: list[tuple] = []

    def _fake_chunked(role, out_dir, cpus, devices, tiny, **kw):
        seen_chunked_formats.append(kw["out_format"])
        ext = kw["out_format"]
        idx_ext = "bai" if ext == "bam" else "crai"
        aln = Path(f"{role}.{ext}")
        idx = Path(f"{role}.{ext}.{idx_ext}")
        aln.write_bytes(b"aln")
        idx.write_bytes(b"idx")
        return aln, idx, 8

    monkeypatch.setattr(worker, "align_gpu_chunked", _fake_chunked)
    monkeypatch.setattr(worker, "run", lambda *argv, **kw: seen_runs.append(argv))
    monkeypatch.setattr(worker, "reconcile_chr_shard_alignments", lambda *a, **kw: {"input_primary_total": 8})
    monkeypatch.setattr(worker, "_emit_whole_sample_global_stats", lambda *a, **kw: None)
    monkeypatch.setattr(worker.subprocess, "check_output", lambda *a, **kw: b"8")

    # 1. Chunked GPU align + CRAM + emit_chr_shards keeps intermediate BAM so indexed -M -L split & idxstats work.
    cnt = worker.align_gpu(
        "normal",
        out,
        16,
        1,
        tiny=False,
        out_format="cram",
        emit_chr_shards=[("shard_00", [("chr1", 0, 1000)])],
        gpu_align_chunks=2,
    )
    assert cnt == 8
    assert seen_chunked_formats == ["bam"]

    # 2. Non-sharded GPU align + CRAM skips samtools idxstats (unsupported on CRAM).
    seen_runs.clear()
    cnt2 = worker.align_gpu(
        "normal",
        out,
        16,
        1,
        tiny=False,
        out_format="cram",
        emit_chr_shards=None,
        gpu_align_chunks=2,
    )
    assert cnt2 == 8
    assert seen_chunked_formats == ["bam", "cram"]
    assert not any(len(argv) >= 2 and argv[0] == "samtools" and argv[1] == "idxstats" for argv in seen_runs)


def test_prewarm_never_triggers_on_tiny_failure_diagnostics_or_after_parent_failure():
    warmed: list[str] = []

    class _Pool:
        def warm(self, fn):
            warmed.append(fn.name)
            return "warm-handle"

    class _App:
        def __init__(self):
            self.worker_pool = _Pool()

    class _Fn:
        def __init__(self, name: str):
            self.name = name
            self.app = _App()

    stages = {
        "normal": {"depends_on": [], "outputs": {}},
        "tumor": {"depends_on": [], "outputs": {}},
        "call_phase_shard_00": {"depends_on": ["normal", "tumor"], "outputs": {}},
    }
    fns = {k: _Fn(k) for k in stages}
    ctrl = benchmark.build_cloud_prewarm_controller(None, stages, fns)
    assert ctrl is not None

    # 1. Tiny ~10 KiB diagnostic uploads from failed aligners must not satisfy parent gates.
    assert ctrl.on_publication("tumor", fields={"uploaded_bytes": 10_385}) == []
    assert ctrl.on_publication("normal", fields={"uploaded_bytes": 9_127}) == []
    assert warmed == []

    # 2. Recording a parent failure permanently blocks downstream prewarming even if sibling publishes >1 MiB.
    ctrl.on_failure("tumor")
    assert ctrl.on_publication("normal", fields={"uploaded_bytes": 100 << 20}) == []
    assert warmed == []
    assert any("upstream parent failed" in s["reason"] for s in ctrl.skipped)

    # 3. Healthy >1 MiB publications from both parents do trigger prewarm.
    ctrl_ok = benchmark.build_cloud_prewarm_controller(None, stages, fns)
    assert ctrl_ok is not None
    assert ctrl_ok.on_publication("tumor", fields={"uploaded_bytes": 50 << 20}) == []
    started = ctrl_ok.on_publication("normal", fields={"uploaded_bytes": 50 << 20})
    assert [s for s, _ in started] == ["call_phase_shard_00"]
    assert warmed == ["call_phase_shard_00"]


def test_dispatch_ready_disables_publication_prewarm_during_failure_drain():
    from concurrent.futures import Future

    from magnetar.dispatch import dispatch_ready

    pub_events: list[str] = []
    failed_events: list[str] = []

    class _Handle:
        def __init__(self, fut: Future, obs_events: list[dict]):
            self._fut = fut
            self._obs = obs_events

        def done(self):
            return self._fut.done()

        def result(self):
            return self._fut.result()

        def observations(self, cursor=0):
            return {"status": "finished", "cursor": len(self._obs), "events": self._obs[cursor:]}

    f_tumor: Future = Future()
    f_normal: Future = Future()
    f_tumor.set_exception(RuntimeError("tumor failed"))

    normal_obs: list[dict] = []

    class _Fn:
        def __init__(self, handle):
            self._handle = handle

        def spawn(self, *a):
            return self._handle

    def _finish_normal():
        # Emit normal's publication event only AFTER tumor has failed (during finally drain).
        normal_obs.append({"kind": "publication", "observed_at": 1798071300.0, "uploaded_bytes": 10 << 20})
        f_normal.set_result({"count": 1})

    stages = {
        "tumor": {"depends_on": [], "outputs": {}},
        "normal": {"depends_on": [], "outputs": {}},
    }
    fns = {
        "tumor": _Fn(_Handle(f_tumor, [])),
        "normal": _Fn(_Handle(f_normal, normal_obs)),
    }

    def _emit(key, shard, state, receipt):
        if key == "tumor" and state == "failed":
            _finish_normal()

    _emit.decision = lambda *a, **kw: None  # type: ignore[attr-defined]
    with pytest.raises(RuntimeError, match="tumor failed"):
        dispatch_ready(
            stages,
            fns,
            cleanup=lambda _k: None,
            max_workers=2,
            emit=_emit,
            on_publication=lambda k, _s, _f: pub_events.append(k),
            on_failure=lambda k, _s=None: failed_events.append(k),
        )
    assert failed_events == ["tumor"]
    assert pub_events == []


def test_align_normal_completion_does_not_kill_slow_sorting_partitions(tmp_path: Path, monkeypatch):
    # Exercise worker.align() end-to-end with a slow sorting partition whose child.wait(timeout=...)
    # raises subprocess.TimeoutExpired twice before exiting 0, proving healthy samtools sort is
    # never SIGKILLed on normal completion (#r14-v027 regression).
    work = tmp_path / "work"
    out = tmp_path / "out"
    work.mkdir()
    out.mkdir()
    monkeypatch.chdir(work)
    monkeypatch.delenv("MAGNETAR_PREBAKED_DIR", raising=False)
    (work / "ref.fa").write_text(">chr1\nACGTACGT\n", encoding="utf-8")
    (work / "input.bam").write_bytes(b"bam")

    import io

    fastq_payload = b"@r1\nACGT\n+\nIIII\n@r2\nACGT\n+\nIIII\n"
    killed_pids: list[int] = []

    class _SlowSortChild:
        def __init__(self, idx: int):
            self.pid = 90000 + idx
            self.stdin = io.BytesIO()
            self._polls_left = 2
            self._done = False

        def poll(self):
            return 0 if self._done else None

        def wait(self, timeout=None):
            if self._polls_left > 0:
                self._polls_left -= 1
                raise worker.subprocess.TimeoutExpired("bash", timeout or 2.0)
            self._done = True
            return 0

        def send_signal(self, sig):
            killed_pids.append(self.pid)

    class _FakeSource:
        def __init__(self):
            self.stdin = None
            self.stdout = io.BytesIO(fastq_payload)

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def wait(self, timeout=None):
            return 0

        def poll(self):
            return 0

    child_idx = [0]

    def _fake_popen(argv, **kw):
        if argv and argv[0] == "bash" and len(argv) >= 6 and argv[5] == "align":
            assert kw.get("start_new_session") is True
            c = _SlowSortChild(child_idx[0])
            child_idx[0] += 1
            return c
        return _FakeSource()

    monkeypatch.setattr(worker, "ensure_bam_reset_fastq", lambda: None)
    monkeypatch.setattr(worker.subprocess, "Popen", _fake_popen)
    monkeypatch.setattr(worker, "run", lambda *a, **kw: None)
    monkeypatch.setattr(worker.os, "killpg", lambda pid, sig: killed_pids.append(pid))
    monkeypatch.setattr(worker.subprocess, "check_output", lambda *a, **kw: b"2")

    cnt = worker.align("normal", out, cpus=4, tiny=True, out_format="bam")
    assert cnt == 2
    assert killed_pids == []


def test_placement_pool_arrange_survives_reuse_workers_plan_drift(tmp_path: Path, monkeypatch):
    from runplz import App, FlexStart, GcpConfig
    from runplz.readiness import NativeEnvironment

    import magnetar.providers as mprov
    from magnetar.placement import PlacementPool, open_prewarm_scopes

    cfg = GcpConfig(
        project="demo-gcp-project",
        zone="us-central1-b",
        fallback_zones=("us-central1-c", "us-central1-f"),
        subnet="demo-subnet",
        no_address=True,
        iap_tunnel=False,
        scopes="storage-rw",
        machine_type="g4-standard-96",
        boot_disk_type="hyperdisk-balanced",
        boot_disk_gb=1000,
        flex_start=FlexStart(180, 2700),
        use_docker=False,
        native_environment=NativeEnvironment("demo-img", "7831319731348042682", "/opt/magnetar-venv/bin/python"),
        image_project="demo-gcp-project",
    )
    app = App("test-arrange-reuse", gcp_config=cfg)

    @app.function(image="ubuntu:24.04")
    def shard_fn():
        return 1

    fn = shard_fn.for_backend("gcp", worker_lifetime_seconds=2700)
    orig_plan = fn.plan("gcp", worker_lifetime_seconds=2700)
    assert orig_plan["ok"] is True
    assert orig_plan["worker"]["lifetime"]["termination_action"] == "DELETE"
    assert orig_plan["worker"]["lifetime"]["worker_lifetime_seconds"] == 2700

    # 1. open_prewarm_scopes(lifetime_seconds=None) preserves exact 2700s bound lifetime.
    stack, statuses = open_prewarm_scopes({"shard": fn}, idle_seconds=300)
    with stack:
        assert statuses == {"shard": "active"}
        during_plan = fn.plan("gcp", worker_lifetime_seconds=2700)
        assert during_plan["worker"]["lifetime"]["worker_lifetime_seconds"] == 2700
        assert during_plan["worker"]["lifetime"]["termination_action"] == "STOP"

        # 2. Trimming slow Flex-Start zones inside PlacementPool.arrange() while reuse_workers is
        # active succeeds cleanly despite termination_action DELETE->STOP and reuse metadata drift (#r14-v029).
        def _fake_order_zones(scope, group, *, locality=None, flows=(), record=None):
            if record:
                record("catalog listed, Flex-start within 30 min", zone="us-central1-b", provisioning="flex_start")
                record("catalog listed, Flex-start over 30 min or unknown", zone="us-central1-c", provisioning="flex_start")
                record("catalog listed, Flex-start over 30 min or unknown", zone="us-central1-f", provisioning="flex_start")
            return list(group)

        monkeypatch.setattr(mprov, "order_zones", _fake_order_zones)
        pool = PlacementPool([(fn, orig_plan)], tmp_path / "placement.jsonl", demote_slow_flex_start=True)
        arranged = pool.arrange(fn, orig_plan, ())
        assert [c["zone"] for c in arranged["candidates"]] == ["us-central1-b", "us-central1-c"]
        assert fn.app.gcp_config.zone == "us-central1-b"
        assert fn.app.gcp_config.fallback_zones == ("us-central1-c",)


def test_ultra_shard_and_rank_profiles_include_high_availability_gpu_failover_shapes():
    from types import SimpleNamespace

    args = SimpleNamespace(
        project="demo-gcp-project",
        zone="us-east1-b",
        subnet="demo-subnet",
        remote_subnet="demo-us-central1-subnet",
        pipeline_profile="ultra",
        preferred_gpu="G4",
        accelerator="auto",
        gpu_align=False,
        g4_provisioning="flex_start",
        h100_provisioning="flex_start",
        internal_ssh=True,
        colocate_dna_region=False,
    )
    shard_prof = benchmark.fast_stage_profile("call_phase_shard_00", preferred_gpu="G4", pipeline_profile="ultra")
    shard_cands, _ = benchmark.resolve_gcp_candidates(
        shard_prof,
        benchmark.gcp_sites_for_stage("call_phase_shard_00", args),
        max_per_family=benchmark.stage_max_per_family("call_phase_shard_00", "ultra"),
    )
    shard_machines = {c.offering.name for c in shard_cands}
    assert {"g4-standard-96", "g2-standard-96", "g2-standard-48", "a2-highgpu-4g"} <= shard_machines
    assert "g4-standard-192" not in shard_machines
    assert worker.caller_memory_gib("deepsomatic", 192, sharded=True) == 148
    assert worker.caller_memory_gib("deepvariant", 192, sharded=True) == 148

    rank_prof = benchmark.fast_stage_profile("rank_unified", preferred_gpu="G4", pipeline_profile="ultra")
    rank_cands, _ = benchmark.resolve_gcp_candidates(
        rank_prof,
        benchmark.gcp_sites_for_stage("rank_unified", args),
        max_per_family=benchmark.stage_max_per_family("rank_unified", "ultra"),
    )
    rank_machines = {c.offering.name for c in rank_cands}
    assert {"g2-standard-32", "g2-standard-48", "g2-standard-24", "g4-standard-96", "a2-highgpu-2g"} <= rank_machines
    assert "g2-standard-96" not in rank_machines

    cap = benchmark.budget(
        benchmark.ultra_roles(6), "auto", 0.0, 200.0,
        allow_remote=True, pipeline_profile="ultra", preferred_gpu="G4",
    )
    assert cap["planned_upper_usd"] < 150.0


def test_prewarm_stockout_ledger_dedup_race_guard_and_truthful_reuse(tmp_path: Path, monkeypatch):
    """#200: stockout-aware prewarm, CapacityExhausted ledger feedback, arrange() guard, dedup skips, truthful reuse."""
    from concurrent.futures import Future
    from dataclasses import dataclass

    from runplz import CapacityExhausted

    import magnetar.providers as mprov
    from magnetar.dispatch import dispatch_ready
    from magnetar.placement import PlacementPool, PrewarmController, StockoutLedger, build_prewarm_triggers

    @dataclass
    class _Cfg:
        zone: str
        fallback_zones: tuple[str, ...]

    def _make_plan(machine: str, zone: str, prov: str = "flex_start"):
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
                    "region": "us-east1",
                    "zone": zone,
                    "machine": machine,
                    "gpu": "G4" if machine.startswith("g4-") else "L4",
                    "gpu_count": 2 if machine.startswith("g4-") else 4,
                    "boot_type": "pd-ssd",
                    "boot_gb": 1000,
                    "provisioning": prov,
                    "vcpus": 96 if machine.startswith("g4-") else 48,
                    "memory_gb": 360 if machine.startswith("g4-") else 192,
                    "worker_lifetime_seconds": 2700,
                }
            ],
        }

    warm_futures: list[tuple[str, Future]] = []

    class _FakePool:
        def __init__(self, machine: str):
            self.machine = machine

        def warm(self, fn):
            fut: Future = Future()
            warm_futures.append((self.machine, fut))
            return fut

    class _FakeApp:
        def __init__(self, machine: str, zone: str):
            self.gcp_config = _Cfg(zone=zone, fallback_zones=("us-east1-d",))
            self.worker_pool = _FakePool(machine)

    class _FakeFn:
        def __init__(self, machine: str, zone: str):
            self.name = machine
            self.app = _FakeApp(machine, zone)

        def plan(self, *_a, **_kw):
            return _make_plan(self.name, self.app.gcp_config.zone)

    g4_fn = _FakeFn("g4-standard-96", "us-east1-b")
    g4_fn_1 = _FakeFn("g4-standard-96", "us-east1-b")
    l4_fn = _FakeFn("g2-standard-48", "us-east1-b")
    g4_plan = _make_plan("g4-standard-96", "us-east1-b", "flex_start")
    l4_plan = _make_plan("g2-standard-48", "us-east1-b", "on_demand")

    ledger = StockoutLedger(ttl_seconds=600.0)
    pool0 = PlacementPool([(g4_fn, g4_plan), (l4_fn, l4_plan)], tmp_path / "p0.jsonl", stockout_ledger=ledger)
    pool1 = PlacementPool([(g4_fn_1, g4_plan), (l4_fn, l4_plan)], tmp_path / "p1.jsonl", stockout_ledger=ledger)

    stages = {
        "normal": {"depends_on": []},
        "tumor": {"depends_on": []},
        "shard_00": {"depends_on": ["normal", "tumor"]},
        "shard_01": {"depends_on": ["normal", "tumor"]},
    }
    functions = {"shard_00": pool0, "shard_01": pool1}
    ctrl = PrewarmController(
        None,
        build_prewarm_triggers(stages, functions),
        required_parents={"shard_00": ("normal", "tumor"), "shard_01": ("normal", "tumor")},
        stockout_ledger=ledger,
        placement_pools=functions,
        max_fallback_attempts=0,
    )

    # 1. Deduplicate repeated waiting-for-remaining-parents publication ticks.
    for _ in range(10):
        assert ctrl.on_publication("tumor") == []
    waiting_skips = [s for s in ctrl.skipped if s["stage"] == "shard_00"]
    assert len(waiting_skips) == 1

    # 2. Final parent arrives -> shard_00 warms g4-standard-96; active warm guards arrange() against gcp_config mutation.
    started = ctrl.on_publication("normal")
    assert [s for s, _ in started] == ["shard_00", "shard_01"]
    shard0_fut = dict(started)["shard_00"]
    assert warm_futures[0][0] == "g4-standard-96"

    def _boom_order_zones(*_a, **_kw):
        raise AssertionError("arrange() must not probe/mutate gcp_config while warm future is active")

    monkeypatch.setattr(mprov, "order_zones", _boom_order_zones)
    arranged_while_warm = pool0.arrange(g4_fn, g4_plan, ())
    assert arranged_while_warm["candidates"][0]["zone"] == "us-east1-b"
    assert g4_fn.app.gcp_config.zone == "us-east1-b"

    # 3. Warm future fails with CapacityExhausted -> StockoutLedger immediately marks g4-standard-96 dry!
    err = CapacityExhausted("G4 stocked out in us-east1", attempts=2, waited_seconds=180.0)
    shard0_fut.set_exception(err)
    assert ledger.is_stocked_out(g4_plan["candidates"][0])
    assert "shard_00" in ctrl.warm_failed
    assert not pool0.has_active_warm(g4_fn)

    # 4. Downstream stage with shared StockoutLedger skips stocked-out g4-standard-96 and warms g2-standard-48!
    pool2 = PlacementPool([(g4_fn, g4_plan), (l4_fn, l4_plan)], tmp_path / "p2.jsonl", stockout_ledger=ledger)
    ctrl2 = PrewarmController(
        None,
        {"normal": (("shard_02", g4_fn),)},
        stockout_ledger=ledger,
        placement_pools={"shard_02": pool2},
    )
    started2 = ctrl2.on_publication("normal")
    assert [s for s, _ in started2] == ["shard_02"]
    assert ctrl2.attempted[0]["machine"] == "g2-standard-48"
    dict(started2)["shard_02"].set_result("worker-l4-1")

    # 5. Truthful reuse accounting:
    # 5a. Fallback to a different shape or failed warm records a MISS, never fake reuse.
    ctrl.on_spawn("shard_00", spawned_fn=l4_fn, machine="g2-standard-48")
    assert ctrl.summary()["reused_count"] == 0
    assert ctrl.summary()["missed_count"] == 1

    # 5b. Cold allocation event on a warmed stage records a MISS.
    ctrl2.on_allocation("shard_02", None, "allocated", {"machine": "g2-standard-48"})
    assert ctrl2.summary()["reused_count"] == 0
    assert ctrl2.summary()["missed_count"] == 1

    # 5c. Provider-verified allocation == "reused" through dispatch_ready + PlacementTrace records verified reuse!
    class _ReuseHandle:
        def __init__(self, machine: str):
            self._machine = machine

        def done(self):
            return True

        def result(self):
            return {"count": 1}

        def events(self, redact=True):
            return [{"timestamp": 1700000000.0, "allocation": "reused", "machine": self._machine}]

    class _ReuseStage:
        def __init__(self, machine: str):
            self.machine = machine

        def spawn(self, *args):
            return _ReuseHandle(self.machine)

    ctrl3 = PrewarmController(
        None,
        {"upstream": (("downstream", l4_fn),)},
        stockout_ledger=ledger,
        placement_pools={"downstream": PlacementPool([(l4_fn, l4_plan)], tmp_path / "p3.jsonl")},
    )
    started3 = ctrl3.on_publication("upstream")
    dict(started3)["downstream"].set_result("worker-l4-2")
    dispatch_ready(
        {"downstream": {"depends_on": [], "outputs": {}}},
        {"downstream": _ReuseStage("g2-standard-48")},
        cleanup=lambda _k: None,
        max_workers=1,
        on_allocation=ctrl3.on_allocation,
    )
    s3 = ctrl3.summary()
    assert s3["reused_count"] == 1
    assert s3["missed_count"] == 0
    assert s3["reused"][0]["verified"] is True
    assert s3["reused"][0]["machine"] == "g2-standard-48"


@pytest.mark.skipif(
    shutil.which("samtools") is None or shutil.which("minimap2") is None,
    reason="samtools and minimap2 required",
)
def test_cpu_align_nonsharded_cram_skips_idxstats(tmp_path: Path, monkeypatch):
    """#201: CPU align() with out_format='cram' and emit_chr_shards=None skips unsupported samtools idxstats."""
    work = tmp_path / "work"
    out_dir = tmp_path / "out"
    work.mkdir()
    out_dir.mkdir()
    monkeypatch.chdir(work)
    monkeypatch.delenv("MAGNETAR_PREBAKED_DIR", raising=False)

    # Deterministic 2 kb reference + 2 unaligned PacBio-like reads.
    motifs = ["ACGTACGTAA", "GCTAGCTACC", "TTAGCGATGA", "CGATCGTTAG", "ATGCGCTAGC"]
    seq = "".join(motifs[(i * 7 + 3) % len(motifs)] for i in range(200))
    (work / "ref.fa").write_text(f">chr1\n{seq}\n", encoding="utf-8")
    subprocess.run(["samtools", "faidx", "ref.fa"], check=True)
    sam = "\n".join([
        "@HD\tVN:1.6\tSO:unsorted",
        f"read1\t4\t*\t0\t0\t*\t*\t0\t0\t{seq[200:700]}\t{'I' * 500}",
        f"read2\t4\t*\t0\t0\t*\t*\t0\t0\t{seq[1000:1500]}\t{'I' * 500}",
    ]) + "\n"
    subprocess.run(["samtools", "view", "-bo", "input.bam", "-"], input=sam.encode(), check=True)

    seen_cmds: list[tuple[str, ...]] = []
    real_run = worker.run

    def _spy_run(*argv, **options):
        cmd = tuple(str(a) for a in argv)
        seen_cmds.append(cmd)
        if cmd and cmd[0] == "cramino":
            if options.get("stdout") is not None:
                options["stdout"].write("stub cramino qc\n")
            return None
        return real_run(*argv, **options)

    monkeypatch.setattr(worker, "run", _spy_run)
    monkeypatch.setattr(worker, "ensure_bam_reset_fastq", lambda: None)

    count = worker.align("normal", out_dir, 4, tiny=False, emit_chr_shards=None, out_format="cram")
    assert count == 2
    assert (out_dir / "normal.cram").is_file()
    assert (out_dir / "normal.cram.crai").is_file()
    assert (out_dir / "normal.qc.txt").is_file()
    assert not (out_dir / "normal.idxstats.tsv").exists()
    assert not any(len(c) >= 2 and c[0] == "samtools" and c[1] == "idxstats" for c in seen_cmds)


def test_gather_ultra_sv_and_translocations_matches_severus_target_bam_sample_column(tmp_path: Path, monkeypatch):
    """#262: Cross-shard Severus receives transloc_sidecar/tumor.ht.bam so sample column matches per-shard tumor.ht."""
    if not shutil.which("samtools"):
        pytest.skip("samtools not installed")
    import gzip

    work = tmp_path / "work"
    out_dir = tmp_path / "out"
    work.mkdir()
    out_dir.mkdir()
    monkeypatch.chdir(work)

    # Create two real indexed sidecar shard BAMs (tumor + normal) with a cross-shard chr1<->chr2 split read.
    sam = (
        "@HD\tVN:1.6\tSO:coordinate\n"
        "@SQ\tSN:chr1\tLN:500000\n"
        "@SQ\tSN:chr2\tLN:500000\n"
        "bnd1\t0\tchr1\t100000\t60\t50=\t*\t0\t0\t" + "A" * 50 + "\t" + "I" * 50 + "\n"
        "bnd1\t2048\tchr2\t250000\t60\t50=\t*\t0\t0\t" + "C" * 50 + "\t" + "I" * 50 + "\n"
    )
    for name in ("tumor_transloc_shard_00.bam", "normal_transloc_shard_00.bam"):
        bam_p = work / name
        subprocess.run(["samtools", "view", "-bo", str(bam_p), "-"], input=sam.encode(), check=True)
        subprocess.run(["samtools", "index", str(bam_p)], check=True)

    # Per-shard Severus VCF emitted with sample column `tumor.ht` (derived from tumor.ht.bam).
    shard_vcf_text = (
        "##fileformat=VCFv4.2\n"
        "##contig=<ID=chr1,length=500000>\n"
        "##contig=<ID=chr2,length=500000>\n"
        "##INFO=<ID=SVTYPE,Number=1,Type=String,Description=\"Type\">\n"
        "##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\">\n"
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\ttumor.ht\n"
        "chr1\t50000\tDEL1\tA\t<DEL>\t60\tPASS\tSVTYPE=DEL;SVLEN=-1000\tGT\t0/1\n"
    )
    with gzip.open(work / "sv_shard_00.vcf.gz", "wt", encoding="utf-8") as fh:
        fh.write(shard_vcf_text)

    def _severus_stem_run(*argv, **kw):
        cmd = [str(x) for x in argv]
        if cmd and cmd[0] == "severus":
            target_bam = Path(cmd[cmd.index("--target-bam") + 1])
            out_sev = Path(cmd[cmd.index("--out-dir") + 1]) / "somatic_SVs"
            out_sev.mkdir(parents=True, exist_ok=True)
            # Mimic real Severus 1.7: derive VCF sample column strictly from target BAM stem!
            sample_col = target_bam.stem
            (out_sev / "severus_somatic.vcf").write_text(
                "##fileformat=VCFv4.2\n"
                "##contig=<ID=chr1,length=500000>\n"
                "##contig=<ID=chr2,length=500000>\n"
                "##INFO=<ID=SVTYPE,Number=1,Type=String,Description=\"Type\">\n"
                "##INFO=<ID=MATEID,Number=1,Type=String,Description=\"Mate\">\n"
                "##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\">\n"
                f"#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\t{sample_col}\n"
                "chr1\t100000\tBND1_1\tA\tA[chr2:250000[\t60\tPASS\tSVTYPE=BND;MATEID=BND1_2\tGT\t0/1\n"
                "chr2\t250000\tBND1_2\tC\t]chr1:100000]C\t60\tPASS\tSVTYPE=BND;MATEID=BND1_1\tGT\t0/1\n",
                encoding="utf-8",
            )
            return None
        return subprocess.run(cmd, check=True)

    monkeypatch.setattr(worker, "run", _severus_stem_run)
    sv_cnt, stats = worker.gather_ultra_sv_and_translocations(
        out_dir,
        cpus=4,
        recover_translocations=True,
        shard_chrom_map={"chr1": "shard_00", "chr2": "shard_01"},
    )
    assert sv_cnt == 3
    assert stats is not None
    assert stats["intra_and_same_shard_records"] == 1
    assert stats["cross_shard_bnd_records"] == 2
    assert stats["mate_pairs_intact"] == 1
    assert (work / "transloc_sidecar" / "tumor.ht.bam").is_file()
    assert (out_dir / "sv.vcf.gz").is_file()


def test_ultra_rank_unified_honors_preferred_gpu_g4():
    """#262: ultra rank_unified respects preferred_gpu='G4' instead of hardcoding L4."""
    ultra_prof = benchmark.fast_stage_profile("rank_unified", preferred_gpu="G4", pipeline_profile="ultra")
    assert ultra_prof.preferred_gpu == "G4"
    fast_prof = benchmark.fast_stage_profile("rank_unified", preferred_gpu="G4", pipeline_profile="fast")
    assert fast_prof.preferred_gpu == "L4"



def test_ultra_rank_unified_prewarms_on_rna_plus_all_shards_tail_and_respects_failures():
    """Tail-aware prewarm starts rank_unified once RNA + all call_phase_shards enter severus_and_cn or publish."""
    warmed: list[str] = []

    class _Pool:
        def warm(self, fn):
            warmed.append(fn.name)
            return f"warm-{fn.name}"

    class _App:
        def __init__(self):
            self.worker_pool = _Pool()

    class _Fn:
        def __init__(self, name: str):
            self.name = name
            self.app = _App()

    stages = {
        "rna": {"depends_on": [], "outputs": {}},
        "call_phase_shard_00": {"depends_on": [], "outputs": {}},
        "call_phase_shard_01": {"depends_on": [], "outputs": {}},
        "rank_unified": {
            "depends_on": ["rna", "call_phase_shard_00", "call_phase_shard_01"],
            "outputs": {},
        },
    }
    fns = {k: _Fn(k) for k in stages}

    ctrl = benchmark.build_cloud_prewarm_controller(None, stages, fns)
    assert ctrl is not None
    # RNA + only 1 of 2 DNA shards must wait for the lagging sibling to enter severus_and_cn.
    assert ctrl.on_publication("rna", fields={"uploaded_bytes": 50 << 20}) == []
    assert ctrl.on_publication("call_phase_shard_00", fields={"uploaded_bytes": 50 << 20}) == []
    assert warmed == []
    # Lagging shard entering severus_and_cn triggers rank_unified prewarm immediately.
    started = ctrl.on_task_event("call_phase_shard_01", kind="admit", task="severus_and_cn")
    assert [s for s, _ in started] == ["rank_unified"]
    assert warmed == ["rank_unified"]
    # Subsequent shard publication is a clean no-op (already warmed).
    assert ctrl.on_publication("call_phase_shard_01", fields={"uploaded_bytes": 50 << 20}) == []
    assert warmed == ["rank_unified"]

    # If any sibling shard has already failed, prewarm must stay blocked.
    warmed.clear()
    ctrl_fail = benchmark.build_cloud_prewarm_controller(None, stages, fns)
    assert ctrl_fail is not None
    ctrl_fail.on_failure("call_phase_shard_01")
    assert ctrl_fail.on_publication("rna", fields={"uploaded_bytes": 50 << 20}) == []
    assert ctrl_fail.on_publication("call_phase_shard_00", fields={"uploaded_bytes": 50 << 20}) == []
    assert ctrl_fail.on_task_event("call_phase_shard_01", kind="admit", task="severus_and_cn") == []
    assert warmed == []


def test_prewarm_on_publication_dispatches_multiple_shards_concurrently():
    """Wave 1 -> Wave 2 multi-target prewarm executes concurrent warm() calls without serializing."""
    import threading

    from magnetar.placement import PrewarmController

    barrier = threading.Barrier(3, timeout=5.0)
    warmed: list[str] = []
    lock = threading.Lock()

    class _ConcurrentPool:
        def warm(self, fn):
            barrier.wait()
            with lock:
                warmed.append(fn.name)
            return f"fut-{fn.name}"

    class _App:
        def __init__(self, pool):
            self.worker_pool = pool

    class _Fn:
        def __init__(self, name: str, pool):
            self.name = name
            self.app = _App(pool)

    pool = _ConcurrentPool()
    targets = [(f"call_phase_shard_0{i}", _Fn(f"call_phase_shard_0{i}", pool)) for i in range(3)]
    ctrl = PrewarmController(
        None,
        triggers={"normal": targets},
        required_parents={name: ("normal",) for name, _ in targets},
    )
    started = ctrl.on_publication("normal")
    assert [name for name, _ in started] == [f"call_phase_shard_0{i}" for i in range(3)]
    assert sorted(warmed) == [f"call_phase_shard_0{i}" for i in range(3)]


def test_placement_pool_prioritize_preserves_prewarmed_worker_and_gpu_capability_tier(tmp_path: Path):
    """PlacementPool.prioritize() keeps active prewarmed workers #1 and ranks remote G4 above home L4."""
    from concurrent.futures import Future

    from magnetar.locality import Flow, Locality, Route, Site
    from magnetar.matching import capability_rank_key
    from magnetar.placement import PlacementPool
    from magnetar.workflow import ResourceProfile

    def _plan(machine: str, gpu: str, gpu_count: int, region: str, zone: str, provisioning: str, vcpus: int, mem_gb: int):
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
                    "vcpus": vcpus,
                    "memory_gb": mem_gb,
                    "boot_type": "hyperdisk-balanced" if gpu == "G4" else "pd-ssd",
                    "boot_gb": 1000,
                    "provisioning": provisioning,
                }
            ],
        }

    fn_home_l4 = object()
    fn_rem_g4 = object()
    fn_home_g4 = object()
    choices = [
        (fn_home_l4, _plan("g2-standard-48", "L4", 4, "us-east1", "us-east1-b", "on_demand", 48, 192)),
        (fn_rem_g4, _plan("g4-standard-48", "G4", 1, "us-central1", "us-central1-b", "flex_start", 48, 180)),
        (fn_home_g4, _plan("g4-standard-48", "G4", 1, "us-east1", "us-east1-b", "flex_start", 48, 180)),
    ]
    home, remote = Site("gcp", "us-east1"), Site("gcp", "us-central1")
    policy = Locality((home, remote), (Route(home, remote, 0.02), Route(remote, home, 0.02)), 200 << 30, 5.0)
    prof = ResourceProfile(
        min_cpu=24,
        desired_cpu=48,
        min_memory_gb=96,
        desired_memory_gb=180,
        min_gpus=1,
        desired_gpus=1,
        min_gpu_memory_gb=24,
        desired_gpu_memory_gb=48,
        preferred_gpu="G4",
    )
    pool = PlacementPool(
        choices,
        tmp_path / "placements.jsonl",
        locality=policy,
        flows=lambda _b: [Flow(home, 10 << 30)],
        rank_key=lambda c, _p: capability_rank_key(c, profile=prof),
    )

    # 1. Without prewarmed workers: home G4 -> remote G4 -> home L4 (never downgrade to slow L4 for $0.20 egress).
    pool.prioritize({})
    assert [(p["candidates"][0]["machine"], p["candidates"][0]["region"]) for _, p in pool.remaining] == [
        ("g4-standard-48", "us-east1"),
        ("g4-standard-48", "us-central1"),
        ("g2-standard-48", "us-east1"),
    ]

    # 2. With an active prewarmed remote G4 worker: prioritize() MUST keep the warm remote G4 at slot #0!
    warm_fut: Future[object] = Future()
    warm_fut.set_result("warm-handle")
    pool._warm_futures[id(fn_rem_g4)] = warm_fut
    pool.prioritize({})
    assert (pool.remaining[0][1]["candidates"][0]["machine"], pool.remaining[0][1]["candidates"][0]["region"]) == (
        "g4-standard-48",
        "us-central1",
    )


def test_placement_pool_retry_placement_handles_released_vs_unreleased_worker_boot_error(tmp_path: Path):
    """Confirmed-deleted WorkerBootError advances placement without stockout blacklisting (pirl-unc/runplz#465)."""
    from runplz import WorkerBootError

    from magnetar.placement import PlacementPool, StockoutLedger

    def _plan(machine: str, gpu: str, zone: str):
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
                    "region": "us-central1",
                    "zone": zone,
                    "machine": machine,
                    "gpu": gpu,
                    "gpu_count": 2,
                    "vcpus": 96,
                    "memory_gb": 360,
                    "boot_type": "hyperdisk-balanced",
                    "boot_gb": 1000,
                    "provisioning": "flex_start",
                }
            ],
        }

    ledger = StockoutLedger()
    p1 = _plan("g4-standard-96", "G4", "us-central1-b")
    p2 = _plan("a3-highgpu-2g", "H100", "us-central1-a")
    pool = PlacementPool([(object(), p1), (object(), p2)], tmp_path / "p.jsonl", stockout_ledger=ledger)
    pool.selected = "g4-standard-96"
    pool._last_candidate = p1["candidates"][0]

    # Unreleased dead-boot VM MUST NOT advance placement (would risk a leaked billing VM).
    assert pool.retry_placement(WorkerBootError("dark", worker_released=False, reason="dead_boot_silent_serial")) is False

    # Confirmed-deleted dead-boot VM advances cleanly to fallback candidate WITHOUT stockout-blacklisting G4!
    pool.selected = "g4-standard-96"
    pool._last_candidate = p1["candidates"][0]
    assert pool.retry_placement(WorkerBootError("dark", worker_released=True, reason="dead_boot_silent_serial")) is True
    assert not ledger.is_stocked_out(p1["candidates"][0])
    assert pool.selected is None
