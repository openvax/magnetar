"""Tests for dynamic LongPhase/HiPhase selection and storage-aware scratch BAM policy."""

from __future__ import annotations

import gzip
import inspect
import json
from pathlib import Path

import pytest

from magnetar import (
    PHASING_PLAN_SCHEMA,
    SCRATCH_STORAGE_POLICY_SCHEMA,
    PipelineInputs,
    build_plan,
    choose_phasing_plan,
    detect_scratch_storage_profile,
    normalize_phasing_platform,
    normalize_scratch_disk_kind,
    run_pipeline,
)
from magnetar.cloud_pipeline import runner as benchmark
from magnetar.cloud_pipeline import worker
from magnetar.registry import LONGPHASE_SHA256, LONGPHASE_URL, LONGPHASE_VERSION, TOOL_RESOURCE_URLS

SAMPLE_PROC_MOUNTS = """\
/dev/sda1 / ext4 rw,relatime 0 0
/dev/nvme0n1 /mnt/magnetar-nvme ext4 rw,noatime 0 0
/dev/md0 /mnt/raid0-scratch xfs rw,noatime 0 0
tmpfs /dev/shm tmpfs rw,nosuid,nodev 0 0
my-bucket /mnt/gcs-data gcsfuse rw,user_id=0,group_id=0 0 0
10.0.0.5:/export/work /mnt/shared-nfs nfs4 rw,relatime 0 0
"""


def test_detect_scratch_storage_profile_from_mounts_and_overrides(tmp_path, monkeypatch):
    monkeypatch.delenv("MAGNETAR_SCRATCH_DISK_TYPE", raising=False)

    nvme_prof = detect_scratch_storage_profile("/mnt/magnetar-nvme/shard_00", proc_mounts_text=SAMPLE_PROC_MOUNTS)
    assert nvme_prof.disk_kind == "nvme"
    assert nvme_prof.scratch_bam_compression_level == 0
    assert nvme_prof.samtools_view_flags == ("-u",)
    assert nvme_prof.samtools_sort_level == 0
    assert nvme_prof.use_inline_write_index is True
    assert nvme_prof.to_dict()["schema"] == SCRATCH_STORAGE_POLICY_SCHEMA

    raid_prof = detect_scratch_storage_profile("/mnt/raid0-scratch/job", proc_mounts_text=SAMPLE_PROC_MOUNTS)
    assert raid_prof.disk_kind == "nvme"
    assert raid_prof.samtools_view_flags == ("-u",)

    ssd_prof = detect_scratch_storage_profile("/var/tmp/work", proc_mounts_text=SAMPLE_PROC_MOUNTS)
    assert ssd_prof.disk_kind == "ssd"
    assert ssd_prof.scratch_bam_compression_level == 1
    assert ssd_prof.samtools_view_flags == ("-b", "-1")
    assert ssd_prof.samtools_sort_level == 1
    assert ssd_prof.use_inline_write_index is True

    gcs_prof = detect_scratch_storage_profile("/mnt/gcs-data/run", proc_mounts_text=SAMPLE_PROC_MOUNTS)
    assert gcs_prof.disk_kind == "network"
    assert gcs_prof.samtools_view_flags == ("-b", "-1")

    nfs_prof = detect_scratch_storage_profile("/mnt/shared-nfs/run", proc_mounts_text=SAMPLE_PROC_MOUNTS)
    assert nfs_prof.disk_kind == "network"
    assert nfs_prof.samtools_view_flags == ("-b", "-1")

    monkeypatch.setenv("MAGNETAR_SCRATCH_DISK_TYPE", "local-nvme")
    env_prof = detect_scratch_storage_profile(tmp_path, proc_mounts_text=SAMPLE_PROC_MOUNTS)
    assert env_prof.disk_kind == "nvme"
    assert env_prof.samtools_view_flags == ("-u",)

    explicit_prof = detect_scratch_storage_profile(tmp_path, disk_kind_override="pd-ssd")
    assert explicit_prof.disk_kind == "ssd"
    assert explicit_prof.samtools_view_flags == ("-b", "-1")

    assert normalize_scratch_disk_kind("lssd") == "nvme"
    assert normalize_scratch_disk_kind("pd_ssd") == "ssd"
    assert normalize_scratch_disk_kind("gcsfuse") == "network"
    with pytest.raises(ValueError, match="Unsupported scratch disk kind"):
        normalize_scratch_disk_kind("tape-drive")


def test_choose_phasing_plan_selects_longphase_and_falls_back_cleanly():
    # Default HiFi WGS + Severus prefers LongPhase when installed
    lp_plan = choose_phasing_plan(
        platform="pacbio_hifi",
        cpus=26,
        overlapped_with_gpu=True,
        available_tools=("longphase", "hiphase"),
    )
    assert lp_plan.tool == "longphase"
    assert lp_plan.platform == "pacbio_hifi"
    assert lp_plan.platform_flag == "--pb"
    assert lp_plan.phase_threads == 16
    assert lp_plan.haplotag_threads_per_bam == 13
    assert lp_plan.parallel_haplotag is True
    assert lp_plan.phase_indels is True
    assert lp_plan.tag_supplementary is True
    assert lp_plan.haplotag_both_bams is True
    assert lp_plan.nice_increment == 10
    assert lp_plan.to_dict()["schema"] == PHASING_PLAN_SCHEMA

    # Graceful fallback to HiPhase on older images without longphase; caps compute/IO from empirical profile
    hp_fallback = choose_phasing_plan(
        platform="hifi",
        cpus=26,
        overlapped_with_gpu=True,
        available_tools={"longphase": None, "hiphase": "/opt/tools/hiphase"},
    )
    assert hp_fallback.tool == "hiphase"
    assert hp_fallback.io_threads == 6
    assert hp_fallback.compute_threads == 20
    assert hp_fallback.nice_increment == 10
    assert hp_fallback.haplotag_both_bams is True

    # Joint SV+STR co-phasing or max N50 explicitly prefers HiPhase
    hp_joint = choose_phasing_plan(
        platform="pacbio_hifi",
        cpus=32,
        needs_joint_sv_str_phasing=True,
        available_tools=("longphase", "hiphase"),
    )
    assert hp_joint.tool == "hiphase"
    assert hp_joint.compute_threads == 20
    assert hp_joint.io_threads == 8
    assert hp_joint.nice_increment == 0

    hp_n50 = choose_phasing_plan(
        platform="pacbio_hifi",
        cpus=16,
        prefer_max_phase_block_n50=True,
        available_tools=("longphase", "hiphase"),
    )
    assert hp_n50.tool == "hiphase"
    assert hp_n50.compute_threads == 12
    assert hp_n50.io_threads == 4

    # ONT selects longphase --ont and rejects hiphase
    ont_plan = choose_phasing_plan(
        platform="ont",
        cpus=16,
        available_tools=("longphase", "hiphase"),
    )
    assert ont_plan.tool == "longphase"
    assert ont_plan.platform_flag == "--ont"
    assert ont_plan.phase_threads == 16
    assert ont_plan.haplotag_threads_per_bam == 8

    with pytest.raises(ValueError, match="PacBio HiFi only"):
        choose_phasing_plan(platform="ont", cpus=16, forced_tool="hiphase", available_tools=("longphase", "hiphase"))

    with pytest.raises(RuntimeError, match="not installed"):
        choose_phasing_plan(platform="pacbio_hifi", cpus=16, forced_tool="longphase", available_tools=("hiphase",))

    with pytest.raises(RuntimeError, match="Neither 'longphase' nor 'hiphase'"):
        choose_phasing_plan(platform="pacbio_hifi", cpus=16, available_tools=())

    assert normalize_phasing_platform("pb") == "pacbio_hifi"
    assert normalize_phasing_platform("oxford-nanopore") == "ont"
    with pytest.raises(ValueError, match="Unsupported long-read phasing platform"):
        normalize_phasing_platform("illumina")


def test_worker_overlap_budget_and_execute_phasing_stage_longphase_and_hiphase(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    # Thread budget adapts cleanly by phasing tool while keeping hiphase default 50/50
    assert worker.compute_shard_overlap_thread_budget(52, 2, phasing_tool="hiphase") == (26, 26)
    assert worker.compute_shard_overlap_thread_budget(96, 2, phasing_tool="hiphase") == (48, 48)
    assert worker.compute_shard_overlap_thread_budget(52, 2, phasing_tool="longphase") == (35, 26)
    assert worker.compute_shard_overlap_thread_budget(96, 2, phasing_tool="longphase") == (64, 32)

    out_dir = tmp_path / "out"
    out_dir.mkdir()
    germline_gz = out_dir / "germline_shard_00.vcf.gz"
    sample_vcf = (
        "##fileformat=VCFv4.2\n"
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tNORMAL\n"
        "chr20\t1000\t.\tA\tG\t50\tPASS\t.\tGT:PS\t1|0:1000\n"
        "chr20\t2500\t.\tC\tT\t50\tPASS\t.\tGT:PS\t0|1:1000\n"
        "chr20\t3000\t.\tG\tA\t50\tPASS\t.\tGT:PS\t0/1:.\n"
        "chr20\t50000\t.\tT\tC\t50\tPASS\t.\tGT:PS\t1|0:50000\n"
    )
    with gzip.open(germline_gz, "wt", encoding="utf-8") as fh:
        fh.write(sample_vcf)

    recorded_lp: list[list[str]] = []

    def fake_lp_runner(*argv, **_kwargs):
        cmd = [str(a) for a in argv]
        recorded_lp.append(cmd)
        # Strip optional leading nice -n <inc>
        core = cmd[3:] if len(cmd) >= 4 and cmd[0] == "nice" else cmd
        if core[0] == "bcftools" and "-Ov" in core:
            Path(core[core.index("-o") + 1]).write_text(sample_vcf, encoding="utf-8")
        elif core[0] == "longphase" and core[1] == "phase":
            pref = core[core.index("-o") + 1]
            Path(f"{pref}.vcf").write_text(sample_vcf, encoding="utf-8")
        elif core[0] == "bcftools" and "-Oz" in core:
            Path(core[core.index("-o") + 1]).write_bytes(b"BGZF")
        elif core[0] == "tabix":
            Path(core[-1] + ".tbi").write_bytes(b"TBI")
        elif core[0] == "longphase" and core[1] == "haplotag":
            pref = core[core.index("-o") + 1]
            Path(f"{pref}.bam").write_bytes(b"HTBAM")
        elif core[0] == "samtools" and core[1] == "index":
            Path(core[-1] + ".bai").write_bytes(b"BAI")

    lp_plan = choose_phasing_plan(
        platform="pacbio_hifi",
        cpus=26,
        overlapped_with_gpu=True,
        available_tools=("longphase", "hiphase"),
    )
    lp_res = worker.execute_phasing_stage(
        plan=lp_plan,
        reference_fasta="ref.fa",
        germline_vcf_gz=germline_gz,
        normal_bam="normal.bam",
        tumor_bam="tumor.bam",
        phased_vcf_out=out_dir / "phased_shard_00.vcf.gz",
        summary_tsv_out=out_dir / "phase_shard_00.tsv",
        stage_label="shard_00",
        runner=fake_lp_runner,
    )
    assert lp_res["tool"] == "longphase"

    phase_cmds = [c for c in recorded_lp if "longphase" in c and "phase" in c]
    assert len(phase_cmds) == 1
    assert "--pb" in phase_cmds[0] and "--indels" in phase_cmds[0]
    assert "-t" in phase_cmds[0] and phase_cmds[0][phase_cmds[0].index("-t") + 1] == "16"

    ht_cmds = [c for c in recorded_lp if "longphase" in c and "haplotag" in c]
    assert len(ht_cmds) == 2
    assert all("--tagSupplementary" in c for c in ht_cmds)
    ht_inputs = {c[c.index("-b") + 1] for c in ht_cmds}
    ht_outputs = {c[c.index("-o") + 1] for c in ht_cmds}
    assert ht_inputs == {"normal.bam", "tumor.bam"}
    assert ht_outputs == {"normal.ht", "tumor.ht"}

    # Scratch plain VCFs cleaned up; shard summary TSV contains real phased counts
    assert not (tmp_path / ".longphase_in_shard_00.vcf").exists()
    assert not (tmp_path / ".longphase_shard_00.vcf").exists()
    summary_lines = (out_dir / "phase_shard_00.tsv").read_text(encoding="utf-8").strip().splitlines()
    assert len(summary_lines) == 2
    assert summary_lines[1].split("\t")[:4] == ["longphase", "pacbio_hifi", "3", "2"]

    # Now verify HiPhase branch respects compute/IO caps and tags both BAMs
    recorded_hp: list[list[str]] = []

    def fake_hp_runner(*argv, **_kwargs):
        cmd = [str(a) for a in argv]
        recorded_hp.append(cmd)
        core = cmd[3:] if len(cmd) >= 4 and cmd[0] == "nice" else cmd
        if core[0] == "hiphase":
            Path("hp_norm.ht.bam").write_bytes(b"BAM")
            Path("hp_tum.ht.bam").write_bytes(b"BAM")
            Path(core[core.index("--output-vcf") + 1]).write_bytes(b"VCFGZ")
            Path(core[core.index("--summary-file") + 1]).write_text("summary\n", encoding="utf-8")

    hp_plan = choose_phasing_plan(
        platform="pacbio_hifi",
        cpus=26,
        overlapped_with_gpu=True,
        available_tools=("hiphase",),
    )
    worker.execute_phasing_stage(
        plan=hp_plan,
        reference_fasta="ref.fa",
        germline_vcf_gz=germline_gz,
        normal_bam="normal.bam",
        tumor_bam="tumor.bam",
        phased_vcf_out=out_dir / "phased_hp.vcf.gz",
        summary_tsv_out=out_dir / "phase_hp.tsv",
        normal_ht_bam="hp_norm.ht.bam",
        tumor_ht_bam="hp_tum.ht.bam",
        stage_label="shard_01",
        runner=fake_hp_runner,
    )
    hp_cmds = [c for c in recorded_hp if "hiphase" in c]
    assert len(hp_cmds) == 1
    assert hp_cmds[0][hp_cmds[0].index("--threads") + 1] == "20"
    assert hp_cmds[0][hp_cmds[0].index("--io-threads") + 1] == "6"
    assert hp_cmds[0].count("--output-bam") == 2


def test_resolve_alignment_for_tool_uses_storage_aware_bam_flags(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "ref.fa").write_text(">chr20\nACGT\n", encoding="utf-8")
    (tmp_path / "normal.cram").write_bytes(b"CRAM")

    seen: list[list[str]] = []

    def fake_run(*argv, **_kwargs):
        cmd = [str(a) for a in argv]
        seen.append(cmd)
        if cmd[0] == "samtools" and cmd[1] == "view":
            (tmp_path / "normal.bam").write_bytes(b"BAM")
            (tmp_path / "normal.bam.bai").write_bytes(b"BAI")

    monkeypatch.setattr(worker, "run", fake_run)

    # Local NVMe -> uncompressed level-0 (-u) + inline --write-index
    monkeypatch.setenv("MAGNETAR_SCRATCH_DISK_TYPE", "nvme")
    out_nvme = worker.resolve_alignment_for_tool("normal", reference_fasta="ref.fa", decode_threads=8)
    assert out_nvme == "normal.bam"
    view_nvme = next(c for c in seen if c[:2] == ["samtools", "view"])
    assert "-u" in view_nvme
    assert "-1" not in view_nvme
    assert "--write-index" in view_nvme

    # PD-SSD -> fast level-1 BGZF (-b -1) + inline --write-index
    (tmp_path / "normal.bam").unlink()
    (tmp_path / "normal.bam.bai").unlink()
    seen.clear()
    monkeypatch.setenv("MAGNETAR_SCRATCH_DISK_TYPE", "pd-ssd")
    out_ssd = worker.resolve_alignment_for_tool("normal", reference_fasta="ref.fa", decode_threads=8)
    assert out_ssd == "normal.bam"
    view_ssd = next(c for c in seen if c[:2] == ["samtools", "view"])
    assert "-b" in view_ssd and "-1" in view_ssd
    assert "-u" not in view_ssd
    assert "--write-index" in view_ssd


def test_runner_longphase_stage_enables_indels_supplementary_tags_and_parallel_haplotag(tmp_path, monkeypatch):
    bin_dir = tmp_path / "fake_bin"
    bin_dir.mkdir()
    lp_log = tmp_path / "longphase_calls.jsonl"

    (bin_dir / "longphase").write_text(
        f"""#!/usr/bin/env python3
import fcntl, json, sys
from pathlib import Path
with open({str(lp_log)!r}, "a", encoding="utf-8") as fh:
    fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
    fh.write(json.dumps(sys.argv[1:]) + "\\n")
sub = sys.argv[1]
out_pref = sys.argv[sys.argv.index("-o") + 1]
if sub == "phase":
    Path(f"{{out_pref}}.vcf").write_text("##fileformat=VCFv4.2\\n#CHROM\\tPOS\\tID\\tREF\\tALT\\tQUAL\\tFILTER\\tINFO\\n", encoding="utf-8")
elif sub == "haplotag":
    Path(f"{{out_pref}}.bam").write_bytes(b"HAPBAM")
""",
        encoding="utf-8",
    )
    (bin_dir / "bcftools").write_text(
        """#!/usr/bin/env python3
import gzip, shutil, sys
out_path = sys.argv[sys.argv.index("-o") + 1]
src_path = sys.argv[-1]
if "-Ov" in sys.argv and src_path.endswith(".gz"):
    with gzip.open(src_path, "rt", encoding="utf-8") as src, open(out_path, "w", encoding="utf-8") as dst:
        dst.write(src.read())
else:
    shutil.copy2(src_path, out_path)
""",
        encoding="utf-8",
    )
    (bin_dir / "tabix").write_text(
        """#!/usr/bin/env python3
import sys
from pathlib import Path
Path(sys.argv[-1] + ".tbi").write_bytes(b"tbi")
""",
        encoding="utf-8",
    )
    (bin_dir / "samtools").write_text(
        """#!/usr/bin/env python3
import sys
from pathlib import Path
if len(sys.argv) >= 3 and sys.argv[1] == "index":
    Path(sys.argv[-1] + ".bai").write_bytes(b"bai")
elif len(sys.argv) >= 2 and sys.argv[1] == "view" and "-H" in sys.argv:
    print("@SQ\\tSN:chr20\\tLN:1000")
""",
        encoding="utf-8",
    )
    for exe in bin_dir.iterdir():
        exe.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}:{Path('/usr/bin')}:{Path('/bin')}")

    ref_fa = tmp_path / "ref.fa"
    ref_fa.write_text(">chr20\nACGTACGT\n", encoding="utf-8")
    (tmp_path / "ref.fa.fai").write_text("chr20\t8\t7\t8\t9\n", encoding="utf-8")
    tum_bam = tmp_path / "pb_tumor.bam"
    norm_bam = tmp_path / "pb_normal.bam"
    tum_bam.write_bytes(b"BAM")
    norm_bam.write_bytes(b"BAM")
    germ_vcf_gz = tmp_path / "normal.germline.vcf.gz"
    with gzip.open(germ_vcf_gz, "wt", encoding="utf-8") as fh:
        fh.write("##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n")

    out_dir = tmp_path / "run_lp"
    plan = build_plan(
        PipelineInputs(
            sample="COLO",
            species="human",
            genome_build="GRCh38",
            tumor_dna_bam=str(tum_bam),
            normal_dna_bam=str(norm_bam),
            existing_germline_vcf=str(germ_vcf_gz),
            reference_fasta=str(ref_fa),
            dna_platform="pacbio_hifi",
            long_reads=True,
            minimap2_preset="map-hifi",
        ),
        output=str(out_dir),
        tools=("longphase",),
        backend="local",
    )
    res = run_pipeline(plan, execute=True, fail_fast=True)
    assert res.returncode == 0

    calls = [json.loads(line) for line in lp_log.read_text(encoding="utf-8").splitlines() if line.strip()]
    phase_calls = [c for c in calls if c[0] == "phase"]
    hap_calls = [c for c in calls if c[0] == "haplotag"]
    assert len(phase_calls) == 1
    assert "--pb" in phase_calls[0] and "--indels" in phase_calls[0]
    assert not phase_calls[0][phase_calls[0].index("-s") + 1].endswith(".gz")
    assert len(hap_calls) == 2
    assert all("--tagSupplementary" in c for c in hap_calls)
    assert not (out_dir / "longphase" / "COLO.normal.germline.plain.vcf").exists()

    manifest = json.loads((out_dir / "magnetar_manifest.json").read_text(encoding="utf-8"))
    lp_stage = manifest["stages"]["longphase"]
    assert lp_stage["status"] == "ok"
    assert lp_stage["indels"] is True
    assert lp_stage["tag_supplementary"] is True
    assert any(p.endswith("COLO_normal.haplotagged.bam") for p in lp_stage["outputs"])
    assert any(p.endswith("COLO_tumor.haplotagged.bam") for p in lp_stage["outputs"])


def test_prebake_and_incremental_refresh_pin_verified_longphase_v212():
    prebake_text = (Path(benchmark.__file__).resolve().parent / "prebake.sh").read_text(encoding="utf-8")
    refresh_src = inspect.getsource(benchmark.refresh_native_worker_image_stack)

    assert LONGPHASE_VERSION == "2.1.2"
    assert TOOL_RESOURCE_URLS["longphase_tar"] == LONGPHASE_URL
    for text in (prebake_text, refresh_src):
        assert LONGPHASE_VERSION in text
        assert LONGPHASE_SHA256 in text
        assert "sha256sum -c -" in text
        assert "--indels" in text
        assert "--tagSupplementary" in text
        assert "longphase_version" in text
