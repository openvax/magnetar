"""Tests for CPU/GPU HiPhase overlap, chunked align_gpu, CRAM v3.1 edges, --use-gds & Parabricks workflow (#94, #97, #99)."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from magnetar import (
    AssayInput,
    BackendRuntimeConfig,
    PatientManifest,
    compile_manifest_to_workflow,
)
from magnetar.cloud_pipeline import remote as launch_remote
from magnetar.cloud_pipeline import runner as benchmark
from magnetar.cloud_pipeline import worker


def test_shard_overlap_thread_budget_and_pbrun_gds_cram_flags():
    ds_cpus, hp_cpus = worker.compute_shard_overlap_thread_budget(96, 2)
    assert ds_cpus + hp_cpus == 96
    assert ds_cpus >= 48 and hp_cpus >= 32

    ds_48, hp_48 = worker.compute_shard_overlap_thread_budget(48, 2)
    assert ds_48 + hp_48 == 48
    assert ds_48 >= 24 and hp_48 >= 12

    # Parabricks DeepVariant & DeepSomatic reject undocumented --use-gds (#144) and accept CRAM/BAM paths
    dv_cmd = worker.pbrun(
        "deepvariant",
        2,
        host_gib=360,
        gpu="G4",
        cpus=96,
        sharded=True,
        interval_chroms=["chr1", "chr2"],
        in_normal="normal.cram",
    )
    assert "--use-gds" not in dv_cmd
    assert "--in-bam" in dv_cmd and "normal.cram" in dv_cmd

    ds_cmd = worker.pbrun(
        "deepsomatic",
        2,
        host_gib=360,
        gpu="G4",
        cpus=96,
        sharded=True,
        interval_chroms=["chr1"],
        in_normal="normal.cram",
        in_tumor="tumor.cram",
        cpu_threads_cap=ds_cpus,
    )
    assert "--use-gds" not in ds_cmd
    assert "tumor.cram" in ds_cmd and "normal.cram" in ds_cmd
    with pytest.raises(ValueError, match="does not support --use-gds"):
        worker.pbrun("deepsomatic", 2, host_gib=360, gpu="G4", cpus=96, sharded=True, use_gds=True)
    with pytest.raises(ValueError, match="does not support --use-gds"):
        worker.pbrun("deepvariant", 2, host_gib=360, gpu="G4", cpus=96, sharded=True, use_gds=True)
    # Confirm cpu_threads_cap lowered threads-per-stream cleanly so HiPhase has spare cores
    plan_ov = worker.caller_plan("deepsomatic", 2, 360, 1, gpu="G4", cpus=96, sharded=True, cpu_threads_cap=ds_cpus)
    assert plan_ov["producer_threads"] <= ds_cpus

    # Parabricks GPU minimap2 CRAM output for DNA vs BAM forced for RNA
    mm_dna = worker.pbrun_minimap2("tumor", 2, 48, in_fq=Path("input.fq"), use_gds=True, out_format="cram")
    assert "--use-gds" in mm_dna
    assert "/work/tumor.cram" in mm_dna

    mm_rna = worker.pbrun_minimap2("rna", 2, 48, in_fq=Path("input.fq"), use_gds=True, out_format="cram")
    assert "/work/rna.bam" in mm_rna


def test_colo829_ultra_cram_edges_and_launch_remote_flag_forwarding(tmp_path: Path):
    args = SimpleNamespace(
        mode="plan",
        project="lccc-rubinsteyn-vincent-labs",
        zone="us-east1-b",
        subnet="private",
        storage="gs://bucket/prefix",
        image="magnetar-smoke:local",
        accelerator="auto",
        preferred_gpu="G4",
        pipeline_profile="ultra",
        somatic_shards=6,
        coding_first_shard=False,
        remote_subnet=None,
        h100_provisioning="flex_start",
        g4_provisioning="flex_start",
        colocate_dna_region=False,
        gpu_align=True,
        gpu_align_chunks=4,
        use_gds=True,
        wgs_format="cram",
        overlap_hiphase=True,
        stream_reads=True,
        internal_ssh=True,
        deepvariant_max_partitions=2,
        deepvariant_t4_cpus=None,
    )
    roles = benchmark.ultra_roles(6)
    spec = benchmark.build(tmp_path, roles, args, {"run_id": "test-cram-ultra"})
    st_map = spec.stage_map()
    assert "normal_shard_00.cram" in st_map["normal"].outputs
    assert "normal_shard_00.cram.crai" in st_map["normal"].outputs
    assert "tumor_shard_00.cram" in st_map["tumor"].outputs
    # RNA stays BAM for pbfusion / isovar / vaxrank compatibility
    assert "rna.bam" in st_map["rna"].outputs
    assert "normal_shard_00.cram" in st_map["call_phase_shard_00"].inputs
    assert "tumor_shard_00.cram.crai" in st_map["call_phase_shard_00"].inputs

    # Verify launch_remote no longer exposes hardware/transport/scheduler-decided knobs
    # (CRAM v3.1, composite uploads, read streaming, GDS, HiPhase overlap, translocation recovery,
    # SV/fusion candidates, preferred GPU, per-GPU provisioning, coding-first shard, dead workflow flags).
    parser = launch_remote.build_parser()
    parsed = parser.parse_args(
        [
            "--manifest", "patient.yaml",
            "--project", "lccc-rubinsteyn-vincent-labs",
            "--subnet", "private",
            "--storage", "gs://bucket/prefix",
            "--pipeline-profile", "ultra",
        ]
    )
    cmd_str = launch_remote.build_cloud_workflow_command(parsed)
    for omitted in (
        "--use-gds",
        "--wgs-format",
        "--gcs-composite-parts",
        "--stream-reads",
        "--gpu-align",
        "--gpu-align-chunks",
        "--overlap-hiphase",
        "--recover-translocations",
        "--include-sv-fusion-candidates",
        "--preferred-gpu",
        "--g4-provisioning",
        "--h100-provisioning",
    ):
        assert omitted not in cmd_str

    for removed_flag in (
        "--use-gds",
        "--wgs-format",
        "--gcs-composite-parts",
        "--stream-reads",
        "--gpu-align",
        "--gpu-align-chunks",
        "--overlap-hiphase",
        "--no-overlap-hiphase",
        "--recover-translocations",
        "--include-sv-fusion-candidates",
        "--preferred-gpu",
        "--g4-provisioning",
        "--h100-provisioning",
        "--coding-first-shard",
        "--coding-bed",
        "--personal-normal-refine",
        "--pangenome-gfa",
    ):
        with pytest.raises(SystemExit):
            parser.parse_args(["--manifest", "p.yaml", "--project", "p", "--subnet", "s", "--storage", "gs://b/p", removed_flag])


def test_should_overlap_hiphase_auto_policy(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("MAGNETAR_OVERLAP_HIPHASE", raising=False)
    # Enabled automatically on >=24 vCPU workers even when omitted from config.
    assert worker.should_overlap_hiphase({}, 96) is True
    assert worker.should_overlap_hiphase({}, 24) is True
    # Never enabled on tiny hosts (<24 vCPUs) even if requested.
    assert worker.should_overlap_hiphase({"overlap_hiphase": True}, 16) is False
    # Explicit config or env opt-out disables overlap cleanly.
    assert worker.should_overlap_hiphase({"overlap_hiphase": False}, 96) is False
    monkeypatch.setenv("MAGNETAR_OVERLAP_HIPHASE", "0")
    assert worker.should_overlap_hiphase({}, 96) is False
    # Explicit config True overrides env opt-out.
    assert worker.should_overlap_hiphase({"overlap_hiphase": True}, 96) is True


def test_iter_reset_fastq_chunks_splits_real_bam_cleanly(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    if shutil.which("samtools") is None:
        pytest.skip("samtools unavailable")
    monkeypatch.chdir(tmp_path)
    sam = tmp_path / "in.sam"
    lines = ["@HD\tVN:1.6\tSO:coordinate", "@SQ\tSN:chr1\tLN:10000"]
    for i in range(10):
        lines.append(f"read_{i}\t0\tchr1\t{100 + i * 20}\t60\t10=\t*\t0\t0\tACGTACGTAC\tIIIIIIIIII")
    sam.write_text("\n".join(lines) + "\n", encoding="utf-8")
    subprocess.run(["samtools", "view", "-b", "-o", str(tmp_path / "input.bam"), str(sam)], check=True)

    chunks = list(worker.iter_reset_fastq_chunks(2, reads_per_chunk=4, dest_dir=tmp_path))
    assert len(chunks) == 3
    assert [cnt for _, _, cnt in chunks] == [4, 4, 2]
    for _, fq_p, cnt in chunks:
        assert fq_p.is_file()
        assert len(fq_p.read_text(encoding="utf-8").splitlines()) == cnt * 4


def test_workflow_parabricks_callers_and_gds_flags():
    manifest = PatientManifest(
        patient_id="P_PB48",
        reference_fasta="gs://refs/GRCh38.fa",
        annotation_gtf="gs://refs/genes.gtf",
        assays=(
            AssayInput(assay_id="ilmn_t", role="tumor", assay_type="wgs", platform="illumina", fastq_1="gs://b/t_R1.fq.gz", fastq_2="gs://b/t_R2.fq.gz"),
            AssayInput(assay_id="ilmn_n", role="normal", assay_type="wgs", platform="illumina", fastq_1="gs://b/n_R1.fq.gz", fastq_2="gs://b/n_R2.fq.gz"),
            AssayInput(assay_id="hifi_t", role="tumor", assay_type="wgs", platform="pacbio_hifi", fastq_1="gs://b/hifi_t.fq.gz"),
            AssayInput(assay_id="hifi_n", role="normal", assay_type="wgs", platform="pacbio_hifi", fastq_1="gs://b/hifi_n.fq.gz"),
            AssayInput(assay_id="rna_t", role="tumor", assay_type="bulk_rna", platform="illumina", fastq_1="gs://b/rna_R1.fq.gz", fastq_2="gs://b/rna_R2.fq.gz"),
        ),
    )
    rt = BackendRuntimeConfig(
        backend="gcp",
        gcp_project="example-proj",
        gcp_zone="us-east1-b",
        use_gpu=True,
        gpu_model="G4",
        use_gds=True,
        use_parabricks_callers=True,
    )
    wf = compile_manifest_to_workflow(manifest, runtime=rt)
    st_map = wf.stage_map()

    # Illumina fq2bam, PacBio minimap2 (with --gpuwrite), and RNA rna_fq2bam support --use-gds;
    # Parabricks 4.8 DeepVariant/DeepSomatic do NOT document --use-gds (#144).
    assert "--use-gds" in st_map["align_illumina_wgs"].command_template
    assert st_map["snv_illumina_wgs"].selected_implementation == "parabricks_deepsomatic_gpu"
    assert "pbrun" in st_map["snv_illumina_wgs"].command_template
    assert "--use-gds" not in st_map["snv_illumina_wgs"].command_template
    assert st_map["germline_illumina_wgs"].selected_implementation == "parabricks_deepvariant_gpu"
    assert "--use-gds" not in st_map["germline_illumina_wgs"].command_template
    assert st_map["align_pacbio_hifi_wgs"].selected_implementation == "parabricks_minimap2"
    assert "--use-gds" in st_map["align_pacbio_hifi_wgs"].command_template
    assert st_map["snv_pacbio_hifi_wgs"].selected_implementation == "parabricks_deepsomatic_pacbio_gpu"
    assert "--use-gds" not in st_map["snv_pacbio_hifi_wgs"].command_template
    assert "--use-gds" in st_map["star_rna_t"].command_template

    # Roundtrip preserves use_gds and use_parabricks_callers
    rt_back = BackendRuntimeConfig.from_dict(rt.to_dict())
    assert rt_back.use_gds is True
    assert rt_back.use_parabricks_callers is True
