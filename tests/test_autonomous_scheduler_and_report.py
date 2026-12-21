"""Tests for the autonomous multi-implementation scheduler, host auto-probe, and end-of-run report."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from magnetar import (
    RUN_REPORT_SCHEMA,
    SCHEDULE_PLAN_SCHEMA,
    AssayInput,
    BackendRuntimeConfig,
    GcpSite,
    HostHardware,
    MachineOfferingSpec,
    PatientManifest,
    SchedulerPolicy,
    build_run_report,
    compile_manifest_to_workflow,
    detect_host_hardware,
    plan_autonomous_schedule,
    render_run_report_html,
    render_run_report_markdown,
    save_patient_manifest,
    save_workflow_spec,
    select_implementation_for_host,
    write_run_report,
)
from magnetar.cli import main as magnetar_cli_main


def _sample_multimodal_manifest() -> PatientManifest:
    return PatientManifest(
        patient_id="P_SCHED_01",
        genome_build="GRCh38",
        reference_fasta="gs://refs/GRCh38.fa",
        annotation_gtf="gs://refs/gencode.v49.gtf",
        assays=(
            AssayInput(
                assay_id="ilmn_wgs_t",
                platform="illumina",
                assay_type="wgs",
                role="tumor",
                fastq_1="gs://data/t_R1.fq.gz",
                fastq_2="gs://data/t_R2.fq.gz",
            ),
            AssayInput(
                assay_id="ilmn_wgs_n",
                platform="illumina",
                assay_type="wgs",
                role="normal",
                fastq_1="gs://data/n_R1.fq.gz",
                fastq_2="gs://data/n_R2.fq.gz",
            ),
            AssayInput(
                assay_id="ilmn_rna_t",
                platform="illumina",
                assay_type="bulk_rna",
                role="tumor",
                fastq_1="gs://data/rna_R1.fq.gz",
                fastq_2="gs://data/rna_R2.fq.gz",
            ),
            AssayInput(
                assay_id="pb_wgs_t",
                platform="pacbio_hifi",
                assay_type="wgs",
                role="tumor",
                fastq_1="gs://data/pb_t.fq.gz",
            ),
            AssayInput(
                assay_id="pb_wgs_n",
                platform="pacbio_hifi",
                assay_type="wgs",
                role="normal",
                fastq_1="gs://data/pb_n.fq.gz",
            ),
        ),
    )


def test_compiled_stages_carry_dual_implementations_and_force_overrides():
    manifest = _sample_multimodal_manifest()
    wf = compile_manifest_to_workflow(
        manifest,
        runtime=BackendRuntimeConfig(use_gpu=True),
        resolve_patterns=False,
    )
    by_id = wf.stage_map()

    # Dual CPU/GPU stages expose both implementations with semantics & postprocess notes.
    for sid in ("align_illumina_wgs", "snv_illumina_wgs", "align_pacbio_hifi_wgs", "snv_pacbio_hifi_wgs", "star_ilmn_rna_t"):
        st = by_id[sid]
        modes = {impl.accelerator_mode for impl in st.implementations}
        assert modes == {"gpu", "cpu"}, f"{sid} should declare both gpu and cpu implementations"
        assert st.resources.uses_gpu is True
        assert st.acceleration_policy == "auto"

    # Explicit per-stage overrides force GPU or CPU independently of global use_gpu.
    wf_forced = compile_manifest_to_workflow(
        manifest,
        runtime=BackendRuntimeConfig(use_gpu=True),
        stage_acceleration={"star_*": "cpu", "snv_illumina_*": "cpu"},
        resolve_patterns=False,
    )
    forced_map = wf_forced.stage_map()
    assert forced_map["star_ilmn_rna_t"].tool == "star"
    assert forced_map["star_ilmn_rna_t"].acceleration_policy == "cpu"
    assert forced_map["snv_illumina_wgs"].tool == "strelka2"
    assert forced_map["snv_illumina_wgs"].acceleration_policy == "cpu"
    assert forced_map["align_illumina_wgs"].tool == "parabricks"

    # Forcing GPU even when global use_gpu=False selects GPU implementation for that stage.
    wf_force_gpu = compile_manifest_to_workflow(
        manifest,
        runtime=BackendRuntimeConfig(use_gpu=False),
        stage_acceleration={"star_*": "gpu"},
        resolve_patterns=False,
    )
    fg_map = wf_force_gpu.stage_map()
    assert fg_map["star_ilmn_rna_t"].tool == "parabricks"
    assert fg_map["star_ilmn_rna_t"].acceleration_policy == "gpu"
    assert fg_map["align_illumina_wgs"].tool == "bwa-mem2"

    # Round-trip serialization preserves implementations & acceleration_policy cleanly.
    roundtrip = type(wf_forced).from_dict(wf_forced.to_dict())
    assert len(roundtrip.stage_map()["star_ilmn_rna_t"].implementations) == 2
    assert roundtrip.stage_map()["star_ilmn_rna_t"].acceleration_policy == "cpu"


def test_host_auto_probe_selects_gpu_on_gpu_host_and_cpu_on_cpu_host():
    manifest = _sample_multimodal_manifest()
    wf = compile_manifest_to_workflow(manifest, runtime=BackendRuntimeConfig(use_gpu=False), resolve_patterns=False)
    rna_stage = wf.stage_map()["star_ilmn_rna_t"]
    snv_stage = wf.stage_map()["snv_illumina_wgs"]

    gpu_host = HostHardware(
        hostname="gpu-node-01",
        vcpus=48,
        memory_gb=180,
        gpu="G4",
        gpu_count=1,
        gpu_memory_gb=96,
        local_nvme_gb=1000,
        available_binaries=("pbrun", "STAR", "run_deepsomatic", "strelka2"),
        backend="slurm",
        zone="gpu-partition",
    )
    cpu_host = HostHardware(
        hostname="cpu-node-01",
        vcpus=64,
        memory_gb=256,
        gpu=None,
        gpu_count=0,
        gpu_memory_gb=0,
        local_nvme_gb=1000,
        available_binaries=("STAR", "strelka2", "configureStrelkaSomaticWorkflow.py", "minimap2"),
        backend="slurm",
        zone="cpu-partition",
    )

    # On a GPU host, auto picks Parabricks GPU RNA and GPU DeepSomatic automatically!
    impl_gpu_rna, dec_gpu_rna = select_implementation_for_host(rna_stage, gpu_host)
    assert impl_gpu_rna.tool == "parabricks"
    assert dec_gpu_rna.accelerator_mode == "gpu"
    assert dec_gpu_rna.canonical is True

    impl_gpu_snv, dec_gpu_snv = select_implementation_for_host(snv_stage, gpu_host)
    assert impl_gpu_snv.tool == "deepsomatic"
    assert dec_gpu_snv.accelerator_mode == "gpu"

    # Explicit CPU override on GPU host forces STAR cleanly.
    impl_forced_cpu, dec_forced_cpu = select_implementation_for_host(rna_stage, gpu_host, override="cpu")
    assert impl_forced_cpu.tool == "star"
    assert dec_forced_cpu.acceleration_policy == "cpu"

    # On a CPU-only host, auto seamlessly falls back to STAR and Strelka2 (and flags non-canonical Strelka2!).
    impl_cpu_rna, dec_cpu_rna = select_implementation_for_host(rna_stage, cpu_host)
    assert impl_cpu_rna.tool == "star"
    assert dec_cpu_rna.accelerator_mode == "cpu"

    impl_cpu_snv, dec_cpu_snv = select_implementation_for_host(snv_stage, cpu_host)
    assert impl_cpu_snv.tool == "strelka2"
    assert dec_cpu_snv.canonical is False
    assert "magnetar.consensus" in dec_cpu_snv.postprocess_notes

    # Explicit GPU override on a CPU-only host fails closed with clear reason.
    with pytest.raises(ValueError, match="host has no GPU"):
        select_implementation_for_host(rna_stage, cpu_host, override="gpu")

    # Local detect_host_hardware runs cleanly without requiring nvidia-smi.
    local_hw = detect_host_hardware(probe_nvidia_smi=False)
    assert local_hw.vcpus >= 1 and local_hw.memory_gb >= 1


def test_autonomous_scheduler_plans_gcp_machines_sharding_stockouts_and_overrides(tmp_path: Path):
    manifest = _sample_multimodal_manifest()
    wf = compile_manifest_to_workflow(
        manifest,
        runtime=BackendRuntimeConfig(backend="gcp", use_gpu=True, gcp_project="openvax-prod", gcp_zone="us-east1-b"),
        resolve_patterns=False,
    )
    site = GcpSite(project="openvax-prod", region="us-east1", zones=("us-east1-b",), subnet="priv-subnet")

    # 1. Default auto policy with <1hr target on GCP chooses GPU on GPU-capable stages, logs decisions & writes artifacts.
    plan = plan_autonomous_schedule(
        wf,
        SchedulerPolicy(
            target_wall_clock_s=3600.0,
            max_concurrent_machines=12,
            budget_limit_usd=200.0,
            sites=(site,),
            data_sizes_gb={"align_pacbio_hifi_wgs": 160.0, "star_ilmn_rna_t": 40.0},
        ),
        run_id="sched-run-01",
    )
    assert plan.peak_concurrent_machines <= 12
    assert plan.meets_budget is True
    by_dec = {d.stage_id: d for d in plan.stage_decisions}
    assert by_dec["star_ilmn_rna_t"].selected_tool == "parabricks"
    assert by_dec["star_ilmn_rna_t"].accelerator_mode == "gpu"
    assert by_dec["align_illumina_wgs"].selected_tool == "parabricks"
    assert by_dec["snv_illumina_wgs"].selected_tool == "deepsomatic"
    assert by_dec["snv_pacbio_hifi_wgs"].selected_tool == "deepsomatic"
    assert len(by_dec["star_ilmn_rna_t"].rejected_alternatives) >= 1

    # Persists schedule_plan.json + decisions.jsonl cleanly.
    plan_path, dec_path = plan.write_artifacts(tmp_path)
    assert plan_path.is_file() and dec_path.is_file()
    saved = json.loads(plan_path.read_text(encoding="utf-8"))
    assert saved["schema"] == SCHEDULE_PLAN_SCHEMA
    assert saved["summary"]["gpu_stages"] >= 4

    # 2. Explicit force_cpu on short-read RNA + stockout of ALL GPU families falls back to CPU & flags normalization!
    pool_cpu_only = (
        MachineOfferingSpec("c3-standard-88-lssd", 88, 352, bundled_nvme_gb=6000, hourly_usd=5.10),
    )
    plan_fallback = plan_autonomous_schedule(
        wf,
        SchedulerPolicy(
            target_wall_clock_s=3600.0,
            max_concurrent_machines=8,
            budget_limit_usd=200.0,
            available_machines=pool_cpu_only,
            stage_acceleration={"star_*": "cpu"},
        ),
        run_id="sched-fallback-01",
    )
    fb_by_dec = {d.stage_id: d for d in plan_fallback.stage_decisions}
    assert fb_by_dec["star_ilmn_rna_t"].selected_tool == "star"
    assert fb_by_dec["snv_illumina_wgs"].selected_tool == "strelka2"
    assert fb_by_dec["snv_illumina_wgs"].canonical is False
    assert any(n.stage_id == "snv_illumina_wgs" and not n.canonical for n in plan_fallback.normalization_actions)
    assert any("Non-canonical" in w for w in plan_fallback.warnings)


def test_end_of_run_report_and_cli_schedule_and_report(tmp_path: Path, capsys):
    manifest = _sample_multimodal_manifest()
    manifest_path = tmp_path / "patient.yaml"
    save_patient_manifest(manifest, manifest_path)

    wf = compile_manifest_to_workflow(
        manifest,
        output=str(tmp_path / "run"),
        runtime=BackendRuntimeConfig(backend="gcp", use_gpu=True, gcp_project="openvax-prod", gcp_zone="us-east1-b"),
        resolve_patterns=False,
    )
    site = GcpSite(project="openvax-prod", region="us-east1", zones=("us-east1-b",), subnet="priv-subnet")
    plan = plan_autonomous_schedule(
        wf,
        SchedulerPolicy(target_wall_clock_s=3600.0, max_concurrent_machines=12, budget_limit_usd=200.0, sites=(site,)),
        run_id="colo-report-01",
    )
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    save_workflow_spec(plan.resolved_workflow, run_dir / "workflow_spec.json")
    plan.write_artifacts(run_dir)

    # Simulate completed events + runtime decision telemetry + budget + artifact manifest.
    events = [
        {"run_id": "colo-report-01", "stage": None, "shard": None, "state": "started", "at": "2026-12-21T21:00:00+00:00", "elapsed_s": 0.0},
    ]
    t = 10.0
    for st in plan.resolved_workflow.stages:
        shards = len(st.scatter_items) if st.is_scattered else 1
        for sh_idx in range(1, shards + 1):
            events.append({
                "run_id": "colo-report-01",
                "stage": st.stage_id,
                "shard": sh_idx if shards > 1 else None,
                "state": "submitted",
                "at": "2026-12-21T21:01:00+00:00",
                "elapsed_s": t,
            })
            events.append({
                "run_id": "colo-report-01",
                "stage": st.stage_id,
                "shard": sh_idx if shards > 1 else None,
                "state": "completed",
                "at": "2026-12-21T21:15:00+00:00",
                "elapsed_s": t + 300.0,
            })
        t += 60.0
    events.append({"run_id": "colo-report-01", "stage": None, "shard": None, "state": "completed", "at": "2026-12-21T21:35:00+00:00", "elapsed_s": 2100.0})
    (run_dir / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events), encoding="utf-8")

    with (run_dir / "decisions.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({
            "run_id": "colo-report-01",
            "at": "2026-12-21T21:10:00+00:00",
            "stage": "star_ilmn_rna_t",
            "decision": "telemetry",
            "reason": "parabricks rna_fq2bam",
            "cpu_percent": 72.5,
            "gpu_percent": 89.0,
            "ram_gib": 42.0,
            "input_bytes": 25 * 1024**3,
            "output_bytes": 18 * 1024**3,
            "verified_bytes": 18 * 1024**3,
            "files": 3,
        }) + "\n")

    (run_dir / "budget.json").write_text(
        json.dumps({"estimated_usd": 14.50, "limit_usd": 200.0, "stage_costs_usd": {"star_ilmn_rna_t": 1.25}}),
        encoding="utf-8",
    )

    rep = build_run_report(run_dir)
    assert rep["schema"] == RUN_REPORT_SCHEMA
    assert rep["state"] == "completed"
    assert rep["summary"]["meets_target_wall_clock"] is True
    assert rep["summary"]["total_cost_usd"] == pytest.approx(14.50)
    assert rep["summary"]["total_input_bytes"] == 25 * 1024**3
    assert rep["summary"]["total_output_bytes"] == 18 * 1024**3
    assert rep["summary"]["throughput_gib_per_min"] > 0

    md = render_run_report_markdown(rep)
    assert "# Magnetar Execution Report" in md
    assert "Machines Provisioned" in md
    assert "Tool Choices, Timings & Scheduling Rationale" in md
    assert "parabricks_rna_fq2bam" in md

    html_doc = render_run_report_html(rep)
    assert "<script>" not in html_doc
    assert "Machines Provisioned" in html_doc
    assert "$14.50" in html_doc

    written = write_run_report(run_dir)
    assert all(p.is_file() for p in written.values())

    # CLI `magnetar schedule` with --force-cpu override and --json
    assert magnetar_cli_main([
        "schedule", str(manifest_path),
        "--gcp-project", "openvax-prod",
        "--gcp-zone", "us-east1-b",
        "--target-minutes", "60",
        "--max-machines", "10",
        "--force-cpu", "star_*",
        "--json",
    ]) == 0
    sched_out = json.loads(capsys.readouterr().out)
    assert sched_out["schema"] == SCHEDULE_PLAN_SCHEMA
    dec_map = {d["stage_id"]: d for d in sched_out["stage_decisions"]}
    assert dec_map["star_ilmn_rna_t"]["selected_tool"] == "star"
    assert dec_map["star_ilmn_rna_t"]["acceleration_policy"] == "cpu"

    # CLI `magnetar report` emits valid JSON and Markdown
    assert magnetar_cli_main(["report", str(run_dir), "--json"]) == 0
    rep_out = json.loads(capsys.readouterr().out)
    assert rep_out["run_id"] == "colo-report-01"
    assert rep_out["summary"]["completed_stages"] == len(plan.resolved_workflow.stages)
