# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""CI tests for tool resource declarations, workflow audits, GPU routing guards, overlap, and parity."""

from __future__ import annotations

import threading
import time
from pathlib import Path

import pytest

from magnetar import (
    TOOL_REQUIREMENTS,
    TOOL_TARGETS,
    TOOLS,
    AssayInput,
    BackendRuntimeConfig,
    ClusterResourceCaps,
    ExecutionContext,
    HostJobLease,
    InputAccessSpec,
    PatientManifest,
    Pipeline,
    PipelineInputs,
    ThreadControlSpec,
    ToolRequirementSpec,
    ToolSpec,
    WorkerNodeSpec,
    WorkUnit,
    analyze_command_resources,
    audit_default_preset_runtime_stacks,
    audit_registry_coverage,
    audit_workflow_stages,
    build_native_thread_env,
    build_plan,
    check_host_overlap,
    compare_serial_vs_concurrent_parity,
    compile_manifest_to_workflow,
    get_tool_requirement,
    plan_tool_requirements,
    run_overlapping_pipeline,
    verify_local_input_indexes,
)
from magnetar.registry import STAGE_ONLY_TARGETS
from magnetar.stages import ALL_STAGE_CLASSES
from tests.test_workflow_ir import _igi_multimodal_manifest


# ---------------------------------------------------------------------------
# 1. Registry Coverage & Declaration Invariants
# ---------------------------------------------------------------------------
def test_100_percent_registry_targets_stages_and_helper_coverage():
    report = audit_registry_coverage()
    assert report.ok is True, f"Registry coverage audit failed: {report.findings}"
    assert report.missing_tools == ()
    assert report.mode_mismatches == ()
    assert report.missing_helpers == ()

    expected_registered = (
        set(TOOLS)
        | set(TOOL_TARGETS)
        | set(STAGE_ONLY_TARGETS)
        | {cls().tool for cls in ALL_STAGE_CLASSES}
    )
    assert expected_registered.issubset(set(TOOL_REQUIREMENTS))

    required_helpers_and_ranking = {
        "samtools",
        "bcftools",
        "tabix",
        "bgzip",
        "bedtools",
        "minimap2",
        "bwa-mem2",
        "hiphase",
        "severus",
        "oarfish",
        "pbfusion",
        "deepvariant",
        "deepsomatic",
        "clairs",
        "mutect2",
        "strelka2",
        "parakeet_clonality",
        "pyclone_vi",
        "amber",
        "cobalt",
        "purple",
        "lilac",
        "isovar",
        "topiary",
        "mhcflurry",
        "vaxrank",
        "sleuth",
        "pirlygenes",
        "piscem",
        "piscem-infer",
        "simpleaf",
        "starsolo",
        "cellsnp-lite",
        "skera",
        "lima",
        "isoseq",
        "longcallr",
        "hifiasm",
        "minigraph",
        "minisv",
        "chopper",
        "cramino",
        "modkit",
        "trgt",
        "arriba",
        "star",
        "consensus",
        "k8",
        "gatk",
        "sratoolkit",
    }
    missing_explicit = required_helpers_and_ranking - set(TOOL_REQUIREMENTS)
    assert not missing_explicit, f"Missing helper/ranking requirement specs: {sorted(missing_explicit)}"

    for name, spec in TOOLS.items():
        req = TOOL_REQUIREMENTS[name]
        assert req.operating_mode == spec.operating_mode
        assert req.min_memory_gb <= spec.recommended_ram_gb


def test_ci_fails_if_registry_tool_lacks_requirement_spec_or_mismatches_mode():
    extended = dict(TOOLS)
    extended["unregistered-caller"] = ToolSpec(
        name="unregistered-caller",
        display_name="Unregistered Caller",
        category="somatic_snv_indel",
        produces=("vcf",),
    )
    missing_report = audit_registry_coverage(extended, include_targets=False, include_stage_classes=False)
    assert missing_report.ok is False
    assert missing_report.missing_tools == ("unregistered-caller",)

    mismatched = {
        "minimap2": ToolSpec(
            name="minimap2",
            display_name="Bad GPU minimap2",
            category="dna_alignment",
            produces=("tumor_dna_bam",),
            runtime_profile="gpu",
            recommended_ram_gb=16,
        )
    }
    mismatch_report = audit_registry_coverage(mismatched, include_targets=False, include_stage_classes=False)
    assert mismatch_report.ok is False
    assert mismatch_report.mode_mismatches == ("minimap2",)


def test_default_presets_have_zero_r_perl_or_java_tools():
    findings = audit_default_preset_runtime_stacks()
    assert findings == [], f"Default/auto presets contain R/Perl/Java tools: {findings}"
    # Verify the audit catches a Java/R preset if ever reintroduced
    clinical_findings = audit_default_preset_runtime_stacks(presets=("openvax-clinical",))
    assert any(f.tool_id in ("purple", "lilac") and f.code == "disallowed_default_runtime" for f in clinical_findings)


def test_tool_requirement_spec_invariants_and_conservative_fallbacks():
    with pytest.raises(ValueError, match="cpu_only tool must declare 0 GPUs"):
        ToolRequirementSpec(
            tool_id="bad_cpu",
            implementation="C",
            pinned_version="1.0",
            operating_mode="cpu_only",
            min_cpu=2,
            max_useful_cpu=8,
            min_memory_gb=4,
            min_scratch_gb=4,
            min_gpus=1,
            min_gpu_memory_gb=16,
            thread_control=ThreadControlSpec(),
            safe_scatter_unit="none",
            reduction_unit="none",
            input_access={"in": InputAccessSpec(kind="sequential_stream", supports_streaming=True)},
            overlap_safe=True,
        )

    with pytest.raises(ValueError, match="supports_streaming=True is only valid"):
        InputAccessSpec(kind="random_indexed", required_indexes=(".bai",), supports_streaming=True)

    with pytest.raises(ValueError, match="reduction_unit must be 'none'"):
        ToolRequirementSpec(
            tool_id="bad_scatter",
            implementation="C",
            pinned_version="1.0",
            operating_mode="cpu_only",
            min_cpu=1,
            max_useful_cpu=4,
            min_memory_gb=2,
            min_scratch_gb=2,
            min_gpus=0,
            min_gpu_memory_gb=0,
            thread_control=ThreadControlSpec(),
            safe_scatter_unit="none",
            reduction_unit="vcf_concat_sort",
            input_access={"in": InputAccessSpec(kind="sequential_stream")},
            overlap_safe=True,
        )

    # Unknown tool: strict raises, non-strict returns conservative CPU-only whole-worker fallback
    with pytest.raises(KeyError):
        get_tool_requirement("mystery-binary", strict=True)
    unknown = get_tool_requirement("mystery-binary", strict=False)
    assert unknown.operating_mode == "cpu_only"
    assert unknown.measured is False
    assert unknown.effective_overlap_safe is False
    assert unknown.effective_reservation_scope == "whole_worker"
    assert unknown.effective_memory_headroom_fraction >= 0.25
    assert unknown.effective_min_memory_gb > unknown.min_memory_gb
    assert all(not acc.supports_streaming for acc in unknown.input_access.values())

    # Unmeasured registry tools also enforce conservative defaults & surface warnings in planner
    unmeasured_spec = get_tool_requirement("strelka2")
    assert unmeasured_spec.measured is False
    assert unmeasured_spec.effective_overlap_safe is False
    assert unmeasured_spec.effective_reservation_scope == "whole_worker"
    assert unmeasured_spec.effective_memory_headroom_fraction >= 0.25

    plan_rep = plan_tool_requirements(["strelka2", "mystery-binary"], use_gpu=True)
    assert set(plan_rep.unmeasured_tools) == {"strelka2", "mystery-binary"}
    assert all(d.conservative_fallback for d in plan_rep.decisions)
    assert all(d.reservation_scope == "whole_worker" for d in plan_rep.decisions)
    assert all(d.planned_worker_class == "cpu" for d in plan_rep.decisions)


# ---------------------------------------------------------------------------
# 2. Multi-Modality Workflow Audit, Nested Pipes, Core/Device Propagation & Indexes
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("use_gpu", [False, True])
def test_multimodal_compiled_workflow_audit(use_gpu):
    wf = compile_manifest_to_workflow(
        _igi_multimodal_manifest(),
        runtime=BackendRuntimeConfig(use_gpu=use_gpu),
        include_hifiasm_minisv=True,
        use_parabricks_gpu_rna=use_gpu,
        resolve_patterns=False,
    )
    report = audit_workflow_stages(wf)
    assert report.ok is True
    assert report.unregistered_tools == ()
    assert report.cpu_only_gpu_violations == ()
    assert report.summary["total_stages"] == len(wf.stages)
    if use_gpu:
        assert report.summary["gpu_stages"] > 0
        for st_rep in report.stage_reports:
            if st_rep.effective_operating_mode == "gpu":
                assert st_rep.requirement.operating_mode in ("optional_gpu", "required_gpu")
    else:
        assert report.summary["gpu_stages"] == 0

    planner_rep = plan_tool_requirements(wf)
    assert planner_rep.ok is True
    assert len(planner_rep.decisions) == len(wf.stages)


def test_nested_simultaneous_pipe_threads_and_native_env_capping():
    # Compiled long-read uBAM workflow has a 5-stage simultaneous pipe + sequential index
    manifest = PatientManifest(
        patient_id="UBAM_PIPE",
        genome_build="GRCh38",
        reference_fasta="gs://refs/GRCh38.fa",
        assays=(
            AssayInput(
                assay_id="pb_t",
                platform="pacbio_hifi",
                assay_type="wgs",
                role="tumor",
                ubam="gs://in/t1.ubam",
                additional_ubams=("gs://in/t2.ubam",),
            ),
            AssayInput(
                assay_id="pb_n",
                platform="pacbio_hifi",
                assay_type="wgs",
                role="normal",
                ubam="gs://in/n1.ubam",
            ),
        ),
    )
    wf = compile_manifest_to_workflow(manifest, resolve_patterns=False)
    rep = audit_workflow_stages(wf)
    assert rep.ok is True
    align_rep = next(r for r in rep.stage_reports if r.stage_id == "align_pacbio_hifi_wgs")
    assert align_rep.command_audit.simultaneous_pipe_commands >= 4
    assert align_rep.command_audit.thread_propagation == "command"
    assert align_rep.command_audit.estimated_peak_threads <= align_rep.command_audit.allocated_cpus

    # Downstream severus consumes tumor_bam whose .bai was explicitly declared by align stage
    sv_rep = next(r for r in rep.stage_reports if r.stage_id == "sv_severus_pacbio_hifi_wgs")
    assert ".bai" in sv_rep.declared_input_indexes.get("tumor_bam", ())

    # Oversubscribed simultaneous pipe is rejected with a hard error
    bad_pipe = (
        "samtools fastq -@ 4 {ubam} | minimap2 -t {cpus} {ref} - | samtools sort -@ 4 -o {bam} -"
    )
    bad_audit = analyze_command_resources(
        "bad_pipe",
        "minimap2",
        bad_pipe,
        allocated_cpus=16,
        allocated_gpus=0,
    )
    assert bad_audit.thread_propagation == "oversubscribed"
    assert bad_audit.estimated_peak_threads == 26
    assert any(f.code == "thread_oversubscription" and f.severity == "error" for f in bad_audit.findings)

    # Hardcoded literal thread flag exceeding allocated cores is rejected
    literal_bad = analyze_command_resources(
        "bad_literal",
        "minimap2",
        ("minimap2", "-t", "32", "ref.fa", "reads.fq.gz"),
        allocated_cpus=8,
        allocated_gpus=0,
    )
    assert literal_bad.thread_propagation == "oversubscribed"
    assert any(f.code == "thread_oversubscription" for f in literal_bad.findings)

    # Native thread env caps nested libraries, respects tighter site limits, and hides GPUs from CPU-only tools
    mm_spec = get_tool_requirement("minimap2")
    env = build_native_thread_env(
        16,
        0,
        mm_spec,
        parent_env={"OMP_NUM_THREADS": "4", "OPENBLAS_NUM_THREADS": "64", "CUDA_VISIBLE_DEVICES": "0,1"},
    )
    assert env["OMP_NUM_THREADS"] == "4"  # never raise tighter pre-existing cap
    assert env["OPENBLAS_NUM_THREADS"] == "1"
    assert env["MKL_NUM_THREADS"] == "1"
    assert env["OMP_MAX_ACTIVE_LEVELS"] == "1"
    assert env["RAYON_NUM_THREADS"] == str(16 - mm_spec.thread_control.nested_pipe_threads)
    assert env["CUDA_VISIBLE_DEVICES"] == ""  # CPU-only tool never sees GPUs


def test_gpu_device_propagation_oversubscription_and_scatter_validation():
    # Multi-GPU stage with proper {gpus} flag passes
    ok_gpu = analyze_command_resources(
        "pb_2gpu",
        "parabricks",
        ("pbrun", "fq2bam", "--num-gpus", "{gpus}", "--num-threads", "{cpus}", "--ref", "{ref}"),
        allocated_cpus=32,
        allocated_gpus=2,
    )
    assert ok_gpu.gpu_propagation == "command"
    assert not any(f.severity == "error" for f in ok_gpu.findings)

    # Multi-GPU stage omitting device propagation fails
    missing_gpu_prop = analyze_command_resources(
        "pb_missing",
        "parabricks",
        ("pbrun", "fq2bam", "--num-threads", "{cpus}", "--ref", "{ref}"),
        allocated_cpus=32,
        allocated_gpus=2,
    )
    assert missing_gpu_prop.gpu_propagation == "missing"
    assert any(f.code == "missing_gpu_propagation" and f.severity == "error" for f in missing_gpu_prop.findings)

    # Explicit GPU count exceeding allocated GPUs fails
    over_gpu = analyze_command_resources(
        "pb_over",
        "parabricks",
        ("pbrun", "fq2bam", "--num-gpus", "4", "--num-threads", "{cpus}"),
        allocated_cpus=32,
        allocated_gpus=2,
    )
    assert over_gpu.gpu_propagation == "oversubscribed"
    assert any(f.code == "gpu_oversubscription" and f.severity == "error" for f in over_gpu.findings)

    # Scattering a safe_scatter_unit="none" tool (severus) is flagged as an error
    bad_wf = (
        Pipeline("BAD_SCAT", output_uri="./out")
        .stage(
            "sv_bad",
            tool="severus",
            cpu=8,
            ram_gb=16,
            scatter_by="chromosome",
            scatter_items=("chr1", "chr2"),
            command=("severus", "-t", "{cpus}", "--target-bam", "{tumor_bam}"),
            inputs={"tumor_bam": "tumor.bam"},
        )
        .build()
    )
    rep = audit_workflow_stages(bad_wf)
    assert rep.ok is False
    assert any(f.code == "unsupported_scatter_unit" and f.severity == "error" for f in rep.findings)


def test_local_random_indexed_inputs_and_cram_compatibility(tmp_path):
    bam = tmp_path / "tumor.bam"
    cram = tmp_path / "tumor.cram"
    vcf = tmp_path / "germline.vcf.gz"
    ref = tmp_path / "ref.fa"
    for p in (bam, cram, vcf, ref):
        p.write_bytes(b"synthetic")

    # Missing companion indexes must be flagged
    missing = verify_local_input_indexes(
        "hiphase",
        {"tumor_bam": bam, "germline_vcf": vcf, "ref": ref},
    )
    assert {f.code for f in missing} == {"missing_required_index"}
    assert len(missing) == 3

    # Create companion indexes -> clean pass
    (tmp_path / "tumor.bam.bai").write_bytes(b"BAI")
    (tmp_path / "germline.vcf.gz.tbi").write_bytes(b"TBI")
    (tmp_path / "ref.fa.fai").write_text("chr1\t1000\t6\t50\t51\n", encoding="utf-8")
    assert verify_local_input_indexes("hiphase", {"tumor_bam": bam, "germline_vcf": vcf, "ref": ref}) == []

    # Passing CRAM to BAM-only tool (pbfusion / longcallr) raises cram_unsupported error
    (tmp_path / "tumor.cram.crai").write_bytes(b"CRAI")
    cram_err = verify_local_input_indexes("longcallr", {"aligned_bam": cram, "ref": ref})
    assert any(f.code == "cram_unsupported" and f.severity == "error" for f in cram_err)


# ---------------------------------------------------------------------------
# 3. CPU-Only GPU Routing Hard Guard (Audit, Planner, Matcher & Scheduler)
# ---------------------------------------------------------------------------
def test_workflow_audit_hard_guards_cpu_only_tools_from_gpu_workers():
    bad_wf = (
        Pipeline("CPU_ON_GPU", output_uri="./out", gpu=True)
        .stage(
            "align_cpu_on_gpu",
            tool="minimap2",
            cpu=16,
            ram_gb=24,
            gpu="L4",
            vram_gb=24,
            command=("minimap2", "-t", "{cpus}", "{ref}", "{fq}"),
        )
        .build()
    )
    rep = audit_workflow_stages(bad_wf)
    assert rep.ok is False
    assert rep.cpu_only_gpu_violations == ("align_cpu_on_gpu",)
    assert any(f.code == "cpu_only_on_gpu_worker" and f.severity == "error" for f in rep.findings)

    # Explicit documented override converts error into auditable warning
    overridden = audit_workflow_stages(
        bad_wf,
        allow_cpu_on_gpu_overrides={"align_cpu_on_gpu": "co-located NVMe benchmark verification"},
    )
    assert overridden.ok is True
    assert overridden.cpu_only_gpu_violations == ()
    assert any(f.code == "cpu_only_gpu_override" and f.severity == "warning" for f in overridden.findings)

    # Required-GPU tool without GPU is also rejected
    missing_req_gpu = (
        Pipeline("NO_GPU_PB", output_uri="./out")
        .stage("pb", tool="parabricks", cpu=16, ram_gb=32, command=("pbrun", "fq2bam", "--num-threads", "{cpus}"))
        .build()
    )
    pb_rep = audit_workflow_stages(missing_req_gpu)
    assert pb_rep.ok is False
    assert any(f.code == "missing_required_gpu" and f.severity == "error" for f in pb_rep.findings)


def test_planner_never_silently_routes_cpu_only_stages_to_gpu_workers():
    # Even when user sets use_gpu=True and gpu_type="A100", a purely CPU-only tool list stays on CPU!
    cpu_plan = build_plan(
        PipelineInputs(
            sample="CPU_ONLY_GUARD",
            tumor_dna_fastq_1="gs://b/t_R1.fq.gz",
            tumor_dna_fastq_2="gs://b/t_R2.fq.gz",
            normal_dna_fastq_1="gs://b/n_R1.fq.gz",
            normal_dna_fastq_2="gs://b/n_R2.fq.gz",
            rna_fastq_1="gs://b/rna_R1.fq.gz",
            rna_fastq_2="gs://b/rna_R2.fq.gz",
            use_gpu=True,
            gpu_type="A100",
        ),
        tools=("bwa-mem2", "manta", "piscem"),
        backend="modal",
    )
    assert cpu_plan.runtime_profile == "cpu"
    assert cpu_plan.gpu_type is None
    assert any("enforced CPU-only worker routing" in note for note in cpu_plan.notes)
    decisions = cpu_plan.to_dict()["tool_requirements"]
    assert len(decisions) == 3
    assert all(d["planned_worker_class"] == "cpu" for d in decisions)
    assert all(d["gpu_routing_decision"] == "cpu_only_enforced_over_gpu_flag" for d in decisions)

    # Mixed plan with optional_gpu tool (deepsomatic) + cpu_only tools exposes per-stage routing split
    mixed_plan = build_plan(
        PipelineInputs(
            sample="MIXED_GPU",
            tumor_dna_bam="gs://b/t.bam",
            normal_dna_bam="gs://b/n.bam",
            rna_fastq_1="gs://b/rna_R1.fq.gz",
            use_gpu=True,
            gpu_type="L4",
        ),
        tools=("deepsomatic", "manta", "piscem"),
        backend="gcp",
    )
    assert mixed_plan.runtime_profile == "gpu"
    assert mixed_plan.gpu_type == "L4"
    by_tool = {d["tool_id"]: d for d in mixed_plan.requirement_decisions}
    assert by_tool["deepsomatic"]["planned_worker_class"] == "gpu"
    assert by_tool["manta"]["planned_worker_class"] == "cpu"
    assert by_tool["piscem"]["planned_worker_class"] == "cpu"


def test_matching_rejects_cpu_only_tool_on_gpu_worker_and_exposes_metadata(tmp_path):
    inv = pytest.importorskip("runplz.inventory")
    from magnetar.matching import match_workflow

    wf = (
        Pipeline("guard", output_uri=str(tmp_path))
        .stage("cpu_bad_gpu", tool="minimap2", cpu=16, ram_gb=32, gpu="H100", command=("minimap2", "-t", "{cpus}"))
        .stage("pb_no_gpu", tool="parabricks", cpu=16, ram_gb=32, command=("pbrun", "fq2bam"))
        .stage("ds_ok", tool="deepsomatic", cpu=16, ram_gb=32, gpu="H100", command=("run_deepsomatic",))
        .build()
    )
    scope = inv.Scope("gcp", "demo", "us-central1", ("us-central1-a",))
    catalog = {
        **scope.observation("catalog", 600),
        "status": "observed",
        "provisioning": "flex_start",
        "worker_lifetime_seconds": 14400,
        "machines": ["a3-highgpu-2g"],
        "offerings": [
            {
                "zone": "us-central1-a",
                "machine": "a3-highgpu-2g",
                "vcpus": 52,
                "memory_gb": 468,
                "gpu_bundled": True,
                "gpu": "H100",
                "gpu_count": 2,
                "gpu_memory_gb": 80,
            }
        ],
    }
    report = match_workflow(wf, [catalog], home="gcp/us-central1")
    assert report["cpu_bad_gpu"]["matches"] == []
    assert any("CPU-only tool refused GPU worker placement" in e["reason"] for e in report["cpu_bad_gpu"]["excluded"])
    assert report["cpu_bad_gpu"]["operating_mode"] == "cpu_only"

    assert report["pb_no_gpu"]["matches"] == []
    assert any("required-GPU tool lacks GPU resource request" in e["reason"] for e in report["pb_no_gpu"]["excluded"])

    assert len(report["ds_ok"]["matches"]) == 1
    assert report["ds_ok"]["operating_mode"] == "optional_gpu"
    assert report["ds_ok"]["reservation_scope"] == "device_overlap"


def test_scheduler_refuses_cpu_only_work_on_gpu_only_pool():
    gpu_only = WorkerNodeSpec("gpu-0", cpus=32, memory_gb=128, scratch_gb=500, gpus=2, gpu_memory_gb=24, hourly_usd=4.0)
    unit = WorkUnit(
        unit_id="sv",
        stage_id="sv",
        tool_id="severus",
        phase="compute",
        cpus=8,
        memory_gb=16,
        fn=lambda ctx: "should_not_run",
    )
    with pytest.raises(ValueError, match="CPU-only tool 'severus'"):
        run_overlapping_pipeline([unit], workers=[gpu_only])


# ---------------------------------------------------------------------------
# 4. Host Overlap, Whole-Worker vs Device-Level Reservations & Memory Headroom
# ---------------------------------------------------------------------------
def test_whole_worker_vs_device_overlap_and_memory_headroom():
    cpu_host = WorkerNodeSpec("cpu-0", cpus=32, memory_gb=64, scratch_gb=400, gpus=0, max_transfers=2)

    # 1. Whole-worker reservation (hifiasm) excludes all concurrent overlap
    whole_lease = HostJobLease(
        unit_id="asm",
        tool_id="hifiasm",
        phase="compute",
        cpus=16,
        memory_gb=32,
        scratch_gb=100,
        gpus=0,
        gpu_device_ids=(),
        transfers=0,
        reservation_scope="whole_worker",
        memory_headroom_fraction=0.25,
    )
    blocked_by_whole = check_host_overlap(cpu_host, [whole_lease], "cramino", phase="verify", cpus=2, memory_gb=2)
    assert blocked_by_whole.allowed is False
    assert blocked_by_whole.blocked_by == ("whole_worker_reservation",)

    # 2. Device-level overlap preserves memory headroom (20% of 64 GiB = 12.8 GiB -> ceiling 51.2 GiB)
    overlap_lease = HostJobLease(
        unit_id="aln",
        tool_id="minimap2",
        phase="compute",
        cpus=16,
        memory_gb=40,
        scratch_gb=80,
        gpus=0,
        gpu_device_ids=(),
        transfers=0,
        reservation_scope="device_overlap",
        memory_headroom_fraction=0.20,
    )
    # 40 + 16 = 56 GiB > 51.2 GiB overlap ceiling -> blocked to preserve headroom!
    headroom_blocked = check_host_overlap(cpu_host, [overlap_lease], "severus", phase="compute", cpus=8, memory_gb=16)
    assert headroom_blocked.allowed is False
    assert "memory_headroom" in headroom_blocked.blocked_by
    assert headroom_blocked.required_headroom_gb == pytest.approx(12.8)

    # 40 + 8 = 48 GiB <= 51.2 GiB overlap ceiling -> admitted!
    headroom_ok = check_host_overlap(cpu_host, [overlap_lease], "cramino", phase="verify", cpus=4, memory_gb=8)
    assert headroom_ok.allowed is True
    assert headroom_ok.reservation_scope == "device_overlap"

    # 3. Sole job on idle host can use up to full static host memory (60 <= 64)
    sole_ok = check_host_overlap(cpu_host, [], "minimap2", phase="compute", cpus=16, memory_gb=60)
    assert sole_ok.allowed is True

    # 4. Candidate requiring whole_worker (or unmeasured tool like savana) waits for active overlap to drain
    unmeasured_wait = check_host_overlap(cpu_host, [overlap_lease], "savana", phase="compute", cpus=4, memory_gb=8)
    assert unmeasured_wait.allowed is False
    assert unmeasured_wait.blocked_by == ("whole_worker_reservation",)

    # 5. CPU-only tool refused on GPU worker even with 0 GPUs requested unless explicitly overridden
    gpu_host = WorkerNodeSpec("gpu-0", cpus=32, memory_gb=128, scratch_gb=400, gpus=1, gpu_memory_gb=24)
    refused = check_host_overlap(gpu_host, [], "cramino", phase="verify", cpus=2, memory_gb=2)
    assert refused.allowed is False
    assert refused.blocked_by == ("cpu_only_on_gpu_worker",)
    allowed_override = check_host_overlap(
        gpu_host,
        [],
        "cramino",
        phase="verify",
        cpus=2,
        memory_gb=2,
        allow_gpu_override_reason="local input verification on GPU worker",
    )
    assert allowed_override.allowed is True


def test_overlapping_prep_io_verify_compute_and_cross_worker_caps():
    cpu_host = WorkerNodeSpec("cpu-0", cpus=16, memory_gb=64, scratch_gb=300, gpus=0, hourly_usd=1.2, max_transfers=2)
    gpu_host = WorkerNodeSpec(
        "gpu-0", cpus=16, memory_gb=64, scratch_gb=300, gpus=1, gpu_memory_gb=24, gpu_model="L4", hourly_usd=3.6
    )
    caps = ClusterResourceCaps(max_workers=3, max_cpus=16, max_gpus=1, max_memory_gb=48, max_transfers=1)

    lock = threading.Lock()
    active_cpus = 0
    active_mem = 0
    active_transfers = 0
    peak_cpus = 0
    peak_mem = 0
    peak_transfers = 0
    overlap_barrier = threading.Barrier(2, timeout=3.0)

    def make_work(tag: str, *, barrier: bool = False, delay: float = 0.04, transfers: int = 0):
        def _run(ctx: ExecutionContext) -> str:
            nonlocal active_cpus, active_mem, active_transfers, peak_cpus, peak_mem, peak_transfers
            with lock:
                active_cpus += ctx.allocated_cpus
                active_mem += ctx.allocated_memory_gb
                active_transfers += transfers
                peak_cpus = max(peak_cpus, active_cpus)
                peak_mem = max(peak_mem, active_mem)
                peak_transfers = max(peak_transfers, active_transfers)
            try:
                if barrier:
                    overlap_barrier.wait()
                time.sleep(delay)
                return f"{tag}:{ctx.worker_id}:gpu={ctx.using_gpu}"
            finally:
                with lock:
                    active_cpus -= ctx.allocated_cpus
                    active_mem -= ctx.allocated_memory_gb
                    active_transfers -= transfers

        return _run

    units = [
        WorkUnit(
            unit_id="io_a",
            stage_id="io_a",
            tool_id="preflight",
            phase="io",
            cpus=2,
            memory_gb=4,
            scratch_gb=5,
            transfers=1,
            bytes_processed=10 * 1024 * 1024,
            fn=make_work("io_a", barrier=True, transfers=1),
        ),
        WorkUnit(
            unit_id="io_b",
            stage_id="io_b",
            tool_id="preflight",
            phase="io",
            cpus=2,
            memory_gb=4,
            scratch_gb=5,
            transfers=1,
            bytes_processed=10 * 1024 * 1024,
            fn=make_work("io_b", delay=0.03, transfers=1),
        ),
        WorkUnit(
            unit_id="gpu_call",
            stage_id="gpu_call",
            tool_id="deepsomatic",
            phase="compute",
            cpus=8,
            memory_gb=24,
            scratch_gb=20,
            gpus=1,
            gpu_memory_gb=16,
            items_processed=500,
            fn=make_work("gpu_call", barrier=True),
        ),
        WorkUnit(
            unit_id="verify_qc",
            stage_id="verify_qc",
            tool_id="cramino",
            phase="verify",
            cpus=2,
            memory_gb=4,
            scratch_gb=2,
            fn=make_work("verify_qc", delay=0.03),
        ),
        WorkUnit(
            unit_id="prep_ref",
            stage_id="prep_ref",
            tool_id="samtools",
            phase="prep",
            cpus=2,
            memory_gb=4,
            scratch_gb=5,
            fn=make_work("prep_ref", delay=0.03),
        ),
    ]

    report = run_overlapping_pipeline(units, workers=[cpu_host, gpu_host], caps=caps)
    assert report.ok is True
    assert peak_cpus <= 16
    assert peak_mem <= 48
    assert peak_transfers <= 1  # global transfer_cap enforced!
    assert report.max_concurrent_units >= 2
    assert ("compute", "io") in report.overlapped_phases
    assert report.backpressure_events >= 1
    assert "transfer_cap" in report.idle_reasons
    # CPU-only units ran exclusively on cpu-0; GPU unit ran on gpu-0
    assert report.stage_metrics["gpu_call"].worker_id == "gpu-0"
    assert report.stage_metrics["gpu_call"].using_gpu is True
    for uid in ("io_a", "io_b", "verify_qc", "prep_ref"):
        assert report.stage_metrics[uid].worker_id == "cpu-0"
        assert report.stage_metrics[uid].using_gpu is False


# ---------------------------------------------------------------------------
# 5. Serial vs Concurrent Parity, Degraded Resources, Missing GPUs, Failure & Retry Safety
# ---------------------------------------------------------------------------
def test_serial_baseline_vs_concurrent_output_parity_and_efficiency(tmp_path):
    cpu_host = WorkerNodeSpec("cpu-0", cpus=16, memory_gb=64, scratch_gb=200, gpus=0, hourly_usd=1.0)
    gpu_host = WorkerNodeSpec(
        "gpu-0", cpus=16, memory_gb=64, scratch_gb=200, gpus=1, gpu_memory_gb=24, gpu_model="L4", hourly_usd=3.0
    )

    def build_synthetic_units(out_dir: Path) -> list[WorkUnit]:
        out_dir.mkdir(parents=True, exist_ok=True)

        def write_stage(name: str, payload: str, delay: float):
            def _fn(ctx: ExecutionContext) -> str:
                time.sleep(delay)
                assert ctx.staging_dir is not None
                (ctx.staging_dir / name).write_text(payload, encoding="utf-8")
                return payload

            return _fn

        def consensus_fn(ctx: ExecutionContext) -> str:
            time.sleep(0.02)
            snv = (out_dir / "somatic.vcf").read_text(encoding="utf-8")
            expr = (out_dir / "gene_expr.tsv").read_text(encoding="utf-8")
            combined = f"{snv}\n---\n{expr}\n"
            assert ctx.staging_dir is not None
            (ctx.staging_dir / "consensus.txt").write_text(combined, encoding="utf-8")
            return combined

        return [
            WorkUnit(
                unit_id="prep_idx",
                stage_id="prep_idx",
                tool_id="samtools",
                phase="prep",
                cpus=2,
                memory_gb=4,
                scratch_gb=2,
                bytes_processed=2 * 1024 * 1024,
                output_path=out_dir / "ref.fai",
                fn=write_stage("ref.fai", "chr1\t1000\t6\t50\t51\n", 0.04),
            ),
            WorkUnit(
                unit_id="verify_bam",
                stage_id="verify_bam",
                tool_id="cramino",
                phase="verify",
                cpus=2,
                memory_gb=4,
                scratch_gb=2,
                bytes_processed=4 * 1024 * 1024,
                output_path=out_dir / "qc.txt",
                fn=write_stage("qc.txt", "n50=18000\tyield_gb=35.0\n", 0.04),
            ),
            WorkUnit(
                unit_id="quant_rna",
                stage_id="quant_rna",
                tool_id="piscem",
                phase="compute",
                depends_on=("prep_idx",),
                cpus=4,
                memory_gb=6,
                scratch_gb=5,
                bytes_processed=8 * 1024 * 1024,
                items_processed=100,
                output_path=out_dir / "gene_expr.tsv",
                fn=write_stage("gene_expr.tsv", "TP53\t42.5\nBRAF\t18.2\n", 0.07),
            ),
            WorkUnit(
                unit_id="call_snv",
                stage_id="call_snv",
                tool_id="deepsomatic",
                phase="compute",
                depends_on=("prep_idx",),
                cpus=8,
                memory_gb=24,
                scratch_gb=10,
                gpus=1,
                gpu_memory_gb=16,
                bytes_processed=16 * 1024 * 1024,
                items_processed=250,
                output_path=out_dir / "somatic.vcf",
                fn=write_stage("somatic.vcf", "chr7\t140753336\t.\tA\tT\t.\tPASS\tVAF=0.45\n", 0.08),
            ),
            WorkUnit(
                unit_id="consensus",
                stage_id="consensus",
                tool_id="consensus",
                phase="compute",
                depends_on=("quant_rna", "call_snv", "verify_bam"),
                cpus=2,
                memory_gb=4,
                scratch_gb=2,
                output_path=out_dir / "consensus.txt",
                fn=consensus_fn,
            ),
        ]

    serial = run_overlapping_pipeline(
        build_synthetic_units(tmp_path / "serial"),
        workers=[cpu_host, gpu_host],
        staging_root=tmp_path / "stage_serial",
        serial_baseline=True,
    )
    concurrent = run_overlapping_pipeline(
        build_synthetic_units(tmp_path / "concurrent"),
        workers=[cpu_host, gpu_host],
        staging_root=tmp_path / "stage_concurrent",
        serial_baseline=False,
    )

    parity = compare_serial_vs_concurrent_parity(serial, concurrent)
    assert parity.parity_ok is True
    assert parity.mismatched_outputs == ()
    assert parity.missing_outputs == ()
    assert len(parity.checked_keys) == 5
    assert serial.max_concurrent_units == 1
    assert concurrent.max_concurrent_units >= 2
    assert parity.speedup_ratio > 1.15
    assert concurrent.throughput_units_per_sec > serial.throughput_units_per_sec
    assert concurrent.gpu_busy_seconds > 0.0
    assert concurrent.gpu_utilization_ratio > 0.0
    assert concurrent.cpu_utilization_ratio > 0.0
    assert concurrent.memory_high_water_gb >= 24.0
    assert concurrent.total_cost_usd > 0.0


def test_missing_gpus_optional_degrades_to_cpu_and_required_fails_fast():
    cpu_host = WorkerNodeSpec("cpu-0", cpus=16, memory_gb=64, scratch_gb=200, gpus=0, hourly_usd=1.0)
    broken_gpu_host = WorkerNodeSpec("gpu-0", cpus=16, memory_gb=64, scratch_gb=200, gpus=1, gpu_memory_gb=24, hourly_usd=3.0)

    # 1. optional_gpu (deepsomatic) degrades cleanly to CPU when all GPUs report unhealthy/missing
    opt_unit = WorkUnit(
        unit_id="ds_opt",
        stage_id="ds_opt",
        tool_id="deepsomatic",
        phase="compute",
        cpus=8,
        memory_gb=24,
        scratch_gb=10,
        fn=lambda ctx: f"ran_on={ctx.worker_id},gpu={ctx.using_gpu},degraded={ctx.degraded_from_gpu},cuda={ctx.env['CUDA_VISIBLE_DEVICES']!r}",
    )
    opt_report = run_overlapping_pipeline(
        [opt_unit],
        workers=[cpu_host, broken_gpu_host],
        observe_host=lambda wid: {"healthy_gpu_ids": []} if wid == "gpu-0" else {},
    )
    assert opt_report.ok is True
    m = opt_report.stage_metrics["ds_opt"]
    assert m.worker_id == "cpu-0"
    assert m.using_gpu is False
    assert m.degraded_from_gpu is True
    assert "missing_gpu_cpu_fallback" in m.idle_reasons
    assert opt_report.outputs["ds_opt"] == "ran_on=cpu-0,gpu=False,degraded=True,cuda=''"

    # 2. required_gpu (parabricks) fails fast on CPU-only pool and skips downstream dependent
    req_units = [
        WorkUnit(unit_id="pb_align", stage_id="pb_align", tool_id="parabricks", phase="compute", fn=lambda ctx: "never"),
        WorkUnit(
            unit_id="post_qc",
            stage_id="post_qc",
            tool_id="cramino",
            phase="verify",
            depends_on=("pb_align",),
            fn=lambda ctx: "never",
        ),
    ]
    req_report = run_overlapping_pipeline(req_units, workers=[cpu_host])
    assert req_report.ok is False
    assert req_report.failed_units == ("pb_align",)
    assert req_report.skipped_units == ("post_qc",)
    assert "missing_required_gpu" in req_report.idle_reasons
    assert req_report.stage_metrics["post_qc"].status == "skipped_upstream_failed"


def test_degraded_host_resources_backpressure_recovery_and_stall():
    cpu_host = WorkerNodeSpec("cpu-0", cpus=16, memory_gb=64, scratch_gb=200, gpus=0)

    # Transient RAM pressure triggers backpressure and then recovers cleanly
    polls = {"n": 0}

    def recovering_obs(_wid: str) -> dict[str, float]:
        polls["n"] += 1
        return {"free_memory_gb": 4.0 if polls["n"] <= 2 else 64.0}

    unit = WorkUnit(
        unit_id="aln",
        stage_id="aln",
        tool_id="minimap2",
        phase="compute",
        cpus=4,
        memory_gb=16,
        scratch_gb=10,
        fn=lambda ctx: "recovered_ok",
    )
    rec_report = run_overlapping_pipeline(
        [unit],
        workers=[cpu_host],
        observe_host=recovering_obs,
        poll_interval_s=0.005,
        stall_timeout_s=1.0,
    )
    assert rec_report.ok is True
    assert rec_report.backpressure_events >= 1
    assert "degraded_host_ram" in rec_report.idle_reasons

    # Persistent RAM pressure stalls cleanly without overcommitting
    stall_report = run_overlapping_pipeline(
        [unit],
        workers=[cpu_host],
        observe_host=lambda _wid: {"free_memory_gb": 2.0},
        poll_interval_s=0.005,
        stall_timeout_s=0.03,
    )
    assert stall_report.ok is False
    assert stall_report.failed_units == ("aln",)
    assert "degraded_host_ram" in stall_report.idle_reasons
    assert "resource_stall_timeout" in stall_report.idle_reasons


def test_failed_upstream_drains_siblings_and_retry_safety_matches_baseline(tmp_path):
    cpu_host = WorkerNodeSpec("cpu-0", cpus=16, memory_gb=64, scratch_gb=200, gpus=0)

    # 1. Upstream failure drains active sibling and skips downstream child
    sibling_finished = threading.Event()

    def failing_upstream(_ctx: ExecutionContext) -> str:
        time.sleep(0.01)
        raise RuntimeError("upstream_boom")

    def slow_sibling(_ctx: ExecutionContext) -> str:
        time.sleep(0.05)
        sibling_finished.set()
        return "sibling_done"

    fail_units = [
        WorkUnit(unit_id="up", stage_id="up", tool_id="minimap2", phase="compute", cpus=4, memory_gb=16, fn=failing_upstream),
        WorkUnit(
            unit_id="down",
            stage_id="down",
            tool_id="severus",
            phase="compute",
            cpus=4,
            memory_gb=16,
            depends_on=("up",),
            fn=lambda ctx: "must_not_run",
        ),
        WorkUnit(unit_id="sib", stage_id="sib", tool_id="cramino", phase="verify", cpus=2, memory_gb=4, fn=slow_sibling),
    ]
    fail_report = run_overlapping_pipeline(fail_units, workers=[cpu_host])
    assert fail_report.ok is False
    assert sibling_finished.is_set()
    assert fail_report.stage_metrics["sib"].status == "completed"
    assert fail_report.failed_units == ("up",)
    assert fail_report.skipped_units == ("down",)
    assert fail_report.stage_metrics["down"].status == "skipped_upstream_failed"

    # 2. Retry safety: corrupt partial output from attempt 1 is discarded; attempt 2 matches clean baseline
    clean_out = tmp_path / "clean" / "calls.vcf"
    retry_out = tmp_path / "retry" / "calls.vcf"
    attempts_seen: list[int] = []

    def flaky_caller(ctx: ExecutionContext) -> str:
        attempts_seen.append(ctx.attempt)
        assert ctx.staging_dir is not None
        staged = ctx.staging_dir / "calls.vcf"
        if ctx.attempt == 1:
            staged.write_text("CORRUPT_TRUNCATED_PARTIAL", encoding="utf-8")
            raise RuntimeError("transient worker I/O error")
        clean_text = "##fileformat=VCFv4.2\nchr1\t100\t.\tC\tG\t.\tPASS\t.\n"
        staged.write_text(clean_text, encoding="utf-8")
        return clean_text

    def clean_caller(ctx: ExecutionContext) -> str:
        assert ctx.staging_dir is not None
        clean_text = "##fileformat=VCFv4.2\nchr1\t100\t.\tC\tG\t.\tPASS\t.\n"
        (ctx.staging_dir / "calls.vcf").write_text(clean_text, encoding="utf-8")
        return clean_text

    clean_rep = run_overlapping_pipeline(
        [
            WorkUnit(
                unit_id="call",
                stage_id="call",
                tool_id="mutect2",
                phase="compute",
                cpus=4,
                memory_gb=16,
                prefer_gpu=False,
                output_path=clean_out,
                fn=clean_caller,
            )
        ],
        workers=[cpu_host],
        staging_root=tmp_path / "st_clean",
        serial_baseline=True,
    )
    retry_rep = run_overlapping_pipeline(
        [
            WorkUnit(
                unit_id="call",
                stage_id="call",
                tool_id="mutect2",
                phase="compute",
                cpus=4,
                memory_gb=16,
                prefer_gpu=False,
                retries=1,
                output_path=retry_out,
                fn=flaky_caller,
            )
        ],
        workers=[cpu_host],
        staging_root=tmp_path / "st_retry",
    )
    assert attempts_seen == [1, 2]
    assert retry_rep.ok is True
    assert retry_rep.stage_metrics["call"].attempts == 2
    assert "retry" in retry_rep.idle_reasons
    assert retry_out.read_text(encoding="utf-8") == clean_out.read_text(encoding="utf-8")
    assert "CORRUPT" not in retry_out.read_text(encoding="utf-8")
    assert compare_serial_vs_concurrent_parity(clean_rep, retry_rep).parity_ok is True
