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

"""Tests for event-driven --max-machines scheduling (#224), verified sharding (#225), and execution parity (#230)."""

from __future__ import annotations

import ast
import json
from dataclasses import replace
from pathlib import Path

import pytest

from magnetar.cli import main as cli_main
from magnetar.handoff import external_files, plan_handoff
from magnetar.scheduler import (
    SchedulerPolicy,
    apply_verified_genomic_sharding,
    balance_chromosomes_into_shards,
    emit_scheduled_workflow,
    plan_autonomous_schedule,
)
from magnetar.submission import submission_command, worker_workflow
from magnetar.workflow import (
    BackendRuntimeConfig,
    ResourceProfile,
    StageImplementation,
    StageSpec,
    WorkflowSpec,
    compile_manifest_to_workflow,
    load_workflow_spec,
)

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def _make_stage(stage_id: str, duration_s: float, *, deps: tuple[str, ...] = (), tool: str = "custom") -> StageSpec:
    return StageSpec(
        stage_id=stage_id,
        tool=tool,
        container_image="ghcr.io/openvax/magnetar:test",
        resources=ResourceProfile(min_cpu=4, min_memory_gb=8, timeout_seconds=3600),
        depends_on=deps,
        inputs={},
        outputs={"out": f"{stage_id}/out.txt"},
        shell="echo ok > {out}",
        implementations=(
            StageImplementation(
                impl_id=f"{stage_id}_cpu",
                tool=tool,
                container_image="ghcr.io/openvax/magnetar:test",
                resources=ResourceProfile(min_cpu=4, min_memory_gb=8, timeout_seconds=3600),
                accelerator_mode="cpu",
                canonical=True,
                output_semantics="test",
                shell="echo ok > {out}",
                outputs={"out": f"{stage_id}/out.txt"},
                estimated_duration_s=duration_s,
            ),
        ),
    )


def test_event_driven_scheduler_honors_max_machines_and_avoids_barrier_inflation() -> None:
    """#224: Width-8 DAG on 1 machine serializes with full cost; 2 machines avoid wave barrier inflation."""
    # Width-8 parallel DAG followed by a vaxrank sink
    width8_stages = tuple(_make_stage(f"w{i}", 300.0) for i in range(1, 9)) + (
        _make_stage("vaxrank_design", 120.0, deps=tuple(f"w{i}" for i in range(1, 9)), tool="vaxrank"),
    )
    wf8 = WorkflowSpec(name="width8", patient_id="PT8", output_uri="/tmp/out8", stages=width8_stages)
    plan1 = plan_autonomous_schedule(
        wf8,
        SchedulerPolicy(max_concurrent_machines=1, target_wall_clock_s=7200.0, budget_limit_usd=500.0),
    )
    assert plan1.peak_concurrent_machines == 1
    assert plan1.estimated_wall_clock_s == pytest.approx(sum(d.estimated_duration_s for d in plan1.stage_decisions), abs=1.0)
    assert plan1.estimated_total_usd == pytest.approx(sum(d.estimated_cost_usd for d in plan1.stage_decisions), rel=1e-4)
    assert plan1.scope_complete is True
    assert plan1.feasible is True
    assert plan1.verdict == "MET"

    # Asymmetric DAG on 2 machines: long_parent (600s) + short_parent (100s) -> child_of_short (200s) -> vaxrank (60s).
    # Event-driven schedule runs child_of_short immediately at t=100s+overhead alongside long_parent!
    asym = WorkflowSpec(
        name="asym",
        patient_id="PTA",
        output_uri="/tmp/outa",
        stages=(
            _make_stage("long_parent", 600.0),
            _make_stage("short_parent", 100.0),
            _make_stage("child_of_short", 200.0, deps=("short_parent",)),
            _make_stage("vaxrank_final", 60.0, deps=("long_parent", "child_of_short"), tool="vaxrank"),
        ),
    )
    plan2 = plan_autonomous_schedule(
        asym,
        SchedulerPolicy(max_concurrent_machines=2, target_wall_clock_s=3600.0, boot_and_staging_overhead_s=0.0),
    )
    assert plan2.peak_concurrent_machines == 2
    # child_of_short must start at end of short_parent, BEFORE long_parent finishes!
    assert plan2.stage_timelines["child_of_short"]["start_s"] == pytest.approx(
        plan2.stage_timelines["short_parent"]["end_s"], abs=0.5
    )
    assert plan2.stage_timelines["child_of_short"]["end_s"] < plan2.stage_timelines["long_parent"]["end_s"]
    assert plan2.estimated_wall_clock_s < (
        plan2.stage_timelines["long_parent"]["duration_s"]
        + plan2.stage_timelines["child_of_short"]["duration_s"]
        + plan2.stage_timelines["vaxrank_final"]["duration_s"]
    )


def test_scheduler_checks_budget_cpu_only_and_partial_scope_honestly() -> None:
    """#224: Unaffordable budget, CPU-only policy, and incomplete assembly-only scope never claim MET."""
    wf = compile_manifest_to_workflow(
        EXAMPLES / "pacbio_wgs_kinnex.yaml",
        runtime=BackendRuntimeConfig(backend="gcp", use_gpu=True, gcp_project="demo", gcp_zone="us-east1-b"),
    )

    # 1. Incomplete scope (ends in assemble_vaxrank, excludes Vaxrank design & verified delivery)
    partial = plan_autonomous_schedule(
        wf,
        SchedulerPolicy(max_concurrent_machines=12, target_wall_clock_s=7200.0, budget_limit_usd=500.0),
    )
    assert partial.scope_complete is False
    assert partial.scope_gaps
    assert partial.feasible is False
    assert partial.verdict == "PARTIAL_SCOPE"

    # 2. Unaffordable budget checked independently of wall-clock time
    over_budget = plan_autonomous_schedule(
        wf,
        SchedulerPolicy(max_concurrent_machines=12, target_wall_clock_s=7200.0, budget_limit_usd=0.05),
    )
    assert over_budget.meets_budget is False
    assert over_budget.feasible is False
    assert over_budget.verdict in ("EXCEEDED_BUDGET", "INFEASIBLE")

    # 3. CPU-only policy emits zero GPU stages
    cpu_only = plan_autonomous_schedule(
        wf,
        SchedulerPolicy(
            max_concurrent_machines=4,
            target_wall_clock_s=72000.0,
            budget_limit_usd=500.0,
            stage_acceleration={"*": "cpu"},
        ),
    )
    assert all(d.accelerator_mode == "cpu" for d in cpu_only.stage_decisions)
    assert cpu_only.peak_concurrent_machines <= 4


def test_verified_genomic_sharding_produces_disjoint_regions_unique_outputs_and_real_gather() -> None:
    """#225: Verified sharding partitions chromosomes disjointly with unique outputs and deterministic gather."""
    wf = compile_manifest_to_workflow(
        EXAMPLES / "pacbio_wgs_kinnex.yaml",
        run_name="shardcheck",
        runtime=BackendRuntimeConfig(
            backend="gcp",
            use_gpu=True,
            gcp_project="demo",
            gcp_zone="us-east1-b",
            handoff_root="gs://demo-bucket/handoff",
        ),
    )
    snv_stage = next(s for s in wf.stages if s.tool == "deepsomatic")
    aln_stage = next(s for s in wf.stages if s.tool == "minimap2")

    # Refuse unsupported stage cleanly
    with pytest.raises(ValueError, match="Refusing to shard"):
        apply_verified_genomic_sharding(wf, aln_stage.stage_id, num_shards=4)

    # Disjoint chromosome balance check
    bins = balance_chromosomes_into_shards(6, genome_build="GRCh38")
    flat = [c for b in bins for c in b]
    assert len(bins) == 6
    assert len(flat) == len(set(flat)) == 24

    # Apply verified 6-way sharding on DeepSomatic
    sharded = apply_verified_genomic_sharding(wf, snv_stage.stage_id, num_shards=6)
    shard_stages = [s for s in sharded.stages if s.stage_id.startswith(f"{snv_stage.stage_id}_shard_")]
    gather_stage = sharded.stage_map()[snv_stage.stage_id]
    assert len(shard_stages) == 6
    assert gather_stage.tool == "bcftools_gather"
    assert set(gather_stage.depends_on) == {s.stage_id for s in shard_stages}
    assert gather_stage.outputs == snv_stage.outputs

    # Every shard has unique output and disjoint --regions covering all 24 GRCh38 contigs
    seen_outs: set[str] = set()
    seen_chroms: list[str] = []
    for sh in shard_stages:
        out_val = sh.outputs["somatic_vcf"]
        assert out_val not in seen_outs
        seen_outs.add(out_val)
        cmd_text = sh.shell or " ".join(sh.command_template)
        assert "--regions=" in cmd_text
        seen_chroms.extend(str(sh.params["regions"]).split())
    assert len(seen_chroms) == len(set(seen_chroms)) == 24

    # Handoff & submission checks MUST pass cleanly with zero duplicate-producer errors!
    plan_handoff({s.stage_id: s.to_dict() for s in sharded.stages}, "/check", "check")
    worker_wf = worker_workflow(sharded)
    ext_meta = {
        uri: {"size": 1024, "etag": "test"}
        for s in worker_wf.stages
        for _, uri in external_files(s.to_dict())
    }
    verified_wf = replace(worker_wf, metadata={**worker_wf.metadata, "external_inputs": ext_meta})
    cmd = submission_command(verified_wf, Path("/tmp/driver.py"), None)
    assert cmd[0] == "runplz"

    # Opt-in scheduler sharding cuts the DeepSomatic stage end time on GPU and slashes overall makespan when critical (CPU)
    unsharded_plan = plan_autonomous_schedule(
        wf, SchedulerPolicy(max_concurrent_machines=12, target_wall_clock_s=3600.0, auto_shard_verified_stages=False)
    )
    sharded_plan = plan_autonomous_schedule(
        wf,
        SchedulerPolicy(
            max_concurrent_machines=12,
            target_wall_clock_s=3600.0,
            auto_shard_verified_stages=True,
            max_shards_per_stage=6,
        ),
    )
    assert sharded_plan.stage_timelines[snv_stage.stage_id]["end_s"] < unsharded_plan.stage_timelines[snv_stage.stage_id]["end_s"]
    assert sharded_plan.peak_concurrent_machines <= 12
    # Every scheduled allocation has count == 1 (real disjoint stages, never fake multiplied counts)
    assert all(a.count == 1 for a in sharded_plan.machine_allocations)
    plan_handoff(
        {s.stage_id: s.to_dict() for s in sharded_plan.resolved_workflow.stages},
        "/check",
        "check",
    )
    # When DeepSomatic sits on the critical path (CPU-only), verified sharding reduces total workflow makespan.
    unsharded_cpu = plan_autonomous_schedule(
        wf,
        SchedulerPolicy(
            max_concurrent_machines=12,
            target_wall_clock_s=72000.0,
            stage_acceleration={"*": "cpu"},
            auto_shard_verified_stages=False,
        ),
    )
    sharded_cpu = plan_autonomous_schedule(
        wf,
        SchedulerPolicy(
            max_concurrent_machines=12,
            target_wall_clock_s=72000.0,
            stage_acceleration={"*": "cpu"},
            auto_shard_verified_stages=True,
            max_shards_per_stage=6,
        ),
    )
    assert sharded_cpu.estimated_wall_clock_s < unsharded_cpu.estimated_wall_clock_s


def test_emit_scheduled_workflow_and_cli_schedule_execution_parity(tmp_path: Path, capsys) -> None:
    """#230: Reviewed SchedulePlan emits the exact workflow_spec.json and runnable runplz driver with limits."""
    out_dir = tmp_path / "sched_run"
    rc = cli_main(
        [
            "schedule",
            str(EXAMPLES / "pacbio_wgs_kinnex.yaml"),
            "--max-machines",
            "4",
            "--shard-verified",
            "--emit-driver",
            "--out-dir",
            str(out_dir),
            "--json",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["summary"]["peak_concurrent_machines"] <= 4
    assert payload["summary"]["scope_complete"] is False
    assert payload["summary"]["verdict"] != "MET"
    assert "emitted_artifacts" in payload

    spec_path = Path(payload["emitted_artifacts"]["workflow_spec"])
    driver_path = Path(payload["emitted_artifacts"]["driver_script"])
    assert spec_path.is_file()
    assert driver_path.is_file()
    ast.parse(driver_path.read_text(encoding="utf-8"))

    saved_wf = load_workflow_spec(spec_path)
    assert saved_wf.runtime.max_workers == 4
    scheduled_ids = [d["stage_id"] for d in payload["stage_decisions"]]
    assert len(saved_wf.stages) == len(scheduled_ids)
    assert {s.stage_id for s in saved_wf.stages} == set(scheduled_ids)
    # Verify programmatic emit_scheduled_workflow matches CLI output structure.
    plan = plan_autonomous_schedule(saved_wf, SchedulerPolicy(max_concurrent_machines=4))
    emitted = emit_scheduled_workflow(plan, tmp_path / "direct_emit")
    assert all(p.is_file() for p in emitted.values())
