"""Tests for backend-agnostic fused whole-chromosome ultra DAG extraction (#306)."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

from magnetar import (
    ULTRA_DAG_SCHEMA,
    BackendRuntimeConfig,
    PatientManifest,
    UltraDagConfig,
    build_fused_ultra_workflow,
    compile_manifest_to_workflow,
    render_multicontainer_runplz_script,
)
from magnetar.cli import main as cli_main
from magnetar.cloud_pipeline import runner as cloud_runner
from magnetar.manifest import AssayInput

REPO_ROOT = Path(__file__).resolve().parents[1]
COLO829_MANIFEST = REPO_ROOT / "benchmarks" / "colo829-gdc-v49.yaml"
PACBIO_EXAMPLE = REPO_ROOT / "examples" / "pacbio_wgs_kinnex.yaml"


def test_fused_ultra_workflow_matches_cloud_runner_topology_without_gcp_skus() -> None:
    """build_fused_ultra_workflow and cloud_pipeline.runner.build emit the exact same fused 6-shard DAG."""
    spec = build_fused_ultra_workflow(
        COLO829_MANIFEST,
        output="gs://demo-bucket/COLO829",
        runtime=BackendRuntimeConfig(backend="slurm", slurm_partition="cpu", slurm_gpu_partition="gpu"),
        config=UltraDagConfig(shard_count=6, wgs_format="cram"),
        allow_realign=True,
    )
    assert spec.metadata["schema"] == ULTRA_DAG_SCHEMA
    assert spec.metadata["pipeline_profile"] == "ultra"
    assert spec.metadata["shard_count"] == 6
    assert spec.metadata["wgs_format"] == "cram"
    assert spec.runtime.backend == "slurm"

    # Build the equivalent cloud runner spec and compare topology, outputs, deps, and temp_outputs.
    args = cloud_runner.build_parser().parse_args(
        [
            "plan",
            "--directory",
            ".",
            "--manifest",
            str(COLO829_MANIFEST),
            "--project",
            "demo-project",
            "--subnet",
            "demo-subnet",
            "--storage",
            "gs://demo-bucket/COLO829",
            "--pipeline-profile",
            "ultra",
            "--somatic-shards",
            "6",
        ]
    )
    cloud_spec = cloud_runner.build(
        Path("."),
        cloud_runner.ultra_roles(6),
        args,
        {"run_id": "demo", "patient": {"patient_id": "COLO829"}},
    )
    assert [s.stage_id for s in spec.stages] == [s.stage_id for s in cloud_spec.stages]
    for unified_stage, cloud_stage in zip(spec.stages, cloud_spec.stages, strict=True):
        assert unified_stage.depends_on == cloud_stage.depends_on
        assert unified_stage.inputs == cloud_stage.inputs
        assert unified_stage.outputs == cloud_stage.outputs
        assert unified_stage.temp_outputs == cloud_stage.temp_outputs
        # Backend-agnostic ultra DAG must not hardcode GCE machine shapes or zones in params.
        assert "shape" not in unified_stage.params
        assert "placement_shapes" not in unified_stage.params
        assert "compute_region" not in unified_stage.params


@pytest.mark.parametrize("backend", ["slurm", "gcp", "aws", "modal", "local"])
def test_fused_ultra_workflow_renders_valid_runplz_script_across_backends(backend: str) -> None:
    """compile_manifest_to_workflow(pipeline_profile='ultra') renders valid Python across all runplz backends."""
    rt = BackendRuntimeConfig(
        backend=backend,
        gcp_project="demo-project" if backend == "gcp" else None,
        gcp_zone="us-east1-b" if backend == "gcp" else None,
        slurm_partition="cpu" if backend == "slurm" else None,
        slurm_gpu_partition="gpu" if backend == "slurm" else None,
        modal_volume="magnetar-vol" if backend == "modal" else None,
    )
    spec = compile_manifest_to_workflow(
        PACBIO_EXAMPLE,
        output="/tmp/magnetar-ultra-demo",
        runtime=rt,
        pipeline_profile="ultra",
        shard_count=6,
    )
    assert len(spec.stages) == 10  # normal, tumor, rna, 6x call_phase_shard, rank_unified
    assert spec.runtime.backend == backend
    script = render_multicontainer_runplz_script(spec)
    ast.parse(script)
    assert "call_phase_shard_00" in script
    assert "rank_unified" in script
    assert "g4-standard-96" not in script


def test_fused_ultra_workflow_dna_only_subset_contigs_and_validation() -> None:
    """DNA-only manifests omit RNA cleanly; subset_contigs bounds shards; missing normal or unauthorized realign fails."""
    dna_only = PatientManifest(
        patient_id="PT_DNA_ONLY",
        genome_build="GRCh38",
        reference_fasta="gs://refs/GRCh38.fa",
        annotation_gtf="gs://refs/gencode.gtf",
        assays=(
            AssayInput(
                assay_id="tum",
                role="tumor",
                platform="pacbio_hifi",
                assay_type="wgs",
                ubam="gs://bucket/tum.ubam",
            ),
            AssayInput(
                assay_id="norm",
                role="normal",
                platform="pacbio_hifi",
                assay_type="wgs",
                ubam="gs://bucket/norm.ubam",
            ),
        ),
    )
    spec = build_fused_ultra_workflow(
        dna_only,
        output="gs://out/PT_DNA_ONLY",
        runtime=BackendRuntimeConfig(backend="slurm"),
        config=UltraDagConfig(shard_count=6, subset_contigs=("chr20", "chr21")),
    )
    stage_ids = [s.stage_id for s in spec.stages]
    assert "rna" not in stage_ids
    assert [sid for sid in stage_ids if sid.startswith("call_phase_shard_")] == [
        "call_phase_shard_00",
        "call_phase_shard_01",
    ]
    assert spec.stage_map()["rank_unified"].depends_on == ("call_phase_shard_00", "call_phase_shard_01")

    with pytest.raises(ValueError, match="realignment"):
        build_fused_ultra_workflow(COLO829_MANIFEST, allow_realign=False)

    missing_normal = PatientManifest(
        patient_id="PT_TUM_ONLY",
        genome_build="GRCh38",
        assays=(
            AssayInput(
                assay_id="tum",
                role="tumor",
                platform="pacbio_hifi",
                assay_type="wgs",
                ubam="gs://bucket/tum.ubam",
            ),
        ),
    )
    with pytest.raises(ValueError, match="matched-normal"):
        build_fused_ultra_workflow(missing_normal)


def test_cli_workflow_build_ultra_profile_slurm(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """magnetar workflow build --pipeline-profile ultra writes workflow_spec.json and inspectable tools view."""
    out_dir = tmp_path / "slurm_ultra"
    rc = cli_main(
        [
            "workflow",
            "build",
            "--manifest",
            str(COLO829_MANIFEST),
            "--allow-realign",
            "--pipeline-profile",
            "ultra",
            "--shards",
            "6",
            "--backend",
            "slurm",
            "-o",
            str(out_dir),
        ]
    )
    assert rc == 0
    spec_path = out_dir / "workflow_spec.json"
    assert spec_path.is_file()
    spec_doc = json.loads(spec_path.read_text(encoding="utf-8"))
    assert spec_doc["metadata"]["pipeline_profile"] == "ultra"
    assert spec_doc["runtime"]["backend"] == "slurm"
    assert len(spec_doc["stages"]) == 10

    capsys.readouterr()
    assert cli_main(["tools", "--workflow", str(spec_path), "--json"]) == 0
    tools_list = json.loads(capsys.readouterr().out)
    assert len(tools_list) == 10
