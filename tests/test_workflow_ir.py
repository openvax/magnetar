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

"""Tests for declarative WorkflowSpec IR, multi-container runplz compiler, and Slurm/Modal/GCP configs."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

from magnetar import (
    TOOL_CONTAINER_IMAGES,
    WORKFLOW_SPEC_SCHEMA,
    AssayInput,
    BackendRuntimeConfig,
    PatientManifest,
    Pipeline,
    ResourceProfile,
    StageSpec,
    WorkflowSpec,
    compile_manifest_to_workflow,
    load_workflow_spec,
    render_multicontainer_runplz_script,
    save_patient_manifest,
    save_workflow_spec,
)
from magnetar.cli import main as cli_main


def _igi_multimodal_manifest() -> PatientManifest:
    return PatientManifest(
        patient_id="IGI_7MOD",
        genome_build="GRCh38",
        cancer_type="LUAD",
        reference_fasta="gs://igi-refs/GRCh38.fa",
        annotation_gtf="gs://igi-refs/gencode.v46.gtf",
        assays=(
            AssayInput(
                assay_id="ilmn_wes_t",
                platform="illumina",
                assay_type="wes",
                role="tumor",
                fastq_1="gs://igi/wes_t_R1.fq.gz",
                fastq_2="gs://igi/wes_t_R2.fq.gz",
            ),
            AssayInput(
                assay_id="ilmn_wes_n",
                platform="illumina",
                assay_type="wes",
                role="normal",
                fastq_1="gs://igi/wes_n_R1.fq.gz",
                fastq_2="gs://igi/wes_n_R2.fq.gz",
            ),
            AssayInput(
                assay_id="ilmn_wgs_t",
                platform="illumina",
                assay_type="wgs",
                role="tumor",
                bam="gs://igi/wgs_t.cram",
            ),
            AssayInput(
                assay_id="ilmn_wgs_n",
                platform="illumina",
                assay_type="wgs",
                role="normal",
                bam="gs://igi/wgs_n.cram",
            ),
            AssayInput(
                assay_id="ont_wgs_t",
                platform="ont",
                assay_type="wgs",
                role="tumor",
                fastq_1="gs://igi/ont_t.fq.gz",
            ),
            AssayInput(
                assay_id="ont_wgs_n",
                platform="ont",
                assay_type="wgs",
                role="normal",
                fastq_1="gs://igi/ont_n.fq.gz",
            ),
            AssayInput(
                assay_id="pb_wgs_t",
                platform="pacbio_hifi",
                assay_type="wgs",
                role="tumor",
                fastq_1="gs://igi/pb_hifi_t.fq.gz",
            ),
            AssayInput(
                assay_id="pb_wgs_n",
                platform="pacbio_hifi",
                assay_type="wgs",
                role="normal",
                fastq_1="gs://igi/pb_hifi_n.fq.gz",
            ),
            AssayInput(
                assay_id="ilmn_bulk_rna",
                platform="illumina",
                assay_type="bulk_rna",
                role="tumor",
                fastq_1="gs://igi/rna_R1.fq.gz",
                fastq_2="gs://igi/rna_R2.fq.gz",
            ),
            AssayInput(
                assay_id="ilmn_10x_scrna",
                platform="illumina",
                assay_type="scrna",
                role="tumor",
                fastq_1="gs://igi/10x_R1.fq.gz",
                fastq_2="gs://igi/10x_R2.fq.gz",
            ),
            AssayInput(
                assay_id="pb_kinnex_scrna",
                platform="pacbio_hifi",
                assay_type="scrna",
                role="tumor",
                bam="gs://igi/kinnex_scrna.bam",
            ),
        ),
    )


def test_workflow_tool_views(tmp_path, capsys):
    assert cli_main(["tools", "--versions", "--json"]) == 0
    rows = {row["tool"]: row for row in json.loads(capsys.readouterr().out)}
    assert {name: row["container_image"] for name, row in rows.items()} == TOOL_CONTAINER_IMAGES
    assert rows["deepsomatic"]["target_version"] == "1.9.0"
    assert rows["parabricks"]["target_version"] == "4.8.0-1"
    assert rows["simpleaf"]["target_version"] == "0.17.3"
    for name in ("assemble", "bcftools-germline", "cramino"):
        assert rows[name]["target_version"] is None

    custom = "localhost:5000/team/other@sha256:" + "a" * 64
    wf = (
        Pipeline("demo", output_uri="./out")
        .stage("one", tool="deepsomatic", command=("other", "--key", "two words"))
        .stage("two", tool="deepsomatic", image=custom, shell="printf '%s' {value}", params={"value": "demo"})
        .build()
    )
    spec = str(save_workflow_spec(wf, tmp_path / "demo.json"))
    assert cli_main(["tools", "--workflow", spec, "--json"]) == 0
    first, second = json.loads(capsys.readouterr().out)
    assert first["command_template"] == ["other", "--key", "two words"]
    assert first["target_version"] == "1.9.0"
    assert second["container_image"] == custom
    assert second["target_version"] is None
    assert second["shell"] == "printf '%s' {value}"
    assert second["params"] == {"value": "demo"}
    assert cli_main(["tools", "--workflow", spec]) == 0
    report = capsys.readouterr().out
    assert "unknown" in report and custom in report
    assert "other --key 'two words'" in report
    assert "printf '%s' {value}" in report
    assert cli_main(["tools", "--workflow", str(tmp_path / "missing")]) == 2
    assert "cannot read workflow" in capsys.readouterr().err


def _command_snapshot():
    """One line per distinct planned invocation, using synthetic inputs only."""
    modes = {}
    for gpu in (False, True):
        workflow = compile_manifest_to_workflow(
            _igi_multimodal_manifest(),
            output="./synthetic",
            runtime=BackendRuntimeConfig(use_gpu=gpu),
            include_hifiasm_minisv=True,
            resolve_patterns=False,
        )
        for row in workflow.tool_report():
            stage_id = row.pop("stage_id")
            details = {key: value for key, value in row.items() if value}
            line = f"{stage_id} {json.dumps(details, sort_keys=True)}"
            modes.setdefault(line, []).append("gpu" if gpu else "cpu")
    return "".join(f"{'+'.join(modes[line])} {line}\n" for line in sorted(modes))


def test_workflow_command_snapshot():
    expected = Path(__file__).with_name("workflow_commands.txt").read_text(encoding="utf-8")
    assert _command_snapshot() == expected


def test_short_read_rna_defaults_to_parabricks_gpu_when_gpu_enabled():
    wf_gpu = compile_manifest_to_workflow(
        _igi_multimodal_manifest(),
        output="./synthetic",
        runtime=BackendRuntimeConfig(use_gpu=True),
        resolve_patterns=False,
    )
    by_id = {s.stage_id: s for s in wf_gpu.stages}
    rna_stage = by_id["star_ilmn_bulk_rna"]
    assert rna_stage.tool == "parabricks"
    assert rna_stage.command_template[:2] == ("pbrun", "rna_fq2bam")
    assert "--min-chim-segment" in rna_stage.command_template
    assert "--out-chim-type" in rna_stage.command_template
    assert "--gpusort" in rna_stage.command_template
    assert "--gpuwrite" in rna_stage.command_template
    assert "--chimSegmentMin" not in rna_stage.command_template

    wf_cpu_opt_out = compile_manifest_to_workflow(
        _igi_multimodal_manifest(),
        output="./synthetic",
        runtime=BackendRuntimeConfig(use_gpu=True),
        stage_acceleration={"star_*": "cpu"},
        resolve_patterns=False,
    )
    assert {s.stage_id: s for s in wf_cpu_opt_out.stages}["star_ilmn_bulk_rna"].tool == "star"


def test_workflow_spec_dag_validation_and_cycle_rejection():
    with pytest.raises(ValueError, match="dependency cycle"):
        WorkflowSpec(
            name="cyclic",
            patient_id="P1",
            stages=(
                StageSpec(stage_id="a", tool="t1", container_image="ubuntu:22.04", depends_on=("b",)),
                StageSpec(stage_id="b", tool="t2", container_image="ubuntu:22.04", depends_on=("a",)),
            ),
        )

    with pytest.raises(ValueError, match="unknown stage"):
        WorkflowSpec(
            name="missing_dep",
            patient_id="P1",
            stages=(
                StageSpec(stage_id="a", tool="t1", container_image="ubuntu:22.04", depends_on=("ghost",)),
            ),
        )


def test_compile_seven_modalities_cpu_slurm_and_gpu_modal(tmp_path):
    manifest = _igi_multimodal_manifest()

    # 1. CPU Slurm + Heng Li hifiasm/minisv: multicore C++ Strelka2 default, opt-in Mutect2 scattered by chrom
    wf_slurm = compile_manifest_to_workflow(
        manifest,
        output="/work/users/igi/PT01",
        runtime=BackendRuntimeConfig(
            backend="slurm",
            slurm_partition="general",
            slurm_gpu_partition="l40-gpu",
            slurm_runtime="apptainer",
            shared_fs_root="/work/users/igi",
            use_gpu=False,
        ),
        scatter_chromosomes=("chr1", "chr17", "chr6"),
        include_hifiasm_minisv=True,
    )
    waves = wf_slurm.execution_waves()
    assert len(waves) >= 3
    assert waves[-1][0].stage_id == "assemble_vaxrank"

    by_id = wf_slurm.stage_map()
    assert by_id["snv_illumina_wgs"].tool == "strelka2"
    assert by_id["snv_illumina_wgs"].is_scattered is False
    # Opt-in Mutect2 CPU scatter still works cleanly when explicitly requested
    wf_mutect2 = compile_manifest_to_workflow(
        manifest,
        output="/work/users/igi/PT01_m2",
        runtime=BackendRuntimeConfig(backend="slurm", use_gpu=False),
        scatter_chromosomes=("chr1", "chr17", "chr6"),
        use_mutect2_cpu=True,
    )
    m2_stage = wf_mutect2.stage_map()["snv_illumina_wgs"]
    assert m2_stage.tool == "mutect2"
    assert m2_stage.is_scattered is True
    assert m2_stage.scatter_items == ("chr1", "chr17", "chr6")
    assert by_id["snv_ont_wgs"].tool == "clairs"
    assert by_id["snv_pacbio_hifi_wgs"].tool == "deepsomatic"
    assert by_id["sv_severus_pacbio_hifi_wgs"].container_image == "ajslee/severus:1.1"
    assert "purple_illumina_wgs" in by_id
    assert "lilac_illumina_wgs" in by_id
    assert "purple_illumina_wgs" in by_id["lilac_illumina_wgs"].depends_on
    assert any("severus" in d for d in by_id["arriba_ilmn_bulk_rna"].depends_on)
    assert by_id["hifiasm_normal_pacbio_hifi_wgs"].tool == "hifiasm"
    assert by_id["minisv_pacbio_hifi_wgs"].tool == "minisv"
    assert by_id["simpleaf_ilmn_10x_scrna"].resources.min_memory_gb == 8
    # Only isolated PacBio Kinnex isoseq stage requests high RAM (~80 GB)
    assert by_id["isoseq_pb_kinnex_scrna"].resources.min_memory_gb == 80
    assert by_id["oarfish_pb_kinnex_scrna"].resources.min_memory_gb == 12
    assert by_id["pbfusion_pb_kinnex_scrna"].container_image == "ajslee/pbfusion:0.5.1"

    # JSON save/reload roundtrip
    spec_path = save_workflow_spec(wf_slurm, tmp_path / "wf.json")
    reloaded = load_workflow_spec(spec_path)
    assert reloaded.to_dict()["schema"] == WORKFLOW_SPEC_SCHEMA
    assert reloaded.stage_map().keys() == by_id.keys()

    # Multi-container runplz script parses as valid Python & uses SlurmConfig and per-shard dispatch
    script_slurm = render_multicontainer_runplz_script(wf_slurm)
    ast.parse(script_slurm)
    assert "SlurmConfig(runtime='apptainer', partition='general')" in script_slurm
    assert "'snv_illumina_wgs': stage_snv_illumina_wgs" in script_slurm
    assert "Image.from_registry('ajslee/strelka2:2.9.10')" in script_slurm
    assert "Image.from_registry('ajslee/severus:1.1')" in script_slurm
    assert "Image.from_registry('ajslee/hifiasm:0.25.0-r726')" in script_slurm
    assert "compute_stage_fingerprint" in script_slurm
    assert "cleanup_temp_outputs" in script_slurm
    assert "Wave 1" in wf_slurm.render_summary()

    # 2. GPU Modal mode routes Parabricks/DeepSomatic/ClairS to GPU shapes + Modal Volume
    wf_gpu = compile_manifest_to_workflow(
        manifest,
        output="gs://igi-out/PT01",
        runtime=BackendRuntimeConfig(
            backend="modal",
            modal_volume="igi-neoantigen-out",
            use_gpu=True,
            gpu_model="L4",
        ),
    )
    gpu_by_id = wf_gpu.stage_map()
    assert gpu_by_id["align_illumina_wes"].tool == "parabricks"
    assert gpu_by_id["align_illumina_wes"].resources.gpu == "L4"
    assert gpu_by_id["snv_illumina_wgs"].tool == "deepsomatic"
    assert gpu_by_id["snv_illumina_wgs"].resources.gpu == "L4"
    assert gpu_by_id["snv_ont_wgs"].resources.gpu == "L4"
    # CPU-only tools stay gpu=None even in GPU mode!
    assert gpu_by_id["sv_severus_ont_wgs"].resources.gpu is None
    assert gpu_by_id["piscem_ilmn_bulk_rna"].resources.gpu is None

    script_modal = render_multicontainer_runplz_script(wf_gpu)
    ast.parse(script_modal)
    assert "ModalConfig()" in script_modal
    assert 'volumes={"/out": \'igi-neoantigen-out\'}' in script_modal
    assert "gpu='L4'" in script_modal
    assert "gpu=None" in script_modal


def test_workflow_build_keeps_profile_settings_when_overriding_backend(tmp_path):
    manifest = save_patient_manifest(_igi_multimodal_manifest(), tmp_path / "manifest.json")
    profile = tmp_path / "site.json"
    endpoint = "https://storage.example.org"
    profile.write_text(json.dumps({"backend": "local", "r2_endpoint_url": endpoint}), encoding="utf-8")
    assert cli_main([
        "workflow", "build", "--manifest", str(manifest),
        "--profile", str(profile), "--backend", "slurm", "--output", str(tmp_path),
    ]) == 0
    runtime = load_workflow_spec(tmp_path / "workflow_spec.json").runtime
    assert runtime.backend == "slurm"
    assert runtime.s3_endpoint_url == endpoint


def test_named_workflow_cli(tmp_path, capsys):
    manifest = save_patient_manifest(_igi_multimodal_manifest(), tmp_path / "manifest.json")
    assert cli_main([
        "workflow", "build", "--manifest", str(manifest),
        "--run-name", "Smoke test", "--max-workers", "3", "--output", str(tmp_path), "--json",
    ]) == 0
    result = json.loads(capsys.readouterr().out)
    run_id = result["run_id"]
    assert "-smoke-test-IGI-7MOD-" in run_id
    spec = load_workflow_spec(result["workflow_spec_path"])
    assert spec.metadata["run_id"] == run_id
    assert spec.metadata["run_created_at"].endswith("Z")
    assert spec.patient_id == "IGI_7MOD"
    assert spec.runtime.max_workers == 3
    assert Path(spec.output_uri) == tmp_path.resolve() / run_id
    assert Path(result["workflow_spec_path"]).parent == Path(spec.output_uri)
    script = Path(result["runplz_script_path"])
    assert script.parent == Path(spec.output_uri)
    assert run_id in script.read_text(encoding="utf-8")


def test_workflow_build_cli_gcp_and_slurm(tmp_path, capsys):
    manifest_file = save_patient_manifest(_igi_multimodal_manifest(), tmp_path / "pt.manifest.json")
    out_slurm = tmp_path / "wf_slurm"
    rc = cli_main([
        "workflow", "build",
        "--manifest", str(manifest_file),
        "--backend", "slurm",
        "--slurm-partition", "general",
        "--gpu",
        "--hifiasm-minisv",
        "--output", str(out_slurm),
        "--json",
    ])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert Path(payload["workflow_spec_path"]).is_file()
    assert Path(payload["runplz_script_path"]).is_file()
    assert "nextflow_slurm_config_path" not in payload

    # GCP backend renders GcpConfig cleanly
    out_gcp = tmp_path / "wf_gcp"
    rc2 = cli_main([
        "workflow", "build",
        "--manifest", str(manifest_file),
        "--backend", "gcp",
        "--gcp-project", "igi-cancer-prod",
        "--gcp-zone", "us-central1-a",
        "--output", str(out_gcp),
    ])
    assert rc2 == 0
    gcp_script = (out_gcp / "magnetar-igi_7mod.py").read_text(encoding="utf-8")
    ast.parse(gcp_script)
    assert "GcpConfig(project='igi-cancer-prod', zone='us-central1-a')" in gcp_script
    assert ResourceProfile(min_cpu=4, min_memory_gb=16).uses_gpu is False


def test_pipeline_dsl_atomic_caching_and_temp_cleanup(tmp_path):
    """Verify the fluent Pipeline DSL, content-hash receipt caching, atomic commit, and temp_outputs cleanup."""
    wf = (
        Pipeline("PT_DSL", output_uri=str(tmp_path), backend="slurm", gpu=True)
        .stage(
            "align",
            tool="minimap2",
            cpu=16,
            ram_gb=24,
            outputs={"bam": "aligned.bam"},
            temp_outputs=("intermediate.sam",),
            command=("python3", "-c", "import os, pathlib; p=pathlib.Path(os.environ['MAGNETAR_STAGE_TMP'])/'aligned.bam'; p.write_text('BAM'); (pathlib.Path(os.environ['MAGNETAR_OUT_DIR'])/'intermediate.sam').write_text('SAM')"),
        )
        .stage(
            "call_sv",
            tool="severus",
            after=("align",),
            cpu=8,
            ram_gb=16,
            scatter_by="chrom",
            scatter_items=("chr1", "chr2"),
            retries=2,
            outputs={"vcf": "sv.{chrom}.vcf"},
            command=("python3", "-c", "import os, pathlib; p=pathlib.Path(os.environ['MAGNETAR_STAGE_TMP'])/'sv.{chrom}.vcf'; p.write_text('VCF')"),
        )
        .build()
    )
    wf.metadata["run_id"] = "test-run"
    script = render_multicontainer_runplz_script(wf)
    ast.parse(script)
    assert "retries=Retries(2," in script
    assert "observe_run(dispatch_ready, STAGE_BY_ID, functions, cleanup_temp_outputs, 8" in script

    # Import the rendered workflow module cleanly via importlib (mocking runplz App)
    import importlib.util
    import sys
    import types

    fake_runplz = types.ModuleType("runplz")

    class _FakeApp:
        def __init__(self, *args, **kwargs):
            pass

        def function(self, **kwargs):
            return lambda fn: fn

        def local_entrypoint(self):
            return lambda fn: fn

    class _FakeImage:
        @staticmethod
        def from_registry(ref):
            return ref

    fake_runplz.App = _FakeApp  # type: ignore[attr-defined]
    fake_runplz.Image = _FakeImage  # type: ignore[attr-defined]
    fake_runplz.Retries = lambda *args, **kwargs: (args, kwargs)  # type: ignore[attr-defined]
    fake_runplz.SlurmConfig = lambda **kw: kw  # type: ignore[attr-defined]
    fake_runplz.gather = lambda futs: list(futs)  # type: ignore[attr-defined]

    script_file = tmp_path / "pt_dsl_workflow.py"
    script_file.write_text(script, encoding="utf-8")
    mod_spec = importlib.util.spec_from_file_location("_magnetar_dsl_mod", script_file)
    assert mod_spec is not None and mod_spec.loader is not None
    dsl_mod = importlib.util.module_from_spec(mod_spec)

    old_mod = sys.modules.get("runplz")
    sys.modules["runplz"] = fake_runplz
    try:
        mod_spec.loader.exec_module(dsl_mod)
    finally:
        if old_mod is None:
            sys.modules.pop("runplz", None)
        else:
            sys.modules["runplz"] = old_mod

    out_dir = tmp_path / "dsl_run"
    out_dir.mkdir()
    exec_fn = dsl_mod.execute_stage_command
    cleanup_fn = dsl_mod.cleanup_temp_outputs
    align_cmd = list(wf.stage_map()["align"].command_template)

    # 1. First run commits aligned.bam atomically and creates intermediate.sam
    r1 = exec_fn("align", align_cmd, out_dir=out_dir, expected_outputs=["aligned.bam"])
    assert r1["cached"] is False
    assert r1["returncode"] == 0
    assert r1["tool"] == "minimap2"
    assert r1["run_id"] == "test-run"
    assert r1["container_image"] == "ajslee/minimap2:2.31"
    assert r1["target_version"] == "2.31"
    assert (out_dir / "aligned.bam").read_text(encoding="utf-8") == "BAM"
    assert (out_dir / "intermediate.sam").is_file()
    assert "peak_rss_mb" in r1

    # 2. Second run with identical command + existing output hits content-hash cache
    r2 = exec_fn("align", align_cmd, out_dir=out_dir, expected_outputs=["aligned.bam"])
    assert r2["cached"] is True
    assert r2["run_id"] == "test-run"
    assert r2["fingerprint"] == r1["fingerprint"]

    # 3. Changing command invalidates fingerprint and re-executes
    changed_cmd = [*align_cmd[:2], align_cmd[2] + "; pass"]
    r3 = exec_fn("align", changed_cmd, out_dir=out_dir, expected_outputs=["aligned.bam"])
    assert r3["cached"] is False
    assert r3["fingerprint"] != r1["fingerprint"]

    # A local receipt is tied to output integrity, input bytes and run identity.
    (out_dir / "aligned.bam").write_text("broken")
    assert not exec_fn("align", changed_cmd, out_dir=out_dir, expected_outputs=["aligned.bam"])["cached"]
    reference = tmp_path / "reference.fa"
    reference.write_text("ref")
    settings = dsl_mod.WORKFLOW_SPEC
    settings["runtime"].update(scratch_root=str(tmp_path / "scratch"), shared_cache_stages=["align"])
    meta = dsl_mod.STAGE_BY_ID["align"]
    meta["inputs"] = {"reference": str(reference)}
    meta["container_image"] = "registry/tool@sha256:" + "b" * 64

    def run():
        return exec_fn("align", align_cmd, out_dir=out_dir, expected_outputs=["aligned.bam"])

    initial = run()
    assert not initial["cached"]
    settings["metadata"]["run_id"] = "next-run"
    (out_dir / "aligned.bam").unlink()
    hit = run()
    assert hit["cached"] and hit["source_run_id"] == "test-run"
    assert hit["run_id"] == "next-run"
    reference.write_text("new-ref")
    updated = run()
    assert updated["fingerprint"] != initial["fingerprint"] and not updated["cached"]
    meta["container_image"] = "registry/tool@sha256:" + "c" * 64
    assert not run()["cached"]
    with pytest.raises(RuntimeError):
        exec_fn("align", ["false"], out_dir=out_dir, expected_outputs=["aligned.bam"])
    diagnostics = tmp_path / "scratch/runs/next-run/debug/align/all"
    assert any(json.loads(p.read_text())["state"] == "failed" for p in diagnostics.glob("*/status.json"))

    # 4. Cleanup deletes temp_outputs while preserving final outputs
    removed = cleanup_fn("align", out_dir=out_dir)
    assert removed == ["intermediate.sam"]
    assert not (out_dir / "intermediate.sam").exists()
    assert (out_dir / "aligned.bam").is_file()


def test_runplz_5_r2_storage_output_nvme_and_scratch(tmp_path):
    """Verify runplz 5.0 R2 endpoint_url outputs, local_nvme_gb defaults, and $RUNPLZ_SCRATCH wiring."""
    manifest = _igi_multimodal_manifest()
    rt = BackendRuntimeConfig.from_dict({
        "backend": "gcp",
        "use_gpu": True,
        "r2_endpoint_url": "https://acct123.r2.cloudflarestorage.com",
    })
    assert rt.s3_endpoint_url == "https://acct123.r2.cloudflarestorage.com"

    wf = compile_manifest_to_workflow(
        manifest,
        output="r2://colo829-out/PT01",
        runtime=rt,
        include_hifiasm_minisv=True,
    )
    by_id = wf.stage_map()
    assert by_id["align_illumina_wes"].resources.local_nvme_gb == 400
    assert by_id["star_ilmn_bulk_rna"].resources.local_nvme_gb == 250
    assert by_id["hifiasm_normal_pacbio_hifi_wgs"].resources.local_nvme_gb == 250
    assert by_id["isoseq_pb_kinnex_scrna"].resources.local_nvme_gb == 200

    script = render_multicontainer_runplz_script(wf)
    ast.parse(script)
    assert "from runplz import storage as runplz_storage" in script
    assert "_OUTPUT_ENDPOINT_URL = 'https://acct123.r2.cloudflarestorage.com'" in script
    assert "outputs=runplz_storage.output('r2://colo829-out/PT01/align_illumina_wes', endpoint_url=_OUTPUT_ENDPOINT_URL)" in script
    assert "local_nvme_gb=400" in script
    assert "RUNPLZ_SCRATCH" in script
    assert '"TMPDIR": str(stage_scratch)' in script

    # gs:// output uses runplz_storage.output without endpoint_url
    wf_gs = compile_manifest_to_workflow(manifest, output="gs://colo829-out/PT01", runtime=BackendRuntimeConfig(backend="gcp"))
    script_gs = render_multicontainer_runplz_script(wf_gs)
    ast.parse(script_gs)
    assert "from runplz import storage as runplz_storage" in script_gs
    assert "outputs=runplz_storage.output('gs://colo829-out/PT01/assemble_vaxrank')" in script_gs
    assert "_OUTPUT_ENDPOINT_URL" not in script_gs


def test_backend_runtime_gcp_private_vpc_fields_and_cli_192(tmp_path):
    """Verify private-VPC GCP fields on BackendRuntimeConfig, runplz GcpConfig, and CLI (#192)."""
    from magnetar.cli import main as cli_main
    from magnetar.workflow import PipelineTemplate, load_runtime_profile

    profile_yaml = tmp_path / "gcp_private_vpc.yaml"
    profile_yaml.write_text(
        "backend: gcp\n"
        "gcp_project: lccc-rubinsteyn-vincent-labs\n"
        "gcp_zone: us-east1-b\n"
        "gcp_network: default\n"
        "gcp_subnet: lccc-rubinsteyn-vincent-labs\n"
        "gcp_no_address: true\n"
        "gcp_iap_tunnel: true\n"
        "gcp_service_account: worker@lccc-rubinsteyn-vincent-labs.iam.gserviceaccount.com\n"
        "gcp_scopes: cloud-platform\n"
        "gcp_spot: true\n"
        "gcp_fallback_zones:\n"
        "  - us-east1-c\n"
        "  - us-east1-d\n"
        "gcp_spot_fallback_to_on_demand: true\n",
        encoding="utf-8",
    )
    rt = load_runtime_profile(profile_yaml)
    assert rt.gcp_network == "default"
    assert rt.gcp_subnet == "lccc-rubinsteyn-vincent-labs"
    assert rt.gcp_no_address is True
    assert rt.gcp_iap_tunnel is True
    assert rt.gcp_service_account == "worker@lccc-rubinsteyn-vincent-labs.iam.gserviceaccount.com"
    assert rt.gcp_scopes == "cloud-platform"
    assert rt.gcp_spot is True
    assert rt.gcp_fallback_zones == ("us-east1-c", "us-east1-d")
    assert rt.gcp_spot_fallback_to_on_demand is True

    opts = rt.gcp_options()
    assert opts == {
        "project": "lccc-rubinsteyn-vincent-labs",
        "zone": "us-east1-b",
        "network": "default",
        "subnet": "lccc-rubinsteyn-vincent-labs",
        "service_account": "worker@lccc-rubinsteyn-vincent-labs.iam.gserviceaccount.com",
        "scopes": "cloud-platform",
        "no_address": True,
        "iap_tunnel": True,
        "spot": True,
        "fallback_zones": ("us-east1-c", "us-east1-d"),
        "spot_fallback_to_on_demand": True,
    }

    # Verify exact compatibility with installed runplz.GcpConfig (if present).
    try:
        import runplz
    except ImportError:
        runplz = None
    if runplz is not None and "spot_fallback_to_on_demand" in runplz.GcpConfig.__dataclass_fields__:
        gcfg = runplz.GcpConfig(**opts)
        assert gcfg.subnet == "lccc-rubinsteyn-vincent-labs"
        assert gcfg.no_address is True
        assert gcfg.iap_tunnel is True
        assert gcfg.fallback_zones == ("us-east1-c", "us-east1-d")
        assert gcfg.spot_fallback_to_on_demand is True

    # Default False/None/() values remain omitted so existing GcpConfig rendering stays concise.
    minimal = BackendRuntimeConfig(backend="gcp", gcp_project="p1", gcp_zone="us-east1-b")
    assert minimal.gcp_options() == {"project": "p1", "zone": "us-east1-b"}

    # Explicit gcp_iap_tunnel=False is preserved (distinct from None).
    no_iap = BackendRuntimeConfig(backend="gcp", gcp_project="p1", gcp_zone="us-east1-b", gcp_iap_tunnel=False)
    assert no_iap.gcp_options()["iap_tunnel"] is False

    # Validation catches bad types cleanly.
    with pytest.raises(ValueError, match="gcp_no_address"):
        BackendRuntimeConfig(backend="gcp", gcp_no_address="true")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="gcp_fallback_zones"):
        BackendRuntimeConfig(backend="gcp", gcp_fallback_zones="us-east1-c")  # type: ignore[arg-type]

    # Pipeline convenience fields and rendered runplz script forward all fields cleanly.
    pipe = PipelineTemplate(
        backend="gcp",
        gcp_project="lccc-rubinsteyn-vincent-labs",
        gcp_zone="us-east1-b",
        gcp_subnet="lccc-rubinsteyn-vincent-labs",
        gcp_no_address=True,
        gcp_iap_tunnel=True,
        gcp_spot=True,
        gcp_fallback_zones=("us-east1-c",),
        gcp_spot_fallback_to_on_demand=True,
    )
    wf = pipe.compile(_igi_multimodal_manifest(), output="gs://colo829-out/PT01")
    script = render_multicontainer_runplz_script(wf)
    ast.parse(script)
    assert "subnet='lccc-rubinsteyn-vincent-labs'" in script
    assert "no_address=True" in script
    assert "iap_tunnel=True" in script
    assert "spot=True" in script
    assert "fallback_zones=('us-east1-c',)" in script
    assert "spot_fallback_to_on_demand=True" in script

    # CLI workflow build accepts the new private-VPC flags.
    manifest_json = tmp_path / "manifest.json"
    manifest_json.write_text(json.dumps(_igi_multimodal_manifest().to_dict()), encoding="utf-8")
    out_dir = tmp_path / "cli_out"
    rc = cli_main([
        "workflow",
        "build",
        "--manifest",
        str(manifest_json),
        "--output",
        str(out_dir),
        "--backend",
        "gcp",
        "--gcp-project",
        "lccc-rubinsteyn-vincent-labs",
        "--gcp-zone",
        "us-east1-b",
        "--gcp-subnet",
        "lccc-rubinsteyn-vincent-labs",
        "--gcp-no-address",
        "--gcp-iap-tunnel",
        "--gcp-spot",
        "--gcp-fallback-zones",
        "us-east1-c,us-east1-d",
        "--gcp-spot-fallback-to-on-demand",
    ])
    assert rc == 0
    cli_script = (out_dir / "magnetar-igi_7mod.py").read_text(encoding="utf-8")
    assert "subnet='lccc-rubinsteyn-vincent-labs'" in cli_script
    assert "no_address=True" in cli_script
    assert "fallback_zones=('us-east1-c', 'us-east1-d')" in cli_script
    assert "spot_fallback_to_on_demand=True" in cli_script
