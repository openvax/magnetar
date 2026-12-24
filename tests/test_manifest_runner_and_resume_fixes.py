"""Regression tests for Batch 2 manifest, runner, submission, and resume fixes (#123-#128, #141, #149-#152)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

from magnetar.assemble import assemble_vaxrank_inputs, discover_outputs
from magnetar.cli import main as cli_main
from magnetar.manifest import load_patient_manifest
from magnetar.planner import PipelineInputs, build_plan
from magnetar.postprocess import run_postprocess_pipeline
from magnetar.runner import (
    collect_curated_publication_inventory,
    publish_curated_outputs_to_cloud,
    render_runplz_script,
)
from magnetar.submission import submission_command, worker_workflow
from magnetar.workflow import BackendRuntimeConfig, compile_manifest_to_workflow

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_pacbio_ubam_manifest_plans_through_magnetar_run_and_preserves_purity(tmp_path: Path):
    """#123: Documented PacBio uBAM manifest works through `magnetar run --dry-run` and keeps tumor_purity=1.0."""
    ex = REPO_ROOT / "examples" / "pacbio_wgs_kinnex.yaml"
    pm = load_patient_manifest(ex)
    proj = pm.to_pipeline_inputs()
    assert proj.tumor_dna_ubam == "gs://my-bucket/COLO829/COLO829.hifi_reads.ubam"
    assert proj.normal_dna_ubam == "gs://my-bucket/COLO829/COLO829BL.hifi_reads.ubam"
    assert proj.rna_ubam == "gs://my-bucket/COLO829/COLO829.kinnex_flnc.ubam"
    assert proj.tumor_purity == 1.0

    out_dir = tmp_path / "plan"
    rc = cli_main(["run", "--manifest", str(ex), "--gpu", "-o", str(out_dir), "--dry-run"])
    assert rc == 0
    plan_data = json.loads((out_dir / "magnetar_plan.json").read_text(encoding="utf-8"))
    tools = [s["tool"] for s in plan_data["stages"]]
    assert "minimap2" in tools
    assert "deepsomatic" in tools
    assert "severus" in tools
    assert "pbfusion" in tools
    assert "oarfish" in tools


def test_pacbio_kinnex_compiled_workflow_is_submittable_with_zero_unbound_outputs(tmp_path: Path):
    """#124: All 15 previously unbound outputs in pacbio_wgs_kinnex.yaml are bound and pass submission_command."""
    pm = load_patient_manifest(REPO_ROOT / "examples" / "pacbio_wgs_kinnex.yaml")
    rt = BackendRuntimeConfig(backend="local", use_gpu=True, handoff_root=str(tmp_path / "handoff"))
    spec = compile_manifest_to_workflow(pm, output=str(tmp_path / "out"), runtime=rt, run_name="pacbio-sub-test")
    w = worker_workflow(spec)
    localized = tuple(
        replace(
            s, inputs={k: v.replace("gs://", "/data/") for k, v in s.inputs.items()},
            file_lists={k: tuple(v.replace("gs://", "/data/") for v in paths) for k, paths in s.file_lists.items()},
        )
        for s in w.stages
    )
    w_local = replace(w, stages=localized)
    cmd = submission_command(w_local, tmp_path / "workflow.py", None)
    assert cmd[0] == "runplz"


def test_manifest_projection_expands_lanes_and_blocks_cross_site_vdj_join():
    """#150: Brace-expanded lanes resolve cleanly and metastatic V(D)J is not silently joined to primary tumor."""
    illumina = load_patient_manifest(REPO_ROOT / "examples" / "illumina_wes_rna.yaml")
    proj_ilmn = illumina.to_pipeline_inputs()
    assert "{001..004}" not in (proj_ilmn.tumor_dna_fastq_1 or "")
    assert len(proj_ilmn.tumor_dna_fastq_1_lanes) == 4

    multisite = load_patient_manifest(REPO_ROOT / "examples" / "multisite_multimodal.yaml")
    proj_ms = multisite.to_pipeline_inputs()
    # Primary tumor should not silently attach a V(D)J assay from a distinct metastatic site.
    assert proj_ms.site is not None
    assert proj_ms.vdj_fastq_1 is None
    assert any("Excluded V(D)J" in n for n in proj_ms.projection_notes)


def test_auto_plan_for_local_aligned_hifi_bams_plus_kinnex_fastq_and_mixed_platforms(tmp_path: Path):
    """#151: Local aligned HiFi WGS + Kinnex FASTQ plans SNV/SV + spliced RNA alignment + pbfusion + oarfish."""
    t_bam = tmp_path / "tumor.hifi.bam"
    n_bam = tmp_path / "normal.hifi.bam"
    rna_fq = tmp_path / "Kinnex.fq"
    for p in (t_bam, n_bam, rna_fq):
        p.write_bytes(b"stub")

    plan = build_plan(
        PipelineInputs(
            sample="COLO829",
            long_reads=True,
            minimap2_preset="map-hifi",
            use_gpu=True,
            tumor_dna_bam=str(t_bam),
            normal_dna_bam=str(n_bam),
            rna_fastq_1=str(rna_fq),
        ),
        output=str(tmp_path / "out"),
    )
    assert "deepsomatic" in plan.tool_names
    assert "severus" in plan.tool_names
    assert "minimap2" in plan.tool_names  # produces splice-aware genomic RNA BAM for pbfusion & Isovar
    assert "pbfusion" in plan.tool_names
    assert "oarfish" in plan.tool_names
    script = render_runplz_script(plan)
    assert "splice:hq" in script
    assert "tx_preset" in script

    # Mixed Illumina DNA + PacBio RNA keeps short-read DNA + long-read RNA tools.
    mixed = build_plan(
        PipelineInputs(
            sample="MIXED",
            dna_platform="illumina",
            rna_platform="pacbio_hifi",
            tumor_dna_fastq_1=str(tmp_path / "t_R1.fq.gz"),
            normal_dna_fastq_1=str(tmp_path / "n_R1.fq.gz"),
            rna_fastq_1=str(rna_fq),
        ),
        output=str(tmp_path / "out_mixed"),
    )
    assert "minimap2" in mixed.tool_names
    assert "pbfusion" in mixed.tool_names
    assert "oarfish" in mixed.tool_names
    assert "star" not in mixed.tool_names


def test_runner_script_isolates_same_basename_remote_inputs_and_propagates_failures(tmp_path: Path):
    """#125, #126, #127, #149, #152: URI-keyed staging, pipefail, failure propagation, and Severus somatic guard."""
    plan = build_plan(
        PipelineInputs(
            sample="COLO829",
            long_reads=True,
            minimap2_preset="map-hifi",
            tumor_dna_bam=str(tmp_path / "t.bam"),
            normal_dna_bam=str(tmp_path / "n.bam"),
            existing_germline_vcf=str(tmp_path / "g.vcf.gz"),
        ),
        output=str(tmp_path / "out"),
        tools=("hiphase", "severus"),
    )
    script_src = render_runplz_script(plan, default_resume=False, default_fail_fast=True)
    # #125: URI-hash isolated staging + atomic part replace
    assert 'work / "inputs" / uri_key' in script_src
    assert ".part." in script_src
    # #126: remote wrapper forwards resume/fail_fast & pipeline raises on failed_stages
    assert "execute_pipeline(out_dir, work_dir, resume=False, fail_fast=True)" in script_src
    assert "raise RuntimeError(f\"Magnetar pipeline failed in required stage(s):" in script_src
    # #152: HiPhase restores BOTH normal & tumor haplotagged BAMs on resume; Severus refuses all_SVs fallback
    assert "resumed_tum = stage_resumed_output(\"hiphase\"" in script_src
    assert "refusing non-somatic all_SVs fallback" in script_src

    # #149: Execute run_cmd from generated script on `false | cat` -> must fail with non-zero rc (pipefail!).
    script_path = tmp_path / "pipefail_check.py"
    script_path.write_text(script_src, encoding="utf-8")
    probe = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                f"import importlib.util; s=importlib.util.spec_from_file_location('m', {str(script_path)!r}); "
                "m=importlib.util.module_from_spec(s); s.loader.exec_module(m); m.run_cmd('false | cat')"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert probe.returncode != 0


def test_curated_publication_excludes_work_and_staging_scratch(tmp_path: Path):
    """#128: Curated cloud publication includes Vaxrank outputs and excludes _work/_staging scratch BAMs."""
    staging = tmp_path / "staging"
    (staging / "_work").mkdir(parents=True)
    (staging / "_staging").mkdir(parents=True)
    (staging / "vaxrank_out").mkdir(parents=True)
    (staging / "_work" / "scratch.bam").write_bytes(b"BIG_SCRATCH")
    (staging / "_staging" / "partial.vcf").write_text("partial", encoding="utf-8")
    (staging / "vaxrank_inputs.json").write_text("{}\n", encoding="utf-8")
    (staging / "vaxrank_out" / "ranked.csv").write_text("gene,amino_acids\nBRAF,X\n", encoding="utf-8")

    inv = collect_curated_publication_inventory(staging)
    assert "vaxrank_inputs.json" in inv
    assert "vaxrank_out/ranked.csv" in inv
    assert all("_work" not in p and "_staging" not in p for p in inv)

    sink = tmp_path / "cloud_sink"
    receipt = publish_curated_outputs_to_cloud(staging, {"scheme": "local", "raw": str(sink)}, sink_dir=sink)
    assert receipt["synced"] is True
    assert (sink / "vaxrank_out" / "ranked.csv").is_file()
    assert not (sink / "_work" / "scratch.bam").exists()
    assert (staging / "publication_receipt.json").is_file()


def test_discovery_and_postprocess_recognize_benchmark_artifacts_and_ignore_staging(tmp_path: Path):
    """#127 & #141: Canonical benchmark filenames are discovered, phased germline preferred, _staging ignored, manifest fields preserved."""
    out = tmp_path / "bench_out"
    out.mkdir()
    (out / "_staging" / "old").mkdir(parents=True)
    (out / "_staging" / "old" / "deepsomatic.vcf").write_text("##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n", encoding="utf-8")
    (out / "_staging" / "old" / "rna.splice.bam").write_bytes(b"OLD")

    hdr = "##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n"
    (out / "somatic.vcf.gz").write_text(hdr + "chr7\t140753336\t.\tA\tT\t60\tPASS\t.\n", encoding="utf-8")
    (out / "sv.vcf.gz").write_text(hdr, encoding="utf-8")
    (out / "germline.vcf.gz").write_text(hdr, encoding="utf-8")
    (out / "phased.vcf.gz").write_text(hdr, encoding="utf-8")
    (out / "rna.bam").write_bytes(b"BAM")
    (out / "expression.tsv").write_text("gene_id\tgene_symbol\ttpm\nENSG1\tBRAF\t100.0\n", encoding="utf-8")

    disc = discover_outputs(out)
    assert any(p.name == "somatic.vcf.gz" for p in disc["somatic_vcf"])
    assert any(p.name == "sv.vcf.gz" for p in disc["sv_vcf"])
    assert any(p.name == "rna.bam" for p in disc["rna_bam"])
    assert any(p.name == "expression.tsv" for p in disc["gene_expression"])
    assert all("_staging" not in str(p) for vals in disc.values() for p in vals)

    assembled = assemble_vaxrank_inputs(out, sample="COLO829")
    assert assembled.germline_vcf_path is not None and assembled.germline_vcf_path.endswith("phased.vcf.gz")
    assert assembled.rna_bam_path is not None and assembled.rna_bam_path.endswith("rna.bam")

    # Manifest-only existing inputs survive through run_postprocess_pipeline (#141).
    ext_fus = tmp_path / "ext_fusions.tsv"
    ext_fus.write_text("#gene1\tgene2\tsplit_reads1\tpeptide_sequence\nA\tB\t5\tMAAAA|BBBBK\n", encoding="utf-8")
    manifest_yml = tmp_path / "m.yaml"
    manifest_yml.write_text(
        f"patient:\n  id: PT_EXT\n  cancer_type: SKCM\n  existing_fusions: {ext_fus}\nreference:\n  build: GRCh38\nsamples: []\n",
        encoding="utf-8",
    )
    res = run_postprocess_pipeline(tmp_path / "empty_out", manifest=manifest_yml, run_sleuth=False, execute_vaxrank=False)
    assert res.assembled["fusions_path"] == str(ext_fus)
    # Touch unused import cleanly to verify os is available for mtime test if extended.
    assert os.path.isdir(tmp_path)
