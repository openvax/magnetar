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

"""Tests for CLI help organization, shared option groups, --existing-dir, and OpenVax router parity (#301)."""

from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path

import pytest

from magnetar.assemble import discover_existing_inputs
from magnetar.cli import build_parser
from magnetar.cli import main as cli_main
from magnetar.cloud_pipeline import remote as cloud_remote
from magnetar.cloud_pipeline import runner as cloud_runner
from magnetar.planner import PipelineInputs, build_plan

REPO_ROOT = Path(__file__).resolve().parents[1]


def _iter_parsers(parser: argparse.ArgumentParser, prefix: str = "") -> list[tuple[str, argparse.ArgumentParser]]:
    label = prefix or parser.prog
    out: list[tuple[str, argparse.ArgumentParser]] = [(label, parser)]
    seen: set[int] = {id(parser)}
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            for name, sub in action.choices.items():
                if id(sub) in seen:
                    continue
                seen.add(id(sub))
                out.extend(_iter_parsers(sub, f"{label} {name}"))
    return out


def _subparser(parser: argparse.ArgumentParser, *names: str) -> argparse.ArgumentParser:
    cur = parser
    for name in names:
        sub_action = next(a for a in cur._actions if isinstance(a, argparse._SubParsersAction))
        cur = sub_action.choices[name]
    return cur


def test_every_public_cli_option_has_meaningful_help_text():
    """All public options across magnetar, subcommands, and cloud run|launch have help text."""
    parsers = [
        *_iter_parsers(build_parser(), "magnetar"),
        ("magnetar cloud run", cloud_runner.build_parser()),
        ("magnetar cloud launch", cloud_remote.build_parser()),
    ]
    missing: list[str] = []
    for cmd_label, p in parsers:
        for action in p._actions:
            if isinstance(action, argparse._SubParsersAction) or action.help is argparse.SUPPRESS:
                continue
            help_s = str(action.help or "").strip()
            if not help_s:
                flag = "/".join(action.option_strings) or action.dest
                missing.append(f"{cmd_label}: {flag}")
    assert missing == []


def test_help_layout_groups_and_upfront_guidance():
    """Top-level, run, workflow build, assemble, finalize, and cloud help use task-ordered groups."""
    root = build_parser()
    top_help = root.format_help()
    assert "magnetar run" in top_help
    assert "magnetar workflow build" in top_help
    assert "magnetar cloud run|launch" in top_help

    run_p = _subparser(root, "run")
    run_help = run_p.format_help()
    assert "Supported input forms" in run_help
    assert "--dry-run" in run_help
    run_groups = [
        "Specimen & manifest:",
        "Raw sequencing inputs:",
        "References & panels:",
        "Existing results & priors:",
        "Assay-specific settings:",
        "Tools & presets:",
        "Execution:",
        "Outputs & Vaxrank handoff:",
    ]
    positions = [run_help.index(g) for g in run_groups]
    assert positions == sorted(positions)

    wf_p = _subparser(root, "workflow", "build")
    wf_help = wf_p.format_help()
    assert "Plan vs. submission:" in wf_help
    wf_groups = [
        "Manifest & output:",
        "Site profile & storage:",
        "Scheduling & tool selection:",
        "Backend overrides:",
        "Submission & finalization:",
    ]
    wf_pos = [wf_help.index(g) for g in wf_groups]
    assert wf_pos == sorted(wf_pos)
    # --allow-realign sits right inside Manifest & output alongside --manifest and --preflight.
    manifest_section = wf_help[wf_help.index("Manifest & output:") : wf_help.index("Site profile & storage:")]
    assert "--manifest" in manifest_section
    assert "--preflight" in manifest_section
    assert "--allow-realign" in manifest_section

    for cloud_p in (cloud_runner.build_parser(), cloud_remote.build_parser()):
        c_help = cloud_p.format_help()
        c_groups = [
            "Manifest & GCP storage:",
            "Execution topology & accelerators:",
            "Worker image & data handling:",
            "Budget & networking:",
        ]
        c_pos = [c_help.index(g) for g in c_groups]
        assert c_pos == sorted(c_pos)


def test_run_defaults_dead_knobs_removed_and_gpu_model_semantics(tmp_path: Path):
    """magnetar run defaults to local backend, drops Colab/shellout/duplicate knobs, and aligns --gpu-model."""
    parser = build_parser()

    ns_min = parser.parse_args(["run", "-o", str(tmp_path / "out")])
    assert ns_min.backend == "local"
    assert ns_min.preset == "auto"
    assert ns_min.species == "human"
    assert ns_min.genome_build == "GRCh38"
    assert ns_min.design_vaccine is True
    assert ns_min.use_gpu is False
    assert ns_min.gpu_type is None
    assert ns_min.existing_dir is None
    assert ns_min.vaxrank_arg is None
    assert ns_min.dry_run is False

    # Dead/duplicate CLI knobs are gone.
    for removed in (
        ["run", "-o", str(tmp_path), "--existing-rna-bam", "a.bam"],
        ["run", "-o", str(tmp_path), "--no-high-mem"],
        ["run", "-o", str(tmp_path), "--runplz-bin", "/bin/runplz"],
    ):
        with pytest.raises(SystemExit) as exc_info:
            parser.parse_args(removed)
        assert exc_info.value.code == 2

    # Both --gpu-model (canonical) and --gpu-type (OpenVax compatibility) populate gpu_type on run
    # without implicitly enabling --gpu.
    ns_model = parser.parse_args(["run", "-o", str(tmp_path), "--gpu-model", "A100"])
    ns_type = parser.parse_args(["run", "-o", str(tmp_path), "--gpu-type", "A100"])
    assert ns_model.gpu_type == "A100"
    assert ns_type.gpu_type == "A100"
    assert ns_model.use_gpu is False

    # Repeated dashed --vaxrank-arg tokens parse cleanly in order.
    ns_vx = parser.parse_args([
        "run",
        "-o",
        str(tmp_path),
        "--run-vaxrank",
        "--no-vaccine-design",
        "--vaxrank-arg=--num-workers",
        "--vaxrank-arg=4",
        "--vaxrank-arg=--duplicate-candidates",
        "--vaxrank-arg=best",
    ])
    assert ns_vx.run_vaxrank is True
    assert ns_vx.design_vaccine is False
    assert ns_vx.vaxrank_arg == ["--num-workers", "4", "--duplicate-candidates", "best"]

    # PipelineInputs normalizes legacy existing_rna_bam -> rna_bam and rejects conflicting values.
    norm_inp = PipelineInputs(existing_rna_bam="/data/rna.bam")
    assert norm_inp.rna_bam == "/data/rna.bam"
    with pytest.raises(ValueError, match="Conflicting rna_bam and existing_rna_bam"):
        PipelineInputs(rna_bam="/data/a.bam", existing_rna_bam="/data/b.bam")

    # build_plan auto-derives Colab high_mem from recommended RAM (>12 GB).
    small_plan = build_plan(
        PipelineInputs(sample="P1", rna_fastq_1="/data/r1.fq.gz"),
        output=str(tmp_path / "small"),
        tools=("piscem",),
    )
    assert small_plan.backend == "local"
    assert small_plan.high_mem == (small_plan.recommended_ram_gb > 12)


def test_shared_vaxrank_handoff_flags_across_run_assemble_and_finalize(tmp_path: Path):
    """run, assemble, and finalize parse identical Vaxrank handoff and purity options."""
    parser = build_parser()
    shared_vx = [
        "--run-vaxrank",
        "--no-vaccine-design",
        "--vaxrank-bin",
        "/opt/bin/vaxrank",
        "--vaxrank-output-dir",
        str(tmp_path / "vx"),
        "--vaxrank-arg=--num-workers",
        "--vaxrank-arg=8",
        "--cancer-type",
        "SKCM",
        "--tumor-purity",
        "0.75",
        "--allow-rna-purity-proxy",
    ]
    ns_run = parser.parse_args(["run", "-o", str(tmp_path / "r"), *shared_vx])
    ns_asm = parser.parse_args(["assemble", str(tmp_path / "r"), *shared_vx])
    ns_fin = parser.parse_args(["finalize", str(tmp_path / "r"), *shared_vx])

    for attr in (
        "run_vaxrank",
        "design_vaccine",
        "vaxrank_bin",
        "vaxrank_output_dir",
        "vaxrank_arg",
        "cancer_type",
        "tumor_purity",
        "allow_rna_purity_proxy",
    ):
        assert getattr(ns_run, attr) == getattr(ns_asm, attr) == getattr(ns_fin, attr), attr


def test_existing_dir_discovery_and_explicit_override(tmp_path: Path):
    """--existing-dir discovers pre-computed outputs and yields to explicit --existing-* overrides."""
    prior = tmp_path / "prior_run"
    (prior / "deepsomatic").mkdir(parents=True)
    (prior / "severus").mkdir(parents=True)
    (prior / "star").mkdir(parents=True)
    (prior / "arriba").mkdir(parents=True)
    (prior / "oarfish").mkdir(parents=True)
    (prior / "hla").mkdir(parents=True)

    somatic_vcf = prior / "deepsomatic" / "PT1.somatic.vcf.gz"
    sv_vcf = prior / "severus" / "PT1.somatic_sv.vcf.gz"
    rna_bam = prior / "star" / "PT1.Aligned.sortedByCoord.out.bam"
    fusions = prior / "arriba" / "arriba.fusions.tsv"
    expr = prior / "oarfish" / "gene_expression.tsv"
    hla_status = prior / "hla" / "PT1.mhc_allele_status.json"
    hla_alleles = prior / "hla" / "PT1.mhc_alleles.txt"
    for p in (somatic_vcf, sv_vcf, rna_bam, fusions, expr):
        p.write_text("stub\n", encoding="utf-8")
    hla_status.write_text("{}", encoding="utf-8")
    hla_alleles.write_text("HLA-A*01:01\nHLA-B*08:01\n", encoding="utf-8")

    discovered = discover_existing_inputs(prior)
    assert discovered["existing_vcf"] == str(somatic_vcf.resolve())
    assert discovered["existing_sv_vcf"] == str(sv_vcf.resolve())
    assert discovered["rna_bam"] == str(rna_bam.resolve())
    assert discovered["existing_fusions"] == str(fusions.resolve())
    assert discovered["existing_gene_expression"] == str(expr.resolve())
    assert discovered["existing_mhc_status"] == str(hla_status.resolve())
    assert discovered["existing_mhc_alleles"] == ("HLA-A*01:01", "HLA-B*08:01")

    # Failed prior run manifest fails closed rather than silently reusing partial artifacts.
    failed_dir = tmp_path / "failed_prior"
    failed_dir.mkdir()
    (failed_dir / "mhc_alleles.txt").write_text("HLA-A*01:01\n", encoding="utf-8")
    (failed_dir / "magnetar_manifest.json").write_text(json.dumps({"status": "error", "stages": {}}), encoding="utf-8")
    assert discover_existing_inputs(failed_dir) == {}

    override_vcf = tmp_path / "override.vcf.gz"
    override_vcf.write_text("override\n", encoding="utf-8")
    plan_out = tmp_path / "plan_out"
    rc = cli_main([
        "run",
        "--sample",
        "PT1",
        "--tumor-dna-bam",
        "/data/tumor.bam",
        "--existing-dir",
        str(prior),
        "--existing-vcf",
        str(override_vcf),
        "--tools",
        "t1k-dna",
        "--dry-run",
        "-o",
        str(plan_out),
    ])
    assert rc == 0
    plan_doc = json.loads((plan_out / "magnetar_plan.json").read_text(encoding="utf-8"))
    inp = plan_doc["inputs"]
    assert inp["existing_vcf"] == str(override_vcf)
    assert inp["existing_sv_vcf"] == str(sv_vcf.resolve())
    assert inp["rna_bam"] == str(rna_bam.resolve())
    assert inp["existing_mhc_alleles"] == ["HLA-A*01:01", "HLA-B*08:01"]


def test_workflow_build_plan_vs_submission_constraints_without_workers(tmp_path: Path):
    """Plan-only workflow build writes artifacts without workers; submission flags require --submit."""
    manifest = REPO_ROOT / "examples" / "pacbio_wgs_kinnex.yaml"

    # Execution flags rejected without --submit.
    with pytest.raises(SystemExit) as exc1:
        cli_main(["workflow", "build", "--manifest", str(manifest), "-o", str(tmp_path / "bad1"), "--run-vaxrank"])
    assert exc1.value.code == 2

    with pytest.raises(SystemExit) as exc2:
        cli_main([
            "workflow",
            "build",
            "--manifest",
            str(manifest),
            "-o",
            str(tmp_path / "bad2"),
            "--worker-lifetime-seconds",
            "3600",
        ])
    assert exc2.value.code == 2

    with pytest.raises(SystemExit) as exc3:
        cli_main([
            "workflow",
            "build",
            "--manifest",
            str(manifest),
            "-o",
            str(tmp_path / "bad3"),
            "--submit",
            "--no-reconcile",
        ])
    assert exc3.value.code == 2

    # Plan-only build with --gpu-model implicitly enables GPU and writes spec + script without launching workers.
    out_dir = tmp_path / "plan_only"
    rc = cli_main([
        "workflow",
        "build",
        "--manifest",
        str(manifest),
        "-o",
        str(out_dir),
        "--gpu-model",
        "A100",
        "--force-cpu",
        "pbfusion_*",
        "--slurm-runtime",
        "singularity",
    ])
    assert rc == 0
    spec_doc = json.loads((out_dir / "workflow_spec.json").read_text(encoding="utf-8"))
    assert spec_doc["runtime"]["use_gpu"] is True
    assert spec_doc["runtime"]["gpu_model"] == "A100"
    assert spec_doc["runtime"]["slurm_runtime"] == "singularity"


def test_openvax_router_previewed_commands_parse_cleanly(tmp_path: Path):
    """Representative OpenVax router commands (and live openvax.router when installed) parse cleanly."""
    parser = build_parser()
    manifest = str(REPO_ROOT / "examples" / "pacbio_wgs_kinnex.yaml")

    # Canonical OpenVax router shapes (Paths 2, 3, and 4 plan + submit).
    canonical_cmds: list[tuple[str, ...]] = [
        (
            "magnetar",
            "run",
            "--sample",
            "PT01",
            "--species",
            "human",
            "--genome-build",
            "GRCh38",
            "--backend",
            "local",
            "--output",
            str(tmp_path / "p2"),
            "--fail-fast",
            "--run-vaxrank",
            "--preset",
            "mhc-rna",
            "--tumor-dna-bam",
            "s3://bucket/t.cram",
            "--rna-bam",
            "/data/rna.bam",
            "--existing-vcf",
            "/data/som.vcf.gz",
            "--existing-sv-vcf",
            "/data/sv.vcf.gz",
            "--existing-mhc-alleles",
            "HLA-A*01:01,HLA-B*08:01",
            "--cancer-type",
            "SKCM",
            "--tumor-purity",
            "0.8000",
            "--gpu",
            "--gpu-type",
            "A100",
            "--vaxrank-arg=--mhc-predictor",
            "--vaxrank-arg=mhcflurry",
            "--vaxrank-arg=--num-workers",
            "--vaxrank-arg=8",
        ),
        (
            "magnetar",
            "workflow",
            "build",
            "--manifest",
            manifest,
            "--output",
            str(tmp_path / "p4_plan"),
            "--backend",
            "slurm",
            "--gpu",
            "--gpu-model",
            "A100",
            "--force-gpu",
            "align_*",
            "--force-cpu",
            "pbfusion_*",
        ),
        (
            "magnetar",
            "workflow",
            "build",
            "--manifest",
            manifest,
            "--output",
            str(tmp_path / "p4_sub"),
            "--backend",
            "gcp",
            "--submit",
            "--run-vaxrank",
            "--sample",
            "PT01",
            "--no-reconcile",
            "--worker-lifetime-seconds",
            "7200",
            "--allow-realign",
        ),
    ]
    for cmd in canonical_cmds:
        ns = parser.parse_args(list(cmd[1:]))
        assert ns.command in ("run", "workflow")

    # If sibling `openvax` is installed in the environment, also exercise real `route_request()` output directly.
    try:
        ov_router = importlib.import_module("openvax.router")
    except ImportError:
        return

    live_requests = [
        ov_router.OpenVaxRequest(
            sample="PT_HYBRID",
            output_dir=str(tmp_path / "ov_p2"),
            vcfs=("/data/som.vcf.gz",),
            tumor_dna_bam="s3://bucket/t.cram",
            rna_bam="/data/rna.bam",
            mhc_alleles=("HLA-A*01:01", "HLA-B*08:01"),
            use_gpu=True,
            gpu_type="A100",
            num_workers=4,
            duplicate_candidates="best",
        ),
        ov_router.OpenVaxRequest(
            sample="PT_RAW",
            output_dir=str(tmp_path / "ov_p3"),
            tumor_dna_fastq_1="/data/t1.fq.gz",
            tumor_dna_fastq_2="/data/t2.fq.gz",
            rna_fastq_1="/data/r1.fq.gz",
            rna_fastq_2="/data/r2.fq.gz",
            backend="gcp",
            use_gpu=True,
            gpu_type="G4",
        ),
        ov_router.OpenVaxRequest(
            sample="PT_WF",
            output_dir=str(tmp_path / "ov_p4"),
            manifest=manifest,
            backend="slurm",
            use_gpu=True,
            gpu_type="A100",
            submit_workflow=True,
            allow_realign=True,
            worker_lifetime_seconds=3600,
        ),
    ]
    for req in live_requests:
        decision = ov_router.route_request(req)
        assert decision.runs_magnetar is True
        for cmd in decision.commands:
            assert cmd[0] == "magnetar"
            ns = parser.parse_args(list(cmd[1:]))
            assert ns.command in ("run", "workflow")


def test_simplified_cli_first_time_help_remote_subnet_and_no_postprocess_alias():
    """First-time help is clear, postprocess alias is removed, and --remote-subnet replaces --h100-subnet."""
    root = build_parser()
    top_help = root.format_help()
    assert "First time here?" in top_help
    assert "docs/cli.md" in top_help

    cloud_help = _subparser(root, "cloud").format_help()
    assert "magnetar cloud launch" in cloud_help
    assert "magnetar cloud run" in cloud_help

    # Duplicate `postprocess` subcommand alias is gone (canonical command is `finalize`).
    with pytest.raises(SystemExit) as exc_pp:
        root.parse_args(["postprocess", "."])
    assert exc_pp.value.code == 2

    # `--remote-subnet` replaces misleading `--h100-subnet` on both cloud parsers.
    for cloud_p, base in (
        (cloud_runner.build_parser(), ["plan", "--directory", "."]),
        (cloud_remote.build_parser(), ["--manifest", "m.yaml", "--project", "p", "--subnet", "s", "--storage", "gs://b/p"]),
    ):
        ns = cloud_p.parse_args([*base, "--remote-subnet", "regions/us-central1/subnetworks/rem"])
        assert ns.remote_subnet == "regions/us-central1/subnetworks/rem"
        with pytest.raises(SystemExit) as exc_old:
            cloud_p.parse_args([*base, "--h100-subnet", "rem"])
        assert exc_old.value.code == 2
