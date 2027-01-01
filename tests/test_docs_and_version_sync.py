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

"""CI tests verifying README/quickstart commands, version sync, and living benchmark report (#167, #168, #169)."""

from __future__ import annotations

import json
import re
import tomllib
from pathlib import Path

from magnetar.cli import main as cli_main
from magnetar.cloud_pipeline import pins as ev_mod
from magnetar.cloud_pipeline import remote as lr_mod
from magnetar.stages import DefaultFastPipeline

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_documented_pacbio_non_spending_commands_succeed_and_preserve_inputs(tmp_path: Path, capsys):
    """#167: Non-spending README commands (DefaultFastPipeline, magnetar run --dry-run, workflow build) succeed."""
    manifest = REPO_ROOT / "examples" / "pacbio_wgs_kinnex.yaml"
    assert manifest.is_file()

    # 1. Typed Python inspection snippet from README.md
    pipe = DefaultFastPipeline.from_manifest(
        str(manifest),
        output_uri="gs://my-bucket/COLO829",
        gpu=True,
    )
    assert len(pipe.stages) >= 5
    assert any(st.tool == "minimap2" for st in pipe.stages)

    # 2. General preset runner dry-run preserves all 3 PacBio uBAMs (#123, #167)
    run_out = tmp_path / "pacbio_plan"
    rc_run = cli_main(["run", "--manifest", str(manifest), "--gpu", "--dry-run", "-o", str(run_out)])
    assert rc_run == 0
    plan_data = json.loads((run_out / "magnetar_plan.json").read_text(encoding="utf-8"))
    inp = plan_data["inputs"]
    assert inp["tumor_dna_ubam"] and inp["tumor_dna_ubam"].endswith("COLO829.hifi_reads.ubam")
    assert inp["normal_dna_ubam"] and inp["normal_dna_ubam"].endswith("COLO829BL.hifi_reads.ubam")
    assert inp["rna_ubam"] and inp["rna_ubam"].endswith("COLO829.kinnex_flnc.ubam")
    assert (run_out / "magnetar_pipeline.py").is_file()

    # 3. Compiled workflow build + tools --workflow inspection
    wf_out = tmp_path / "pacbio_wf"
    rc_wf = cli_main(["workflow", "build", "--manifest", str(manifest), "--gpu", "-o", str(wf_out)])
    assert rc_wf == 0
    wf_spec_path = wf_out / "workflow_spec.json"
    assert wf_spec_path.is_file()
    capsys.readouterr()
    rc_tools = cli_main(["tools", "--workflow", str(wf_spec_path), "--json"])
    assert rc_tools == 0
    tools_payload = json.loads(capsys.readouterr().out)
    assert isinstance(tools_payload, list) and len(tools_payload) >= 5

    # 4. README and compatibility docs accurately reflect scheduler-driven auto profile defaults
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    compat = (REPO_ROOT / "docs" / "compatibility.md").read_text(encoding="utf-8")
    lr_defaults = lr_mod.build_parser().parse_args(
        ["--manifest", "benchmarks/colo829-gdc-v49.yaml", "--project", "p", "--subnet", "s", "--storage", "gs://b/p"]
    )
    assert lr_defaults.pipeline_profile == "auto"
    assert lr_defaults.somatic_shards is None
    assert lr_defaults.mode == "full"
    from magnetar.cloud_pipeline import runner as cloud_runner

    runner_defaults = cloud_runner.build_parser().parse_args(["plan", "--directory", "."])
    assert runner_defaults.pipeline_profile == "auto"
    assert runner_defaults.somatic_shards is None
    assert "--pipeline-profile auto" in readme and "--pipeline-profile legacy" in readme
    assert "legacy" in compat and "fast" in compat and "ultra" in compat


def test_dependency_floors_and_worker_pins_synchronized_across_metadata_ci_and_docs():
    """#168: pyproject.toml, CI, COLO829 workers, and docs agree with zero stale 5.7/5.10/3.131 floors."""
    pyproj = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    extras = pyproj["project"]["optional-dependencies"]
    assert "runplz>=5.30.0" in extras["runplz"]
    assert "vaxrank>=4.0.0" in extras["vaxrank"]

    ci_yml = (REPO_ROOT / ".github" / "workflows" / "checks.yml").read_text(encoding="utf-8")
    bm_py = (REPO_ROOT / "magnetar" / "cloud_pipeline" / "runner.py").read_text(encoding="utf-8")
    prebake_sh = (REPO_ROOT / "magnetar" / "cloud_pipeline" / "prebake.sh").read_text(encoding="utf-8")
    worker_py = (REPO_ROOT / "magnetar" / "cloud_pipeline" / "worker.py").read_text(encoding="utf-8")

    # Extract worker runplz pin from benchmark.py and verify CI + prebake.sh + controller spec + compatibility.md match it
    m_pin = re.search(r'"runplz==([0-9.]+)"', bm_py)
    assert m_pin is not None
    worker_runplz = m_pin.group(1)
    assert f"runplz=={worker_runplz}" in ci_yml
    assert f"runplz=={worker_runplz}" in prebake_sh
    from magnetar.cloud import RemoteControllerSpec

    assert RemoteControllerSpec(project="demo-project", workflow_command="true").install_runplz_spec == f"runplz=={worker_runplz}"

    # Verify pins.worker_pip_specs() (used by runner.py refresh) and prebake.sh match every LATEST_PINS & WORKER_BASE_PINS entry
    worker_specs = set(ev_mod.worker_pip_specs())
    assert "pins.worker_pip_specs()" in bm_py
    for pkg, ver in {**ev_mod.WORKER_BASE_PINS, **ev_mod.LATEST_PINS}.items():
        pin = f"{pkg}=={ver}"
        assert pin in worker_specs, f"Missing {pin} in pins.worker_pip_specs()"
        if pkg != "vaxrank":
            assert pin in prebake_sh, f"Missing {pin} in magnetar/cloud_pipeline/prebake.sh"
        else:
            assert f'VAXRANK_PIP_SPEC:-{pin}' in prebake_sh, f"Missing {pin} in magnetar/cloud_pipeline/prebake.sh"

    # Verify Parabricks image tag in worker.py matches prebake.sh and compatibility.md
    m_img = re.search(r'PARABRICKS_IMAGE\s*=\s*"([^"]+)"', worker_py)
    assert m_img is not None
    pb_img = m_img.group(1)
    assert pb_img in prebake_sh

    compat = (REPO_ROOT / "docs" / "compatibility.md").read_text(encoding="utf-8")
    assert "5.30.0" in compat
    assert "4.0.0" in compat
    assert worker_runplz in compat
    assert pb_img in compat
    assert ev_mod.PINS["vaxrank"] in compat
    assert ev_mod.LATEST_PINS["vaxrank"] in compat

    # Active guides must not advertise stale runplz 5.7/5.10 or vaxrank 3.131 install floors
    for rel in ("README.md", "docs/dsl.md", "docs/index.md", "docs/tools.md"):
        text = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert "5.7.0" not in text, rel
        assert "5.10.0" not in text, rel
        assert "runplz 5.7" not in text, rel
        assert "5.30.0" in text, rel

    recipe = (REPO_ROOT / "docs" / "colo829-recipe.md").read_text(encoding="utf-8")
    assert "runplz 5.10.0" not in recipe
    assert worker_runplz in recipe
    assert "rank_unified" in recipe


def test_living_benchmark_report_version_stamp_and_sanitized_timings_json():
    """#169: docs/benchmarks.md is stamped with version/date matching colo829_timings.json and records failed r13 cleanly."""
    bench_md = (REPO_ROOT / "docs" / "benchmarks.md").read_text(encoding="utf-8")
    m_stamp = re.search(r"`?magnetar v(\d+\.\d+\.\d+)`? \(updated (\d{4}-\d{2}-\d{2})\)", bench_md)
    assert m_stamp is not None
    assert "FAILED / INCOMPLETE" in bench_md
    assert "136m 04s" in bench_md
    assert "colo829_3node_fast_v7" in bench_md

    timings_path = REPO_ROOT / "docs" / "benchmarks" / "colo829_timings.json"
    assert timings_path.is_file()
    data = json.loads(timings_path.read_text(encoding="utf-8"))
    assert data["schema"] == "magnetar.colo829_benchmark_summary.v1"
    assert data["report_version"] == m_stamp.group(1)
    assert data["updated_date"] == m_stamp.group(2)

    runs_by_id = {r["run_id"]: r for r in data["runs"]}
    assert runs_by_id["colo829_3node_fast_v7"]["status"] == "completed"
    r13 = runs_by_id["colo829_ultra_r13_4shard"]
    assert r13["status"] == "failed"
    assert r13["verified_endpoint"] is None
    assert r13["milestones_elapsed_seconds"]["rank_failed"] == 8164
    r16 = runs_by_id["colo829_ultra_r16_6shard_v0266"]
    assert r16["status"] == "completed"
    assert r16["correctness_gates_passed"] is True
    assert r16["elapsed_submit_to_verified_seconds"] == 7621.5
    r21 = runs_by_id["colo829_ultra_r21_6shard_v0274"]
    assert r21["status"] == "completed"
    assert r21["correctness_gates_passed"] is True
    assert r21["elapsed_submit_to_verified_seconds"] == 5478.0
    assert r21["wave1_and_wave2_complete_seconds"] == 3162.1
    assert r21["verified_counts"]["required_controls_recovered"] == 5
    assert r21["verified_counts"]["unassessed_hla_alleles"] == 0
    r23 = runs_by_id["colo829_ultra_r23_6shard_cram_v038"]
    assert r23["status"] == "completed"
    assert r23["correctness_gates_passed"] is True
    assert r23["elapsed_submit_to_verified_seconds"] == 4040.2
    assert r23["verified_counts"]["required_controls_recovered"] == 5
    assert r23["verified_counts"]["parakeet_clonality_healthy"] is True
    r25b = runs_by_id["colo829_ultra_r25b_6shard_cram_v0311"]
    assert r25b["status"] == "failed"
    assert r25b["verified_endpoint"] is None
    r26 = runs_by_id["colo829_ultra_r26_6shard_cram_v0315"]
    assert r26["status"] == "completed"
    assert r26["correctness_gates_passed"] is True
    assert r26["elapsed_submit_to_verified_seconds"] == 4843.8
    assert r26["elapsed_first_download_to_vaxrank_report_seconds"] == 4586.2
    assert r26["verified_counts"]["required_controls_recovered"] == 5
    assert r26["verified_counts"]["hla_alleles_intact"] == 5
    r28 = runs_by_id["colo829_ultra_r28_6shard_cram_v0322"]
    assert r28["status"] == "completed"
    assert r28["correctness_gates_passed"] is True
    assert r28["elapsed_dag_seconds"] == 3512.5
    assert r28["elapsed_first_download_to_vaxrank_report_seconds"] == 3280.0
    assert r28["verified_counts"]["required_controls_recovered"] == 5
    assert r28["verified_counts"]["flyby_clonality_healthy"] is True
    r29 = runs_by_id["colo829_ultra_r29_6shard_cram_v0323"]
    assert r29["status"] == "completed"
    assert r29["correctness_gates_passed"] is True
    assert r29["elapsed_dag_seconds"] == 4401.0
    assert r29["elapsed_first_download_to_vaxrank_report_seconds"] == 4105.4
    assert r29["verified_counts"]["required_controls_recovered"] == 5
    assert r29["verified_counts"]["flyby_clonality_healthy"] is True
    assert r29["verified_counts"]["vaxrank_pdf_bytes"] == 169228

    sv = data["sv_ablations_svtype_strict"]
    assert sv["require_matching_svtype"] is True
    assert sv["methods"]["sharded_plus_sidecar_6shard"]["valle_inclan_2022"]["tp"] == 46
    assert sv["methods"]["minisv_tier2_chm13_hprc"]["status"] == "failed_build"

    # #342: COLO829 benchmark/example manifests and truth use verified HLA-C*07:01 (not C*07:06).
    for rel in ("benchmarks/colo829-gdc-v49.yaml", "examples/pacbio_wgs_kinnex.yaml"):
        txt = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert "HLA-C*07:01" in txt and "HLA-C*07:06" not in txt, rel
    from magnetar.yaml_io import loads_yaml

    truth = loads_yaml((REPO_ROOT / "benchmarks" / "colo829_ms_truth.yaml").read_text(encoding="utf-8"))
    assert "HLA-C*07:01" in truth["germline_hla_alleles"]
    assert "HLA-C*07:06" not in truth["germline_hla_alleles"]
    assert "HLA-C*07:01" in truth["subline_loh_alleles"]
    assert "HLA-C*07:06" not in truth["subline_loh_alleles"]


def test_docs_links_cli_guide_and_no_stale_readme_floors():
    """All relative Markdown links resolve, docs/cli.md is synced, and README reflects vaxrank>=4.0.0."""
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert "vaxrank>=4.0.0" in readme
    assert "3.156.0" not in readme
    assert "docs/cli.md" in readme

    cli_doc = (REPO_ROOT / "docs" / "cli.md").read_text(encoding="utf-8")
    for required in (
        "magnetar run",
        "magnetar workflow build",
        "magnetar cloud launch",
        "magnetar finalize",
        "--remote-subnet",
        "MAGNETAR_MAX_CROSS_REGION_RUN_GIB",
    ):
        assert required in cli_doc
    assert "--h100-subnet" not in cli_doc

    # Superseded Dec 18-20 narratives live under docs/archive/, not top-level docs/.
    for archived in ("colo829-rerun.md", "colo829-h100.md", "colo829-speed-plan.md"):
        assert not (REPO_ROOT / "docs" / archived).exists()
        assert (REPO_ROOT / "docs" / "archive" / archived).is_file()

    link_re = re.compile(r"\[[^\]]*\]\(([^)]+)\)", re.DOTALL)
    broken: list[tuple[str, str]] = []
    for md in [REPO_ROOT / "README.md", *sorted((REPO_ROOT / "docs").rglob("*.md"))]:
        txt = md.read_text(encoding="utf-8")
        for m in link_re.finditer(txt):
            raw = m.group(1).strip()
            if raw.startswith(("http://", "https://", "#", "mailto:")):
                continue
            target = raw.split("#", 1)[0]
            if not target:
                continue
            if not (md.parent / target).resolve().exists():
                broken.append((str(md.relative_to(REPO_ROOT)), raw))
    assert broken == []
