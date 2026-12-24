"""End-to-end boundaries for sample identity, HLA evidence and scheduling."""

import gzip
import json
import shutil
import subprocess
from dataclasses import replace
from pathlib import Path

import pytest

from magnetar.assemble import assemble_vaxrank_inputs, build_vaxrank_command, discover_outputs, run_vaxrank
from magnetar.cli import main
from magnetar.consensus import classify_assay_platform, reconcile_somatic_vcfs
from magnetar.hla import parse_t1k_alleles, reconcile_hla, typing_reads
from magnetar.manifest import load_patient_manifest
from magnetar.planner import build_plan
from magnetar.read_inputs import prepare_libraries, receipt_files
from magnetar.runner import publication_snapshot, publish_curated_outputs_to_cloud, render_runplz_script, run_pipeline
from magnetar.scheduler import SchedulerPolicy, plan_autonomous_schedule
from magnetar.workflow import BackendRuntimeConfig, compile_manifest_to_workflow

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def test_projection_checks_normal_and_rna_identity():
    pm = load_patient_manifest(EXAMPLES / "pacbio_wgs_kinnex.yaml")
    _, tumor, normal = pm.dna_pairs()[0]
    rna = pm.rna_assays()[0]
    with pytest.raises(ValueError, match="requires a normal"):
        replace(pm, assays=(replace(tumor, matched_normal_id=tumor.assay_id), normal)).to_pipeline_inputs()
    with pytest.raises(ValueError, match="Multiple"):
        replace(
            pm, assays=(replace(tumor, matched_normal_id=None), normal, replace(normal, assay_id="other"))
        ).dna_pairs()
    scoped = replace(
        pm,
        assays=(
            replace(tumor, specimen_id="A", timepoint="1"),
            normal,
            replace(rna, specimen_id="B", timepoint="2", role="normal"),
        ),
    )
    assert scoped.to_pipeline_inputs().rna_ubam is None
    with pytest.raises(ValueError, match="compatible RNA"):
        scoped.to_pipeline_inputs(rna_modality=rna.modality_key)


def test_mixed_platforms_and_independent_typing():
    pm = load_patient_manifest(EXAMPLES / "pacbio_wgs_kinnex.yaml")
    ilmn = load_patient_manifest(EXAMPLES / "illumina_wes_rna.yaml")
    pair = pm.dna_pairs()[0][1:]
    inputs = replace(pm, assays=(*pair, ilmn.rna_assays()[0])).to_pipeline_inputs()
    plan = build_plan(inputs)
    assert {"star", "arriba", "piscem", "pbstarphase", "t1k-dna"} <= set(plan.tool_names)
    assert "oarfish" not in plan.tool_names
    assert ilmn.to_pipeline_inputs().dna_assay_type == "wes"


@pytest.mark.skipif(not shutil.which("samtools"), reason="samtools unavailable")
def test_single_and_paired_reads_survive_typing(tmp_path):
    for flags in ((0,), (77, 141), (77, 141, 0)):
        sam = tmp_path / "in.sam"
        sam.write_text(
            "@HD\tVN:1.6\n@SQ\tSN:chr6\tLN:2000\n"
            + "".join(
                (
                    f"pair\t{flag}\t*\t0\t0\t*\t*\t0\t0\tACGT\tIIII\n"
                    if flag
                    else "single\t0\tchr6\t100\t60\t4M\t*\t0\t0\tACGT\tIIII\n"
                )
                for flag in flags
            )
        )
        bam = tmp_path / "reads.bam"
        subprocess.run(["samtools", "view", "-b", "-o", bam, sam], check=True)
        argv, count = typing_reads(bam, tmp_path / "t", 1)
        assert count == len(flags)
        if 0 in flags:
            assert argv[0] == "-u"
            opener = gzip.open if argv[1].endswith(".gz") else open
            with opener(argv[1], "rt") as handle:
                assert handle.read().count("ACGT") == len(flags)
        else:
            assert argv[::2] == ["-1", "-2"]


def test_normal_allele_survives_tumor_dropout_and_disputes_block_ranking(tmp_path):
    dna = tmp_path / "t1k_dna"
    dna.mkdir()
    normal = dna / "tumor_name_normal_dna_genotype.tsv"
    normal.write_text("HLA-A\t2\tHLA-A*02:01\t10\t60\tHLA-A*03:01\t10\t60\nHLA-B\t2\tHLA-B*08:01\t10\t0\t.\t0\t-1\n")
    (dna / "tumor_name_tumor_dna_genotype.tsv").write_text("HLA-A\t1\tHLA-A*02:01\t20\t60\t.\t0\t-1\n")
    assert parse_t1k_alleles(normal) == ["HLA-A*02:01", "HLA-A*03:01"]
    assert assemble_vaxrank_inputs(tmp_path).mhc_alleles == ("HLA-A*02:01", "HLA-A*03:01")
    second = tmp_path / "normal.pbstarphase.json"
    for allele, status in (("03:01:01", "confirmed"), ("24:02", "conflict")):
        second.write_text(json.dumps({"gene_details": {"HLA-A": {"diplotypes": [{"hap1": allele, "hap2": "02:01"}]}}}))
        assert reconcile_hla(normal, second)["HLA-A"]["status"] == status
    result = assemble_vaxrank_inputs(tmp_path)
    assert not result.mhc_alleles
    with pytest.raises(ValueError, match="HLA-A"):
        run_vaxrank(result)


def test_lanes_receipts_and_failed_discovery(tmp_path):
    fq = tmp_path / "a.fq"
    fq.write_bytes(b"@one\nAC\n+\nII\n")
    second = tmp_path / "b.fq.gz"
    second.write_bytes(gzip.compress(b"@two\nTG\n+\nII\n"))
    inputs = {"rna_fastq_1_lanes": [str(fq), str(second)]}
    ready = prepare_libraries(inputs, tmp_path, 2, lambda name, work: Path(name), lambda: None)
    with gzip.open(ready["rna_fastq_1"]) as stream:
        assert stream.read() == fq.read_bytes() + gzip.decompress(second.read_bytes())
    bam = tmp_path / "test.rna.splice.bam"
    bam.write_bytes(b"123")
    assert not receipt_files(tmp_path, [bam.name])
    Path(str(bam) + ".bai").write_bytes(b"idx")
    before = receipt_files(tmp_path, [bam.name])
    bam.write_bytes(b"456")
    assert before and before != receipt_files(tmp_path, [bam.name])
    assert discover_outputs(tmp_path)["rna_bam"] == [bam]
    (tmp_path / "magnetar_manifest.json").write_text('{"status":"failed","stages":{}}')
    assert not discover_outputs(tmp_path)["rna_bam"]
    with pytest.raises(ValueError, match="incomplete"):
        assemble_vaxrank_inputs(tmp_path)


def test_unknown_platform_gets_no_support_flags(tmp_path):
    assert classify_assay_platform("control") == "unknown"
    vcf = tmp_path / "somatic.vcf"
    vcf.write_text("##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n1\t3\t.\tA\tT\t50\tPASS\t.\n")
    result = tmp_path / "result.vcf"
    reconcile_somatic_vcfs({"control": vcf}, result)
    row = result.read_text().splitlines()[-1]
    assert "SR_SUPPORTED" not in row and "LR_SUPPORTED" not in row
    reconcile_somatic_vcfs({"control": vcf}, result, assay_platforms={"control": "pacbio_hifi"})
    assert "LR_SUPPORTED" in result.read_text().splitlines()[-1]
    assembled = assemble_vaxrank_inputs(tmp_path)
    assert "mhcflurry" in build_vaxrank_command(assembled)
    assert "mhcflurry" not in build_vaxrank_command(assembled, extra_args=["--predictor=netmhcpan"])


def test_scheduler_never_creates_unbound_partitions():
    wf = compile_manifest_to_workflow(
        EXAMPLES / "pacbio_wgs_kinnex.yaml",
        runtime=BackendRuntimeConfig(backend="gcp", use_gpu=True, gcp_project="demo", gcp_zone="us-east1-b"),
    )
    plan = plan_autonomous_schedule(wf, SchedulerPolicy(max_concurrent_machines=1))
    assert plan.peak_concurrent_machines == 1
    assert sum(a.estimated_duration_s for a in plan.machine_allocations) == pytest.approx(
        plan.estimated_wall_clock_s, abs=1
    )
    fast = plan_autonomous_schedule(wf, SchedulerPolicy(max_concurrent_machines=24, target_wall_clock_s=600))
    assert all(a.count == 1 for a in fast.machine_allocations)


def test_select_a_visit_without_borrowing_rna(tmp_path):
    manifest = EXAMPLES / "multisite_multimodal.yaml"
    patient = load_patient_manifest(manifest)
    assert len(patient.specimens()) == 2
    with pytest.raises(ValueError, match="Matched 2"):
        patient.select_specimen()
    baseline = patient.select_specimen(timepoint="baseline")
    assert len(baseline.dna_pairs()) == 2
    assert baseline.to_pipeline_inputs().rna_assay_id == "primary_t0_rna"
    assert not baseline.has_til_vdj_data()
    assert (
        main(
            [
                "run",
                "--manifest",
                str(manifest),
                "--timepoint",
                "progression",
                "--dry-run",
                "--suspected-purity",
                "0.44",
                "--suspected-cancer-type",
                "SKCM",
                "-o",
                str(tmp_path),
            ]
        )
        == 0
    )
    inputs = json.loads((tmp_path / "magnetar_plan.json").read_text())["inputs"]
    assert inputs["site"] == "lung_met" and inputs["normal_assay_id"] is None
    assert inputs["dna_assay_id"] == "lung_met_t1_ont" and inputs["rna_assay_id"] == "lung_met_t1_scrna"
    assert inputs["suspected_purity"] == 0.44 and inputs["tumor_purity"] is None
    assert inputs["suspected_cancer_type"] == "SKCM"
    wrong = {
        "sample": "PT42",
        "status": "ok",
        "stages": {},
        "collection": {"timepoint": "progression", "site": "lung_met"},
    }
    (tmp_path / "magnetar_manifest.json").write_text(json.dumps(wrong))
    with pytest.raises(ValueError, match="different collection"):
        assemble_vaxrank_inputs(tmp_path, sample="PT42", existing_inputs=baseline.to_pipeline_inputs())


def test_current_delivery_inventory_and_verified_files(tmp_path):
    pytest.importorskip("runplz")
    staging, sink = tmp_path / "source", tmp_path / "destination"
    staging.mkdir()
    (staging / "prior-design.csv").write_text("old")
    (staging / "evidence.tsv").write_text("current")
    (staging / "magnetar_pipeline.py").write_text("worker script")
    (staging / "magnetar_plan.json").write_text("input uris")
    manifest = {"status": "ok", "stages": {"evidence": {"status": "ok", "outputs": ["evidence.tsv"]}}}
    (staging / "magnetar_manifest.json").write_text(json.dumps(manifest))
    before = publication_snapshot(staging)
    (staging / "ranked.csv").write_text("current design")
    (staging / "external").symlink_to(staging / "prior-design.csv")
    receipt = publish_curated_outputs_to_cloud(staging, {}, sink_dir=sink, before_postprocessing=before)
    assert receipt["published_files"] == ["evidence.tsv", "magnetar_manifest.json", "ranked.csv"]
    assert receipt["publication"]["destinations"][0]["manifest_sha256"]
    assert (sink / "ranked.csv").read_text() == "current design"
    assert not (sink / "prior-design.csv").exists()
    assert not (sink / "external").exists()
    (staging / "evidence.tsv").unlink()
    with pytest.raises(ValueError, match="Missing"):
        publish_curated_outputs_to_cloud(staging, {}, sink_dir=sink)


def test_unprovisioned_remote_worker_fails_before_submission(tmp_path):
    patient = load_patient_manifest(EXAMPLES / "pacbio_wgs_kinnex.yaml")
    inputs = replace(patient.to_pipeline_inputs(), use_gpu=True)
    plan = build_plan(inputs, output=str(tmp_path), backend="gcp")
    with pytest.raises(ValueError, match="worker-image.*pbfusion"):
        run_pipeline(plan, runplz_bin="/usr/bin/false")
    rendered = render_runplz_script(replace(plan, worker_image="registry.example/validated:1"))
    assert "Image.from_registry('registry.example/validated:1')" in rendered
    assert rendered.index("missing_commands =") < rendered.index("inputs = prepare_libraries(")
    assert rendered.index("starphase_future = starphase_pool.submit") < rendered.index('if "deepsomatic" in stages and')
    compile(rendered, "worker.py", "exec")
