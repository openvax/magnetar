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
    assert "trufflepig" in plan.tool_names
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
    patient_plan = json.loads((tmp_path / "magnetar_plan.json").read_text())
    tools = {stage["tool"] for stage in patient_plan["stages"]}
    assert "simpleaf" in tools
    assert not tools.intersection({"star", "arriba", "t1k-rna", "piscem", "trufflepig"})
    inputs = patient_plan["inputs"]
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


def test_fingerprint_ignores_missing_filtered_and_non_diploid_calls(tmp_path):
    from magnetar.read_inputs import fingerprint_status, panel_concordance

    panel = tmp_path / "panel.vcf"
    calls = [
        (".", "0|1", "1/0"), ("PASS", "1/1", "0/0"), ("LowQual", "1/1", "1/1"),
        (".", "1", "1"), (".", "./.", "./."), (".", "0/1", "0/."),
    ]
    panel.write_text("".join(
        f"chr1\t{i}\t.\tA\tC\t.\t{filt}\t.\tDP:GT\t12:{a}\t13:{b}\n"
        for i, (filt, a, b) in enumerate(calls, 1)
    ))
    assert panel_concordance(panel) == {
        "shared_snps": 2, "matching_snps": 1, "concordance": 0.5, "status": "LOW_OVERLAP",
    }
    assert fingerprint_status(10, 9) == "MATCH"
    assert fingerprint_status(10, 8) == "BORDERLINE"
    assert fingerprint_status(10, 7) == "POSSIBLE_SAMPLE_SWAP"


@pytest.mark.skipif(not (shutil.which("samtools") and shutil.which("bcftools")), reason="needs samtools and bcftools")
def test_pre_call_alignment_checks_reject_swaps_and_reference_mismatch(tmp_path):
    from magnetar.read_inputs import check_alignments

    ref = tmp_path / "ref.fa"
    ref.write_text(">chr1\n" + "A" * 2000 + "\n")
    subprocess.run(["samtools", "faidx", ref], check=True)
    positions = range(101, 1601, 150)
    panel = tmp_path / "panel.vcf"
    panel.write_text(
        "##fileformat=VCFv4.2\n##contig=<ID=chr1,length=2000>\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n"
        + "".join(f"chr1\t{i}\t.\tA\tC\t.\tPASS\t.\n" for i in positions)
    )

    def bam(name, base, size=2000):
        path = tmp_path / (name + ".bam")
        seq = "A" * 40 + base + "A" * 39
        sam = f"@HD\tVN:1.6\tSO:coordinate\n@SQ\tSN:chr1\tLN:{size}\n@RG\tID:g\tSM:{name}\n"
        sam += "".join(
            f"r{i}_{j}\t0\tchr1\t{i - 40}\t60\t80M\t*\t0\t0\t{seq}\t{'I' * 80}\tRG:Z:g\n"
            for i in positions for j in range(12)
        )
        subprocess.run(["samtools", "view", "-bo", path, "-"], input=sam, text=True, check=True)
        subprocess.run(["samtools", "index", path], check=True)
        return path

    normal = bam("normal", "C")
    report = tmp_path / "alignment_qc.json"
    good = check_alignments({"normal": normal, "tumor": bam("tumor", "C")}, report, panel, ref)
    assert good["dna_pair"]["matching_snps"] == 10
    from magnetar import PipelineInputs

    inputs = PipelineInputs(
        sample="Test", reference_fasta=str(ref), normal_dna_bam=str(normal),
        tumor_dna_bam=str(tmp_path / "tumor.bam"), fingerprint_panel_vcf=str(panel),
    )
    with pytest.raises(ValueError, match="both normal and tumor"):
        build_plan(replace(inputs, normal_dna_bam=None), tools=("cramino",), backend="local")
    assert good["alignments"]["normal"]["mapped_segments"] == 120
    run = tmp_path / "run"
    swapped = replace(inputs, tumor_dna_bam=str(bam("other", "A")))
    plan = build_plan(swapped, tools=("cramino",), backend="local", output=str(run))
    with pytest.raises(RuntimeError, match="Pipeline exited"):
        run_pipeline(plan, fail_fast=True)
    failed = json.loads((run / "alignment_qc.json").read_text())
    assert failed["status"] == "failed" and failed["dna_pair"]["matching_snps"] == 0
    assert failed["dna_pair"]["status"] == "POSSIBLE_SAMPLE_SWAP"
    assert list(json.loads((run / "magnetar_manifest.json").read_text())["stages"]) == ["alignment_qc"]
    with pytest.raises(ValueError, match="Incompatible alignment references"):
        check_alignments({"normal": normal, "tumor": bam("other_build", "C", 2200)}, report)


@pytest.mark.skipif(not shutil.which("samtools"), reason="samtools unavailable")
@pytest.mark.parametrize("orphan", (False, True))
def test_parallel_hla_fastq_streams_retain_every_name_and_base(tmp_path, orphan):
    import random

    rng = random.Random(93)
    reads = {f"molecule{i}": "".join(rng.choices("ACGT", k=2800)) for i in range(50)}
    sam = "@HD\tVN:1.6\n@SQ\tSN:chr6\tLN:30000\n"
    sam += "".join(
        f"{name}\t0\tchr6\t101\t60\t2800M\t*\t0\t0\t{seq}\t{'I' * len(seq)}\n" for name, seq in reads.items()
    )
    if orphan:
        sam += "orphan\t77\t*\t0\t0\t*\t*\t0\t0\tACGT\tIIII\n"
        reads["orphan"] = "ACGT"
    bam = tmp_path / "input.bam"
    subprocess.run(["samtools", "view", "-bo", bam, "-"], check=True, input=sam, text=True)
    args, count = typing_reads(bam, tmp_path / "normal", 3)
    assert args[0] == "-u" and count == len(reads)
    opener = gzip.open if args[1].endswith(".gz") else open
    with opener(args[1], "rt") as fastq:
        observed = {name[1:].strip().removesuffix("/1"): seq.strip()
                    for name, seq, _, _ in zip(fastq, fastq, fastq, fastq, strict=True)}
    assert observed == reads


def test_hifi_compiled_typing_depends_only_on_normal_and_reconciles_no_call(tmp_path):
    manifest = load_patient_manifest(EXAMPLES / "pacbio_wgs_kinnex.yaml")
    wf = compile_manifest_to_workflow(manifest, output=str(tmp_path))
    typing = next(stage for stage in wf.stages if stage.tool == "t1k-dna")
    assert len(typing.depends_on) == 1
    normal = wf.stage_map()[typing.depends_on[0]]
    assert normal.outputs["normal_bam"] == typing.inputs["normal_bam"]
    assert "tumor_bam" not in typing.inputs
    assert "independent" in typing.outputs
    primary = tmp_path / typing.outputs["genotype"]
    primary.parent.mkdir(parents=True)
    primary.write_text("HLA-A\t1\tHLA-A*01:11N\t0.905797\t0\t.\t0\t-1\n")
    second = tmp_path / typing.outputs["independent"]
    second.write_text(json.dumps({"gene_details": {"HLA-A": {
        "diplotypes": [{"hap1": "01:01:01", "hap2": "02:01:01"}],
    }}}))
    assembled = assemble_vaxrank_inputs(tmp_path)
    assert "HLA-A" in assembled.unresolved_hla_loci
    retained = json.loads((tmp_path / "hla_concordance.json").read_text())["HLA-A"]
    assert retained["status"] == "no_call"
    assert retained["independent"] == [["HLA-A*01:01", "HLA-A*02:01"]]
    assert retained["t1k"] == []
