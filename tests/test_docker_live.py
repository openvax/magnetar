"""Opt-in Docker integration checks. See docs/local-smoke-tests.md."""

import csv
import os
import random
import shutil
import subprocess
from dataclasses import replace
from pathlib import Path

import pytest

from magnetar import (
    AssayInput,
    PatientManifest,
    Pipeline,
    compile_manifest_to_workflow,
    save_workflow_spec,
)
from magnetar.submission import submit_workflow
from magnetar.workflow import BackendRuntimeConfig, ResourceProfile, StageSpec


@pytest.fixture
def live(tmp_path, monkeypatch):
    image = os.environ.get("MAGNETAR_LIVE_IMAGE")
    if not image:
        pytest.skip("Set MAGNETAR_LIVE_IMAGE for the explicit Docker integration test")
    monkeypatch.chdir(tmp_path)
    return tmp_path, image


def submit(root, wf, manifest, *, rank):
    script = root / "driver.py"
    script.write_text(wf.render_runplz())
    save_workflow_spec(wf, root / "workflow_spec.json")
    result = submit_workflow(
        wf, script, manifest, lifetime=None, rank=rank, sample=None, reconcile=False
    )
    assert result["state"] == "completed"
    print(result)
    return result


def test_paired_docker_handoff(live):
    root, image = live
    randomizer = random.Random(321)
    reference = "".join(randomizer.choices("ACGT", k=20000))
    (root / "reference.fa").write_text(">chr1\n" + reference + "\n")
    assays = []
    for i, (sample, role, kind) in enumerate(
        (
            ("tumor", "tumor", "wgs"),
            ("normal", "normal", "wgs"),
            ("rna", "tumor", "bulk_rna"),
        )
    ):
        read = reference[3000:5000]
        sam = "@HD\tVN:1.6\tSO:unknown\n"
        for j in range(8):
            sam += f"{sample}_{j}\t4\t*\t0\t0\t*\t*\t0\t0\t{read}\t{'I' * 2000}\tMM:Z:C+m,0;\tML:B:C,200\n"
        subprocess.run(
            ["samtools", "view", "-bo", sample + ".bam", "-"],
            input=sam,
            text=True,
            check=True,
        )
        assays.append(
            AssayInput(sample, "pacbio_hifi", kind, role, ubam=sample + ".bam")
        )
    manifest = PatientManifest(
        patient_id="demo", reference_fasta="reference.fa", assays=tuple(assays)
    )
    rt = BackendRuntimeConfig(
        backend="local",
        handoff_root="/workspace/published",
        max_workers=3,
        max_cpus=6,
        max_memory_gb=6,
    )
    spec = compile_manifest_to_workflow(
        manifest,
        output=str(root),
        runtime=replace(rt, max_cpus=None, max_memory_gb=None),
        run_name="paired",
    )
    alignments = [
        replace(
            s,
            container_image=image,
            resources=ResourceProfile(min_cpu=2, min_memory_gb=2),
        )
        for s in spec.stages
        if s.stage_id.startswith("align_")
    ]
    assert len(alignments) == 3
    inputs = {
        key: path
        for s in alignments
        for key, path in s.outputs.items()
        if key.endswith("_bam")
    }
    verify = StageSpec(
        stage_id="verify",
        tool="samtools",
        container_image=image,
        resources=ResourceProfile(min_cpu=1, min_memory_gb=1),
        depends_on=tuple(s.stage_id for s in alignments),
        inputs=inputs,
        outputs={"report": "verified.tsv"},
        shell="""for bam in {tumor_bam} {normal_bam} {rna_bam}; do
        samtools quickcheck "$bam"
        test "$(samtools view -c "$bam" chr1)" -eq 8
        test "$(samtools view "$bam" chr1 | grep -c 'MM:Z:.*ML:B:C,200')" -eq 8
        samtools view "$bam" chr1 | cut -f 1 >> {report}
    done""",
    )
    wf = replace(spec, runtime=rt, stages=(*alignments, verify), output_uri=str(root))

    submit(root, wf, manifest, rank=False)
    report = next((root / "jobs").rglob("verified.tsv"))
    assert sorted(report.read_text().splitlines()) == sorted(
        f"{s}_{i}" for s in ("tumor", "normal", "rna") for i in range(8)
    )


def test_selected_colo829_ranking(live):
    root, image = live
    data = os.environ.get("MAGNETAR_COLO829_FIXTURE")
    if not data:
        pytest.skip(
            "Set MAGNETAR_COLO829_FIXTURE to the absolute public fixture directory"
        )
    src = Path(data)
    for name in [
        "colo829_selected.vcf",
        "colo829_srr8615617.bam",
        "colo829_srr8615617.bam.bai",
    ]:
        shutil.copyfile(src / name, root / name)
    wf = (
        Pipeline("COLO829", backend="local", output_uri=str(root))
        .stage(
            "selected_calls",
            tool="python",
            image=image,
            cpu=1,
            ram_gb=1,
            inputs={"raw": "colo829_selected.vcf"},
            outputs={"vcf": "calls/COLO829.somatic_snv.vcf"},
            shell="grep -q '^#CHROM' {raw} && cp {raw} {vcf}",
        )
        .stage(
            "aligned_rna",
            tool="python",
            image=image,
            cpu=1,
            ram_gb=1,
            inputs={
                "raw": "colo829_srr8615617.bam",
                "index": "colo829_srr8615617.bam.bai",
            },
            outputs={"bam": "rna/tumor_rna.bam", "bai": "rna/tumor_rna.bam.bai"},
            shell="gzip -t {raw} && cp {raw} {bam} && cp {index} {bai}",
        )
        .build()
    )
    m = PatientManifest(
        patient_id="COLO829", existing_mhc_alleles=("HLA-A*01:01", "HLA-B*08:01")
    )

    result = submit(root, wf, m, rank=True)
    for key, path in result["outputs"].items():
        with Path(path).open() as stream:
            if key == "topiary":
                assert next(
                    (line for line in stream if not line.startswith("#")), ""
                ).startswith("prediction_id\t")
                assert next(stream, "").strip()
            else:
                assert next(csv.DictReader(stream), None)
