"""Exercise generated runplz stages with real reads, indexes and worker-local files."""

import gzip
import runpy
import shutil
import subprocess
from dataclasses import replace
from pathlib import Path

import pytest

from magnetar import BackendRuntimeConfig, compile_manifest_to_workflow, load_patient_manifest
from magnetar.submission import bind_external_inputs, submission_command, worker_workflow

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


@pytest.mark.skipif(not all(map(shutil.which, ("minimap2", "samtools"))), reason="alignment tools unavailable")
@pytest.mark.parametrize("platform", ["pacbio_hifi", "ont"])
def test_two_real_cpu_alignments(tmp_path, monkeypatch, platform):
    pytest.importorskip("runplz")
    from examples.colo829.benchmark import fixture

    fixture(tmp_path)
    ref = tmp_path / "ref.fa"
    sequence = ref.read_text().splitlines()[1]
    patient = load_patient_manifest(EXAMPLES / "pacbio_wgs_kinnex.yaml")
    assays = []
    for _, tumor, normal in patient.dna_pairs():
        for assay in (tumor, normal):
            lane_a = tmp_path / f"{assay.role} 1.fq"
            lane_b = tmp_path / f"{assay.role} 2.fq.gz"
            lane_a.write_text(f"@{assay.role}_1\n{sequence[2000:4000]}\n+\n{'I' * 2000}\n")
            lane_b.write_bytes(gzip.compress(f"@{assay.role}_2\n{sequence[6000:8000]}\n+\n{'I' * 2000}\n".encode()))
            assays.append(
                replace(
                    assay, platform=platform, ubam=None, fastq_1=lane_a.as_uri(), additional_fastq_1=(lane_b.as_uri(),)
                )
            )
    patient = replace(patient, assays=tuple(assays), reference_fasta=ref.as_uri())
    wf = worker_workflow(compile_manifest_to_workflow(patient, runtime=BackendRuntimeConfig(backend="local")))
    selected = tuple(s for s in wf.stages if s.stage_id.startswith("align_"))
    assert len(selected) == 2
    subprocess.run(["samtools", "faidx", ref], check=True)
    wf = bind_external_inputs(replace(wf, stages=selected))
    script = tmp_path / "driver.py"
    submission_command(wf, script, None)
    script.write_text(wf.render_runplz())
    worker = runpy.run_path(str(script))
    out = tmp_path / "outputs"
    monkeypatch.setenv("RUNPLZ_OUT", str(out))
    for stage in selected:
        role = "normal" if "normal_bam" in stage.outputs else "tumor"
        result = worker["stage_" + stage.stage_id].local()
        assert result["returncode"] == 0
        path = out / stage.outputs[role + "_bam"]
        header = subprocess.check_output(["samtools", "view", "-H", path], text=True)
        assay = next(a for a in assays if a.role == role)
        assert "SO:coordinate" in header and f"SM:{assay.assay_id}" in header
        rows = subprocess.check_output(["samtools", "view", path, "chr1:1-20000"], text=True)
        assert [row.split()[0] for row in rows.splitlines()] == [role + "_1", role + "_2"]


def test_changed_object_is_rejected_before_running_a_worker(tmp_path, monkeypatch):
    pytest.importorskip("runplz")
    from magnetar import Pipeline

    src = tmp_path / "sample.fastq"
    src.write_text("first")
    wf = (
        Pipeline("integrity", backend="local", output_uri=str(tmp_path))
        .stage(
            "copy",
            tool="minimap2",
            inputs={"source": src.as_uri()},
            outputs={"dest": "copy.txt"},
            shell="cat {source} > {dest}",
        )
        .build()
    )
    pinned = bind_external_inputs(wf)
    script = tmp_path / "worker.py"
    script.write_text(pinned.render_runplz())
    worker = runpy.run_path(str(script))
    src.write_text("other")
    monkeypatch.setenv("RUNPLZ_OUT", str(tmp_path / "out"))
    with pytest.raises((RuntimeError, ValueError, OSError)):
        worker["stage_copy"].local()
    assert not (tmp_path / "out/copy.txt").exists()
