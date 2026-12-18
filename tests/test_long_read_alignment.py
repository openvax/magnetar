"""Local alignment smoke test. No backend credentials or cloud jobs."""

import random
import runpy
import shutil
import subprocess
from pathlib import Path

import pytest

from magnetar import AssayInput, PatientManifest, compile_manifest_to_workflow


def _plan(tmp_path, realign):
    assays = []
    for sample, role, assay in (("T", "tumor", "wgs"), ("N", "normal", "wgs"), ("RNA", "tumor", "bulk_rna")):
        path = str(tmp_path / f"{sample}.bam")
        args = {"bam": path, "realign": True} if realign else {"ubam": path}
        assays.append(AssayInput(sample, "pacbio_hifi", assay, role, **args))
    manifest = PatientManifest(
        patient_id="Test", reference_fasta=str(tmp_path / "test reference.fa"), assays=tuple(assays)
    )
    return compile_manifest_to_workflow(manifest, output=str(tmp_path / "plan"), runtime=None, allow_realign=realign)


@pytest.mark.parametrize("realign", [False, True])
def test_alignment_dependencies(tmp_path, realign):
    stages = _plan(tmp_path, realign).stage_map()
    align = [s for s in stages.values() if s.stage_id.startswith("align_")]
    assert len(align) == 3
    for stage in align:
        assert not stage.depends_on
        assert stage.shell and ("samtools reset" in stage.shell) == realign
        assert "samtools index" in stage.shell
        assert all("{" + name + "}" in stage.shell for name in stage.outputs)
    splice = next(s for s in align if "splice:hq" in s.shell)
    for stage in stages.values():
        if stage.tool in ("pbfusion", "oarfish", "longcallr"):
            assert stage.depends_on == (splice.stage_id,)
            assert splice.outputs["rna_bam"] in stage.inputs.values()


@pytest.mark.parametrize("realign", [False, True])
def test_local_minimap2_and_samtools(tmp_path, monkeypatch, realign):
    if not shutil.which("samtools") or not shutil.which("minimap2"):
        pytest.skip("Requires samtools with reset and minimap2")
    pytest.importorskip("runplz", minversion="5.0.0")
    wf = _plan(tmp_path, realign)
    rng = random.Random(11)
    genome = "".join(rng.choices("ACGT", k=20000))
    (tmp_path / "test reference.fa").write_text(">chr1\n" + genome + "\n")
    for i, sample in enumerate(("T", "N", "RNA")):
        start = (i + 1) * 3000
        read = genome[start : start + 2000]
        pos = f"0\tchr1\t{start + 1}\t60\t2000M" if realign else "4\t*\t0\t0\t*"
        sam = (
            "@HD\tVN:1.6\n@SQ\tSN:chr1\tLN:20000\n"
            f"{sample}\t{pos}\t*\t0\t0\t{read}\t{'I' * 2000}\tMM:Z:C+m,0;\tML:B:C,200\n"
        )
        subprocess.run(
            ["samtools", "view", "-bo", str(tmp_path / f"{sample}.bam"), "-"], input=sam, text=True, check=True
        )
    path = tmp_path / "example.py"
    path.write_text(wf.render_runplz())
    driver = runpy.run_path(str(path))
    out = tmp_path / "outputs"
    monkeypatch.setenv("RUNPLZ_OUT", str(out))
    for s in wf.stages:
        if not s.stage_id.startswith("align_"):
            continue
        receipt = driver["stage_" + s.stage_id].local()
        assert receipt["returncode"] == 0
        bam, index = (out / p for p in s.outputs.values())
        assert index.is_file()
        row = subprocess.check_output(["samtools", "view", str(bam), "chr1"], text=True)
        assert len(row.splitlines()) == 1
        assert row.startswith(Path(next(iter(s.file_lists.values()))[0]).stem + "\t")
        assert "MM:Z:C+m,0;" in row and "ML:B:C,200" in row
