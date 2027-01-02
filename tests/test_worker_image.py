"""Exercise both worker-image paths with only the files sent to a builder VM."""

import json
import os
import shutil
import subprocess
import sys

import pytest

from magnetar.cloud_pipeline import pins, runner, worker, worker_image


def stage_image_assets(tmp_path, monkeypatch, *, refresh):
    def capture(_config, **kwargs):
        return kwargs

    monkeypatch.setattr(runner, "bake_native_image", capture)
    build = runner.refresh_native_worker_image_stack if refresh else runner.bake_native_worker_image
    setup = build(
        None, image="updated" if refresh else "original",
        ref_gcs_uri="gs://test/ref.fa", gtf_gcs_uri="gs://test/genes.gtf",
    )
    subprocess.run(["bash", "-n"], input=setup["setup_script"], text=True, check=True)
    for name, path in setup["assets"].items():
        shutil.copyfile(path, tmp_path / name)
    assert setup["imports"] == runner.PREBAKED_IMPORTS
    return setup["env"]


def image_command(tmp_path, env, *args):
    return subprocess.check_output(
        [sys.executable, "-S", "worker_image.py", *args],
        cwd=tmp_path, env={"PATH": os.defpath, **env}, text=True,
    )


def stage_reference(root):
    (root / "ref.fa").write_text(">chr1\n" + "ACGT" * 32 + "\n")
    (root / "ref.fa.fai").write_text("chr1\t128\t6\t128\t129\n")
    attrs = 'gene_id "G1.3"; transcript_id "T1.2"; gene_name "G";'
    features = [("gene", 1, 98), ("transcript", 1, 98), ("exon", 1, 30), ("exon", 61, 98), ("CDS", 8, 28)]
    (root / "genes.gtf").write_text("".join(
        f"chr1\tfixture\t{kind}\t{start}\t{end}\t.\t+\t.\t{attrs}\n" for kind, start, end in features
    ))


@pytest.mark.parametrize("bad_row,reason", [
    ("chr1\ttruncated", "nine GTF fields"),
    ("chrMissing\tfixture\tgene\t1\t12\t.\t+\t.\t.", "missing from ref.fa.fai"),
])
def test_annotation_cache_rejects_invalid_input_before_writing(tmp_path, bad_row, reason):
    stage_reference(tmp_path)
    with (tmp_path / "genes.gtf").open("a") as gtf:
        gtf.write(bad_row + "\n")
    with pytest.raises(ValueError, match=reason):
        worker_image.build_annotation_cache(tmp_path)
    assert not (tmp_path / "coding.bed").exists()
    assert not (tmp_path / "annotation-cache-identity.json").exists()


def test_fresh_build_and_refresh_use_the_same_worker_requirements(tmp_path, monkeypatch):
    for refresh in (False, True):
        env = stage_image_assets(tmp_path, monkeypatch, refresh=refresh)
        specs = image_command(tmp_path, env, "requirements").splitlines()
        assert specs == list(pins.worker_pip_specs())
        env["VAXRANK_PIP_SPEC"] = "vaxrank @ file:///test.whl"
        custom = image_command(tmp_path, env, "requirements").splitlines()
        assert set(custom) - set(specs) == {env["VAXRANK_PIP_SPEC"]}
        assert set(specs) - set(custom) == {"vaxrank==" + pins.LATEST_PINS["vaxrank"]}


def test_refresh_reuses_verified_source_generations_and_original_size(tmp_path, monkeypatch):
    stage_reference(tmp_path)
    packages = pins.WORKER_BASE_PINS | pins.LATEST_PINS
    for name, release in packages.items():
        meta = tmp_path / f"{name.replace('-', '_')}-{release}.dist-info"
        meta.mkdir()
        (meta / "METADATA").write_text(f"Name: {name}\nVersion: {release}\n")
    (tmp_path / "ref.splice-hq.mmi").write_bytes(b"mmi")
    (tmp_path / "transcripts.fa").write_text(">T1.2\nACGT\n")
    (tmp_path / "transcripts.sfi").write_bytes(b"sfi")
    (tmp_path / "genes.bin").write_bytes(b"cache")
    env = stage_image_assets(tmp_path, monkeypatch, refresh=False)
    env.update(REF_SOURCE_SIZE="1234", REF_GCS_VERSION="101", GTF_GCS_VERSION="202",
               TRANSCRIPTS_GCS_URI="gs://test/transcripts.fa")
    image_command(tmp_path, env, "annotations", ".")
    assert (tmp_path / "coding.bed").read_text() == "chr1\t0\t53\n"
    assert (tmp_path / "genes_spans.bed").read_text() == "chr1\t0\t98\tG1.3\n"
    assert (tmp_path / "transcript_to_gene.tsv").read_text() == "T1.2\tG1\tG\n"
    assert (tmp_path / "junctions.bed").read_text().startswith("chr1\t29\t61\t")
    new = json.loads(image_command(tmp_path, env, "bake", ".", ".", "container"))
    assert new["ranking_packages"] == packages
    manifest = tmp_path / "bundle-identity.json"
    manifest.write_text(json.dumps(new))

    # No live URI lookup on refresh. The source may have been replaced since baking.
    env = stage_image_assets(tmp_path, monkeypatch, refresh=True)
    refreshed = json.loads(image_command(tmp_path, env, "refresh", ".", ".", "container"))
    assert refreshed == new | {"image_name": "updated"}
    manifest.write_text(json.dumps(refreshed))
    assert worker.verify_prebaked_reference(tmp_path, {"uri": "gs://test/ref.fa", "version": "101", "size": 1234})
    assert worker.verify_prebaked_reference(tmp_path, {"version": "102"}) is None
    assert worker.verify_prebaked_gtf(tmp_path, {"version": "202"})
    assert worker.verify_prebaked_mmi(tmp_path, "splice:hq", active_ref_sha256=new["ref"]["sha256"])
    assert worker.verify_prebaked_pbfusion_cache(tmp_path, active_gtf_sha256=new["gtf"]["sha256"])
    assert worker.verify_prebaked_spearfish_index(tmp_path, active_gtf_sha256=new["gtf"]["sha256"])


@pytest.mark.parametrize("changed", ["ref.fa", "ref.fa.fai", "genes.gtf", "transcripts.fa", "uri", "generation", "missing"])
def test_refresh_rejects_inconsistent_cache_inputs(tmp_path, monkeypatch, changed):
    stage_reference(tmp_path)
    (tmp_path / "transcripts.fa").write_text(">T1.2\nACGT\n")
    for key in ("REF", "GTF", "TRANSCRIPTS"):
        monkeypatch.setenv(f"{key}_GCS_URI", f"gs://test/{key}")
        monkeypatch.setenv(f"{key}_GCS_VERSION", "123")
    fresh = worker_image.bundle_identity(tmp_path, tmp_path, "container", refresh=False, packages={})
    manifest = tmp_path / "bundle-identity.json"
    manifest.write_text(json.dumps(fresh))
    if changed == "uri":
        monkeypatch.setenv("REF_GCS_URI", "gs://test/another.fa")
    elif changed == "generation":
        monkeypatch.setenv("GTF_GCS_VERSION", "124")
    elif changed == "missing":
        (tmp_path / "ref.fa").unlink()
    else:
        file = tmp_path / changed
        file.write_bytes(b"X" + file.read_bytes()[1:])
    with pytest.raises((ValueError, FileNotFoundError)):
        worker_image.bundle_identity(tmp_path, tmp_path, "container", refresh=True, packages={})
    assert json.loads(manifest.read_text()) == fresh
