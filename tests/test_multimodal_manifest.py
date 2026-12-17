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

"""Tests for multi-modality patient manifests, platform-aware minimap2, and Rust NanoPack2 QC."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

from magnetar import (
    PATIENT_MANIFEST_SCHEMA,
    AssayInput,
    PatientManifest,
    PipelineInputs,
    build_plan,
    discover_outputs,
    infer_minimap2_preset,
    infer_minimap2_preset_from_uri,
    load_patient_manifest,
    manifest_from_intake,
    render_runplz_script,
    run_doctor,
    save_patient_manifest,
    validate_manifest_uris,
)
from magnetar.cli import main as cli_main


def _full_seven_modality_manifest() -> PatientManifest:
    return PatientManifest(
        patient_id="IGI_PT01",
        genome_build="GRCh38",
        cancer_type="MEL",
        reference_fasta="gs://igi-refs/GRCh38.fa",
        annotation_gtf="gs://igi-refs/gencode.v46.gtf",
        assays=(
            AssayInput(
                assay_id="ilmn_wes_tumor",
                platform="illumina",
                assay_type="wes",
                role="tumor",
                aliquot_id="T-WES-1",
                fastq_1="gs://igi-bucket/PT01/ilmn_wes_tumor_R1.fastq.gz",
                fastq_2="gs://igi-bucket/PT01/ilmn_wes_tumor_R2.fastq.gz",
                target_bed="gs://igi-refs/twist_exome.bed",
            ),
            AssayInput(
                assay_id="ilmn_wes_normal",
                platform="illumina",
                assay_type="wes",
                role="normal",
                aliquot_id="N-WES-1",
                fastq_1="gs://igi-bucket/PT01/ilmn_wes_normal_R1.fastq.gz",
                fastq_2="gs://igi-bucket/PT01/ilmn_wes_normal_R2.fastq.gz",
            ),
            AssayInput(
                assay_id="ilmn_wgs_tumor",
                platform="illumina",
                assay_type="wgs",
                role="tumor",
                aliquot_id="T-WGS-1",
                bam="gs://igi-bucket/PT01/ilmn_wgs_tumor.cram",
            ),
            AssayInput(
                assay_id="ilmn_wgs_normal",
                platform="illumina",
                assay_type="wgs",
                role="normal",
                aliquot_id="N-WGS-1",
                bam="gs://igi-bucket/PT01/ilmn_wgs_normal.cram",
            ),
            AssayInput(
                assay_id="ont_wgs_tumor",
                platform="ont",
                assay_type="wgs",
                role="tumor",
                aliquot_id="T-ONT-1",
                fastq_1="gs://igi-bucket/PT01/ont_wgs_tumor.fastq.gz",
                chemistry="ont_r1041",
            ),
            AssayInput(
                assay_id="ont_wgs_normal",
                platform="ont",
                assay_type="wgs",
                role="normal",
                aliquot_id="N-ONT-1",
                fastq_1="gs://igi-bucket/PT01/ont_wgs_normal.fastq.gz",
            ),
            AssayInput(
                assay_id="pb_wgs_tumor",
                platform="pacbio_hifi",
                assay_type="wgs",
                role="tumor",
                aliquot_id="T-PB-1",
                fastq_1="gs://igi-bucket/PT01/pacbio_hifi_wgs_tumor.fastq.gz",
            ),
            AssayInput(
                assay_id="pb_wgs_normal",
                platform="pacbio_hifi",
                assay_type="wgs",
                role="normal",
                aliquot_id="N-PB-1",
                fastq_1="gs://igi-bucket/PT01/pacbio_hifi_wgs_normal.fastq.gz",
            ),
            AssayInput(
                assay_id="ilmn_bulk_rna_tumor",
                platform="illumina",
                assay_type="bulk_rna",
                role="tumor",
                fastq_1="gs://igi-bucket/PT01/ilmn_bulk_rna_R1.fastq.gz",
                fastq_2="gs://igi-bucket/PT01/ilmn_bulk_rna_R2.fastq.gz",
            ),
            AssayInput(
                assay_id="ilmn_scrna_tumor",
                platform="illumina",
                assay_type="scrna",
                role="tumor",
                fastq_1="gs://igi-bucket/PT01/ilmn_10x_scrna_R1.fastq.gz",
                fastq_2="gs://igi-bucket/PT01/ilmn_10x_scrna_R2.fastq.gz",
                chemistry="10x_v3",
                barcode_whitelist="gs://igi-refs/3M-february-2018.txt",
            ),
            AssayInput(
                assay_id="pb_scrna_tumor",
                platform="pacbio_hifi",
                assay_type="scrna",
                role="tumor",
                bam="gs://igi-bucket/PT01/pacbio_kinnex_scrna.bam",
                chemistry="kinnex_10x_3p",
            ),
        ),
    )


def test_seven_modality_manifest_roundtrip_and_projections(tmp_path):
    manifest = _full_seven_modality_manifest()
    assert manifest.modalities() == (
        "illumina_wes",
        "illumina_wgs",
        "ont_wgs",
        "pacbio_hifi_wgs",
        "illumina_bulk_rna",
        "illumina_scrna",
        "pacbio_hifi_scrna",
    )
    assert manifest.has_short_read_dna() is True
    assert manifest.has_long_read_dna() is True
    assert manifest.has_single_cell_rna() is True
    assert len(manifest.dna_pairs()) == 4
    assert len(manifest.rna_assays()) == 3
    assert validate_manifest_uris(manifest) == ()

    # Save & reload JSON round-trip
    out_json = save_patient_manifest(manifest, tmp_path / "igi_pt01.manifest.json")
    loaded = load_patient_manifest(out_json)
    assert loaded.to_dict()["schema"] == PATIENT_MANIFEST_SCHEMA
    assert loaded == manifest

    # Default projection selects Illumina WGS + Illumina bulk RNA
    default_inputs = loaded.to_pipeline_inputs()
    assert default_inputs.tumor_dna_bam == "gs://igi-bucket/PT01/ilmn_wgs_tumor.cram"
    assert default_inputs.normal_dna_bam == "gs://igi-bucket/PT01/ilmn_wgs_normal.cram"
    assert default_inputs.rna_fastq_1 == "gs://igi-bucket/PT01/ilmn_bulk_rna_R1.fastq.gz"
    assert default_inputs.long_reads is False
    assert default_inputs.purity_aliquot_id == "T-WGS-1"

    # PacBio HiFi WGS projection automatically sets long_reads=True and minimap2_preset='map-hifi'
    pb_inputs = loaded.to_pipeline_inputs(dna_modality="pacbio_hifi_wgs", rna_modality="pacbio_hifi_scrna")
    assert pb_inputs.long_reads is True
    assert pb_inputs.minimap2_preset == "map-hifi"
    assert pb_inputs.tumor_dna_fastq_1 and "pacbio_hifi_wgs_tumor" in pb_inputs.tumor_dna_fastq_1
    assert pb_inputs.rna_bam == "gs://igi-bucket/PT01/pacbio_kinnex_scrna.bam"

    # ONT WGS projection automatically sets minimap2_preset='map-ont'
    ont_inputs = loaded.to_pipeline_inputs(dna_modality="ont_wgs")
    assert ont_inputs.long_reads is True
    assert ont_inputs.minimap2_preset == "map-ont"

    # Validation errors
    with pytest.raises(ValueError, match="Duplicate assay_id"):
        PatientManifest(
            patient_id="DUP",
            assays=(
                AssayInput(assay_id="a1", platform="ont", assay_type="wgs", bam="/t.bam"),
                AssayInput(assay_id="a1", platform="ont", assay_type="wgs", bam="/n.bam"),
            ),
        )
    with pytest.raises(ValueError, match="at least one of"):
        AssayInput(assay_id="empty", platform="illumina", assay_type="wgs")


def test_minimap2_preset_inference_and_rust_nanopack2_qc(tmp_path):
    assert infer_minimap2_preset("pacbio_hifi", "wgs") == "map-hifi"
    assert infer_minimap2_preset("ont", "wgs") == "map-ont"
    assert infer_minimap2_preset("illumina", "wes") == "sr"
    assert infer_minimap2_preset("pacbio_hifi", "scrna") == "splice:hq"
    assert infer_minimap2_preset("ont", "bulk_rna") == "splice"
    assert infer_minimap2_preset_from_uri("gs://b/sample_revio_hifi.fq.gz") == "map-hifi"
    assert infer_minimap2_preset_from_uri("gs://b/sample_promethion.fq.gz") == "map-ont"

    plan = build_plan(
        PipelineInputs(
            sample="PB_01",
            tumor_dna_fastq_1="gs://b/pb_hifi_tumor.fq.gz",
            normal_dna_fastq_1="gs://b/pb_hifi_normal.fq.gz",
            long_reads=True,
            minimap2_preset="map-hifi",
        ),
        tools=("chopper", "minimap2", "cramino", "severus"),
        backend="brev",
    )
    assert plan.tool_names == ("chopper", "minimap2", "cramino", "severus")
    script = render_runplz_script(plan)
    ast.parse(script)
    assert '"map-hifi"' in script
    assert "chopper" in script and "cramino" in script
    assert "'cargo'" in script

    doc = run_doctor(tools=("chopper", "cramino"), backend="local")
    assert {c.name for c in doc.checks} == {"chopper", "cramino"}

    qc_dir = tmp_path / "out" / "qc"
    qc_dir.mkdir(parents=True)
    (qc_dir / "PB_01_tumor_dna.cramino.txt").write_text("N50: 18500\n", encoding="utf-8")
    discovered = discover_outputs(tmp_path / "out")
    assert len(discovered["qc"]) == 1


def test_intake_manifest_from_mixed_modalities_and_cli_run_manifest(tmp_path, capsys):
    uris = [
        "gs://igi/PT99_wes_tumor_R1.fastq.gz",
        "gs://igi/PT99_wes_tumor_R2.fastq.gz",
        "gs://igi/PT99_wes_normal_R1.fastq.gz",
        "gs://igi/PT99_wes_normal_R2.fastq.gz",
        "gs://igi/PT99_ont_wgs_tumor.fastq.gz",
        "gs://igi/PT99_ont_wgs_normal.fastq.gz",
        "gs://igi/PT99_pacbio_hifi_wgs_tumor.fastq.gz",
        "gs://igi/PT99_pacbio_hifi_wgs_normal.fastq.gz",
        "gs://igi/PT99_bulk_rna_R1.fastq.gz",
        "gs://igi/PT99_bulk_rna_R2.fastq.gz",
        "gs://igi/PT99_10x_scrna_R1.fastq.gz",
        "gs://igi/PT99_10x_scrna_R2.fastq.gz",
        "gs://igi/PT99_kinnex_scrna.bam",
    ]
    manifest = manifest_from_intake(uris, patient_id="PT99")
    assert set(manifest.modalities()) == {
        "illumina_wes",
        "ont_wgs",
        "pacbio_hifi_wgs",
        "illumina_bulk_rna",
        "illumina_scrna",
        "pacbio_hifi_scrna",
    }

    manifest_file = save_patient_manifest(manifest, tmp_path / "pt99_manifest.json")
    out_dir = tmp_path / "run_pb"
    rc = cli_main([
        "run",
        "--manifest", str(manifest_file),
        "--dna-modality", "pacbio_hifi_wgs",
        "--preset", "auto",
        "--output", str(out_dir),
        "--backend", "colab",
        "--dry-run",
        "--json",
    ])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["plan"]["inputs"]["minimap2_preset"] == "map-hifi"
    assert "severus" in [s["tool"] for s in payload["plan"]["stages"]]
    assert Path(payload["script_path"]).is_file()
