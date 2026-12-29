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

"""Tests for magnetar I/O, vendor/PDF intake, DAG planner, runplz runner, and assembly."""

from __future__ import annotations

import ast
import gzip
import importlib.util
import json
import re
import zlib
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import patch

import pytest

from magnetar import (
    PRESETS,
    TOOLS,
    DataURI,
    OutputLocation,
    PipelineInputs,
    assemble_vaxrank_inputs,
    build_command,
    build_plan,
    classify_clinical_uris,
    extract_uris_from_pdf,
    get_preset,
    get_tool,
    intake_from_sources,
    list_presets,
    list_tools,
    new_run_id,
    normalize_ensembl_id,
    render_runplz_script,
    repair_wrapped_uris,
    rollup_gencode_quant_to_gene_tsv,
    rollup_oarfish_gencode_to_gene_tsv,
    run_pipeline,
)
from magnetar.assemble import _prefer_t1k_genotype_files
from magnetar.cli import main as cli_main


def _make_minimal_pdf(lines: list[str], dest: Path) -> Path:
    """Create a valid minimal single-page PDF with a FlateDecode text stream."""
    escaped = [
        line.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        for line in lines
    ]
    ops = ["BT /F1 10 Tf 36 750 Td"]
    for idx, text in enumerate(escaped):
        if idx > 0:
            ops.append("0 -14 Td")
        ops.append(f"({text}) Tj")
    ops.append("ET")
    stream_bytes = zlib.compress("\n".join(ops).encode("latin-1"))

    objects = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R >>\nendobj\n",
        (
            f"4 0 obj\n<< /Length {len(stream_bytes)} /Filter /FlateDecode >>\nstream\n".encode("ascii")
            + stream_bytes
            + b"\nendstream\nendobj\n"
        ),
    ]
    buf = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objects:
        offsets.append(len(buf))
        buf.extend(obj)
    xref_pos = len(buf)
    buf.extend(f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode("ascii"))
    for off in offsets[1:]:
        buf.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    buf.extend(
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("ascii")
    )
    dest.write_bytes(bytes(buf))
    return dest


def test_run_id_time_order_name_and_suffix():
    with patch("magnetar.io.datetime") as clock:
        clock.now.return_value = datetime(2026, 12, 31, 23, 59, 59, tzinfo=UTC)
        first = new_run_id("../Zeta / test_V7")
        second = new_run_id("../Zeta / test_V7")
        clock.now.assert_called_with(UTC)
        assert re.fullmatch("2026-12-31-23h59m59s-zeta-test-v7-[a-f0-9]{10}", first)
        assert first != second
        clock.now.return_value = datetime(2027, 1, 1, tzinfo=UTC)
        assert first < new_run_id("alpha")
        assert "-patient-" not in new_run_id("alpha", sample="patient")
        assert "-alpha-PT01-T2-" in new_run_id("alpha", sample="../PT01/T2")
        assert "-alpha-PT01-T2-" in new_run_id("alpha", sample="PT01_T2")
        assert "-a-b-C-D-" in new_run_id("a_b", sample="C..._D")
        assert new_run_id("x" * 120).startswith("2027-01-01-00h00m00s-" + "x" * 40 + "-")
    with pytest.raises(ValueError, match="Run name"):
        new_run_id("../...")


def test_named_run_cli_cloud_staging(tmp_path, capsys):
    root = "gs://example-outputs/cohort"
    assert cli_main([
        "run", "--output", root + "/", "--run-name", "Baseline v2",
        "--sample", "SYNTHETIC", "--staging-dir", str(tmp_path),
        "--rna-fastq-1", "/data/r1.fq.gz", "--tools", "piscem", "--dry-run", "--json",
    ]) == 0
    result = json.loads(capsys.readouterr().out)
    run_id = result["run_id"]
    assert "-baseline-v2-SYNTHETIC-" in run_id
    assert result["output_uri"] == f"{root}/{run_id}"
    assert result["staging_dir"] == str(tmp_path.resolve() / run_id)
    plan = json.loads(Path(result["plan_path"]).read_text(encoding="utf-8"))
    assert plan["run_id"] == run_id
    created = datetime.fromisoformat(plan["run_created_at"])
    assert created.tzinfo == UTC
    assert run_id.startswith(created.strftime("%Y-%m-%d-%Hh%Mm%Ss-"))
    assert plan["output"]["prefix"] == f"cohort/{run_id}"


def test_data_uri_and_cloud_output_locations():
    cram = DataURI.parse("s3://clinical-bucket/cohort/patient1_tumor.cram")
    assert cram.scheme == "s3"
    assert cram.bucket == "clinical-bucket"
    assert cram.is_cram is True
    assert cram.is_remote is True
    assert cram.index_uri == "s3://clinical-bucket/cohort/patient1_tumor.cram.crai"

    bam = DataURI.parse("gs://my-gcp-bucket/samples/normal.bam")
    assert bam.scheme == "gs"
    assert bam.file_format == "bam"
    assert bam.index_uri == "gs://my-gcp-bucket/samples/normal.bam.bai"

    sra = DataURI.parse("SRR8615617")
    assert sra.uri == "https://sra-pub-run-odp.s3.amazonaws.com/sra/SRR8615617/SRR8615617"
    assert sra.file_format == "sra"

    s3_out = OutputLocation.parse("s3://vax-results/patient_01/")
    assert s3_out.is_cloud is True
    assert s3_out.scheme == "s3"
    assert s3_out.bucket == "vax-results"
    assert s3_out.prefix == "patient_01"

    gs_out = OutputLocation.parse("gs://vax-gcs/patient_01")
    assert gs_out.is_cloud is True
    assert gs_out.scheme == "gs"

    with pytest.raises(ValueError, match="Unsupported output scheme"):
        OutputLocation.parse("ftp://unsupported.example.org/out")


def test_pdf_vendor_intake_wrapped_uris_bostongene_tempus_and_bucket_keys(tmp_path):
    pdf_path = _make_minimal_pdf(
        [
            "BostonGene / Tempus Clinical Data Delivery Manifest",
            "Sample: BG010720",
            "Tumor DNA CRAM: s3://bostongene-deliveries/BG010720/",
            "BG010720_tumor_wgs.cram",
            "Normal DNA CRAM: s3://bostongene-deliveries/BG010720/",
            "BG010720_normal_blood.cram",
            "Tumor RNA R1: gs://clinical-rna-bucket/BostonGene-BG010720_Tumor-RNA_RNASeq-",
            "tumor_R1.fastq.gz",
            "Tumor RNA R2: gs://clinical-rna-bucket/BostonGene-BG010720_Tumor-RNA_RNASeq-",
            "tumor_R2.fastq.gz",
            "Tempus VCF: s3://tempus-deliveries/TL-23-7CM8EEGZ/annotated_filtered.vcf.gz",
        ],
        tmp_path / "clinical_delivery.pdf",
    )
    uris = extract_uris_from_pdf(pdf_path)
    assert "s3://bostongene-deliveries/BG010720/BG010720_tumor_wgs.cram" in uris
    assert "s3://bostongene-deliveries/BG010720/BG010720_normal_blood.cram" in uris
    assert "gs://clinical-rna-bucket/BostonGene-BG010720_Tumor-RNA_RNASeq-tumor_R1.fastq.gz" in uris
    assert "gs://clinical-rna-bucket/BostonGene-BG010720_Tumor-RNA_RNASeq-tumor_R2.fastq.gz" in uris
    assert "s3://tempus-deliveries/TL-23-7CM8EEGZ/annotated_filtered.vcf.gz" in uris

    report = intake_from_sources([pdf_path])
    assert report.sample == "BG010720"
    assert "bostongene" in report.vendor_hints
    assert "tempus" in report.vendor_hints
    slots = report.slots_dict()
    assert slots["tumor_dna_bam"].endswith("BG010720_tumor_wgs.cram")
    assert slots["normal_dna_bam"].endswith("BG010720_normal_blood.cram")
    assert slots["rna_fastq_1"].endswith("_R1.fastq.gz")
    assert slots["rna_fastq_2"].endswith("_R2.fastq.gz")
    assert slots["existing_vcf"].endswith("annotated_filtered.vcf.gz")
    assert any("CRAM alignment detected" in w for w in report.warnings)

    # Separate Bucket + Path lines in a clinical email/PDF
    sep_text = "S3 Bucket: tempus-partner-data\nPath: cohort1/TL-24-ABC123_tumor_rna.bam\n"
    sep_uris = repair_wrapped_uris(sep_text)
    assert "tempus-partner-data" in sep_uris
    sep_report = classify_clinical_uris(
        ["s3://tempus-partner-data/cohort1/TL-24-ABC123_tumor_rna.bam", "SRR8615617"]
    )
    assert sep_report.slots_dict()["rna_bam"].endswith("TL-24-ABC123_tumor_rna.bam")


def test_registry_presets_and_modern_2026_defaults():
    tools = list_tools()
    assert {t.name for t in tools} == set(TOOLS)
    for t in tools:
        assert t.runtime_profile in {"cpu", "gpu_optional", "gpu"}
        if t.default_in_auto:
            assert t.runtime_profile in {"cpu", "gpu_optional"}
        assert get_tool(t.name) == t
    assert {p.name for p in list_presets()} == set(PRESETS)

    # Modern openvax default uses C++/Rust only: minibwa + strelka2 + manta + t1k-dna + star + arriba + piscem
    ov_preset = get_preset("openvax")
    assert "minibwa" in ov_preset.tools
    assert "strelka2" in ov_preset.tools
    assert "manta" in ov_preset.tools
    assert "t1k-dna" in ov_preset.tools
    assert "piscem" in ov_preset.tools
    assert "mutect2" not in ov_preset.tools
    assert "lilac" not in ov_preset.tools

    # Long-read preset uses minimap2 + deepsomatic + hiphase + severus + t1k-dna + oarfish
    lr_preset = get_preset("openvax-longread")
    assert "minimap2" in lr_preset.tools
    assert "deepsomatic" in lr_preset.tools
    assert "hiphase" in lr_preset.tools
    assert "severus" in lr_preset.tools
    assert "oarfish" in lr_preset.tools


def test_planner_cram_cloud_outputs_and_dag_chaining():
    plan = build_plan(
        PipelineInputs(
            sample="PATIENT_01",
            tumor_dna_fastq_1="s3://in-bucket/t_R1.fq.gz",
            tumor_dna_fastq_2="s3://in-bucket/t_R2.fq.gz",
            normal_dna_fastq_1="s3://in-bucket/n_R1.fq.gz",
            normal_dna_fastq_2="s3://in-bucket/n_R2.fq.gz",
            rna_fastq_1="gs://rna-bucket/rna_R1.fq.gz",
            rna_fastq_2="gs://rna-bucket/rna_R2.fq.gz",
            annotation_gtf="/refs/gencode.gtf",
        ),
        output="s3://out-bucket/patient_01",
        preset="auto",
        backend="brev",
    )
    assert plan.tool_names == (
        "minibwa",
        "strelka2",
        "bcftools-germline",
        "manta",
        "t1k-dna",
        "mhc-baf",
        "star",
        "arriba",
        "t1k-rna",
        "piscem",
    )
    assert plan.output.is_cloud is True
    assert any("verify final delivery under s3://out-bucket/patient_01" in n for n in plan.notes)
    assert any("Arriba (-d)" in n for n in plan.notes)

    # Auto preset with use_gpu=True on short-read FASTQs promotes directly to openvax-gpu
    gpu_auto = build_plan(
        PipelineInputs(
            sample="PATIENT_GPU_AUTO",
            tumor_dna_fastq_1="s3://in-bucket/t_R1.fq.gz",
            tumor_dna_fastq_2="s3://in-bucket/t_R2.fq.gz",
            normal_dna_fastq_1="s3://in-bucket/n_R1.fq.gz",
            normal_dna_fastq_2="s3://in-bucket/n_R2.fq.gz",
            use_gpu=True,
        ),
        preset="auto",
        backend="gcp",
    )
    assert gpu_auto.tool_names[:2] == ("parabricks", "deepsomatic")
    assert gpu_auto.runtime_profile == "gpu"

    # Tumor-only short-read DNA auto-substitutes DeepSomatic in place of paired-only Strelka2
    tumor_only = build_plan(
        PipelineInputs(
            sample="TUMOR_ONLY",
            tumor_dna_fastq_1="s3://in-bucket/t_R1.fq.gz",
            tumor_dna_fastq_2="s3://in-bucket/t_R2.fq.gz",
        ),
        preset="auto",
        backend="gcp",
    )
    assert "deepsomatic" in tumor_only.tool_names
    assert "strelka2" not in tumor_only.tool_names

    # Long-read ONT workflow selects minimap2 + deepsomatic + bcftools-germline + hiphase + severus + t1k-dna + mhc-baf + t1k-rna + oarfish
    lr_plan = build_plan(
        PipelineInputs(
            sample="ONT_01",
            tumor_dna_fastq_1="/data/t.fq.gz",
            normal_dna_fastq_1="/data/n.fq.gz",
            rna_fastq_1="/data/rna_ont.fq.gz",
            transcriptome_fasta="/refs/cdna.fa.gz",
            long_reads=True,
        ),
        output="gs://ont-results/ont_01",
        preset="auto",
    )
    assert lr_plan.tool_names == (
        "minimap2",
        "deepsomatic",
        "bcftools-germline",
        "hiphase",
        "severus",
        "t1k-dna",
        "mhc-baf",
        "t1k-rna",
        "oarfish",
    )

    # Non-human CRAM without reference_fasta must fail loudly
    with pytest.raises(ValueError, match="--reference-fasta"):
        build_plan(
            PipelineInputs(sample="DOG1", species="dog", tumor_dna_bam="/data/dog.cram"),
            tools=("t1k-dna",),
        )


def test_render_runplz_script_valid_python_with_cram_cloud_sync_and_modern_tools():
    plan = build_plan(
        PipelineInputs(
            sample="P_FULL",
            genome_build="GRCh38",
            tumor_dna_fastq_1="s3://in/t1.fq.gz",
            tumor_dna_fastq_2="s3://in/t2.fq.gz",
            normal_dna_fastq_1="s3://in/n1.fq.gz",
            normal_dna_fastq_2="s3://in/n2.fq.gz",
            rna_fastq_1="gs://in/r1.fq.gz",
            rna_fastq_2="gs://in/r2.fq.gz",
            annotation_gtf="/refs/gencode.gtf",
        ),
        output="s3://results-bucket/P_FULL",
        tools=(
            "minibwa", "mutect2", "strelka2", "bcftools-germline", "manta",
            "delly", "sniffles2", "lilac", "t1k-dna", "mhc-baf", "star",
            "arriba", "t1k-rna", "piscem", "oarfish", "kallisto", "salmon",
        ),
        backend="colab",
    )
    script = render_runplz_script(plan)
    ast.parse(script)
    assert "gpu=None" in script
    assert f"min_memory={plan.recommended_ram_gb}" in script
    assert "lh3/minibwa" in script
    assert '"index", "-t"' in script and '"index", "-o"' not in script
    assert "map -t" in script
    assert "piscem" in script and "piscem-infer" in script
    assert '"quant", "-i", str(map_stem), "-l", "auto"' in script
    assert 'id_col="target_name", tpm_col="tpm"' in script
    assert "oarfish" in script
    assert "sync_outputs_to_cloud" not in script
    assert "awscli" in script and "gsutil" in script
    assert '"-T", str(ref_fa)' in script  # CRAM decoding support
    assert "--wildcards" not in script  # portable tarfile extraction for LILAC
    assert 'manifest["status"] = "ok"' in script
    assert script.index('if "minibwa" in stages') < script.index("Prepare MHC + APM BAM slices")

    cmd = build_command("/tmp/magnetar_pipeline.py", staging_dir="/tmp/stage", backend="colab", runplz_bin="/bin/runplz")
    assert cmd == ("/bin/runplz", "--outputs-dir", "/tmp/stage", "colab", "/tmp/magnetar_pipeline.py")


def test_assemble_and_par_y_safe_gencode_rollup(tmp_path):
    assert normalize_ensembl_id("ENSG00000123456.1") == "ENSG00000123456"
    assert normalize_ensembl_id("ENSG00000123456.1_PAR_Y") == "ENSG00000123456_PAR_Y"

    out_dir = tmp_path / "run_out"
    (out_dir / "mutect2").mkdir(parents=True)
    (out_dir / "mutect2" / "P1.mutect2.somatic_snv_indel.vcf.gz").write_bytes(b"vcf")
    (out_dir / "manta").mkdir()
    (out_dir / "manta" / "P1.manta.somaticSV.vcf.gz").write_bytes(b"sv")
    (out_dir / "germline").mkdir()
    (out_dir / "germline" / "P1.germline.vcf.gz").write_bytes(b"germ")
    (out_dir / "star").mkdir()
    (out_dir / "star" / "P1.Aligned.sortedByCoord.out.bam").write_bytes(b"bam")
    (out_dir / "arriba").mkdir()
    (out_dir / "arriba" / "fusions.tsv").write_text(
        "#gene1\tgene2\tsplit_reads1\tsplit_reads2\tpeptide_sequence\n"
        "BRAF\tAKAP9\t12\t8\tMAAAAK|LLLLVV\n",
        encoding="utf-8",
    )
    (out_dir / "lilac").mkdir()
    (out_dir / "lilac" / "P1.lilac.tsv").write_text(
        "Genes\tAllele\tRefTotal\tTumorTotal\tTumorCopyNumber\n"
        "MHC_CLASS_1\tA*01:01\t100\t200\t0.00\n"
        "MHC_CLASS_1\tB*08:01\t100\t200\t0.00\n",
        encoding="utf-8",
    )
    (out_dir / "piscem").mkdir()
    (out_dir / "piscem" / "quant.sf").write_text(
        "Name\tLength\tEffectiveLength\tTPM\tNumReads\n"
        "ENST00000123456.1|ENSG00000123456.1|-|-|G1-201|G1|1000|\t1000\t800\t12.0\t100\n"
        "ENST00000123458.2|ENSG00000123456.1|-|-|G1-202|G1|900|\t900\t700\t30.0\t200\n"
        "ENST00000123457.1_PAR_Y|ENSG00000123456.1_PAR_Y|-|-|G1Y-201|G1Y|1000|\t1000\t800\t58.0\t400\n",
        encoding="utf-8",
    )

    # Pure-Python GENCODE roll-up preserves _PAR_Y and sums isoforms cleanly
    rolled_tsv = rollup_gencode_quant_to_gene_tsv(
        out_dir / "piscem" / "quant.sf",
        tmp_path / "check_rollup.tsv",
        id_col="Name",
        tpm_col="TPM",
    )
    rolled_text = rolled_tsv.read_text(encoding="utf-8")
    assert "ENSG00000123456\tG1\t42.000000" in rolled_text
    assert "ENSG00000123456_PAR_Y\tG1Y\t58.000000" in rolled_text

    assembled = assemble_vaxrank_inputs(out_dir, sample="P1", cloud_output_uri="s3://results/P1")
    flags = list(assembled.recommended_vaxrank_flags)
    for flag in ("--vcf", "--germline-vcf", "--bam", "--input-manifest", "--mhc-alleles-file", "--gene-expression", "--reference-fallback"):
        assert flag in flags
    assert "--fusions" not in flags
    assert "--sv-vcf" not in flags
    assert "--gene-expression-table" not in flags
    vcf_values = [flags[i + 1] for i, tok in enumerate(flags) if tok == "--vcf"]
    assert any(v.endswith("P1.mutect2.somatic_snv_indel.vcf.gz") for v in vcf_values)
    assert any(v.endswith("P1.manta.somaticSV.vcf.gz") for v in vcf_values)
    manifest_idx = flags.index("--input-manifest")
    assert assembled.vaxrank_input_manifest_path == flags[manifest_idx + 1]
    manifest_doc = json.loads(Path(flags[manifest_idx + 1]).read_text(encoding="utf-8"))
    assert manifest_doc["schema"] == "vaxrank.input_manifest.v1"
    assert manifest_doc["inputs"][0]["format"] == "fusions"
    assert manifest_doc["inputs"][0]["path"].endswith("fusions.tsv")
    fb_idx = flags.index("--reference-fallback")
    assert flags[fb_idx + 1] == "always"
    assert assembled.cloud_output_uri == "s3://results/P1"
    assert assembled.fusions_path and assembled.fusions_path.endswith("fusions.tsv")
    assert assembled.fusions_paths == (assembled.fusions_path,)

    # Explicit reference_fallback override and validation
    assembled_rna_alt = assemble_vaxrank_inputs(out_dir, sample="P1", reference_fallback="rna_alt")
    fb_idx2 = assembled_rna_alt.recommended_vaxrank_flags.index("--reference-fallback")
    assert assembled_rna_alt.recommended_vaxrank_flags[fb_idx2 + 1] == "rna_alt"
    with pytest.raises(ValueError, match="reference_fallback"):
        assemble_vaxrank_inputs(out_dir, sample="P1", reference_fallback="invalid")


def test_cli_end_to_end_intake_and_cloud_dry_run(tmp_path, capsys):
    assert cli_main(["tools", "--json"]) == 0
    tools_payload = json.loads(capsys.readouterr().out)
    assert {"minibwa", "piscem", "oarfish", "manta", "sniffles2", "lilac"} <= {t["name"] for t in tools_payload}

    assert cli_main(["presets", "--json"]) == 0
    presets_payload = json.loads(capsys.readouterr().out)
    assert {"auto", "openvax", "openvax-longread", "mhc-rna", "rna-quant"} <= {p["name"] for p in presets_payload}

    pdf_path = _make_minimal_pdf(
        [
            "s3://vendor-bucket/PFO99/PFO99_tumor.cram",
            "s3://vendor-bucket/PFO99/PFO99_normal.cram",
            "gs://vendor-rna/PFO99_rna_R1.fastq.gz",
            "gs://vendor-rna/PFO99_rna_R2.fastq.gz",
        ],
        tmp_path / "manifest.pdf",
    )
    assert cli_main(["intake", str(pdf_path), "--json"]) == 0
    intake_payload = json.loads(capsys.readouterr().out)
    assert intake_payload["resolved_inputs"]["tumor_dna_bam"].endswith("PFO99_tumor.cram")

    staging = tmp_path / "stage_out"
    rc = cli_main([
        "run",
        "--intake", str(pdf_path),
        "--preset", "openvax",
        "--output", "s3://my-vax-outputs/PFO99",
        "--staging-dir", str(staging),
        "--backend", "colab",
        "--dry-run",
        "--json",
    ])
    assert rc == 0
    run_payload = json.loads(capsys.readouterr().out)
    assert run_payload["executed"] is False
    assert run_payload["output_uri"] == "s3://my-vax-outputs/PFO99"
    script_path = Path(run_payload["script_path"])
    assert script_path.is_file()
    ast.parse(script_path.read_text(encoding="utf-8"))

    # Missing runplz raises FileNotFoundError when execute=True on a remote backend
    plan = build_plan(
        PipelineInputs(sample="P1", rna_fastq_1="/data/r1.fq.gz"),
        output=str(tmp_path / "o"),
        tools=("piscem",),
        backend="gcp",
    )
    with pytest.raises(FileNotFoundError, match="requires `runplz`"):
        run_pipeline(plan, execute=True, runplz_bin="/nonexistent/runplz")


def test_piscem_infer_quant_assembly_and_t1k_preference(tmp_path):
    out_dir = tmp_path / "piscem_out"
    (out_dir / "piscem").mkdir(parents=True)
    (out_dir / "piscem" / "P1.quant").write_text(
        "target_name\tlen\teelen\ttpm\tecount\n"
        "ENST00000123456.1|ENSG00000123456.1|-|-|G1-201|G1|1000|\t1000\t800\t15.5\t100\n"
        "ENST00000123458.2|ENSG00000123456.1|-|-|G1-202|G1|900|\t900\t700\t24.5\t150\n"
        "ENST00000123457.1_PAR_Y|ENSG00000123456.1_PAR_Y|-|-|G1Y-201|G1Y|1000|\t1000\t800\t60.0\t400\n",
        encoding="utf-8",
    )
    assembled = assemble_vaxrank_inputs(out_dir, sample="P1")
    assert assembled.gene_expression_table_path is not None
    gene_text = Path(assembled.gene_expression_table_path).read_text(encoding="utf-8")
    assert "ENSG00000123456\tG1\t40.000000" in gene_text
    assert "ENSG00000123456_PAR_Y\tG1Y\t60.000000" in gene_text
    assert "--gene-expression" in assembled.recommended_vaxrank_flags
    assert "--reference-fallback" not in assembled.recommended_vaxrank_flags  # no --bam + --vcf combo

    # T1K genotype files take precedence over sibling *_expression.tsv in the same dir
    t1k_dir_a = tmp_path / "t1k_a"
    t1k_dir_b = tmp_path / "t1k_b"
    kept = _prefer_t1k_genotype_files([
        t1k_dir_a / "s_rna_expression.tsv",
        t1k_dir_a / "s_rna_genotype.tsv",
        t1k_dir_b / "s_rna_expression.tsv",
    ])
    assert kept == [t1k_dir_a / "s_rna_genotype.tsv", t1k_dir_b / "s_rna_expression.tsv"]


def test_assemble_oarfish_normalizes_counts_to_tpm(tmp_path):
    out_dir = tmp_path / "oar_out"
    (out_dir / "oarfish").mkdir(parents=True)
    quant_path = out_dir / "oarfish" / "P_ONT.quant"
    quant_path.write_text(
        "tname\tlen\tnum_reads\n"
        "ENST00000123456.1|ENSG00000123456.1|-|-|G1-201|G1|1000|\t1000\t10.0\n"
        "ENST00000123458.2|ENSG00000123456.1|-|-|G1-202|G1|900|\t900\t15.0\n"
        "ENST00000123457.1_PAR_Y|ENSG00000123456.1_PAR_Y|-|-|G1Y-201|G1Y|1000|\t1000\t75.0\n",
        encoding="utf-8",
    )

    direct = rollup_oarfish_gencode_to_gene_tsv(quant_path, tmp_path / "direct_oar.tsv")
    direct_text = direct.read_text(encoding="utf-8")
    assert "ENSG00000123456\tG1\t250000.000000" in direct_text
    assert "ENSG00000123456_PAR_Y\tG1Y\t750000.000000" in direct_text

    assembled = assemble_vaxrank_inputs(out_dir, sample="P_ONT")
    assert assembled.gene_expression_table_path is not None
    asm_text = Path(assembled.gene_expression_table_path).read_text(encoding="utf-8")
    assert "ENSG00000123456\tG1\t250000.000000" in asm_text
    assert "ENSG00000123456_PAR_Y\tG1Y\t750000.000000" in asm_text


def test_intake_and_planner_existing_fusions_and_gtf_checks():
    report = classify_clinical_uris([
        "s3://b/sample/fusions.tsv",
        "s3://b/sample/fusions.discarded.tsv",
        "s3://b/sample/sample.purple.cnv.somatic.tsv",
    ])
    slots = report.slots_dict()
    assert slots["existing_fusions"] == "s3://b/sample/fusions.tsv"
    assert slots["existing_clonality_input"] == "s3://b/sample/sample.purple.cnv.somatic.tsv"
    assert "s3://b/sample/fusions.discarded.tsv" in report.unclassified

    # Supplying existing_fusions skips arriba in preset="openvax"
    plan_with_fusions = build_plan(
        PipelineInputs(
            sample="P2",
            tumor_dna_bam="/data/t.bam",
            normal_dna_bam="/data/n.bam",
            rna_fastq_1="/data/r1.fq.gz",
            existing_fusions="/data/fusions.tsv",
        ),
        preset="openvax",
    )
    assert "arriba" not in plan_with_fusions.tool_names
    assert "star" in plan_with_fusions.tool_names

    # Human arriba without --annotation-gtf notes automatic human GTF download
    plan_human_auto_gtf = build_plan(
        PipelineInputs(sample="P3", rna_bam="/data/star.bam"),
        tools=("arriba",),
    )
    assert any("auto-download matching human GENCODE/Ensembl GTF" in n for n in plan_human_auto_gtf.notes)

    # Non-human arriba without --annotation-gtf fails fast at plan time
    with pytest.raises(ValueError, match="--annotation-gtf"):
        build_plan(
            PipelineInputs(sample="DOG2", species="dog", rna_bam="/data/dog_rna.bam", reference_fasta="/refs/dog.fa"),
            tools=("arriba",),
        )


def test_rendered_script_helpers_and_cram_rna_support(tmp_path, monkeypatch):
    plan = build_plan(
        PipelineInputs(
            sample="P_HELP",
            genome_build="GRCh38",
            tumor_dna_bam="/data/t.bam",
            existing_rna_bam="s3://bucket/rna.cram",
            reference_fasta="/refs/ref.fa",
        ),
        output="s3://out-bucket/P_HELP",
        tools=("t1k-dna", "t1k-rna", "piscem"),
        backend="brev",
    )
    script_text = render_runplz_script(plan)
    assert 'inputs.get("rna_bam") or inputs.get("existing_rna_bam")' in script_text
    assert '"--reference", str(ref_fa)' in script_text
    assert '"--fld-mean", "200", "--fld-sd", "30"' in script_text
    assert "parse_t1k_alleles" in script_text
    assert "'awscli'" in script_text

    script_file = tmp_path / "rendered_pipeline.py"
    script_file.write_text(script_text, encoding="utf-8")
    spec = importlib.util.spec_from_file_location("rendered_pipeline_mod", script_file)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    # Test parse_t1k_alleles extracts 2-field prefixes from T1K headerless genotype TSV
    gt_tsv = tmp_path / "sample_genotype.tsv"
    gt_tsv.write_text(
        "HLA-A\t2\tHLA-A*01:01:01\t42.0\t30\tHLA-A*02:01:01:02\t38.0\t30\n"
        "HLA-B\t1\tHLA-B*08:01:01\t25.0\t30\t.\t0\t0\n",
        encoding="utf-8",
    )
    assert mod.parse_t1k_alleles(gt_tsv) == ["HLA-A*01:01", "HLA-A*02:01", "HLA-B*08:01"]

    # Test ensure_annotation_gtf decompresses .gtf.gz cleanly for STAR/Arriba
    gz_gtf = tmp_path / "genes.gtf.gz"
    with gzip.open(gz_gtf, "wt", encoding="utf-8") as fh:
        fh.write("chr1\ttest\texon\t1\t100\t.\t+\t.\tgene_id \"G1\";\n")
    plain_gtf = mod.ensure_annotation_gtf("GRCh38", str(gz_gtf), tmp_path / "work", is_human=True)
    assert plain_gtf is not None and plain_gtf.name == "genes.gtf"
    assert "gene_id" in plain_gtf.read_text(encoding="utf-8")

    # Test _resolve_remote_work_dir respects MAGNETAR_WORK_DIR override
    custom_work = tmp_path / "custom_work"
    monkeypatch.setenv("MAGNETAR_WORK_DIR", str(custom_work))
    assert mod._resolve_remote_work_dir() == custom_work


def test_clinical_preset_trufflepig_and_real_purple_rendering():
    # Clinical preset chains minibwa -> strelka2/manta -> purple -> lilac + piscem -> trufflepig
    plan = build_plan(
        PipelineInputs(
            sample="CLIN_01",
            tumor_dna_fastq_1="s3://b/t1.fq.gz",
            tumor_dna_fastq_2="s3://b/t2.fq.gz",
            normal_dna_fastq_1="s3://b/n1.fq.gz",
            normal_dna_fastq_2="s3://b/n2.fq.gz",
            rna_fastq_1="s3://b/r1.fq.gz",
            rna_fastq_2="s3://b/r2.fq.gz",
            cancer_type="LUAD",
        ),
        preset="openvax-clinical",
        backend="brev",
    )
    assert plan.tool_names == (
        "minibwa",
        "strelka2",
        "bcftools-germline",
        "manta",
        "purple",
        "lilac",
        "mhc-baf",
        "star",
        "arriba",
        "t1k-rna",
        "piscem",
        "trufflepig",
    )
    assert any("merged into a single multi-assay purity_evidence.json" in n for n in plan.notes)

    script = render_runplz_script(plan)
    ast.parse(script)
    assert "amber_jar" in script and "cobalt_jar" in script and "purple_jar" in script
    assert '"-somatic_vcf"' in script and '"-somatic_sv_vcf"' in script
    assert '"-no_charts"' in script
    assert "configureStrelkaSomaticWorkflow.py" in script
    assert "blacklist_*" in script and "known_fusions_*" in script and "protein_domains_*" in script
    assert "ensure_hmf_resources" in script
    assert '"trufflepig"' in script and '"--no-figures"' in script
    assert "rna_unpaired.fastq.gz" in script  # single-end RNA BAM fix
    assert "rna_for_arriba.bam" in script  # CRAM decoding for Arriba
    assert "stage_already_done" in script and "record_stage_error" in script

    # Standalone Trufflepig from existing_gene_expression works without running piscem
    tp_plan = build_plan(
        PipelineInputs(sample="TP_ONLY", existing_gene_expression="/data/gene_expression.tsv"),
        tools=("trufflepig",),
        backend="local",
    )
    assert tp_plan.tool_names == ("trufflepig",)


def test_intake_and_assembly_multi_assay_purity_cn_segments_and_existing_inputs(tmp_path):
    # Intake classifies Sequenza *_segments.txt and hyphenated Trufflepig *-purity-evidence.json
    report = classify_clinical_uris([
        "s3://b/P1/P1_segments.txt",
        "s3://b/P1/P1-purity-evidence.json",
        "s3://b/P1/mhc_allele_status.json",
    ])
    slots = report.slots_dict()
    assert slots["existing_cn_segments"] == "s3://b/P1/P1_segments.txt"
    assert slots["existing_purity_evidence"] == "s3://b/P1/P1-purity-evidence.json"
    assert slots["existing_mhc_status"] == "s3://b/P1/mhc_allele_status.json"

    # Multi-assay assembly merges PURPLE DNA purity + Trufflepig hyphenated RNA purity without averaging
    out_dir = tmp_path / "clinical_out"
    (out_dir / "purple").mkdir(parents=True)
    (out_dir / "purple" / "P1.purple.purity.tsv").write_text(
        "purity\tnormFactor\tscore\tdiploidProportion\tploidy\tgender\tstatus\tpolyclonalProportion\tminPurity\tmaxPurity\n"
        "0.72\t1.0\t0.1\t0.8\t2.0\tMALE\tNORMAL\t0.05\t0.66\t0.78\n",
        encoding="utf-8",
    )
    (out_dir / "trufflepig").mkdir()
    (out_dir / "trufflepig" / "P1-purity-evidence.json").write_text(
        json.dumps({
            "schema": "openvax2.purity_evidence.v1",
            "schema_version": 1,
            "specimen_id": "P1",
            "estimates": [{
                "estimate_id": "trufflepig-rna-1",
                "specimen": {"specimen_id": "P1", "aliquot_id": "RNA-1"},
                "assay": "rna_bulk",
                "modality": "rna",
                "quantity": "rna_tumor_content_estimate",
                "units": "fraction_of_rna_reference_calibrated",
                "point_estimate": 0.42,
                "uncertainty": {
                    "status": "interval",
                    "lower": 0.30,
                    "upper": 0.55,
                    "interval_type": "method_spread",
                    "confidence_level": None,
                    "is_calibrated_ci": False,
                    "notes": "",
                },
                "method": {"name": "trufflepig", "version": "0.12.0"},
                "qc": {"status": "pass", "flags": [], "caveats": []},
                "source": None,
                "notes": [],
            }],
            "conflicts": [],
            "notes": [],
        }),
        encoding="utf-8",
    )
    (out_dir / "sequenza").mkdir()
    (out_dir / "sequenza" / "P1_segments.txt").write_text("chromosome\tstart.pos\tend.pos\tCNt\tA\tB\nchr1\t1\t1000\t2\t1\t1\n", encoding="utf-8")

    existing = PipelineInputs(
        sample="P1",
        existing_vcf="/data/preexisting_somatic.vcf.gz",
        existing_germline_vcf="/data/preexisting_germline.vcf.gz",
        existing_mhc_alleles=("HLA-A*02:01", "HLA-B*07:02"),
        cancer_type="LUAD",
    )
    assembled = assemble_vaxrank_inputs(out_dir, sample="P1", existing_inputs=existing)
    assert assembled.vcf_paths == ("/data/preexisting_somatic.vcf.gz",)
    assert assembled.germline_vcf_path == "/data/preexisting_germline.vcf.gz"
    assert assembled.cn_segments_path and assembled.cn_segments_path.endswith("P1_segments.txt")
    assert assembled.tumor_purity == pytest.approx(0.72)  # DNA selected without averaging with 0.42 RNA
    assert assembled.purity_evidence_path is not None
    merged_rec = json.loads(Path(assembled.purity_evidence_path).read_text(encoding="utf-8"))
    assert len(merged_rec["estimates"]) == 2
    assert any(c["kind"] == "cross_assay_discordance" for c in merged_rec["conflicts"])
    flags = list(assembled.recommended_vaxrank_flags)
    assert "--vcf" in flags and "/data/preexisting_somatic.vcf.gz" in flags
    assert "--germline-vcf" in flags
    assert "--cn-segments" in flags
    assert "--purity-evidence" in flags
    assert "--tumor-purity" not in flags
    assert "--cancer-type" in flags and "LUAD" in flags
    assert "--mhc-alleles-file" in flags


@pytest.mark.parametrize("run_name", [None, "resume test"])
def test_end_to_end_local_execution_resume_and_vaxrank_handoff(tmp_path, monkeypatch, run_name):
    """Execute a rendered magnetar pipeline end-to-end locally through piscem -> trufflepig -> assemble -> vaxrank."""
    bin_dir = tmp_path / "fake_bin"
    bin_dir.mkdir()
    call_log = tmp_path / "calls.jsonl"

    # Minimal shims on PATH simulating piscem, piscem-infer, trufflepig, and vaxrank
    (bin_dir / "piscem").write_text(
        f"""#!/usr/bin/env python3
import json, sys
from pathlib import Path
with open({str(call_log)!r}, "a", encoding="utf-8") as fh:
    fh.write(json.dumps({{"tool": "piscem", "argv": sys.argv[1:]}}) + "\\n")
if sys.argv[1] == "map-bulk":
    out_stem = sys.argv[sys.argv.index("-o") + 1]
    Path(out_stem + ".rad").write_text("rad", encoding="utf-8")
""",
        encoding="utf-8",
    )
    (bin_dir / "piscem-infer").write_text(
        f"""#!/usr/bin/env python3
import json, sys
from pathlib import Path
with open({str(call_log)!r}, "a", encoding="utf-8") as fh:
    fh.write(json.dumps({{"tool": "piscem-infer", "argv": sys.argv[1:]}}) + "\\n")
out_pref = sys.argv[sys.argv.index("-o") + 1]
Path(out_pref + ".quant").write_text(
    "target_name\\tlen\\teelen\\ttpm\\tecount\\n"
    "ENST00000123456.1|ENSG00000123456.1|-|-|BRAF-201|BRAF|1000|\\t1000\\t800\\t50.0\\t200\\n",
    encoding="utf-8",
)
""",
        encoding="utf-8",
    )
    (bin_dir / "trufflepig").write_text(
        f"""#!/usr/bin/env python3
import json, sys
from pathlib import Path
with open({str(call_log)!r}, "a", encoding="utf-8") as fh:
    fh.write(json.dumps({{"tool": "trufflepig", "argv": sys.argv[1:]}}) + "\\n")
out_dir = Path(sys.argv[sys.argv.index("--workspace") + 1])
assert Path(sys.argv[sys.argv.index("--sample") + 1]).name == "gene_expression.tsv"
sample = json.loads(Path(sys.argv[sys.argv.index("--clinical-context") + 1]).read_text())["specimen_id"]
assert "--cancer-type" not in sys.argv
out_dir = out_dir / "analyze"
out_dir.mkdir(parents=True, exist_ok=True)
(out_dir / f"{{sample}}-report.json").write_text(json.dumps({{
    "schema_version":2, "headline":{{
        "cancer_type":"SKCM","cancer_type_confidence":"moderate","cancer_type_alternatives":[["UVM",0.95]],
        "purity":0.9862,"purity_lo":0.0,"purity_hi":0.9862,"purity_confidence":"low",
    }},
    "therapy_assessments": ["unrelated"],
}}))
(out_dir / f"{{sample}}-decomposition-components.tsv").write_text("component\\tmix_within_tme\\tfraction\\nmelanocyte\\t0.992\\t0.0137\\n")
(out_dir / f"{{sample}}-purity-evidence.json").write_text(json.dumps({{
    "schema": "openvax2.purity_evidence.v1",
    "schema_version": 1,
    "specimen_id": sample,
    "estimates": [{{
        "estimate_id": "tp-rna-1",
        "specimen": {{"specimen_id": sample, "aliquot_id": "RNA-A"}},
        "assay": "rna_bulk",
        "modality": "rna",
        "quantity": "rna_tumor_content_estimate",
        "units": "fraction_of_rna_reference_calibrated",
        "point_estimate": 0.52,
        "uncertainty": {{
            "status": "interval",
            "lower": 0.36,
            "upper": 0.68,
            "interval_type": "method_spread",
            "confidence_level": None,
            "is_calibrated_ci": False,
            "notes": "",
        }},
        "method": {{"name": "trufflepig", "version": "0.12.0"}},
        "qc": {{"status": "pass", "flags": [], "caveats": []}},
        "source": None,
        "notes": [],
    }}],
    "conflicts": [],
    "notes": [],
}}), encoding="utf-8")
""",
        encoding="utf-8",
    )
    vaxrank_args_file = tmp_path / "vaxrank_argv.json"
    vaxrank_shim = bin_dir / "vaxrank"
    vaxrank_shim.write_text(
        f"""#!/usr/bin/env python3
import json, sys
from pathlib import Path
if "--help" in sys.argv:
    print("usage: vaxrank --vcf VCF --output-dir DIR --mhc-predictor PRED --vaccine-type peptide mrna")
    raise SystemExit(0)
Path({str(vaxrank_args_file)!r}).write_text(json.dumps(sys.argv[1:]), encoding="utf-8")
out = Path(sys.argv[sys.argv.index("--output-dir") + 1])
out.mkdir(parents=True, exist_ok=True)
(out / "manifest.json").write_text(json.dumps(dict(mode="peptide")))
(out / "vaccine.fasta").write_text(">test\\nTEST\\n")
(out / "order_form.csv").write_text("name\\ntest\\n")
""",
        encoding="utf-8",
    )
    for exe in bin_dir.iterdir():
        exe.chmod(0o755)

    monkeypatch.setenv("PATH", f"{bin_dir}:{Path('/usr/bin')}:{Path('/bin')}")

    cdna = tmp_path / "cdna.fa"
    cdna.write_text(">ENST00000123456.1|ENSG00000123456.1|-|-|BRAF-201|BRAF|1000|\nACGTACGT\n", encoding="utf-8")
    rna_r1 = tmp_path / "r1.fastq"
    rna_r1.write_text("@read1\nACGT\n+\nIIII\n", encoding="utf-8")
    somatic_vcf = tmp_path / "somatic.vcf"
    somatic_vcf.write_text("##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n", encoding="utf-8")
    cn_segs = tmp_path / "E2E_segments.txt"
    cn_segs.write_text("chromosome\tstart.pos\tend.pos\tCNt\tA\tB\nchr7\t1\t1000\t2\t1\t1\n", encoding="utf-8")

    out_dir = tmp_path / "pipeline_out"
    vr_out = tmp_path / "vaxrank_out"
    plan = build_plan(
        PipelineInputs(
            sample="E2E_01",
            rna_fastq_1=str(rna_r1),
            transcriptome_fasta=str(cdna),
            existing_vcf=str(somatic_vcf),
            existing_cn_segments=str(cn_segs),
            existing_mhc_alleles=("HLA-A*02:01",),
            allow_rna_purity_proxy=True,
            cancer_type="SKCM",
        ),
        output=str(out_dir),
        run_name=run_name,
        tools=("piscem", "trufflepig"),
        backend="local",
    )
    if run_name:
        assert plan.run_id and "-resume-test-" in plan.run_id
        out_dir = out_dir / plan.run_id

    res1 = run_pipeline(
        plan,
        execute=True,
        resume=True,
        fail_fast=True,
        execute_vaxrank=True,
        vaxrank_bin=str(vaxrank_shim),
        vaxrank_output_dir=vr_out,
        vaxrank_extra_args=("--mhc-predictor", "random", "--vaccine-type", "peptide"),
    )
    assert res1.executed is True
    assert res1.returncode == 0
    assert res1.vaxrank_returncode == 0
    assert res1.assembled is not None
    assert (out_dir / "gene_expression.tsv").is_file()
    assert (out_dir / "trufflepig" / "E2E_01-purity-evidence.json").is_file()
    summary = json.loads((out_dir / "sleuth" / "E2E_01.sleuth.json").read_text())
    tp = summary["rna_sleuthing"]["trufflepig"]
    assert tp["deconvolution_fractions"]["melanocyte"] == 0.0137
    assert tp["top_cancer_type_candidates"] == [{"cancer_type": "UVM", "score": 0.95}]
    assert tp["rna_purity"]["confidence"] == "low"
    assert tp["cancer_type_confidence"] == "moderate"
    assert "with low confidence" in (out_dir / "sleuth" / "E2E_01.sleuth.md").read_text()
    assert "therapy_assessments" not in (out_dir / "trufflepig" / "E2E_01-report.json").read_text()

    vr_argv = json.loads(vaxrank_args_file.read_text(encoding="utf-8"))
    assert "--vcf" in vr_argv and str(somatic_vcf) in vr_argv
    assert "--gene-expression" in vr_argv
    assert "--cn-segments" in vr_argv and str(cn_segs) in vr_argv
    assert "--purity-evidence" in vr_argv
    assert "--allow-rna-purity-proxy" in vr_argv
    assert "--tumor-purity" not in vr_argv
    # Vaxrank rejects passing --cancer-type alongside --gene-expression; preserve it on the manifest only.
    assert "--cancer-type" not in vr_argv
    assert res1.assembled.cancer_type == "SKCM"
    assert "--output-dir" in vr_argv and str(vr_out) in vr_argv
    assert "--mhc-predictor" in vr_argv and "random" in vr_argv

    calls_before = len(call_log.read_text(encoding="utf-8").splitlines())
    # Second run with resume=True must skip both completed stages cleanly
    res2 = run_pipeline(plan, execute=True, resume=True, execute_vaxrank=False)
    assert res2.returncode == 0
    calls_after = len(call_log.read_text(encoding="utf-8").splitlines())
    assert calls_after == calls_before
    manifest2 = json.loads((out_dir / "magnetar_manifest.json").read_text(encoding="utf-8"))
    assert manifest2.get("run_id") == plan.run_id
    assert manifest2.get("run_created_at") == plan.run_created_at
    assert manifest2["stages"]["piscem"].get("resumed") is True
    assert manifest2["stages"]["trufflepig"].get("resumed") is True


def test_doctor_local_and_remote_cli_report(capsys):
    from magnetar import run_doctor

    rep_local = run_doctor(tools=("piscem", "trufflepig"), backend="local")
    assert rep_local.backend == "local"
    assert rep_local.tools_checked == ("piscem", "trufflepig")
    assert {c.name for c in rep_local.checks} == {"piscem", "piscem-infer", "trufflepig"}

    rep_remote = run_doctor(preset="openvax-clinical", backend="brev")
    assert rep_remote.backend == "brev"
    assert all(c.status in ("ok", "auto_fetch") for c in rep_remote.checks)

    assert cli_main(["doctor", "--preset", "mhc-rna", "--backend", "colab", "--json"]) == 0
    doc_payload = json.loads(capsys.readouterr().out)
    assert doc_payload["schema"] == "magnetar.doctor_report.v1"
    assert doc_payload["backend"] == "colab"
    assert set(doc_payload["tools_checked"]) == {"t1k-dna", "mhc-baf", "t1k-rna", "piscem"}


def test_longread_somatic_sv_callers_planning_rendering_intake_and_assembly(tmp_path):
    # Intake classifies Severus, SAVANA, and nanomonsv VCFs as existing_sv_vcf
    for uri in (
        "s3://lr-bucket/P1/P1.severus.somatic_sv.vcf.gz",
        "s3://lr-bucket/P1/P1.savana.classified.somatic.vcf",
        "s3://lr-bucket/P1/P1.nanomonsv.result.vcf",
    ):
        rep = classify_clinical_uris([uri])
        assert rep.slots_dict()["existing_sv_vcf"] == uri

    # Render script with Severus + SAVANA + nanomonsv + Arriba
    plan_ont = build_plan(
        PipelineInputs(
            sample="LR_ONT",
            tumor_dna_bam="/data/tumor_ont.bam",
            normal_dna_bam="/data/normal_ont.bam",
            rna_bam="/data/rna_star.bam",
            reference_fasta="/refs/GRCh38.fa",
            annotation_gtf="/refs/gencode.gtf",
        ),
        tools=("severus", "savana", "nanomonsv", "arriba"),
        backend="brev",
    )
    assert plan_ont.tool_names == ("severus", "nanomonsv", "savana", "arriba")
    assert any("Arriba (-d)" in n for n in plan_ont.notes)
    script = render_runplz_script(plan_ont)
    ast.parse(script)
    assert '"--target-bam"' in script and '"--control-bam"' in script and '"--vntr-bed"' in script
    assert '"--tumour"' in script and '"--normal"' in script and '"--pb"' in script and '"--ont"' in script
    assert '"parse", "--reference_fasta"' in script and '"--control_prefix"' in script and '"--use_racon"' in script
    assert 'arriba_cmd.extend(["-d", str(sv_vcf_path)])' in script
    assert "'severus'" in script and "'savana'" in script and "'nanomonsv'" in script
    assert "'mafft'" in script and "'racon'" in script

    # Existing SV VCF + Arriba also notes -d wiring
    plan_ext_sv = build_plan(
        PipelineInputs(
            sample="EXT_SV",
            rna_bam="/data/rna_star.bam",
            existing_sv_vcf="/data/manta.somaticSV.vcf.gz",
            annotation_gtf="/refs/gencode.gtf",
        ),
        tools=("arriba",),
        backend="local",
    )
    assert any("Arriba (-d)" in n for n in plan_ext_sv.notes)

    # Non-human long-read SV caller requires --reference-fasta
    with pytest.raises(ValueError, match="--reference-fasta"):
        build_plan(
            PipelineInputs(sample="M1", species="mouse", tumor_dna_bam="/data/t.bam", normal_dna_bam="/data/n.bam"),
            tools=("severus",),
        )

    # Assembly discovers Severus, SAVANA, and nanomonsv somatic SV VCFs and ignores raw SAVANA VCFs
    out_dir = tmp_path / "lr_out"
    (out_dir / "severus").mkdir(parents=True)
    (out_dir / "severus" / "LR_ONT.severus.somatic_sv.vcf.gz").write_bytes(b"sv1")
    (out_dir / "savana").mkdir()
    (out_dir / "savana" / "LR_ONT.savana.somatic_sv.vcf.gz").write_bytes(b"sv2")
    (out_dir / "savana" / "LR_ONT.raw.vcf").write_bytes(b"ignore")
    (out_dir / "nanomonsv").mkdir()
    (out_dir / "nanomonsv" / "LR_ONT.nanomonsv.somatic_sv.vcf.gz").write_bytes(b"sv3")

    assembled = assemble_vaxrank_inputs(out_dir, sample="LR_ONT")
    vcf_flags = [
        assembled.recommended_vaxrank_flags[i + 1]
        for i, tok in enumerate(assembled.recommended_vaxrank_flags)
        if tok == "--vcf"
    ]
    assert len(vcf_flags) == 3
    assert any("severus.somatic_sv.vcf.gz" in v for v in vcf_flags)
    assert any("savana.somatic_sv.vcf.gz" in v for v in vcf_flags)
    assert any("nanomonsv.somatic_sv.vcf.gz" in v for v in vcf_flags)
    assert not any(".raw.vcf" in v for v in vcf_flags)

    # Doctor checks binaries for all three long-read somatic SV callers
    from magnetar import run_doctor

    doc = run_doctor(tools=("severus", "savana", "nanomonsv"), backend="local")
    assert {"severus", "savana", "nanomonsv", "minimap2", "bcftools", "tabix", "samtools"} <= {
        c.name for c in doc.checks
    }


def test_local_execution_severus_wires_sv_vcf_into_arriba_d_across_resume(tmp_path, monkeypatch):
    """Verify upstream SV VCF flows into Arriba -d on initial run AND when upstream SV stage is resumed."""
    bin_dir = tmp_path / "fake_bin"
    bin_dir.mkdir()
    arriba_argv_log = tmp_path / "arriba_argv.jsonl"

    (bin_dir / "severus").write_text(
        """#!/usr/bin/env python3
import sys
from pathlib import Path
out_dir = Path(sys.argv[sys.argv.index("--out-dir") + 1])
somatic_dir = out_dir / "somatic_SVs"
somatic_dir.mkdir(parents=True, exist_ok=True)
(somatic_dir / "severus_somatic.vcf").write_text(
    "##fileformat=VCFv4.2\\n#CHROM\\tPOS\\tID\\tREF\\tALT\\tQUAL\\tFILTER\\tINFO\\n",
    encoding="utf-8",
)
(somatic_dir / "breakpoint_clusters_list.tsv").write_text("cluster_id\\tsize\\n", encoding="utf-8")
""",
        encoding="utf-8",
    )
    (bin_dir / "bcftools").write_text(
        """#!/usr/bin/env python3
import shutil, sys
out_path = sys.argv[sys.argv.index("-o") + 1]
in_path = sys.argv[-1]
shutil.copy2(in_path, out_path)
""",
        encoding="utf-8",
    )
    (bin_dir / "tabix").write_text(
        """#!/usr/bin/env python3
import sys
from pathlib import Path
Path(sys.argv[-1] + ".tbi").write_bytes(b"tbi")
""",
        encoding="utf-8",
    )
    (bin_dir / "samtools").write_text(
        """#!/usr/bin/env python3
import sys
from pathlib import Path
if len(sys.argv) >= 3 and sys.argv[1] == "faidx":
    Path(sys.argv[2] + ".fai").write_text("chr1\\t100\\t6\\t50\\t51\\n", encoding="utf-8")
elif len(sys.argv) >= 2 and sys.argv[1] == "view" and "-H" in sys.argv:
    print("@SQ\\tSN:chr1\\tLN:1000")
""",
        encoding="utf-8",
    )
    (bin_dir / "arriba").write_text(
        f"""#!/usr/bin/env python3
import json, sys
from pathlib import Path
with open({str(arriba_argv_log)!r}, "a", encoding="utf-8") as fh:
    fh.write(json.dumps(sys.argv[1:]) + "\\n")
out_tsv = Path(sys.argv[sys.argv.index("-o") + 1])
out_tsv.write_text("#gene1\\tgene2\\nEML4\\tALK\\n", encoding="utf-8")
""",
        encoding="utf-8",
    )
    for exe in bin_dir.iterdir():
        exe.chmod(0o755)

    monkeypatch.setenv("PATH", f"{bin_dir}:{Path('/usr/bin')}:{Path('/bin')}")

    ref_fa = tmp_path / "ref.fa"
    ref_fa.write_text(">chr1\nACGTACGT\n", encoding="utf-8")
    (tmp_path / "ref.fa.fai").write_text("chr1\t8\t6\t8\t9\n", encoding="utf-8")
    gtf = tmp_path / "genes.gtf"
    gtf.write_text('chr1\ttest\texon\t1\t8\t.\t+\t.\tgene_id "G1";\n', encoding="utf-8")
    tum_bam = tmp_path / "tumor.bam"
    norm_bam = tmp_path / "normal.bam"
    rna_bam = tmp_path / "rna.bam"
    for p in (tum_bam, norm_bam, rna_bam):
        p.write_bytes(b"BAM")

    out_dir = tmp_path / "sv_arriba_out"
    plan = build_plan(
        PipelineInputs(
            sample="SV_FUS",
            species="mouse",  # skips human VNTR network download cleanly in offline test
            genome_build="GRCm39",
            tumor_dna_bam=str(tum_bam),
            normal_dna_bam=str(norm_bam),
            rna_bam=str(rna_bam),
            reference_fasta=str(ref_fa),
            annotation_gtf=str(gtf),
        ),
        output=str(out_dir),
        tools=("severus", "arriba"),
        backend="local",
    )

    res1 = run_pipeline(plan, execute=True, resume=True, fail_fast=True)
    assert res1.returncode == 0
    expected_sv = out_dir / "severus" / "SV_FUS.severus.somatic_sv.vcf.gz"
    assert expected_sv.is_file()
    assert (out_dir / "severus" / "SV_FUS.severus.breakpoint_clusters.tsv").is_file()

    argv_run1 = json.loads(arriba_argv_log.read_text(encoding="utf-8").splitlines()[0])
    assert "-d" in argv_run1
    assert argv_run1[argv_run1.index("-d") + 1] == str(expected_sv)

    manifest1 = json.loads((out_dir / "magnetar_manifest.json").read_text(encoding="utf-8"))
    assert manifest1["stages"]["arriba"]["sv_vcf_used"] == str(expected_sv)

    # Delete ONLY arriba output and re-run with resume=True: severus must resume and STILL wire -d into arriba!
    (out_dir / "arriba" / "fusions.tsv").unlink()
    res2 = run_pipeline(plan, execute=True, resume=True, fail_fast=True)
    assert res2.returncode == 0
    manifest2 = json.loads((out_dir / "magnetar_manifest.json").read_text(encoding="utf-8"))
    assert manifest2["stages"]["severus"].get("resumed") is True
    assert manifest2["stages"]["arriba"].get("resumed") is not True
    argv_run2 = json.loads(arriba_argv_log.read_text(encoding="utf-8").splitlines()[1])
    assert "-d" in argv_run2
    assert argv_run2[argv_run2.index("-d") + 1] == str(expected_sv)
