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

"""Tests for split patient:/samples: YAML, brace/glob resolution, uBAM/CRAM support,
realignment permission gating, preflight integrity/header checks, and LCL/FFPE sleuth context."""

from __future__ import annotations

import ast
import json
import struct
import zlib
from pathlib import Path

import pytest

from magnetar import (
    BAM_ONLY_TOOLS,
    CRAM_NATIVE_TOOLS,
    PREFLIGHT_REPORT_SCHEMA,
    AssayInput,
    PatientManifest,
    compile_manifest_to_workflow,
    expand_brace_pattern,
    expand_uri_pattern,
    load_patient_manifest,
    read_bam_header_text,
    resolve_manifest_patterns,
    run_holistic_sleuth,
    run_preflight_checks,
    save_patient_manifest,
    validate_paired_read_lockstep,
)
from magnetar.cli import main as cli_main

_BGZF_EOF_BLOCK = bytes.fromhex("1f8b08040000000000ff0600424302001b0003000000000000000000")


def _make_bgzf_block(payload: bytes) -> bytes:
    """Wrap raw bytes in a valid single BGZF block (RFC 1952 + BC extra subfield)."""
    comp = zlib.compressobj(6, zlib.DEFLATED, -15)
    cdata = comp.compress(payload) + comp.flush()
    bsize = 18 + len(cdata) + 8 - 1
    header = struct.pack(
        "<BBBBIBBBBHH",
        0x1F, 0x8B, 0x08, 0x04, 0, 0, 255, 6, 0, 0x4342, 2,
    ) + struct.pack("<H", bsize)
    # Use standard BGZF header bytes: 1f 8b 08 04 00000000 00 ff 06 00 42 43 02 00 <bsize:u16>
    header = bytes.fromhex("1f8b08040000000000ff060042430200") + struct.pack("<H", bsize)
    crc = zlib.crc32(payload) & 0xFFFFFFFF
    trailer = struct.pack("<II", crc, len(payload))
    return header + cdata + trailer


def _write_minimal_bam(path: Path, header_text: str, *, include_eof: bool = True) -> Path:
    """Write a genuine minimal BAM file with valid BGZF framing and SAM header text."""
    hdr_bytes = header_text.encode("utf-8")
    # BAM payload: magic "BAM\x01" + l_text (int32) + text + n_ref (int32 = 0)
    bam_body = b"BAM\x01" + struct.pack("<i", len(hdr_bytes)) + hdr_bytes + struct.pack("<i", 0)
    raw = _make_bgzf_block(bam_body) + (_BGZF_EOF_BLOCK if include_eof else b"")
    path.write_bytes(raw)
    return path


def test_split_patient_and_samples_yaml_with_lcl_ffpe_and_ubam(tmp_path):
    yaml_path = tmp_path / "colo829_split.yaml"
    yaml_path.write_text(
        """patient:
  id: COLO829
  cancer_type: SKCM
  sex: male
  mhc_alleles:
    - HLA-A*01:01
    - HLA-B*08:01

samples:
  normal:
    - id: colo829bl_ilmn_wgs
      aliquot_id: COLO829BL
      specimen_type: lcl
      platform: illumina
      assay: wgs
      cram: gs://igi-colo829/ilmn/COLO829BL.cram
    - id: colo829bl_pb_wgs
      aliquot_id: COLO829BL
      specimen_type: lcl
      platform: pacbio_hifi
      assay: wgs
      ubam: gs://igi-colo829/pb/COLO829BL.cell{1..2}.hifi.ubam
  tumor:
    - id: colo829_ilmn_wgs
      aliquot_id: COLO829
      specimen_type: cell_line
      site: cutaneous_melanoma
      tumor_purity: 0.99
      platform: illumina
      assay: wgs
      cram: gs://igi-colo829/ilmn/COLO829.cram
    - id: colo829_pb_wgs
      aliquot_id: COLO829
      specimen_type: cell_line
      site: cutaneous_melanoma
      platform: pacbio_hifi
      assay: wgs
      ubam: gs://igi-colo829/pb/COLO829.cell{1..2}.hifi.ubam
  rna:
    - id: colo829_bulk_rna
      aliquot_id: COLO829
      specimen_type: cell_line
      platform: illumina
      assay: bulk_rna
      r1: gs://igi-colo829/rna/COLO829_L{001..004}_R1.fq.gz
      r2: gs://igi-colo829/rna/COLO829_L{001..004}_R2.fq.gz

reference:
  build: GRCh38
  genome: gs://igi-colo829/ref/GRCh38.fa
  transcripts: gs://igi-colo829/ref/gencode.v46.gtf

mirrors:
  r2:
    "gs://igi-colo829/": "https://pub-colo829.r2.dev/"
""",
        encoding="utf-8",
    )

    m = load_patient_manifest(yaml_path)
    assert m.patient_id == "COLO829"
    assert m.cancer_type == "SKCM"
    assert m.sex == "male"
    assert m.effective_tumor_specimen_type == "cell_line"
    assert m.normal_specimen_types == ("lcl",)

    by_id = {a.assay_id: a for a in m.assays}
    assert by_id["colo829bl_ilmn_wgs"].specimen_type == "lcl"
    assert by_id["colo829bl_ilmn_wgs"].has_cram is True
    assert by_id["colo829_ilmn_wgs"].specimen_type == "cell_line"
    assert by_id["colo829_ilmn_wgs"].tumor_purity == 0.99
    assert by_id["colo829_pb_wgs"].has_ubam is True

    # Mirror rewrite + pattern expansion work offline even on https://*.r2.dev/!
    m_r2 = m.with_mirror("r2")
    resolved = resolve_manifest_patterns(m_r2)
    r_by_id = {a.assay_id: a for a in resolved.manifest.assays}
    assert r_by_id["colo829_bulk_rna"].all_fastq_1 == (
        "https://pub-colo829.r2.dev/rna/COLO829_L001_R1.fq.gz",
        "https://pub-colo829.r2.dev/rna/COLO829_L002_R1.fq.gz",
        "https://pub-colo829.r2.dev/rna/COLO829_L003_R1.fq.gz",
        "https://pub-colo829.r2.dev/rna/COLO829_L004_R1.fq.gz",
    )
    assert r_by_id["colo829_pb_wgs"].all_ubams == (
        "https://pub-colo829.r2.dev/pb/COLO829.cell1.hifi.ubam",
        "https://pub-colo829.r2.dev/pb/COLO829.cell2.hifi.ubam",
    )

    # Round-trip save preserves patient:/samples: + cram: + ubam: + per-sample specimen_type
    out_yaml = save_patient_manifest(resolved.manifest, tmp_path / "frozen.yaml")
    text = out_yaml.read_text(encoding="utf-8")
    assert "patient:" in text and "samples:" in text and "cram:" in text and "ubam:" in text
    reloaded = load_patient_manifest(out_yaml)
    assert reloaded.normal_specimen_types == ("lcl",)
    assert reloaded.effective_tumor_specimen_type == "cell_line"

    # Also accepts flat list under samples: with benchmark: and patient.hla: aliases
    flat_yaml = tmp_path / "flat_colo829.yaml"
    flat_yaml.write_text(
        """patient:
  id: COLO829
  cancer_type: SKCM
  hla: [HLA-A*01:01, HLA-B*40:02]
reference:
  build: GRCh38
  genome: gs://raft-refs/GRCh38.fa
benchmark:
  somatic_vcf: gs://b/truth_snv.vcf
  sv_vcf: gs://b/truth_sv.vcf
samples:
  - id: pb_t
    role: tumor
    specimen_type: cell_line
    platform: pacbio_hifi
    assay: wgs
    bam: gs://b/COLO829.bam
  - id: pb_n
    role: normal
    specimen_type: lcl
    platform: pacbio_hifi
    assay: wgs
    bam: gs://b/COLO829BL.bam
""",
        encoding="utf-8",
    )
    m_flat = load_patient_manifest(flat_yaml)
    assert len(m_flat.assays) == 2
    assert m_flat.existing_mhc_alleles == ("HLA-A*01:01", "HLA-B*40:02")
    assert m_flat.truth_somatic_vcf == "gs://b/truth_snv.vcf"
    assert m_flat.truth_sv_vcf == "gs://b/truth_sv.vcf"
    assert m_flat.normal_specimen_types == ("lcl",)


def test_brace_expansion_cloud_glob_and_r1_r2_lockstep():
    # 1. Deterministic 24-lane brace expansion
    lanes_r1 = expand_brace_pattern("gs://b/COLO829_L{001..024}_R1.fq.gz")
    lanes_r2 = expand_brace_pattern("gs://b/COLO829_L{001..024}_R2.fq.gz")
    assert len(lanes_r1) == 24
    assert lanes_r1[0].endswith("_L001_R1.fq.gz")
    assert lanes_r1[-1].endswith("_L024_R1.fq.gz")
    validate_paired_read_lockstep(lanes_r1, lanes_r2, assay_id="colo829")

    # Comma brace list
    assert expand_brace_pattern("r2://b/s_{A,B}.bam") == ["r2://b/s_A.bam", "r2://b/s_B.bam"]

    # 2. Cloud glob excludes Undetermined_* by default & fails on 0 matches
    def _mock_lister(pat: str) -> list[str]:
        if "empty" in pat:
            return []
        return [
            "gs://b/Undetermined_S0_L001_R1_001.fastq.gz",
            "gs://b/PT01_S1_L002_R1_001.fastq.gz",
            "gs://b/PT01_S1_L001_R1_001.fastq.gz",
        ]

    matched = expand_uri_pattern("gs://b/*_R1_001.fastq.gz", lister=_mock_lister)
    assert matched == [
        "gs://b/PT01_S1_L001_R1_001.fastq.gz",
        "gs://b/PT01_S1_L002_R1_001.fastq.gz",
    ]
    with pytest.raises(ValueError, match="matched 0 files"):
        expand_uri_pattern("gs://b/empty/*.fq.gz", lister=_mock_lister)

    # HTTP/HTTPS glob rejected cleanly with guidance
    with pytest.raises(ValueError, match="brace ranges"):
        expand_uri_pattern("https://pub-123.r2.dev/COLO829_*_R1.fq.gz")

    # Bare R1/R2 filenames (no leading separator before R1/R2) also pair cleanly
    validate_paired_read_lockstep(["gs://b/r1.fq.gz"], ["gs://b/r2.fq.gz"], assay_id="bare_r1_r2")
    validate_paired_read_lockstep(["/tmp/1.fastq.gz"], ["/tmp/2.fastq.gz"], assay_id="bare_1_2")

    # 3. R1/R2 mismatch caught immediately
    with pytest.raises(ValueError, match="count mismatch"):
        validate_paired_read_lockstep(lanes_r1, lanes_r2[:-1], assay_id="colo829")
    with pytest.raises(ValueError, match="pairing mismatch"):
        validate_paired_read_lockstep(
            ["gs://b/S1_L001_R1.fq.gz", "gs://b/S1_L002_R1.fq.gz"],
            ["gs://b/S1_L001_R2.fq.gz", "gs://b/S1_L003_R2.fq.gz"],
            assay_id="colo829",
        )


def test_preflight_checks_bgzf_truncation_ubam_detection_and_reference_build_gate(tmp_path, capsys):
    ref_fa = tmp_path / "GRCh38.fa"
    ref_fa.write_text(">chr1\nACGT\n", encoding="utf-8")
    (tmp_path / "GRCh38.fa.fai").write_text("chr1\t248956422\t6\t4\t5\n", encoding="utf-8")

    # 1. Valid GRCh38 aligned BAM + index + valid uBAM (0 @SQ contigs) -> PASS
    ok_bam = _write_minimal_bam(
        tmp_path / "tumor.grch38.bam",
        "@HD\tVN:1.6\tSO:coordinate\n@SQ\tSN:chr1\tLN:248956422\n@RG\tID:T1\tSM:COLO829\n",
    )
    (tmp_path / "tumor.grch38.bam.bai").write_bytes(b"BAI")
    ok_ubam = _write_minimal_bam(
        tmp_path / "pb.hifi.ubam",
        "@HD\tVN:1.6\tSO:unknown\n@RG\tID:PB1\tSM:COLO829\n",
    )
    assert "@SQ\tSN:chr1" in read_bam_header_text(ok_bam)

    good_manifest = PatientManifest(
        patient_id="COLO829",
        genome_build="GRCh38",
        reference_fasta=str(ref_fa),
        assays=(
            AssayInput("ilmn_t", "illumina", "wgs", "tumor", specimen_type="cell_line", bam=str(ok_bam)),
            AssayInput("pb_t", "pacbio_hifi", "wgs", "tumor", specimen_type="cell_line", ubam=str(ok_ubam)),
        ),
    )
    good_rep = run_preflight_checks(good_manifest)
    assert good_rep.ok is True
    assert good_rep.to_dict()["schema"] == PREFLIGHT_REPORT_SCHEMA
    assert any(f.code == "UBAM_METHYLATION_TAGS_PRESERVED" for f in good_rep.findings)

    # CLI preflight passes with exit code 0 & writes frozen resolved manifest
    m_path = save_patient_manifest(good_manifest, tmp_path / "good.yaml")
    frozen_out = tmp_path / "frozen_out.yaml"
    rc = cli_main(["preflight", "--manifest", str(m_path), "--resolve-out", str(frozen_out), "--json"])
    assert rc == 0
    assert json.loads(capsys.readouterr().out)["ok"] is True
    assert frozen_out.is_file()

    # 2. Catch truncated BGZF BAM, uBAM accidentally put in bam:, GRCh37 build mismatch, and contig prefix mismatch
    trunc_bam = _write_minimal_bam(
        tmp_path / "trunc.bam",
        "@HD\tVN:1.6\n@SQ\tSN:chr1\tLN:248956422\n",
        include_eof=False,
    )
    grch37_bam = _write_minimal_bam(
        tmp_path / "old_hg19.bam",
        "@HD\tVN:1.6\n@SQ\tSN:1\tLN:249250621\n",
    )
    (tmp_path / "old_hg19.bam.bai").write_bytes(b"BAI")
    empty_fq = tmp_path / "empty.fq.gz"
    empty_fq.write_bytes(b"")

    bad_manifest = PatientManifest(
        patient_id="BAD_PT",
        genome_build="GRCh38",
        reference_fasta=str(ref_fa),
        assays=(
            AssayInput("trunc_a", "illumina", "wgs", "tumor", bam=str(trunc_bam)),
            AssayInput("ubam_wrong_slot", "pacbio_hifi", "wgs", "tumor", bam=str(ok_ubam)),
            AssayInput("hg19_a", "illumina", "wes", "tumor", bam=str(grch37_bam)),
            AssayInput("empty_rna", "illumina", "bulk_rna", "tumor", fastq_1=str(empty_fq)),
        ),
    )
    bad_rep = run_preflight_checks(bad_manifest)
    assert bad_rep.ok is False
    err_codes = {f.code for f in bad_rep.errors}
    assert "TRUNCATED_BGZF" in err_codes
    assert "UBAM_IN_ALIGNED_SLOT" in err_codes
    assert "REFERENCE_BUILD_MISMATCH" in err_codes
    assert "CONTIG_NAMING_MISMATCH" in err_codes
    assert "EMPTY_FILE" in err_codes

    # 3. Realign gate: setting realign=True still fails preflight & compile WITHOUT allow_realign=True
    realign_manifest = PatientManifest(
        patient_id="REALIGN_PT",
        genome_build="GRCh38",
        reference_fasta=str(ref_fa),
        assays=(
            AssayInput("hg19_realign", "illumina", "wgs", "tumor", bam=str(grch37_bam), realign=True, reference_build="GRCh37"),
        ),
    )
    blocked = run_preflight_checks(realign_manifest, allow_realign=False)
    assert blocked.ok is False
    assert any(f.code == "REALIGN_PERMISSION_REQUIRED" for f in blocked.errors)
    with pytest.raises(ValueError, match="allow_realign"):
        compile_manifest_to_workflow(realign_manifest, allow_realign=False)

    # With allow_realign=True, preflight passes with explicit warning & workflow emits streaming realignment
    allowed = run_preflight_checks(realign_manifest, allow_realign=True)
    assert allowed.ok is True
    assert any(f.code == "REFERENCE_BUILD_REALIGN_CONFIRMED" for f in allowed.warnings)
    wf_realign = compile_manifest_to_workflow(realign_manifest, allow_realign=True)
    aln_st = wf_realign.stage_map()["align_illumina_wgs"]
    assert (
        aln_st.shell is not None
        and "samtools collate -u -O" in aln_st.shell
        and "bwa-mem2 mem -Y -K 100000000 -p -C" in aln_st.shell
    )


def test_cram_native_dna_chain_ubam_methylation_preservation_and_lcl_ffpe_sleuth(tmp_path):
    assert {"manta", "delly", "purple", "lilac", "arriba", "severus", "deepsomatic", "clairs", "mutect2"} <= CRAM_NATIVE_TOOLS
    assert {"pbfusion", "longcallr", "skera"} <= BAM_ONLY_TOOLS

    manifest = PatientManifest(
        patient_id="COLO829_CRAM_UBAM",
        genome_build="GRCh38",
        cancer_type="SKCM",
        reference_fasta="gs://ref/GRCh38.fa",
        annotation_gtf="gs://ref/gencode.v46.gtf",
        assays=(
            # Aligned CRAM short-read WGS stays 100% CRAM-native end-to-end!
            AssayInput("ilmn_t", "illumina", "wgs", "tumor", specimen_type="cell_line", bam="gs://b/t.cram"),
            AssayInput("ilmn_n", "illumina", "wgs", "normal", specimen_type="lcl", bam="gs://b/n.cram"),
            # Multi-cell PacBio HiFi uBAM preserves MM/ML methylation tags via samtools fastq -T MM,ML,Mm,Ml | minimap2 -y!
            AssayInput("pb_t", "pacbio_hifi", "wgs", "tumor", specimen_type="cell_line", ubam="gs://b/t.cell{1..2}.ubam"),
            AssayInput("pb_n", "pacbio_hifi", "wgs", "normal", specimen_type="lcl", ubam="gs://b/n.ubam"),
            # Long-read PacBio bulk RNA CRAM auto-inserts temp CRAM->BAM shim for BAM-only pbfusion/longcallR!
            AssayInput("pb_rna", "pacbio_hifi", "bulk_rna", "tumor", specimen_type="cell_line", bam="gs://b/rna.cram"),
        ),
    )

    wf = compile_manifest_to_workflow(manifest, output="/work/COLO829")
    stages = wf.stage_map()

    # Short-read DNA CRAM runs zero conversion stages and passes -ref_genome to PURPLE & LILAC
    assert "align_illumina_wgs" not in stages
    assert "cram_to_bam_ilmn_t" not in stages
    assert "-ref_genome" in stages["purple_illumina_wgs"].command_template
    assert "-ref_genome" in stages["lilac_illumina_wgs"].command_template
    assert "--referenceFasta" in stages["sv_manta_illumina_wgs"].command_template

    # PacBio uBAM triggers streaming alignment preserving MM/ML methylation tags & multi-file samtools cat!
    pb_aln = stages["align_pacbio_hifi_wgs"]
    assert pb_aln.shell is not None
    assert "samtools cat {tumor_ubam} | samtools fastq -T MM,ML,Mm,Ml -" in pb_aln.shell
    assert "minimap2 -y -Y --MD --eqx --secondary=no -r 500,500 -z 400,50 -K 1G -ax map-hifi" in pb_aln.shell
    assert len(pb_aln.file_lists["tumor_ubam"]) == 2
    normal = stages["align_normal_pacbio_hifi_wgs"]
    assert normal.inputs["normal_ubam"] == "gs://b/n.ubam"
    assert normal.shell and "{normal_bam}" in normal.shell
    assert pb_aln.stage_id not in normal.depends_on
    for caller in ("snv_pacbio_hifi_wgs", "sv_severus_pacbio_hifi_wgs"):
        assert stages[caller].inputs["normal_bam"] == normal.outputs["normal_bam"]
        assert set(stages[caller].depends_on) == {pb_aln.stage_id, normal.stage_id, "qc_alignment_pacbio_hifi_wgs"}

    # Long-read PacBio RNA CRAM auto-inserts temporary CRAM->BAM shim feeding pbfusion + longcallR
    assert "cram_to_bam_pb_rna" in stages
    assert stages["cram_to_bam_pb_rna"].temp_outputs == ("pb_rna/rna.from_cram.bam",)
    assert "cram_to_bam_pb_rna" in stages["pbfusion_pb_rna"].depends_on
    assert "cram_to_bam_pb_rna" in stages["longcallr_pb_rna"].depends_on
    ast.parse(wf.render_runplz())

    # Holistic sleuth recognizes LCL matched normal & FFPE tumor context cleanly
    expr_tsv = tmp_path / "expr.tsv"
    expr_tsv.write_text("gene_id\tgene_symbol\ttpm\nENSG1\tMLANA\t200\nENSG2\tPMEL\t180\nENSG3\tTYR\t90\n", encoding="utf-8")
    sleuth_rep = run_holistic_sleuth(
        sample="COLO829",
        annotated_cancer_type="SKCM",
        specimen_type="ffpe",
        normal_specimen_type="lcl",
        gene_expression_tsv=expr_tsv,
    )
    codes = {f.code for f in sleuth_rep.findings}
    assert "NORMAL_IS_LCL_CELL_LINE" in codes
    assert "FFPE_SPECIMEN_CONTEXT" in codes
