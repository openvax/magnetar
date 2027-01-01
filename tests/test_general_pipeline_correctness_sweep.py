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

"""Regression tests for the general magnetar/ correctness sweep (#206-#252)."""

from __future__ import annotations

import ast
import gzip
import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from magnetar import (
    TOOLS,
    AssayInput,
    BackendRuntimeConfig,
    PatientManifest,
    PipelineInputs,
    assemble_vaxrank_inputs,
    build_plan,
    build_vaxrank_command,
    compile_manifest_to_workflow,
    discover_outputs,
    render_multicontainer_runplz_script,
    render_runplz_script,
    run_pipeline,
    worker_binaries,
)
from magnetar import handoff as handoff_mod
from magnetar.assemble import (
    is_zero_eligible_design_manifest,
    requested_design_files,
    validate_vaxrank_installation,
    verify_vaxrank_design_outputs,
)
from magnetar.cli import build_parser
from magnetar.cli import main as cli_main
from magnetar.doctor import _TOOL_BINARIES, unbundled_remote_tools
from magnetar.postprocess import evaluate_sample, prefilter_germline_near_somatic
from magnetar.preflight import resolve_manifest_patterns
from magnetar.read_inputs import alignment_summary, prepare_libraries
from magnetar.registry import TOOL_IMAGE_LAYERS
from magnetar.runner import collect_curated_publication_inventory, preflight_host_execution
from magnetar.submission import (
    materialize_handoff_ranking_artifacts,
    submit_workflow,
)


def _write_shim(bin_dir: Path, name: str, body: str) -> Path:
    path = bin_dir / name
    path.write_text("#!/usr/bin/env python3\n" + body.lstrip("\n"), encoding="utf-8")
    path.chmod(0o755)
    return path


def _make_bam_from_sam(sam_text: str, out_bam: Path) -> Path:
    sam_path = out_bam.with_suffix(".sam")
    sam_path.write_text(sam_text, encoding="utf-8")
    subprocess.run(["samtools", "view", "-bS", "-o", str(out_bam), str(sam_path)], check=True)
    sam_path.unlink()
    return out_bam


# ---------------------------------------------------------------------------
# 1. #220: Suspected purity/cancer-type propagation, conflict reporting, BED prefilter
# ---------------------------------------------------------------------------
def test_resolve_manifest_patterns_preserves_suspected_fields_and_assay_overrides(tmp_path: Path):
    fq1 = tmp_path / "tum_L1_R1.fq.gz"
    fq2 = tmp_path / "tum_L1_R2.fq.gz"
    nfq1 = tmp_path / "norm_L1_R1.fq.gz"
    nfq2 = tmp_path / "norm_L1_R2.fq.gz"
    for p in (fq1, fq2, nfq1, nfq2):
        p.write_bytes(gzip.compress(b"@r1\nACGT\n+\nIIII\n"))

    manifest = PatientManifest(
        patient_id="PT220",
        suspected_purity=0.35,
        suspected_cancer_type="LUAD",
        reference_fasta="/ref/GRCh38.fa",
        annotation_gtf="/ref/gencode.gtf",
        storage_mirrors={"s3": {"/ref/": "s3://mirror/ref/"}},
        assays=(
            AssayInput(
                assay_id="dna_t",
                platform="illumina",
                assay_type="wgs",
                role="tumor",
                specimen_id="S1",
                fastq_1=str(tmp_path / "tum_*_R1.fq.gz"),
                fastq_2=str(tmp_path / "tum_*_R2.fq.gz"),
                suspected_purity=0.62,
                suspected_cancer_type="SKCM",
            ),
            AssayInput(
                assay_id="dna_n",
                platform="illumina",
                assay_type="wgs",
                role="normal",
                fastq_1=str(nfq1),
                fastq_2=str(nfq2),
            ),
        ),
    )

    res = resolve_manifest_patterns(manifest)
    resolved = res.manifest
    assert resolved.suspected_purity == pytest.approx(0.35)
    assert resolved.suspected_cancer_type == "LUAD"
    assert resolved.assays[0].suspected_purity == pytest.approx(0.62)
    assert resolved.assays[0].suspected_cancer_type == "SKCM"

    # YAML dict round-trip and mirror rewrite preserve suspected fields
    roundtripped = PatientManifest.from_dict(resolved.to_openvax_yaml_dict())
    assert roundtripped.suspected_purity == pytest.approx(0.35)
    assert roundtripped.suspected_cancer_type == "LUAD"
    rt_by_id = {a.assay_id: a for a in roundtripped.assays}
    assert rt_by_id["dna_t"].suspected_purity == pytest.approx(0.62)
    assert rt_by_id["dna_t"].suspected_cancer_type == "SKCM"
    mirrored = resolved.with_mirror("s3")
    assert mirrored.suspected_purity == pytest.approx(0.35)
    assert mirrored.suspected_cancer_type == "LUAD"

    # Assay-level suspected values override patient-level while fixed fields stay None
    projected = resolved.to_pipeline_inputs()
    assert projected.suspected_purity == pytest.approx(0.62)
    assert projected.suspected_cancer_type == "SKCM"
    assert projected.tumor_purity is None
    assert projected.cancer_type is None

    wf = compile_manifest_to_workflow(resolved, output=str(tmp_path / "wf_out"))
    assert wf.metadata["suspected_purity"] == pytest.approx(0.35)
    assert wf.metadata["suspected_cancer_type"] == "LUAD"
    assert wf.metadata["tumor_purity"] is None
    assert wf.metadata["allow_rna_purity_proxy"] is False


def test_cli_finalize_flags_and_purity_cancer_conflict_reporting(tmp_path: Path):
    parser = build_parser()
    ns = parser.parse_args([
        "finalize",
        str(tmp_path),
        "--suspected-purity", "0.45",
        "--suspected-cancer-type", "LUAD",
        "--allow-rna-purity-proxy",
        "--no-vaccine-design",
    ])
    assert ns.suspected_purity == pytest.approx(0.45)
    assert ns.suspected_cancer_type == "LUAD"
    assert ns.allow_rna_purity_proxy is True
    assert ns.design_vaccine is False

    # Build a realistic run directory with PURPLE purity=0.30, melanoma RNA expression, and fixed purity=0.80
    run_dir = tmp_path / "run_220"
    (run_dir / "purple").mkdir(parents=True)
    (run_dir / "piscem").mkdir(parents=True)
    (run_dir / "strelka2").mkdir(parents=True)
    (run_dir / "purple" / "PT220.purple.purity.tsv").write_text(
        "purity\tnormFactor\tscore\tdiploidProportion\tploidy\tgender\tstatus\tpolyclonalProportion\tminPurity\tmaxPurity\tqcStatus\n"
        "0.30\t1.0\t0.1\t0.8\t2.0\tFEMALE\tNORMAL\t0.05\t0.25\t0.35\tPASS\n",
        encoding="utf-8",
    )
    (run_dir / "piscem" / "PT220.gene_expression.tsv").write_text(
        "gene_id\tgene_symbol\ttpm\nENSG00000120215\tMLANA\t240.0\nENSG00000185664\tPMEL\t210.0\nENSG00000077498\tTYR\t120.0\n",
        encoding="utf-8",
    )
    (run_dir / "strelka2" / "PT220.strelka2.somatic_snv_indel.vcf").write_text(
        "##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\nchr7\t140753336\t.\tA\tT\t50\tPASS\t.\n",
        encoding="utf-8",
    )
    (run_dir / "alignment_qc.json").write_text(
        json.dumps({"status": "ok", "checks": {"tumor_dna": {"mapped_reads": 100000}}}),
        encoding="utf-8",
    )
    (run_dir / "magnetar_manifest.json").write_text(
        json.dumps({
            "status": "ok",
            "sample": "PT220",
            "species": "human",
            "genome_build": "GRCh38",
            "stages": {
                "purple": {"status": "ok", "outputs": ["purple/PT220.purple.purity.tsv"]},
                "piscem": {"status": "ok", "outputs": ["piscem/PT220.gene_expression.tsv"]},
                "strelka2": {"status": "ok", "outputs": ["strelka2/PT220.strelka2.somatic_snv_indel.vcf"]},
            },
        }),
        encoding="utf-8",
    )

    # assemble_vaxrank_inputs surfaces the conflict instead of silently hiding measured purity
    assembled = assemble_vaxrank_inputs(run_dir, sample="PT220", tumor_purity=0.80)
    assert assembled.fixed_vs_measured_purity_conflict is not None
    assert assembled.fixed_vs_measured_purity_conflict["status"] == "conflict"
    assert any("Fixed tumor_purity=0.800 conflicts with measured purity" in w for w in assembled.warnings)

    ev = evaluate_sample(
        assembled,
        PipelineInputs(
            sample="PT220",
            tumor_purity=0.80,
            suspected_cancer_type="LUAD",
            suspected_purity=0.32,
        ),
    )
    assert ev.sample_evidence["suspected_vs_inferred_cancer_type"] == "mismatch"
    assert ev.sample_evidence["cancer_type"]["suspected"] == "LUAD"
    assert ev.sample_evidence["cancer_type"]["inferred"] == "SKCM"
    conflict = ev.sample_evidence["fixed_vs_measured_purity_conflict"]
    assert conflict["status"] == "conflict"
    assert conflict["fixed"] == pytest.approx(0.80)
    assert conflict["measured"] == pytest.approx(0.30)
    codes = {f.code for f in ev.findings}
    assert "SUSPECTED_CANCER_TYPE_MISMATCH" in codes
    assert "FIXED_VS_MEASURED_PURITY_CONFLICT" in codes


def test_prefilter_germline_near_somatic_with_gene_spans_bed(tmp_path: Path):
    som_vcf = tmp_path / "somatic.vcf"
    germ_vcf = tmp_path / "germline.vcf"
    bed = tmp_path / "genes_spans.bed"
    out_vcf = tmp_path / "filtered_germline.vcf"

    som_vcf.write_text(
        "##fileformat=VCFv4.2\n"
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n"
        "chr7\t140753336\t.\tA\tT\t60\tPASS\t.\n",
        encoding="utf-8",
    )
    germ_vcf.write_text(
        "##fileformat=VCFv4.2\n"
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tSAMPLE\n"
        "chr7\t140780000\trs1\tG\tA\t99\tPASS\t.\tGT\t0/1\n"
        "chr7\t150000000\trs2\tC\tT\t99\tPASS\t.\tGT\t0/1\n",
        encoding="utf-8",
    )
    # BRAF spans 140719327-140924929 (0-based BED), covering both somatic (140753336) and intragenic rs1 (140780000)
    bed.write_text("chr7\t140719326\t140924929\tBRAF\n", encoding="utf-8")

    stats = prefilter_germline_near_somatic(
        germline_vcf=germ_vcf,
        somatic_vcf=som_vcf,
        vcf_out=out_vcf,
        gene_spans_bed=bed,
        pad_bp=2000,
    )
    assert stats.kept_count == 1
    assert stats.scope_mode == "gene_span_plus_pad"
    body = [ln for ln in out_vcf.read_text(encoding="utf-8").splitlines() if not ln.startswith("#")]
    assert len(body) == 1 and "140780000" in body[0]

    with pytest.raises(FileNotFoundError, match="gene_spans_bed"):
        prefilter_germline_near_somatic(
            germline_vcf=germ_vcf,
            somatic_vcf=som_vcf,
            vcf_out=tmp_path / "missing.vcf",
            gene_spans_bed=tmp_path / "does_not_exist.bed",
        )

    bad_bed = tmp_path / "bad.bed"
    bad_bed.write_text("chr7\tnot_an_int\t200\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid gene_spans_bed"):
        prefilter_germline_near_somatic(
            germline_vcf=germ_vcf,
            somatic_vcf=som_vcf,
            vcf_out=tmp_path / "bad_out.vcf",
            gene_spans_bed=bad_bed,
        )


# ---------------------------------------------------------------------------
# 2. #207: Reference build mismatch & deterministic multi-specimen projection
# ---------------------------------------------------------------------------
def test_manifest_dna_pairs_reference_build_mismatch_and_deterministic_projection():
    mismatched = PatientManifest(
        patient_id="PT207_MM",
        assays=(
            AssayInput(assay_id="t_38", platform="illumina", assay_type="wgs", role="tumor", bam="/t.bam", reference_build="GRCh38"),
            AssayInput(assay_id="n_37", platform="illumina", assay_type="wgs", role="normal", bam="/n.bam", reference_build="GRCh37"),
        ),
    )
    with pytest.raises(ValueError, match="Incompatible reference_build"):
        mismatched.dna_pairs()

    # Realigning the mismatched normal resolves compatibility
    realigned = PatientManifest(
        patient_id="PT207_OK",
        assays=(
            AssayInput(assay_id="t_38", platform="illumina", assay_type="wgs", role="tumor", bam="/t.bam", reference_build="GRCh38"),
            AssayInput(assay_id="n_37", platform="illumina", assay_type="wgs", role="normal", bam="/n.bam", reference_build="GRCh37", realign=True),
        ),
    )
    assert len(realigned.dna_pairs()) == 1

    # Ambiguous multi-specimen same-modality DNA ties fail closed until narrowed
    multi = PatientManifest(
        patient_id="PT207_MULTI",
        assays=(
            AssayInput(assay_id="wgs_lung", platform="illumina", assay_type="wgs", role="tumor", specimen_id="SPEC_LUNG", site="lung", timepoint="T0", bam="/lung.bam"),
            AssayInput(assay_id="wgs_liver", platform="illumina", assay_type="wgs", role="tumor", specimen_id="SPEC_LIVER", site="liver", timepoint="T1", bam="/liver.bam"),
            AssayInput(assay_id="wgs_norm", platform="illumina", assay_type="wgs", role="normal", bam="/norm.bam"),
        ),
    )
    with pytest.raises(ValueError, match="Ambiguous multi-specimen DNA tie"):
        multi.to_pipeline_inputs()

    selected = multi.to_pipeline_inputs(dna_modality="illumina_wgs", site="liver")
    assert selected.dna_assay_id == "wgs_liver"
    assert any("wgs_lung" in note for note in selected.projection_notes)

    selected_tp = multi.to_pipeline_inputs(timepoint="T0")
    assert selected_tp.dna_assay_id == "wgs_lung"
    assert any("wgs_liver" in note for note in selected_tp.projection_notes)

    # Normal-only ambiguous normals reject silent [0] fallback
    multi_norm = PatientManifest(
        patient_id="PT207_NORM",
        assays=(
            AssayInput(assay_id="n1", platform="illumina", assay_type="wgs", role="normal", bam="/n1.bam"),
            AssayInput(assay_id="n2", platform="illumina", assay_type="wgs", role="normal", bam="/n2.bam"),
        ),
    )
    with pytest.raises(ValueError, match="Ambiguous normal-only DNA selection"):
        multi_norm.to_pipeline_inputs()


# ---------------------------------------------------------------------------
# 3. #208: --allow-realign CLI default False, real samtools BAM realignment, multi-lane TRUST4
# ---------------------------------------------------------------------------
def test_cli_run_allow_realign_default_false_and_real_samtools_prepare_libraries(tmp_path: Path):
    m_path = tmp_path / "realign_manifest.json"
    manifest = PatientManifest(
        patient_id="PT208",
        assays=(
            AssayInput(assay_id="t1", platform="illumina", assay_type="wgs", role="tumor", bam=str(tmp_path / "t.bam"), realign=True),
        ),
    )
    m_path.write_text(json.dumps(manifest.to_dict()), encoding="utf-8")

    # Default (no --allow-realign) must refuse realignment manifests
    with pytest.raises(SystemExit) as exc_info:
        cli_main(["run", "--manifest", str(m_path), "--dry-run", "-o", str(tmp_path / "run_denied")])
    assert exc_info.value.code == 2

    # Explicit --allow-realign succeeds
    rc = cli_main(["run", "--manifest", str(m_path), "--allow-realign", "--dry-run", "-o", str(tmp_path / "run_ok")])
    assert rc == 0

    if not shutil.which("samtools"):
        pytest.skip("samtools not installed in environment")

    # (a) Long-read BAM with 1 primary + 1 secondary (0x100) + 1 supplementary (0x800) alignment -> 1 read extracted!
    lr_sam = (
        "@HD\tVN:1.6\tSO:coordinate\n"
        "@SQ\tSN:chr1\tLN:1000\n"
        "lr_read1\t0\tchr1\t10\t60\t20M\t*\t0\t0\tACGTACGTACGTACGTACGT\tIIIIIIIIIIIIIIIIIIII\tMM:Z:C+m?,0;\tML:B:C,200\n"
        "lr_read1\t256\tchr1\t50\t0\t20M\t*\t0\t0\tACGTACGTACGTACGTACGT\tIIIIIIIIIIIIIIIIIIII\n"
        "lr_read1\t2048\tchr1\t80\t30\t20M\t*\t0\t0\tACGTACGTACGTACGTACGT\tIIIIIIIIIIIIIIIIIIII\n"
    )
    lr_bam = _make_bam_from_sam(lr_sam, tmp_path / "lr.bam")
    prep_lr = prepare_libraries(
        {
            "tumor_dna_bam": str(lr_bam),
            "realign_tumor_dna": True,
            "long_reads": True,
            "dna_platform": "pacbio_hifi",
        },
        tmp_path / "work_lr",
        2,
        lambda uri, dest_dir: Path(uri),
        lambda: None,
    )
    assert prep_lr["tumor_dna_fastq_1"]
    with gzip.open(prep_lr["tumor_dna_fastq_1"], "rt", encoding="utf-8") as fh:
        lr_lines = [ln for ln in fh.read().splitlines() if ln]
    assert len(lr_lines) == 4  # Exactly 1 FASTQ record (4 lines), not 3!
    assert prep_lr["library_inventory"]["tumor_dna"]["realigned"] is True
    assert prep_lr["library_inventory"]["tumor_dna"]["extracted_reads"] == 1

    # (b) Short-read paired BAM realignment + (c) Single-end Illumina RNA BAM realignment
    pe_sam = (
        "@HD\tVN:1.6\tSO:coordinate\n"
        "@SQ\tSN:chr1\tLN:1000\n"
        "pe_read1\t99\tchr1\t10\t60\t10M\t=\t50\t50\tACGTACGTAC\tIIIIIIIIII\n"
        "pe_read1\t147\tchr1\t50\t60\t10M\t=\t10\t-50\tTGCATGCATG\tIIIIIIIIII\n"
    )
    se_rna_sam = (
        "@HD\tVN:1.6\tSO:coordinate\n"
        "@SQ\tSN:chr1\tLN:1000\n"
        "rna_se1\t0\tchr1\t20\t60\t10M\t*\t0\t0\tGGCCAATTCC\tIIIIIIIIII\n"
        "rna_se2\t16\tchr1\t40\t60\t10M\t*\t0\t0\tAATTCCGGAA\tIIIIIIIIII\n"
    )
    pe_bam = _make_bam_from_sam(pe_sam, tmp_path / "pe.bam")
    rna_bam = _make_bam_from_sam(se_rna_sam, tmp_path / "rna_se.bam")
    prep_sr = prepare_libraries(
        {
            "tumor_dna_bam": str(pe_bam),
            "realign_tumor_dna": True,
            "rna_bam": str(rna_bam),
            "realign_rna": True,
            "dna_platform": "illumina",
        },
        tmp_path / "work_sr",
        2,
        lambda uri, dest_dir: Path(uri),
        lambda: None,
    )
    assert prep_sr["tumor_dna_fastq_1"] and prep_sr["tumor_dna_fastq_2"]
    assert prep_sr["tumor_dna_fastq_1"] != prep_sr["tumor_dna_fastq_2"]
    assert prep_sr["library_inventory"]["tumor_dna"]["extracted_reads_r1"] == 1
    assert prep_sr["rna_fastq_1"]
    assert prep_sr.get("rna_fastq_2") is None
    assert prep_sr["library_inventory"]["rna"]["layout"] == "single_end"
    assert prep_sr["library_inventory"]["rna"]["extracted_reads_r1"] == 2


def test_runner_trust4_consumes_all_vdj_fastq_lanes(tmp_path: Path, monkeypatch):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    seen_log = tmp_path / "trust4_seen.json"
    _write_shim(
        bin_dir,
        "run-trust4",
        f"""
import gzip, json, pathlib, sys
args = sys.argv[1:]
r1_path = pathlib.Path(args[args.index("-1") + 1])
r2_path = pathlib.Path(args[args.index("-2") + 1])
def _read(p):
    raw = p.read_bytes()
    return gzip.decompress(raw).decode() if raw[:2] == b"\\x1f\\x8b" else raw.decode()
pathlib.Path({str(seen_log)!r}).write_text(json.dumps({{"r1": _read(r1_path), "r2": _read(r2_path)}}))
out_pref = pathlib.Path(args[args.index("-o") + 1])
out_pref.parent.mkdir(parents=True, exist_ok=True)
(out_pref.parent / "filtered_contig_annotations.csv").write_text("barcode,contig_id,chain,cdr3,productive\\nB1,c1,TRB,CASSL,true\\n")
""",
    )
    monkeypatch.setenv("PATH", f"{bin_dir}:{os.environ.get('PATH', '')}")

    r1_l1 = tmp_path / "vdj_L1_R1.fq.gz"
    r1_l2 = tmp_path / "vdj_L2_R1.fq.gz"
    r2_l1 = tmp_path / "vdj_L1_R2.fq.gz"
    r2_l2 = tmp_path / "vdj_L2_R2.fq.gz"
    r1_l1.write_bytes(gzip.compress(b"@lane1_r1\nACGT\n+\nIIII\n"))
    r1_l2.write_bytes(gzip.compress(b"@lane2_r1\nTGCA\n+\nIIII\n"))
    r2_l1.write_bytes(gzip.compress(b"@lane1_r2\nGGGG\n+\nIIII\n"))
    r2_l2.write_bytes(gzip.compress(b"@lane2_r2\nCCCC\n+\nIIII\n"))

    out_dir = tmp_path / "trust4_out"
    plan = build_plan(
        PipelineInputs(
            sample="PT_T4",
            vdj_fastq_1=str(r1_l1),
            vdj_fastq_2=str(r2_l1),
            vdj_fastq_1_lanes=(str(r1_l1), str(r1_l2)),
            vdj_fastq_2_lanes=(str(r2_l1), str(r2_l2)),
        ),
        output=str(out_dir),
        tools=("trust4",),
        backend="local",
    )
    run_pipeline(plan, execute=True, fail_fast=True)
    seen = json.loads(seen_log.read_text(encoding="utf-8"))
    assert "@lane1_r1" in seen["r1"] and "@lane2_r1" in seen["r1"]
    assert "@lane1_r2" in seen["r2"] and "@lane2_r2" in seen["r2"]


# ---------------------------------------------------------------------------
# 4. #206, #246, #252: t1k-rna rna_ubam, discover_outputs role binding, Kinnex & STARsolo compile
# ---------------------------------------------------------------------------
def test_t1k_rna_ubam_and_discover_outputs_stage_binding_and_sc_exclusion(tmp_path: Path):
    assert ("rna_ubam",) in TOOLS["t1k-rna"].requires_any

    # Without manifest: STAR01_dna.bam, starsolo/, isoseq/ must NOT bind to bulk rna_bam
    run_no_manifest = tmp_path / "run_no_manifest"
    (run_no_manifest / "dna_bam").mkdir(parents=True)
    (run_no_manifest / "starsolo").mkdir(parents=True)
    (run_no_manifest / "isoseq").mkdir(parents=True)
    (run_no_manifest / "dna_bam" / "STAR01_dna.bam").write_bytes(b"DNA_BAM")
    (run_no_manifest / "starsolo" / "Aligned.sortedByCoord.out.bam").write_bytes(b"SC_BAM")
    (run_no_manifest / "isoseq" / "kinnex.dedup.bam").write_bytes(b"ISOSEQ_BAM")

    disc_clean = discover_outputs(run_no_manifest)
    assert disc_clean["rna_bam"] == []

    # With manifest: stage/role bindings win deterministically
    run_with_manifest = tmp_path / "run_with_manifest"
    (run_with_manifest / "star").mkdir(parents=True)
    (run_with_manifest / "starsolo").mkdir(parents=True)
    (run_with_manifest / "dna_bam").mkdir(parents=True)
    bulk_bam = run_with_manifest / "star" / "STAR01.Aligned.sortedByCoord.out.bam"
    bulk_bam.write_bytes(b"BULK_RNA_BAM")
    (run_with_manifest / "starsolo" / "Aligned.sortedByCoord.out.bam").write_bytes(b"SC_BAM")
    (run_with_manifest / "dna_bam" / "STAR01_dna.bam").write_bytes(b"DNA_BAM")
    (run_with_manifest / "magnetar_manifest.json").write_text(
        json.dumps({
            "status": "ok",
            "sample": "STAR01",
            "stages": {
                "star": {"status": "ok", "outputs": ["star/STAR01.Aligned.sortedByCoord.out.bam"]},
                "starsolo": {"status": "ok", "outputs": ["starsolo/Aligned.sortedByCoord.out.bam"]},
            },
        }),
        encoding="utf-8",
    )
    disc_manifest = discover_outputs(run_with_manifest)
    assert disc_manifest["rna_bam"] == [bulk_bam]


def test_compiled_kinnex_scrna_and_starsolo_fail_early_and_preserve_tags():
    # Missing kinnex_adapters / isoseq_primers / barcode_whitelist fails early at compile time
    missing_kinnex = PatientManifest(
        patient_id="PT_KNX_BAD",
        reference_fasta="/ref/GRCh38.fa",
        annotation_gtf="/ref/gencode.gtf",
        assays=(
            AssayInput(
                assay_id="knx1",
                platform="pacbio_hifi",
                assay_type="scrna",
                role="tumor",
                bam="/data/kinnex.bam",
            ),
        ),
    )
    with pytest.raises(ValueError, match="kinnex_adapters"):
        compile_manifest_to_workflow(missing_kinnex, output="/out/knx")

    # Complete Kinnex scRNA binds adapters/primers/whitelist cleanly and preserves CB/XM/UB/XU in oarfish
    valid_kinnex = PatientManifest(
        patient_id="PT_KNX_OK",
        reference_fasta="/ref/GRCh38.fa",
        annotation_gtf="/ref/gencode.gtf",
        assays=(
            AssayInput(
                assay_id="knx1",
                platform="pacbio_hifi",
                assay_type="scrna",
                role="tumor",
                bam="/data/kinnex.bam",
                kinnex_adapters="/ref/custom_mas.fasta",
                isoseq_primers="/ref/custom_primers.fasta",
                barcode_whitelist="/ref/custom_wl.txt",
            ),
        ),
    )
    wf_knx = compile_manifest_to_workflow(valid_kinnex, output="/out/knx_ok")
    by_id = wf_knx.stage_map()
    skera = by_id["skera_knx1"]
    isoseq = by_id["isoseq_knx1"]
    oarfish = by_id["oarfish_knx1"]
    assert skera.inputs["adapters"] == "/ref/custom_mas.fasta"
    assert "mas_adapters.fasta" not in (skera.shell or "")
    assert isoseq.inputs["primers"] == "/ref/custom_primers.fasta"
    assert isoseq.inputs["whitelist"] == "/ref/custom_wl.txt"
    assert "whitelist.txt" not in (isoseq.shell or "")
    assert isoseq.shell is not None
    for tok in ("lima", "isoseq tag", "isoseq refine", "isoseq correct", "isoseq groupdedup", "minimap2 -y", "{dedup_bam}", "{aligned_bam}", "{aligned_bam_index}"):
        assert tok in isoseq.shell
    assert oarfish.shell is not None and "-T CB,XM,UB,XU" in oarfish.shell

    # STARsolo with empty star_index or empty barcode_whitelist rejects early at compile time
    bad_starsolo = PatientManifest(
        patient_id="PT_SOLO_BAD",
        reference_fasta="/ref/GRCh38.fa",
        annotation_gtf="/ref/gencode.gtf",
        star_index="",
        assays=(
            AssayInput(
                assay_id="sc1",
                platform="illumina",
                assay_type="scrna",
                role="tumor",
                fastq_1="/data/sc_R1.fq.gz",
                fastq_2="/data/sc_R2.fq.gz",
                barcode_whitelist="",
            ),
        ),
    )
    with pytest.raises(ValueError, match="star_index|barcode_whitelist"):
        compile_manifest_to_workflow(bad_starsolo, output="/out/solo", scrna_quantifier="starsolo")


# ---------------------------------------------------------------------------
# 5. #209 & #250: Scratch intermediates, Parabricks @RG SM, RNA .bai, unbound outputs, tcrsift check
# ---------------------------------------------------------------------------
def test_compiled_scratch_rg_rna_bai_and_optional_stage_bindings(tmp_path: Path, monkeypatch):
    manifest = PatientManifest(
        patient_id="PT209",
        reference_fasta="/ref/GRCh38.fa",
        annotation_gtf="/ref/gencode.gtf",
        star_index="/ref/star_idx",
        simpleaf_index="/ref/simpleaf_idx",
        assays=(
            AssayInput(
                assay_id="ilmn_t",
                platform="illumina",
                assay_type="wgs",
                role="tumor",
                fastq_1="/data/t_L1_R1.fq.gz",
                fastq_2="/data/t_L1_R2.fq.gz",
                additional_fastq_1=("/data/t_L2_R1.fq.gz",),
                additional_fastq_2=("/data/t_L2_R2.fq.gz",),
            ),
            AssayInput(
                assay_id="ilmn_n",
                platform="illumina",
                assay_type="wgs",
                role="normal",
                fastq_1="/data/n_L1_R1.fq.gz",
                fastq_2="/data/n_L1_R2.fq.gz",
            ),
            AssayInput(
                assay_id="ont_t",
                platform="ont",
                assay_type="wgs",
                role="tumor",
                ubam="/data/ont_t.ubam",
            ),
            AssayInput(
                assay_id="ont_n",
                platform="ont",
                assay_type="wgs",
                role="normal",
                ubam="/data/ont_n.ubam",
            ),
            AssayInput(
                assay_id="pb_t",
                platform="pacbio_hifi",
                assay_type="wgs",
                role="tumor",
                ubam="/data/pb_t_1.ubam",
                additional_ubams=("/data/pb_t_2.ubam",),
            ),
            AssayInput(
                assay_id="pb_n",
                platform="pacbio_hifi",
                assay_type="wgs",
                role="normal",
                ubam="/data/pb_n.ubam",
            ),
            AssayInput(
                assay_id="bulk_rna",
                platform="illumina",
                assay_type="bulk_rna",
                role="tumor",
                fastq_1="/data/rna_L1_R1.fq.gz",
                fastq_2="/data/rna_L1_R2.fq.gz",
                additional_fastq_1=("/data/rna_L2_R1.fq.gz",),
                additional_fastq_2=("/data/rna_L2_R2.fq.gz",),
            ),
            AssayInput(
                assay_id="til_gex",
                platform="illumina",
                assay_type="scrna",
                role="til",
                aliquot_id="TIL1",
                fastq_1="/data/gex_L1_R1.fq.gz",
                fastq_2="/data/gex_L1_R2.fq.gz",
            ),
            AssayInput(
                assay_id="til_vdj",
                platform="illumina",
                assay_type="scrna_vdj",
                role="til",
                aliquot_id="TIL1",
                fastq_1="/data/vdj_L1_R1.fq.gz",
                fastq_2="/data/vdj_L1_R2.fq.gz",
                additional_fastq_1=("/data/vdj_L2_R1.fq.gz",),
                additional_fastq_2=("/data/vdj_L2_R2.fq.gz",),
            ),
        ),
    )

    wf_gpu = compile_manifest_to_workflow(
        manifest,
        output=str(tmp_path / "wf_gpu"),
        runtime=BackendRuntimeConfig(use_gpu=True),
        include_hifiasm_minisv=True,
        vdj_caller="trust4",
    )
    by_gpu = wf_gpu.stage_map()
    # Multi-lane DNA alignment uses $MAGNETAR_SCRATCH_DIR (never $MAGNETAR_STAGE_TMP) and sets distinct @RG SM
    aln_t = by_gpu["align_illumina_wgs"]
    aln_n = by_gpu["align_normal_illumina_wgs"]
    assert "$MAGNETAR_SCRATCH_DIR" in (aln_t.shell or "")
    assert "$MAGNETAR_STAGE_TMP" not in (aln_t.shell or "")
    assert "--read-group-sm ilmn_t" in (aln_t.shell or "")
    assert "--read-group-id-prefix ilmn_t" in (aln_t.shell or "")
    assert "--read-group-sm ilmn_n" in (aln_n.shell or "")

    # GPU RNA rna_fq2bam binds rna_bam_index and loops over multi-lane FASTQs
    star_gpu = by_gpu["star_bulk_rna"]
    assert "rna_bam_index" in star_gpu.outputs
    assert star_gpu.shell is not None
    assert "samtools index" in star_gpu.shell and "{rna_bam_index}" in star_gpu.shell
    assert "IFS=','" in star_gpu.shell and "--in-fq" in star_gpu.shell

    # CPU STAR also binds rna_bam_index
    wf_cpu = compile_manifest_to_workflow(
        manifest,
        output=str(tmp_path / "wf_cpu"),
        runtime=BackendRuntimeConfig(use_gpu=False),
        include_hifiasm_minisv=True,
        vdj_caller="trust4",
    )
    star_cpu = wf_cpu.stage_map()["star_bulk_rna"]
    assert "rna_bam_index" in star_cpu.outputs
    assert star_cpu.shell is not None and "{rna_bam_index}" in star_cpu.shell

    # Paired ONT clairs, PacBio hifiasm/minisv (all_ubams), and multi-lane trust4 have zero unbound outputs
    by_cpu = wf_cpu.stage_map()
    for st_id in ("snv_ont_wgs", "hifiasm_normal_pacbio_hifi_wgs", "minisv_pacbio_hifi_wgs", "trust4_til_vdj"):
        st = by_cpu[st_id]
        assert st.shell is not None
        for out_key in st.outputs:
            assert f"{{{out_key}}}" in st.shell, f"{st_id} missing {{{out_key}}} binding"
    assert len(by_cpu["minisv_pacbio_hifi_wgs"].file_lists["tumor_ubams"]) == 2
    assert len(by_cpu["trust4_til_vdj"].file_lists["vdj_r1"]) == 2
    # Verify every non-assemble stage has zero unbound outputs and zero empty inputs
    for st in wf_gpu.stages + wf_cpu.stages:
        if st.stage_id == "assemble_vaxrank":
            continue
        tpl = st.shell or " ".join(st.command_template)
        for out_k in st.outputs:
            assert f"{{{out_k}}}" in tpl, f"{st.stage_id}: unbound output {out_k}"
        for in_k, in_v in st.inputs.items():
            assert in_v, f"{st.stage_id}: empty input {in_k}"

    # Preset runner tcrsift fails loudly if tcrsift writes nothing beyond tcrsift_samples.yaml
    bin_dir = tmp_path / "bin_tcr"
    bin_dir.mkdir()
    _write_shim(bin_dir, "tcrsift", "import sys\n# writes nothing!\n")
    monkeypatch.setenv("PATH", f"{bin_dir}:{os.environ.get('PATH', '')}")
    vdj_dir = tmp_path / "vdj_in"
    gex_dir = tmp_path / "gex_in"
    vdj_dir.mkdir()
    gex_dir.mkdir()
    (vdj_dir / "filtered_contig_annotations.csv").write_text("barcode,contig_id\nB1,c1\n", encoding="utf-8")
    (gex_dir / "barcodes.tsv").write_text("B1\n", encoding="utf-8")
    plan = build_plan(
        PipelineInputs(sample="PT_TCR_FAIL", vdj_dir=str(vdj_dir), gex_dir=str(gex_dir), tcrsift_context="solid-tumor"),
        output=str(tmp_path / "tcr_fail_out"),
        tools=("tcrsift",),
        backend="local",
    )
    with pytest.raises(RuntimeError, match="exited with code 1"):
        run_pipeline(plan, execute=True, fail_fast=True)
    m_fail = json.loads((tmp_path / "tcr_fail_out" / "magnetar_manifest.json").read_text(encoding="utf-8"))
    assert m_fail["stages"]["tcrsift"]["status"] == "error"
    assert "candidate_clones.csv" in m_fail["stages"]["tcrsift"]["error"]


# ---------------------------------------------------------------------------
# 6. #210: Unbundled remote tools, Colab guard, cargo, GPU probe, image layers, pre-transfer check_binary
# ---------------------------------------------------------------------------
def test_remote_tool_guards_image_layers_and_pre_transfer_binary_check(tmp_path: Path, monkeypatch):
    # Derived directly from doctor._TOOL_BINARIES and includes starsolo
    unbundled = unbundled_remote_tools(tuple(_TOOL_BINARIES.keys()))
    assert "starsolo" in unbundled

    # Colab rejects unbundled tools without worker_image (not just modal)
    plan_colab = build_plan(
        PipelineInputs(
            sample="PT_COLAB",
            star_index="/ref/star",
            barcode_whitelist="/ref/wl.txt",
            rna_fastq_1="/data/r1.fq.gz",
            rna_fastq_2="/data/r2.fq.gz",
        ),
        output=str(tmp_path / "colab_out"),
        tools=("starsolo",),
        backend="colab",
    )
    with pytest.raises(ValueError, match="worker-image"):
        run_pipeline(plan_colab, execute=True)

    # worker_binaries includes cargo fallback for Rust tools
    bins_rust = worker_binaries(("chopper", "cramino", "piscem", "oarfish"))
    for tool_bin in ("chopper", "cramino", "piscem", "oarfish"):
        assert f"{tool_bin}|cargo" in bins_rust[tool_bin]

    # preflight_host_execution catches missing local binary before starting
    empty_bin = tmp_path / "empty_bin"
    empty_bin.mkdir()
    monkeypatch.setenv("PATH", str(empty_bin))
    plan_local = build_plan(
        PipelineInputs(sample="PT_PRE", tumor_dna_bam="/t.bam", reference_fasta="/r.fa"),
        output=str(tmp_path / "local_pre"),
        tools=("manta",),
        backend="local",
    )
    with pytest.raises(RuntimeError, match="Missing local host commands"):
        preflight_host_execution(plan_local)

    # GPU preset script probes nvidia-smi before transferring inputs
    plan_gpu = build_plan(
        PipelineInputs(sample="PT_GPU", tumor_dna_bam="/t.bam", reference_fasta="/r.fa", use_gpu=True),
        output=str(tmp_path / "gpu_pre"),
        tools=("deepsomatic",),
        backend="local",
    )
    script_gpu = render_runplz_script(plan_gpu)
    assert script_gpu.index("nvidia-smi") < script_gpu.index("inputs = prepare_libraries(")

    # Explicit runnable image layers for all shipped tools (not bare ubuntu:22.04)
    for tool_name in ("piscem", "cramino", "t1k-rna", "pbstarphase", "mhc-baf", "minibwa", "chopper", "modkit", "minisv", "assemble"):
        layer = TOOL_IMAGE_LAYERS.get(tool_name)
        assert layer is not None and (layer.get("apt") or layer.get("pip") or layer.get("run_commands")), tool_name

    # Compiled multi-container script runs check_binary BEFORE fetch_external/fetch_handoff
    wf = compile_manifest_to_workflow(
        PatientManifest(
            patient_id="PT210",
            reference_fasta="gs://b/GRCh38.fa",
            annotation_gtf="gs://b/gencode.gtf",
            assays=(
                AssayInput(assay_id="t1", platform="pacbio_hifi", assay_type="wgs", role="tumor", bam="gs://b/t.bam"),
                AssayInput(assay_id="n1", platform="pacbio_hifi", assay_type="wgs", role="normal", bam="gs://b/n.bam"),
                AssayInput(assay_id="r1", platform="illumina", assay_type="bulk_rna", role="tumor", fastq_1="gs://b/r1.fq.gz", fastq_2="gs://b/r2.fq.gz"),
            ),
        ),
        output=str(tmp_path / "wf210"),
        runtime=BackendRuntimeConfig(backend="modal", handoff_root="gs://b/handoff"),
        run_name="pt210-run",
    )
    from dataclasses import replace

    wf = replace(
        wf,
        metadata={
            **wf.metadata,
            "external_inputs": {
                "gs://b/GRCh38.fa": {"size": 100, "etag": "e1"},
                "gs://b/GRCh38.fa.fai": {"size": 10, "etag": "e2"},
            },
        },
    )
    mc_script = render_multicontainer_runplz_script(wf)
    ast.parse(mc_script)
    stage_body = mc_script[mc_script.index("def stage_"):]
    assert stage_body.index("prechecked_version = None if dry_run else check_binary(") < stage_body.index("fetch_handoff(")
    assert stage_body.index("prechecked_version = None if dry_run else check_binary(") < stage_body.index("fetch_external(")


# ---------------------------------------------------------------------------
# 7. #211: Mixed-platform planner order, ONT mapping, WES flags & platform priority
# ---------------------------------------------------------------------------
def test_planner_mixed_platform_ordering_ont_mapping_and_wes_flags(tmp_path: Path):
    # Illumina DNA + PacBio Kinnex RNA keeps minimap2, oarfish BEFORE t1k-rna & trufflepig
    plan_mixed = build_plan(
        PipelineInputs(
            sample="MIX01",
            tumor_dna_bam="/t.bam",
            normal_dna_bam="/n.bam",
            dna_platform="illumina",
            rna_fastq_1="/kinnex.fq.gz",
            rna_platform="pacbio_hifi",
            reference_fasta="/ref/GRCh38.fa",
            annotation_gtf="/ref/gencode.gtf",
        ),
        output=str(tmp_path / "mix_out"),
        preset="openvax-clinical",
    )
    tools = [s.tool for s in plan_mixed.stages]
    assert "minimap2" in tools and "oarfish" in tools
    assert "t1k-rna" in tools and "trufflepig" in tools
    assert tools.index("minimap2") < tools.index("t1k-rna")
    assert tools.index("oarfish") < tools.index("trufflepig")

    # ONT paired DNA maps to longphase + clairs (not PacBio hiphase)
    plan_ont_paired = build_plan(
        PipelineInputs(
            sample="ONT_P",
            tumor_dna_bam="/t.bam",
            normal_dna_bam="/n.bam",
            dna_platform="ont",
            long_reads=True,
            reference_fasta="/ref/GRCh38.fa",
        ),
        output=str(tmp_path / "ont_p"),
        preset="openvax-longread",
    )
    ont_paired_tools = [s.tool for s in plan_ont_paired.stages]
    assert "longphase" in ont_paired_tools
    assert "clairs" in ont_paired_tools
    assert "hiphase" not in ont_paired_tools

    # Tumor-only ONT falls back to deepsomatic
    plan_ont_to = build_plan(
        PipelineInputs(
            sample="ONT_TO",
            tumor_dna_bam="/t.bam",
            dna_platform="ont",
            long_reads=True,
            reference_fasta="/ref/GRCh38.fa",
        ),
        output=str(tmp_path / "ont_to"),
        preset="openvax-longread",
    )
    assert "deepsomatic" in [s.tool for s in plan_ont_to.stages]

    # Preset runner WES flags (--exome on strelka2/manta) & dna_platform before filename heuristics
    plan_wes = build_plan(
        PipelineInputs(
            sample="WES01",
            tumor_dna_bam="/data/pacbio_named_but_illumina.bam",
            normal_dna_bam="/data/pacbio_named_normal.bam",
            dna_platform="illumina",
            dna_assay_type="wes",
            existing_germline_vcf="/g.vcf",
            reference_fasta="/ref/GRCh38.fa",
        ),
        output=str(tmp_path / "wes_out"),
        tools=("strelka2", "manta", "clairs", "longphase", "savana"),
    )
    wes_script = render_runplz_script(plan_wes)
    assert 'if inputs.get("dna_assay_type") == "wes":' in wes_script
    assert '"--exome"' in wes_script
    assert 'elif dna_plat == "illumina":' in wes_script
    assert 'elif inputs.get("minimap2_preset") == "map-hifi":' in wes_script

    # Compiled GPU Parabricks DeepSomatic selects "wes" for WES and "shortread" for WGS
    wes_manifest = PatientManifest(
        patient_id="PT_WES_GPU",
        reference_fasta="/ref/GRCh38.fa",
        assays=(
            AssayInput(assay_id="t_wes", platform="illumina", assay_type="wes", role="tumor", bam="/t.bam"),
            AssayInput(assay_id="n_wes", platform="illumina", assay_type="wes", role="normal", bam="/n.bam"),
        ),
    )
    wf_wes_gpu = compile_manifest_to_workflow(
        wes_manifest,
        output=str(tmp_path / "wf_wes_gpu"),
        runtime=BackendRuntimeConfig(use_gpu=True, use_parabricks_callers=True),
    )
    ds_cmd = wf_wes_gpu.stage_map()["snv_illumina_wes"].command_template
    assert "--mode" in ds_cmd and ds_cmd[ds_cmd.index("--mode") + 1] == "wes"


# ---------------------------------------------------------------------------
# 8. #215: Vaxrank validation, design modes, zero-eligible receipts, submission verify
# ---------------------------------------------------------------------------
def test_vaxrank_validation_design_modes_zero_eligible_and_submission_verify(tmp_path: Path):
    run_vx = tmp_path / "run_vx"
    (run_vx / "strelka2").mkdir(parents=True)
    (run_vx / "star").mkdir(parents=True)
    (run_vx / "strelka2" / "PT_VX.strelka2.somatic_snv_indel.vcf").write_text(
        "##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n",
        encoding="utf-8",
    )
    (run_vx / "star" / "PT_VX.Aligned.sortedByCoord.out.bam").write_bytes(b"BAM")
    assembled = assemble_vaxrank_inputs(
        run_vx,
        sample="PT_VX",
        existing_inputs=PipelineInputs(sample="PT_VX", existing_mhc_alleles=("HLA-A*02:01",)),
    )

    # Ranking-only mode omits --output-dir and requests no design files
    cmd_rank_only = build_vaxrank_command(
        assembled,
        output_dir=tmp_path / "vx",
        design_vaccine=False,
    )
    assert "--output-dir" not in cmd_rank_only
    assert requested_design_files(["--output-dir", str(tmp_path / "vx")], design_vaccine=False) == ()
    assert requested_design_files(["--output-dir", str(tmp_path / "vx"), "--no-vaccine-design"]) == ()

    # --no-peptide-design & repeated --vaccine-type
    mrna_only = requested_design_files(
        ["--output-dir", str(tmp_path / "vx"), "--vaccine-type", "peptide", "--vaccine-type", "mrna", "--no-peptide-design"],
    )
    assert any(p.name == "full.fasta" for p in mrna_only)
    assert not any(p.name == "vaccine.fasta" for p in mrna_only)

    # Zero-eligible design receipt succeeds without crashing on empty/missing FASTAs
    zero_dir = tmp_path / "zero_design"
    zero_dir.mkdir(parents=True)
    zero_manifest = zero_dir / "manifest.json"
    zero_manifest.write_text(json.dumps({"num_constructs": 0, "status": "no_eligible_candidates"}), encoding="utf-8")
    assert is_zero_eligible_design_manifest({"num_constructs": 0}) is True
    expected_zero = requested_design_files(["--output-dir", str(zero_dir), "--vaccine-type", "peptide"])
    verified_zero = verify_vaxrank_design_outputs(expected_zero)
    assert zero_manifest in verified_zero

    # Non-zero manifest with missing construct FASTA fails loudly
    nonzero_dir = tmp_path / "nonzero_design"
    nonzero_dir.mkdir(parents=True)
    (nonzero_dir / "manifest.json").write_text(json.dumps({"num_constructs": 2, "constructs": ["P1", "P2"]}), encoding="utf-8")
    with pytest.raises(RuntimeError, match="Missing, empty or stale Vaxrank design output"):
        verify_vaxrank_design_outputs(
            requested_design_files(["--output-dir", str(nonzero_dir), "--vaccine-type", "peptide"])
        )

    # validate_vaxrank_installation catches bad extra_args flags, invalid --vaccine-type, unknown predictors
    if shutil.which("vaxrank"):
        with pytest.raises(ValueError, match="Unsupported Vaxrank CLI flag"):
            validate_vaxrank_installation(extra_args=["--totally-nonexistent-flag-xyz"])
        with pytest.raises(ValueError, match="Invalid --vaccine-type"):
            validate_vaxrank_installation(extra_args=["--vaccine-type", "invalid_modality"])
        with pytest.raises(ValueError, match="Unknown Vaxrank MHC predictor"):
            validate_vaxrank_installation(mhc_predictor="definitely_not_a_real_predictor_xyz")


# ---------------------------------------------------------------------------
# 9. #219: Pre-call alignment QC stage, CRAM alignment_summary, Sleuth INCONCLUSIVE gate
# ---------------------------------------------------------------------------
def test_pre_call_alignment_qc_stage_and_sleuth_inconclusive_gate(tmp_path: Path):
    manifest = PatientManifest(
        patient_id="PT219",
        reference_fasta="/ref/GRCh38.fa",
        fingerprint_panel_vcf="/ref/fingerprint.vcf.gz",
        assays=(
            AssayInput(assay_id="dna_t", platform="illumina", assay_type="wgs", role="tumor", bam="/t.bam"),
            AssayInput(assay_id="dna_n", platform="illumina", assay_type="wgs", role="normal", bam="/n.bam"),
        ),
    )
    wf = compile_manifest_to_workflow(manifest, output=str(tmp_path / "wf219"))
    by_id = wf.stage_map()
    assert "qc_alignment_illumina_wgs" in by_id
    qc_stage = by_id["qc_alignment_illumina_wgs"]
    assert qc_stage.inputs["fingerprint_panel"] == "/ref/fingerprint.vcf.gz"
    assert "qc_alignment_illumina_wgs" in by_id["snv_illumina_wgs"].depends_on
    assert "qc_alignment_illumina_wgs" in by_id["sv_manta_illumina_wgs"].depends_on

    # Preset runner includes check_alignments even when dna_assay_id is unset
    plan_direct = build_plan(
        PipelineInputs(
            sample="PT219_DIR",
            tumor_dna_bam="/t.bam",
            normal_dna_bam="/n.bam",
            reference_fasta="/ref/GRCh38.fa",
        ),
        output=str(tmp_path / "direct_219"),
        tools=("strelka2",),
    )
    assert plan_direct.inputs.dna_assay_id is None
    direct_script = render_runplz_script(plan_direct)
    assert "def check_alignments(" in direct_script
    assert 'manifest["alignment_qc"] = check_alignments(' in direct_script

    # Real CRAM alignment_summary when samtools is installed
    if shutil.which("samtools"):
        ref_fa = tmp_path / "ref.fa"
        ref_fa.write_text(">chr1\n" + ("ACGT" * 50) + "\n", encoding="utf-8")
        subprocess.run(["samtools", "faidx", str(ref_fa)], check=True)
        sam_txt = (
            "@HD\tVN:1.6\tSO:coordinate\n"
            "@SQ\tSN:chr1\tLN:200\n"
            "r1\t0\tchr1\t1\t60\t20M\t*\t0\t0\tACGTACGTACGTACGTACGT\tIIIIIIIIIIIIIIIIIIII\n"
        )
        sam_p = tmp_path / "mini.sam"
        sam_p.write_text(sam_txt, encoding="utf-8")
        cram_p = tmp_path / "mini.cram"
        subprocess.run(["samtools", "view", "-C", "-T", str(ref_fa), "-o", str(cram_p), str(sam_p)], check=True)
        subprocess.run(["samtools", "index", str(cram_p)], check=True)
        summary = alignment_summary(cram_p)
        assert summary["mapped_segments"] == 1
        assert summary["total_reference_bp"] == 200

    # Paired DNA with skipped sample_swap AND unassessed alignment_qc escalates PASS -> INCONCLUSIVE & blocks ranking
    run_unassessed = tmp_path / "run_unassessed"
    (run_unassessed / "strelka2").mkdir(parents=True)
    (run_unassessed / "strelka2" / "PT219.strelka2.somatic_snv_indel.vcf").write_text(
        "##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\nchr1\t100\t.\tA\tT\t50\tPASS\t.\n",
        encoding="utf-8",
    )
    (run_unassessed / "magnetar_manifest.json").write_text(
        json.dumps({
            "status": "ok",
            "sample": "PT219",
            "species": "human",
            "genome_build": "GRCh38",
            "stages": {
                "strelka2": {"status": "ok", "outputs": ["strelka2/PT219.strelka2.somatic_snv_indel.vcf"]},
            },
        }),
        encoding="utf-8",
    )
    asm_unassessed = assemble_vaxrank_inputs(run_unassessed, sample="PT219")
    inp_unassessed = PipelineInputs(sample="PT219", tumor_dna_bam="/t.bam", normal_dna_bam="/n.bam")
    ev = evaluate_sample(asm_unassessed, inp_unassessed, normal_specimen_type="lcl")
    assert ev.verdict == "INCONCLUSIVE"
    assert any(f.code == "PAIRED_IDENTITY_UNASSESSED" for f in ev.findings)
    with pytest.raises(ValueError, match="INCONCLUSIVE"):
        evaluate_sample(asm_unassessed, inp_unassessed, normal_specimen_type="lcl", for_ranking=True)


# ---------------------------------------------------------------------------
# 10. #227: Upstream invalidation, fingerprint provenance, non-empty + index verification
# ---------------------------------------------------------------------------
def test_runner_upstream_invalidation_fingerprint_and_nonempty_output_check(tmp_path: Path, monkeypatch):
    bin_dir = tmp_path / "bin_227"
    bin_dir.mkdir()
    counter_file = tmp_path / "counts.json"
    counter_file.write_text(json.dumps({"minimap2": 0, "clairs": 0}), encoding="utf-8")

    _write_shim(
        bin_dir,
        "samtools",
        """
import pathlib, sys
args = sys.argv[1:]
if args and args[0] == "sort":
    out_bam = pathlib.Path(args[args.index("-o") + 1])
    out_bam.parent.mkdir(parents=True, exist_ok=True)
    data = sys.stdin.buffer.read()
    out_bam.write_bytes(data or b"SORTED_BAM")
elif args and args[0] == "index":
    pathlib.Path(args[-1] + ".bai").write_bytes(b"BAI")
elif args and args[0] == "faidx":
    pathlib.Path(args[-1] + ".fai").write_text("chr1\\t1000\\t6\\t50\\t51\\n")
elif args and args[0] == "view" and "-H" in args:
    print("@SQ\\tSN:chr1\\tLN:1000")
""",
    )
    _write_shim(
        bin_dir,
        "minimap2",
        f"""
import json, pathlib, sys
c_path = pathlib.Path({str(counter_file)!r})
c = json.loads(c_path.read_text())
c["minimap2"] += 1
c_path.write_text(json.dumps(c))
sys.stdout.write(f"@HD\\tVN:1.6\\n@SQ\\tSN:chr1\\tLN:1000\\n#run={{c['minimap2']}}\\n")
""",
    )
    _write_shim(
        bin_dir,
        "run_clairs",
        f"""
import gzip, json, pathlib, sys
args = sys.argv[1:]
c_path = pathlib.Path({str(counter_file)!r})
c = json.loads(c_path.read_text())
c["clairs"] += 1
c_path.write_text(json.dumps(c))
out_d = pathlib.Path(args[args.index("--output_dir") + 1])
out_d.mkdir(parents=True, exist_ok=True)
with gzip.open(out_d / "output.vcf.gz", "wt") as f:
    f.write(f"##fileformat=VCFv4.2\\n#CHROM\\tPOS\\tID\\tREF\\tALT\\tQUAL\\tFILTER\\tINFO\\n#run={{c['clairs']}}\\n")
""",
    )
    _write_shim(
        bin_dir,
        "tabix",
        """
import pathlib, sys
pathlib.Path(sys.argv[-1] + ".tbi").write_bytes(b"TBI")
""",
    )
    _write_shim(bin_dir, "bcftools", "raise SystemExit(0)\n")
    monkeypatch.setenv("PATH", f"{bin_dir}:{os.environ.get('PATH', '')}")

    ref_fa = tmp_path / "ref.fa"
    ref_fa.write_text(">chr1\nACGTACGT\n", encoding="utf-8")
    tum_fq = tmp_path / "tum.fq"
    norm_fq = tmp_path / "norm.fq"
    tum_fq.write_text("@t1\nACGTACGT\n+\nIIIIIIII\n", encoding="utf-8")
    norm_fq.write_text("@n1\nACGTACGT\n+\nIIIIIIII\n", encoding="utf-8")
    out_dir = tmp_path / "run_227"

    plan = build_plan(
        PipelineInputs(
            sample="PT227",
            tumor_dna_fastq_1=str(tum_fq),
            normal_dna_fastq_1=str(norm_fq),
            dna_platform="pacbio_hifi",
            long_reads=True,
            reference_fasta=str(ref_fa),
        ),
        output=str(out_dir),
        tools=("minimap2", "clairs"),
        backend="local",
    )

    # First run: minimap2 aligns tumor+normal (2 invocations) and clairs runs once
    run_pipeline(plan, execute=True, fail_fast=True)
    counts1 = json.loads(counter_file.read_text(encoding="utf-8"))
    assert counts1 == {"minimap2": 2, "clairs": 1}

    # Unchanged resume: neither stage re-runs!
    run_pipeline(plan, execute=True, fail_fast=True)
    counts2 = json.loads(counter_file.read_text(encoding="utf-8"))
    assert counts2 == {"minimap2": 2, "clairs": 1}

    # Mutate upstream input -> minimap2 re-runs AND downstream clairs is invalidated & re-runs too!
    tum_fq.write_text("@t1\nACGTACGT\n+\nIIIIIIII\n@t2\nGGGGCCCC\n+\nIIIIIIII\n", encoding="utf-8")
    run_pipeline(plan, execute=True, fail_fast=True)
    counts3 = json.loads(counter_file.read_text(encoding="utf-8"))
    assert counts3 == {"minimap2": 4, "clairs": 2}

    # Empty output on initial completion fails loudly instead of recording status="ok"
    _write_shim(
        bin_dir,
        "run_clairs",
        """
import pathlib, sys
args = sys.argv[1:]
out_d = pathlib.Path(args[args.index("--output_dir") + 1])
out_d.mkdir(parents=True, exist_ok=True)
(out_d / "output.vcf.gz").write_bytes(b"")
""",
    )
    out_empty = tmp_path / "run_227_empty"
    plan_empty = build_plan(
        PipelineInputs(
            sample="PT227E",
            tumor_dna_fastq_1=str(tum_fq),
            normal_dna_fastq_1=str(norm_fq),
            dna_platform="pacbio_hifi",
            long_reads=True,
            reference_fasta=str(ref_fa),
        ),
        output=str(out_empty),
        tools=("minimap2", "clairs"),
        backend="local",
    )
    with pytest.raises(RuntimeError, match="exited with code 1"):
        run_pipeline(plan_empty, execute=True, fail_fast=True)
    m_empty = json.loads((out_empty / "magnetar_manifest.json").read_text(encoding="utf-8"))
    assert m_empty["stages"]["clairs"]["status"] == "error"
    assert "empty output or missing/stale companion index" in m_empty["stages"]["clairs"]["error"]


# ---------------------------------------------------------------------------
# 11. #228: R2 handoff, remote .vcf.gz indexes, non-leaf ranking materialization, curated BAM exclusion
# ---------------------------------------------------------------------------
def test_handoff_r2_vcf_index_materialize_ranking_and_curated_exclusion(tmp_path: Path, monkeypatch):
    # (a) external_files emits .tbi (or declared .csi) for remote .vcf.gz
    stage_tbi = {
        "inputs": {"vcf": "gs://bucket/somatic.vcf.gz", "ref": "r2://bucket/GRCh38.fa"},
        "file_lists": {},
    }
    ext_tbi = list(handoff_mod.external_files(stage_tbi))
    assert ("gs://bucket/somatic.vcf.gz", "gs://bucket/somatic.vcf.gz.tbi") in ext_tbi
    assert ("r2://bucket/GRCh38.fa", "r2://bucket/GRCh38.fa.fai") in ext_tbi

    stage_csi = {
        "inputs": {"vcf": "s3://bucket/somatic.vcf.gz", "vcf_index": "s3://bucket/somatic.vcf.gz.csi"},
        "file_lists": {},
    }
    ext_csi = list(handoff_mod.external_files(stage_csi))
    assert ("s3://bucket/somatic.vcf.gz", "s3://bucket/somatic.vcf.gz.csi") in ext_csi

    # (b) plan_handoff accepts r2:// and _resolve_object_endpoint resolves R2 env vars
    stages_map = {
        "star": {"outputs": {"rna_bam": "rna/star.bam"}, "inputs": {}, "depends_on": [], "scatter_items": []},
        "arriba": {"outputs": {"fusions": "rna/fusions.tsv"}, "inputs": {"rna_bam": "rna/star.bam"}, "depends_on": ["star"], "scatter_items": []},
    }
    plans = handoff_mod.plan_handoff(stages_map, "r2://my-bucket/handoff", "run123")
    assert plans["star"]["prefix"] == "r2://my-bucket/handoff/runs/run123/work/star"

    monkeypatch.setenv("R2_ENDPOINT_URL", "https://acct123.r2.cloudflarestorage.com")
    assert handoff_mod._resolve_object_endpoint("r2://my-bucket/key") == "https://acct123.r2.cloudflarestorage.com"

    # (c) materialize_handoff_ranking_artifacts materializes non-leaf RNA BAM + index + expression from receipts
    wf = compile_manifest_to_workflow(
        PatientManifest(
            patient_id="PT228",
            reference_fasta="/ref/GRCh38.fa",
            annotation_gtf="/ref/gencode.gtf",
            assays=(
                AssayInput(assay_id="rna1", platform="illumina", assay_type="bulk_rna", role="tumor", fastq_1="/r1.fq.gz", fastq_2="/r2.fq.gz"),
            ),
        ),
        output=str(tmp_path / "wf228"),
        runtime=BackendRuntimeConfig(handoff_root="gs://b/handoff"),
    )
    remote_store = tmp_path / "remote_store"
    remote_store.mkdir()
    bam_bytes = b"REMOTE_RNA_BAM_PAYLOAD"
    bai_bytes = b"REMOTE_RNA_BAI_PAYLOAD"
    (remote_store / "rna1.bam").write_bytes(bam_bytes)
    (remote_store / "rna1.bam.bai").write_bytes(bai_bytes)

    root = tmp_path / "submit_root"
    jobs = root / "jobs"
    jobs.mkdir(parents=True)
    star_out = wf.stage_map()["star_rna1"].outputs
    bam_rel = star_out["rna_bam"]
    bai_rel = star_out["rna_bam_index"]
    handoff_doc = {
        "invocation": "a" * 32,
        "publications": [
            {
                "stage": "star_rna1",
                "receipt": {
                    "compute_status": "succeeded",
                    "delivery_ok": True,
                    "destinations": [
                        {
                            "name": "default",
                            "status": "published",
                            "files": [
                                {
                                    "path": bam_rel,
                                    "uri": str(remote_store / "rna1.bam"),
                                    "size": len(bam_bytes),
                                    "sha256": "sha256:" + hashlib.sha256(bam_bytes).hexdigest(),
                                    "verified": True,
                                },
                                {
                                    "path": bai_rel,
                                    "uri": str(remote_store / "rna1.bam.bai"),
                                    "size": len(bai_bytes),
                                    "sha256": "sha256:" + hashlib.sha256(bai_bytes).hexdigest(),
                                    "verified": True,
                                },
                            ],
                        }
                    ],
                },
            }
        ],
    }
    (root / "handoffs.json").write_text(json.dumps(handoff_doc), encoding="utf-8")

    # Mock fetch_handoff locally so test stays 100% offline while exercising receipt parsing & verification
    def _local_fetch_handoff(bindings, dest_root, *, workers=1, metrics=None):
        out = {}
        for rel, meta in bindings.items():
            target = Path(dest_root) / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(meta["uri"], target)
            out[rel] = str(target)
        return out

    monkeypatch.setattr(handoff_mod, "fetch_handoff", _local_fetch_handoff)
    materialized = materialize_handoff_ranking_artifacts(wf, root, jobs)
    assert bam_rel in materialized and bai_rel in materialized
    assert (jobs / bam_rel).read_bytes() == bam_bytes
    assert (jobs / bai_rel).read_bytes() == bai_bytes

    # (d) collect_curated_publication_inventory excludes dna_bam/*.bam unless include_alignments=True
    staging = tmp_path / "curated_staging"
    (staging / "dna_bam").mkdir(parents=True)
    (staging / "strelka2").mkdir(parents=True)
    (staging / "star").mkdir(parents=True)
    (staging / "dna_bam" / "PT228.tumor.bam").write_bytes(b"BIG_WGS_BAM")
    (staging / "dna_bam" / "PT228.tumor.bam.bai").write_bytes(b"BIG_WGS_BAI")
    (staging / "strelka2" / "PT228.somatic.vcf.gz").write_bytes(b"VCF")
    (staging / "star" / "PT228.Aligned.sortedByCoord.out.bam").write_bytes(b"RNA_BAM")

    default_inv = collect_curated_publication_inventory(staging)
    assert "dna_bam/PT228.tumor.bam" not in default_inv
    assert "dna_bam/PT228.tumor.bam.bai" not in default_inv
    assert "strelka2/PT228.somatic.vcf.gz" in default_inv
    assert "star/PT228.Aligned.sortedByCoord.out.bam" in default_inv

    full_inv = collect_curated_publication_inventory(staging, include_alignments=True)
    assert "dna_bam/PT228.tumor.bam" in full_inv
    assert "dna_bam/PT228.tumor.bam.bai" in full_inv


def test_submit_workflow_verifies_requested_vaxrank_construct_deliverables(tmp_path: Path, monkeypatch):
    """#215: submit_workflow(..., rank=True, design_vaccine=True) verifies requested construct deliverables."""
    from magnetar import Pipeline

    manifest = PatientManifest(
        patient_id="PT_SUB_VX",
        reference_fasta="/ref/GRCh38.fa",
        assays=(
            AssayInput(assay_id="t1", platform="illumina", assay_type="wgs", role="tumor", bam="/t.bam"),
        ),
    )
    wf = (
        Pipeline("sub_vx", output_uri=str(tmp_path / "sub_vx"), backend="local")
        .stage(
            "call",
            tool="minimap2",
            outputs={"dest": "variants/somatic.vcf"},
            command=("echo", "{dest}"),
        )
        .build()
    )
    import magnetar.submission as sub_mod

    monkeypatch.setattr(sub_mod, "read_status", lambda spec, ev: {"state": "completed"})

    def _fake_run(cmd, env=None, stdout=None, check=False):
        jobs_dir = Path(cmd[cmd.index("--outputs-dir") + 1])
        (jobs_dir / "somatic.vcf").write_text(
            "##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n",
            encoding="utf-8",
        )
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(sub_mod.subprocess, "run", _fake_run)

    class _FakeSummary:
        def __init__(self, jobs_dir: Path, *, write_constructs: bool):
            vx_dir = jobs_dir / "vaxrank"
            iso_dir = jobs_dir / "isovar"
            top_dir = jobs_dir / "topiary"
            for d in (vx_dir, iso_dir, top_dir):
                d.mkdir(parents=True, exist_ok=True)
            (vx_dir / "PT_SUB_VX.ranked_candidates.csv").write_text("gene\nBRAF\n", encoding="utf-8")
            (iso_dir / "PT_SUB_VX.isovar.csv").write_text("gene\nBRAF\n", encoding="utf-8")
            (top_dir / "PT_SUB_VX.epitopes.tsv").write_text("peptide\nSIINFEKL\n", encoding="utf-8")
            if write_constructs:
                (vx_dir / "manifest.json").write_text(json.dumps({"num_constructs": 1}), encoding="utf-8")
                (vx_dir / "vaccine.fasta").write_text(">P1\nSIINFEKL\n", encoding="utf-8")
                (vx_dir / "order_form.csv").write_text("id,seq\nP1,SIINFEKL\n", encoding="utf-8")
            self.vaxrank_executed = True
            self.vaxrank_command = ("vaxrank", "--output-dir", str(vx_dir), "--vaccine-type", "peptide")

    # Case 1: construct deliverables missing -> submit_workflow fails loudly!
    out_missing = tmp_path / "sub_vx_missing"
    out_missing.mkdir()
    script_missing = out_missing / "workflow.py"
    script_missing.write_text("# stub\n", encoding="utf-8")
    monkeypatch.setattr(sub_mod, "run_postprocess_pipeline", lambda jobs_dir, **kw: _FakeSummary(jobs_dir, write_constructs=False))
    with pytest.raises(RuntimeError, match="Missing, empty or stale Vaxrank design output"):
        submit_workflow(
            wf,
            script_missing,
            manifest,
            lifetime=None,
            rank=True,
            sample="PT_SUB_VX",
            reconcile=False,
            design_vaccine=True,
        )

    # Case 2: valid peptide construct deliverables exist -> submit_workflow succeeds and returns design_outputs!
    out_ok = tmp_path / "sub_vx_ok"
    out_ok.mkdir()
    script_ok = out_ok / "workflow.py"
    script_ok.write_text("# stub\n", encoding="utf-8")
    monkeypatch.setattr(sub_mod, "run_postprocess_pipeline", lambda jobs_dir, **kw: _FakeSummary(jobs_dir, write_constructs=True))
    res = submit_workflow(
        wf,
        script_ok,
        manifest,
        lifetime=None,
        rank=True,
        sample="PT_SUB_VX",
        reconcile=False,
        design_vaccine=True,
    )
    assert any(p.endswith("vaccine.fasta") for p in res["design_outputs"])


def test_selected_vaxrank_executable_uses_complete_help_and_its_own_catalog(tmp_path):
    from magnetar.assemble import validate_vaxrank_installation

    executable = tmp_path / "vaxrank"
    executable.write_text(
        """#!/bin/sh
case "$*" in
  --help) echo 'vaxrank help all for every option, vaxrank list-predictors' ;;
  'help all') echo 'usage: vaxrank --vcf V --output-dir DIR --mhc-predictor NAME --vaccine-type MODE --custom-option' ;;
  list-predictors) printf 'MHC Class I\\n  random, custom-model\\n' ;;
  *) exit 3 ;;
esac
"""
    )
    executable.chmod(0o755)
    path = str(executable)
    result = validate_vaxrank_installation(
        path, extra_args=["--custom-option=fast", "--mhc-predictor", "custom-model", "--vaccine-type", "peptide"],
    )
    assert result["predictors"] == ["custom-model"]
    with pytest.raises(ValueError, match="Unsupported Vaxrank CLI flag"):
        validate_vaxrank_installation(path, extra_args=["--custom=fast"])
    with pytest.raises(RuntimeError, match="missing required CLI flag"):
        validate_vaxrank_installation(path, required_flags=["--output"])
    with pytest.raises(ValueError, match="Unknown Vaxrank MHC predictor"):
        validate_vaxrank_installation(path, mhc_predictor="missing")
    with pytest.raises(ValueError, match="Invalid --vaccine-type"):
        validate_vaxrank_installation(path, extra_args=["--vaccine-type=missing"])


def test_vaxrank_incomplete_help_is_a_failed_probe(tmp_path):
    from magnetar.assemble import validate_vaxrank_installation

    exe = tmp_path / "vaxrank"
    exe.write_text('#!/bin/sh\nif [ "$1" = "--help" ]; then echo "vaxrank help all"; else exit 2; fi\n')
    exe.chmod(0o755)
    with pytest.raises(RuntimeError, match="help all probe failed"):
        validate_vaxrank_installation(str(exe))
