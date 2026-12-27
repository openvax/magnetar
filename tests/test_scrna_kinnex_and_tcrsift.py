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

"""Tests for #2 (10x scRNA simpleaf / STARsolo+cellsnp-lite, PacBio Kinnex skera->isoseq->pbfusion+oarfish+longcallR)
and the 10x V(D)J + GEX TIL / T-cell repertoire pipeline feeding pirl-unc/tcrsift."""

from __future__ import annotations

import ast
import gzip
import json
import os
from dataclasses import replace
from pathlib import Path

import pytest

from magnetar import (
    AssayInput,
    BackendRuntimeConfig,
    PatientManifest,
    PipelineInputs,
    TcrSiftSampleEntry,
    assemble_vaxrank_inputs,
    build_plan,
    build_tcrsift_command,
    compile_manifest_to_workflow,
    render_multicontainer_runplz_script,
    render_tcrsift_samples_yaml,
    run_doctor,
    run_pipeline,
    save_patient_manifest,
    write_tcrsift_sample_sheet,
)
from magnetar.cli import main as cli_main
from magnetar.tcrsift_bridge import simpleaf_expression


def _make_shim(bin_dir: Path, name: str, body: str) -> Path:
    path = bin_dir / name
    path.write_text("#!/usr/bin/env python3\n" + body, encoding="utf-8")
    path.chmod(0o755)
    return path


def test_simpleaf_preserves_cell_gene_pairs_and_rejects_mismatched_labels(tmp_path):
    matrix, cells, genes = (tmp_path / name for name in ("counts.mtx", "cells", "genes"))
    cells.write_text("CTAA\nCTAG\n")
    genes.write_text("CD3D\nCD3E\nCD8A\n")
    matrix.write_text("%%MatrixMarket matrix coordinate integer general\n% counts\n2 3 2\n1 3 4\n2 1 10\n")
    result = simpleaf_expression(matrix, cells, genes, tmp_path / "tenx")
    with gzip.open(result / "matrix.mtx.gz", "rt") as f:
        assert f.read().splitlines()[1:] == ["3 2 2", "3 1 4", "1 2 10"]
    with gzip.open(result / "features.tsv.gz", "rt") as f:
        assert f.read().splitlines()[2] == "CD8A\tCD8A\tGene Expression"
    with gzip.open(result / "barcodes.tsv.gz", "rt") as f:
        assert f.read() == cells.read_text()
    genes.write_text("CD3D\n")
    with pytest.raises(ValueError, match="dimensions"):
        simpleaf_expression(matrix, cells, genes, tmp_path / "bad")


def test_vdj_cannot_borrow_other_cells_or_pick_an_ambiguous_library(tmp_path):
    vdj = AssayInput(assay_id="v", role="til", platform="illumina", assay_type="scrna_vdj",
                     vdj_dir="/data/vdj", aliquot_id="A")
    gex = AssayInput(assay_id="g", role="tumor", platform="illumina", assay_type="scrna",
                     gex_dir="/data/gex", aliquot_id="B")
    pt = PatientManifest(patient_id="P", assays=(vdj, gex))
    assert pt.til_vdj_gex_pairs() == ((vdj, None),)
    projected = pt.to_pipeline_inputs()
    assert projected.gex_dir is None
    with pytest.raises(ValueError, match="paired GEX"):
        build_plan(projected, output=str(tmp_path), tools=("tcrsift",))
    with pytest.raises(ValueError, match="paired GEX"):
        compile_manifest_to_workflow(pt)
    matched = replace(gex, role="til", aliquot_id="A")
    assert replace(pt, assays=(vdj, matched)).to_pipeline_inputs().gex_dir == "/data/gex"
    with pytest.raises(ValueError, match="Ambiguous GEX"):
        replace(pt, assays=(vdj, matched, replace(matched, assay_id="g2", gex_dir="/data/gex2"))).til_vdj_gex_pairs()


def test_cell_genotypes_follow_matching_visit_and_real_caller_path():
    normal = AssayInput(assay_id="n", platform="illumina", assay_type="wgs", role="normal", bam="/n.bam")
    primary = replace(normal, assay_id="p", role="tumor", bam="/p.bam", timepoint="baseline")
    met = replace(primary, assay_id="m", bam="/m.bam", timepoint="progression")
    gex = AssayInput(assay_id="g", role="tumor", platform="illumina", assay_type="scrna",
                     timepoint="progression", fastq_1="/g_R1.fq", fastq_2="/g_R2.fq", barcode_whitelist="/wl")
    pt = PatientManifest(patient_id="P", assays=(normal, primary, met, gex), star_index="/idx")
    for ordered in (pt.assays, pt.assays[::-1]):
        wf = compile_manifest_to_workflow(replace(pt, assays=ordered), scrna_quantifier="starsolo")
        stages = wf.stage_map()
        geno = stages["cellsnp_lite_g"]
        assert set(geno.depends_on) == {"starsolo_g", "snv_illumina_wgs_m"}
        assert geno.inputs["somatic_vcf"] == stages["snv_illumina_wgs_m"].outputs["somatic_vcf"]
        assert geno.inputs["bai"] == stages["starsolo_g"].outputs["bai"]
    ambiguous = replace(pt, assays=(normal, primary, met, replace(gex, timepoint=None)))
    with pytest.raises(ValueError, match="Ambiguous DNA support"):
        compile_manifest_to_workflow(ambiguous, scrna_quantifier="starsolo")
    unmatched = replace(pt, assays=(normal, primary, gex))
    with pytest.raises(ValueError, match="matched somatic VCF"):
        compile_manifest_to_workflow(unmatched, scrna_quantifier="starsolo", include_cellsnp_lite=True)


def test_all_10x_lanes_are_individually_staged():
    gex = AssayInput(assay_id="g", role="tumor", platform="illumina", assay_type="scrna",
                     fastq_1="gs://b/g_L001_R1.fq.gz", fastq_2="gs://b/g_L001_R2.fq.gz", additional_fastq_1=("gs://b/g_L002_R1.fq.gz",),
                     additional_fastq_2=("gs://b/g_L002_R2.fq.gz",))
    vdj = replace(gex, assay_id="v", assay_type="scrna_vdj", fastq_1="gs://b/v_L001_R1.fq.gz", fastq_2="gs://b/v_L001_R2.fq.gz",
                  additional_fastq_1=("gs://b/v_L002_R1.fq.gz",), additional_fastq_2=("gs://b/v_L002_R2.fq.gz",))
    pt = PatientManifest(patient_id="P", assays=(gex, vdj), simpleaf_index="/idx", vdj_reference="/vdj")
    projection = pt.to_pipeline_inputs()
    assert projection.vdj_fastq_2_lanes == ("gs://b/v_L001_R2.fq.gz", "gs://b/v_L002_R2.fq.gz")
    assert projection.vdj_gex_assay_id == "g"
    wf = compile_manifest_to_workflow(pt)
    stages = {stage.tool: stage for stage in wf.stages}
    for name, assay in (("simpleaf", gex), ("cellranger-vdj", vdj)):
        stage = stages[name]
        assert set(assay.all_fastq_1 + assay.all_fastq_2) <= set(stage.inputs.values())
        assert set(stage.outputs.values()) <= set(stages["tcrsift"].inputs.values())


def test_tcrsift_bridge_yaml_and_commands(tmp_path):
    entries = [
        TcrSiftSampleEntry(
            sample="PT01_TIL",
            vdj_dir="/data/PT01/til_vdj/outs",
            gex_dir="/data/PT01/til_gex/filtered_feature_bc_matrix",
            source="til",
        ),
        TcrSiftSampleEntry(
            sample="PT01_PBMC",
            vdj_dir="/data/PT01/pbmc_vdj/outs",
        ),
    ]
    yaml_text = render_tcrsift_samples_yaml(entries)
    assert "samples:" in yaml_text
    assert 'sample: "PT01_TIL"' in yaml_text
    assert 'gex_dir: "/data/PT01/til_gex/filtered_feature_bc_matrix"' in yaml_text
    assert 'sample: "PT01_PBMC"' in yaml_text

    sheet = write_tcrsift_sample_sheet(entries, tmp_path / "til_samples.yaml")
    assert sheet.is_file()

    cmd_til = build_tcrsift_command(sheet, tmp_path / "out_til", context="solid-tumor", species="human", tcrsift_bin="/bin/tcrsift")
    assert cmd_til[:3] == ("/bin/tcrsift", "prioritize", str(sheet))
    assert "--context" in cmd_til and "solid-tumor" in cmd_til
    assert "--species" in cmd_til and "human" in cmd_til
    assert "--assemble" in cmd_til

    cmd_stim = build_tcrsift_command(sheet, tmp_path / "out_stim", context="stimulated", tcrsift_bin="/bin/tcrsift")
    assert cmd_stim == ("/bin/tcrsift", "run", "--sample-sheet", str(sheet), "--output-dir", str(tmp_path / "out_stim"))

    cmd_mouse = build_tcrsift_command(sheet, tmp_path / "out_mm", context="pbmc", species="mus_musculus", assemble=False, tcrsift_bin="/bin/tcrsift")
    assert "blood" in cmd_mouse and "mouse" in cmd_mouse and "--assemble" not in cmd_mouse


def test_multimodal_manifest_workflow_scrna_kinnex_and_til_tcrsift(tmp_path):
    manifest = PatientManifest(
        patient_id="IGI_PT99",
        cancer_type="SKCM",
        reference_fasta="/ref/GRCh38.fa",
        annotation_gtf="/ref/gencode.v46.gtf",
        star_index="/ref/star_index",
        assays=(
            AssayInput(
                assay_id="ilmn_wgs_t",
                platform="illumina",
                assay_type="wgs",
                role="tumor",
                bam="/data/ilmn_wgs.t.bam",
            ),
            AssayInput(
                assay_id="ilmn_wgs_n",
                platform="illumina",
                assay_type="wgs",
                role="normal",
                bam="/data/ilmn_wgs.n.bam",
            ),
            AssayInput(
                assay_id="tumor_10x_gex",
                platform="illumina",
                assay_type="scrna",
                role="tumor",
                fastq_1="/data/tumor_10x_R1.fq.gz",
                fastq_2="/data/tumor_10x_R2.fq.gz",
                chemistry="10xv3",
                barcode_whitelist="/ref/3M-february-2018.txt",
            ),
            AssayInput(
                assay_id="kinnex_scrna",
                platform="pacbio_hifi",
                assay_type="scrna",
                role="tumor",
                bam="/data/kinnex_hifi.bam",
                kinnex_adapters="/ref/mas_adapters.fasta",
                isoseq_primers="/ref/isoseq_primers.fasta",
                barcode_whitelist="/ref/3M-february-2018.txt",
            ),
            AssayInput(
                assay_id="til_10x_gex",
                platform="illumina",
                assay_type="scrna",
                role="til",
                aliquot_id="TIL_A1",
                fastq_1="/data/til_gex_R1.fq.gz",
                fastq_2="/data/til_gex_R2.fq.gz",
                chemistry="5prime",
                barcode_whitelist="/ref/3M-february-2018.txt",
            ),
            AssayInput(
                assay_id="til_10x_vdj",
                platform="illumina",
                assay_type="scrna_vdj",
                role="til",
                aliquot_id="TIL_A1",
                fastq_1="/data/til_vdj_R1.fq.gz",
                fastq_2="/data/til_vdj_R2.fq.gz",
                tcr_context="solid-tumor",
            ),
        ),
    )

    assert manifest.has_til_vdj_data() is True
    til_pairs = manifest.til_vdj_gex_pairs()
    assert len(til_pairs) == 1
    assert til_pairs[0][0].assay_id == "til_10x_vdj"
    assert til_pairs[0][1] is not None and til_pairs[0][1].assay_id == "til_10x_gex"

    # 1. Default lightweight mode: simpleaf (~8 GB) + Kinnex skera -> isoseq (80 GB) -> oarfish/pbfusion/longcallR + cellranger-vdj -> tcrsift
    wf = compile_manifest_to_workflow(manifest, output="/shared/IGI_PT99", runtime=BackendRuntimeConfig(backend="slurm"))
    by_id = wf.stage_map()
    assert by_id["simpleaf_tumor_10x_gex"].resources.min_memory_gb == 8
    assert by_id["simpleaf_til_10x_gex"].resources.min_memory_gb == 8
    assert "skera_kinnex_scrna" in by_id
    assert by_id["skera_kinnex_scrna"].temp_outputs == ("kinnex_scrna/skera.segmented.bam",)
    assert by_id["isoseq_kinnex_scrna"].resources.min_memory_gb == 80
    assert by_id["isoseq_kinnex_scrna"].depends_on == ("skera_kinnex_scrna",)
    assert by_id["oarfish_kinnex_scrna"].depends_on == ("isoseq_kinnex_scrna",)
    assert by_id["pbfusion_kinnex_scrna"].depends_on == ("isoseq_kinnex_scrna",)
    assert by_id["longcallr_kinnex_scrna"].depends_on == ("isoseq_kinnex_scrna",)
    assert "cellranger_vdj_til_10x_vdj" in by_id
    assert "tcrsift_til_repertoire" in by_id
    tcr_stage = by_id["tcrsift_til_repertoire"]
    assert "cellranger_vdj_til_10x_vdj" in tcr_stage.depends_on
    assert "simpleaf_til_10x_gex" in tcr_stage.depends_on
    assert "tcrsift_til_repertoire" in by_id["assemble_vaxrank"].depends_on

    script = render_multicontainer_runplz_script(wf)
    ast.parse(script)
    assert "observe_run(dispatch_ready, STAGE_BY_ID, functions, cleanup_temp_outputs" in script

    # 2. STARsolo + cellsnp-lite + TRUST4 mode via CLI `magnetar workflow build`
    manifest_p = save_patient_manifest(manifest, tmp_path / "pt99.json")
    out_dir = tmp_path / "wf_out"
    rc = cli_main([
        "workflow", "build",
        "--manifest", str(manifest_p),
        "--output", str(out_dir),
        "--scrna-quantifier", "starsolo",
        "--vdj-caller", "trust4",
        "--json",
    ])
    assert rc == 0
    wf_starsolo = compile_manifest_to_workflow(
        manifest,
        output=str(out_dir),
        scrna_quantifier="starsolo",
        vdj_caller="trust4",
    )
    by_s = wf_starsolo.stage_map()
    assert "starsolo_tumor_10x_gex" in by_s
    assert "cellsnp_lite_tumor_10x_gex" in by_s
    assert "starsolo_tumor_10x_gex" in by_s["cellsnp_lite_tumor_10x_gex"].depends_on
    assert "snv_illumina_wgs" in by_s["cellsnp_lite_tumor_10x_gex"].depends_on
    assert "trust4_til_10x_vdj" in by_s
    assert "trust4_til_10x_vdj" in by_s["tcrsift_til_repertoire"].depends_on
    assert "starsolo_til_10x_gex" in by_s["tcrsift_til_repertoire"].depends_on


def test_prebuilt_til_vdj_gex_skips_assembly_and_runs_tcrsift():
    manifest = PatientManifest(
        patient_id="PT_PREBUILT",
        assays=(
            AssayInput(
                assay_id="til_prebuilt",
                platform="illumina",
                assay_type="scrna_vdj",
                role="til",
                vdj_dir="/data/cellranger/vdj/outs",
                gex_dir="/data/cellranger/gex/filtered_feature_bc_matrix",
                tcr_context="stimulated",
            ),
        ),
    )
    wf = compile_manifest_to_workflow(manifest, output="/out/pt")
    stage_ids = set(wf.stage_map())
    assert stage_ids == {"tcrsift_til_repertoire", "assemble_vaxrank"}
    tcr = wf.stage_map()["tcrsift_til_repertoire"]
    assert tcr.params["context"] == "stimulated"
    assert "{vdj_dir_1}" in tcr.shell and "{gex_dir_1}" in tcr.shell
    assert tcr.inputs["vdj_dir_1"] == "/data/cellranger/vdj/outs"
    assert tcr.inputs["gex_dir_1"] == "/data/cellranger/gex/filtered_feature_bc_matrix"


def test_local_shim_e2e_starsolo_cellsnp_and_til_tcrsift(tmp_path, monkeypatch):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()

    _make_shim(
        bin_dir,
        "samtools",
        """
import pathlib, sys
args = sys.argv[1:]
if args and args[0] == "index":
    bam = pathlib.Path(args[-1])
    pathlib.Path(str(bam) + ".bai").write_bytes(b"BAI")
elif args and args[0] == "faidx":
    fa = pathlib.Path(args[-1])
    pathlib.Path(str(fa) + ".fai").write_text("chr1\\t1000\\t6\\t50\\t51\\n")
""",
    )
    _make_shim(
        bin_dir,
        "STAR",
        """
import pathlib, sys
args = sys.argv[1:]
pref = args[args.index("--outFileNamePrefix") + 1]
bam = pathlib.Path(pref + "Aligned.sortedByCoord.out.bam")
bam.parent.mkdir(parents=True, exist_ok=True)
bam.write_bytes(b"BARCODED_BAM")
filt = pathlib.Path(pref + "Solo.out/Gene/filtered")
filt.mkdir(parents=True, exist_ok=True)
(filt / "features.tsv").write_text("CD3D\\tCD3D\\tGene Expression\\n")
assert args[args.index("--soloUMIlen") + 1] == "12"
(filt / "barcodes.tsv").write_text("AAACCCAAGAAACACT-1\\n")
(filt / "matrix.mtx").write_text("%%MatrixMarket matrix coordinate integer general\\n1 1 1\\n1 1 5\\n")
""",
    )
    _make_shim(
        bin_dir,
        "cellsnp-lite",
        """
import pathlib, sys
args = sys.argv[1:]
out_d = pathlib.Path(args[args.index("-O") + 1])
out_d.mkdir(parents=True, exist_ok=True)
import gzip
assert "--genotype" in args and "-b" in args
with gzip.open(out_d / "cellSNP.cells.vcf.gz", "wt") as f:
    f.write("#CHROM\\tPOS\\tID\\tREF\\tALT\\tQUAL\\tFILTER\\tINFO\\tFORMAT\\tAAACCCAAGAAACACT-1\\n")
(out_d / "cellSNP.cells.vcf.gz.tbi").write_bytes(b"TBI")
""",
    )
    _make_shim(
        bin_dir,
        "tabix",
        """
import pathlib, sys
pathlib.Path(sys.argv[-1] + ".tbi").write_bytes(b"TBI")
""",
    )
    _make_shim(
        bin_dir,
        "run-trust4",
        """
import pathlib, sys
args = sys.argv[1:]
out_pref = pathlib.Path(args[args.index("-o") + 1])
out_pref.parent.mkdir(parents=True, exist_ok=True)
(out_pref.parent / "filtered_contig_annotations.csv").write_text(
    "barcode,contig_id,chain,cdr3,productive\\nAAACCCAAGAAACACT-1,c1,TRB,CASSLGQAYEQYF,true\\n"
)
""",
    )
    _make_shim(
        bin_dir,
        "tcrsift",
        """
import pathlib, sys
args = sys.argv[1:]
assert args[0] == "prioritize", args
sheet = pathlib.Path(args[1])
assert sheet.is_file()
sheet_txt = sheet.read_text()
assert "vdj_dir:" in sheet_txt and "gex_dir:" in sheet_txt, sheet_txt
out_d = pathlib.Path(args[args.index("-o") + 1])
(out_d / "data").mkdir(parents=True, exist_ok=True)
(out_d / "candidate_clones.csv").write_text("clonotype_id,cdr3_beta,tier\\n1,CASSLGQAYEQYF,tier1\\n")
(out_d / "candidate_constructs.csv").write_text("clonotype_id,construct_name\\n1,TCR1\\n")
(out_d / "data" / "full_sequences.csv").write_text("clonotype_id,full_nt\\n1,ATGCCC\\n")
""",
    )

    monkeypatch.setenv("PATH", f"{bin_dir}:{os.environ.get('PATH', '')}")

    r1 = tmp_path / "til_gex_R1.fq"
    r2 = tmp_path / "til_gex_R2.fq"
    v1 = tmp_path / "til_vdj_R1.fq"
    v2 = tmp_path / "til_vdj_R2.fq"
    som_vcf = tmp_path / "somatic.vcf"
    for f in (r1, r2, v1, v2):
        f.write_text("@r1\nACGTACGT\n+\nIIIIIIII\n", encoding="utf-8")
    som_vcf.write_text("##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n", encoding="utf-8")

    whitelist = tmp_path / "wl.txt"
    whitelist.write_text("AAACCCAAGAAACACT\n")
    out_dir = tmp_path / "til_run_out"
    plan = build_plan(
        PipelineInputs(
            sample="PT_TIL",
            star_index=str(tmp_path),
            barcode_whitelist=str(whitelist),
            rna_fastq_1=str(r1),
            rna_fastq_2=str(r2),
            vdj_fastq_1=str(v1),
            vdj_fastq_2=str(v2),
            existing_vcf=str(som_vcf),
            tcrsift_context="solid-tumor",
        ),
        output=str(out_dir),
        tools=("starsolo", "cellsnp-lite", "trust4", "tcrsift"),
        backend="local",
    )
    res = run_pipeline(plan, execute=True, fail_fast=True)
    assert res.returncode == 0
    assert res.assembled is not None
    assert res.assembled.tcrsift_candidates_path is not None
    assert Path(res.assembled.tcrsift_candidates_path).name == "candidate_clones.csv"
    assert "cellsnp_lite" in res.assembled.scrna_outputs
    assert "scrna_counts" in res.assembled.scrna_outputs
    assert "vdj_contigs" in res.assembled.scrna_outputs
    assert "tcrsift" in res.assembled.scrna_outputs


def test_local_shim_e2e_kinnex_skera_isoseq_pbfusion_oarfish_longcallr(tmp_path, monkeypatch):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()

    _make_shim(
        bin_dir,
        "skera",
        """
import pathlib, sys
out = pathlib.Path(sys.argv[-1])
out.parent.mkdir(parents=True, exist_ok=True)
out.write_bytes(b"SEGMENTED_BAM")
""",
    )
    _make_shim(
        bin_dir,
        "lima",
        """
import pathlib, sys
out = pathlib.Path(sys.argv[-1])
out.write_bytes(b"FL_BAM")
""",
    )
    _make_shim(
        bin_dir,
        "isoseq",
        """
import pathlib, sys
out = pathlib.Path(sys.argv[-1])
out.parent.mkdir(parents=True, exist_ok=True)
out.write_bytes(b"ISOSEQ_" + sys.argv[1].encode())
""",
    )
    _make_shim(
        bin_dir,
        "minimap2",
        """
import sys
if "-" in sys.argv[1:]:
    sys.stdin.read()
sys.stdout.write("@HD\\tVN:1.6\\n")
""",
    )
    _make_shim(
        bin_dir,
        "samtools",
        """
import pathlib, sys
args = sys.argv[1:]
cmd = args[0] if args else ""
if cmd == "fastq":
    sys.stdout.write("@r1\\nACGTACGT\\n+\\nIIIIIIII\\n")
elif cmd in ("sort", "view"):
    if "-" in args:
        sys.stdin.read()
    out = pathlib.Path(args[args.index("-o") + 1])
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(b"ALIGNED_BAM")
elif cmd == "index":
    pathlib.Path(args[-1] + ".bai").write_bytes(b"BAI")
elif cmd == "faidx":
    pathlib.Path(args[-1] + ".fai").write_text("chr1\\t1000\\t6\\t50\\t51\\n")
""",
    )
    _make_shim(
        bin_dir,
        "pbfusion",
        """
import pathlib, sys
args = sys.argv[1:]
pref = pathlib.Path(args[args.index("--output-prefix") + 1])
pref.parent.mkdir(parents=True, exist_ok=True)
pathlib.Path(f"{pref}.breakpoints.groups.bed").write_text("#chr1\\tstart1\\tend1\\tchr2\\tstart2\\tend2\\n")
""",
    )
    _make_shim(
        bin_dir,
        "oarfish",
        """
import pathlib, sys
args = sys.argv[1:]
assert "--single-cell" in args
pref = pathlib.Path(args[args.index("--output") + 1])
pref.parent.mkdir(parents=True, exist_ok=True)
for suffix in (".count.mtx", ".features.txt", ".barcodes.txt"):
    pathlib.Path(f"{pref}{suffix}").write_text("data\\n")
""",
    )
    _make_shim(
        bin_dir,
        "longcallR",
        """
import pathlib, sys
args = sys.argv[1:]
pref = pathlib.Path(args[args.index("-o") + 1])
pref.parent.mkdir(parents=True, exist_ok=True)
pathlib.Path(f"{pref}.phased.vcf").write_text("##fileformat=VCFv4.2\\n#CHROM\\tPOS\\tID\\tREF\\tALT\\tQUAL\\tFILTER\\tINFO\\n")
pathlib.Path(f"{pref}.ase.tsv").write_text("gene\\thap1\\thap2\\nBRAF\\t25\\t12\\n")
""",
    )

    monkeypatch.setenv("PATH", f"{bin_dir}:{os.environ.get('PATH', '')}")

    ref_fa = tmp_path / "ref.fa"
    ref_fa.write_text(">chr1\n" + "ACGT" * 50 + "\n", encoding="utf-8")
    gtf = tmp_path / "genes.gtf"
    gtf.write_text('chr1\ttest\texon\t1\t100\t.\t+\t.\tgene_id "ENSG000001";\n', encoding="utf-8")
    cdna = tmp_path / "cdna.fa"
    cdna.write_text(">ENST000001.1|ENSG000001.1|-|-|BRAF|BRAF\nACGTACGTACGT\n", encoding="utf-8")
    kinnex_bam = tmp_path / "kinnex_hifi.bam"
    kinnex_bam.write_bytes(b"KINNEX_HIFI_RAW")

    out_dir = tmp_path / "kinnex_out"
    for name in ("primers.fa", "adapters.fa", "barcodes.txt"):
        (tmp_path / name).write_text("test fixture\n")
    plan = build_plan(
        PipelineInputs(
            sample="PT_KINNEX",
            rna_bam=str(kinnex_bam),
            isoseq_primers=str(tmp_path / "primers.fa"),
            kinnex_adapters=str(tmp_path / "adapters.fa"),
            barcode_whitelist=str(tmp_path / "barcodes.txt"),
            reference_fasta=str(ref_fa),
            annotation_gtf=str(gtf),
            transcriptome_fasta=str(cdna),
            long_reads=True,
        ),
        output=str(out_dir),
        preset="scrna-kinnex",
        backend="local",
    )
    assert plan.tool_names == ("skera", "isoseq", "pbfusion", "oarfish", "longcallr")
    res = run_pipeline(plan, execute=True, fail_fast=True)
    assert res.returncode == 0
    manifest_json = json.loads((out_dir / "magnetar_manifest.json").read_text(encoding="utf-8"))
    for st in ("skera", "isoseq", "pbfusion", "oarfish", "longcallr"):
        assert manifest_json["stages"][st]["status"] == "ok"

    assembled = assemble_vaxrank_inputs(out_dir, sample="PT_KINNEX")
    # pbfusion breakpoint BED is preserved as breakpoint evidence, not forwarded as translated --fusions (#183)
    assert any(p.endswith(".breakpoints.groups.bed") for p in assembled.fusion_breakpoint_paths)
    assert assembled.fusions_paths == ()
    assert "--fusions" not in assembled.recommended_vaxrank_flags
    assert any("breakpoint BED" in w for w in assembled.warnings)
    assert assembled.gene_expression_table_path is None
    assert len(assembled.scrna_outputs["scrna_counts"]) == 3
    assert "longcallr" in assembled.scrna_outputs

    # Doctor recognizes new presets & optional packages
    doc = run_doctor(preset="til-tcr", backend="slurm")
    assert set(doc.tools_checked) == {"simpleaf", "trust4", "tcrsift"}
    opt_names = {p.name for p in doc.optional_packages}
    assert {"pirlygenes", "tcrsift"} <= opt_names
