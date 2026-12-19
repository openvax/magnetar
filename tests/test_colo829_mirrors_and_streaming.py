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

"""Tests for Cloudflare R2 & multi-mirror manifests, multi-lane/SMRT-cell streaming,
STAR Pass-1 tee-streaming, variable multi-site/timepoint PipelineTemplate compilation,
cell-line sleuth context, and COLO829 truth-set benchmarking."""

from __future__ import annotations

import ast
import json
import os
from pathlib import Path

import pytest

from magnetar import (
    TRUTH_BENCHMARK_SCHEMA,
    AssayInput,
    DataURI,
    OutputLocation,
    PatientManifest,
    PipelineInputs,
    PipelineTemplate,
    benchmark_against_truth,
    build_plan,
    build_stream_argv,
    build_stream_shell_cmd,
    can_stream_uri,
    is_cloudflare_r2_uri,
    load_patient_manifest,
    open_streamed_fifo,
    open_streamed_multi_fifo,
    resolve_s3_endpoint_url,
    run_holistic_sleuth,
    run_pipeline,
    save_patient_manifest,
    validate_manifest_uris,
)
from magnetar.cli import main as cli_main


def _lines(*rows: str) -> str:
    return "\n".join(rows) + "\n"


def _make_shim(bin_dir: Path, name: str, body: str) -> Path:
    path = bin_dir / name
    path.write_text("#!/usr/bin/env python3\n" + body, encoding="utf-8")
    path.chmod(0o755)
    return path


def test_cloudflare_r2_uris_endpoints_and_streaming():
    r2_uri = "r2://openvax-colo829/pacbio/COLO829.hifi.fq.gz"
    r2_https = "https://pub-1234567890.r2.dev/colo829/COLO829.hifi.fq.gz"
    assert DataURI.parse(r2_uri).scheme == "r2"
    assert DataURI.parse(r2_uri).is_remote is True
    assert OutputLocation.parse("r2://openvax-results/COLO829").is_cloud is True
    assert is_cloudflare_r2_uri(r2_uri) is True
    assert is_cloudflare_r2_uri(r2_https) is True
    assert is_cloudflare_r2_uri("gs://bucket/file.bam") is False
    assert can_stream_uri(r2_uri) is True
    assert can_stream_uri(r2_https) is True

    # Endpoint resolution via CLOUDFLARE_ACCOUNT_ID and explicit endpoint
    ep = resolve_s3_endpoint_url(r2_uri, env={"CLOUDFLARE_ACCOUNT_ID": "acct42"})
    assert ep == "https://acct42.r2.cloudflarestorage.com"
    argv = build_stream_argv(r2_uri, env={"CLOUDFLARE_ACCOUNT_ID": "acct42"})
    assert argv == [
        "aws", "--endpoint-url", "https://acct42.r2.cloudflarestorage.com",
        "s3", "cp", "s3://openvax-colo829/pacbio/COLO829.hifi.fq.gz", "-",
    ]
    sh_cmd = build_stream_shell_cmd(r2_uri, endpoint_url="https://acct42.r2.cloudflarestorage.com")
    assert "--endpoint-url" in sh_cmd and "s3://openvax-colo829/" in sh_cmd

    with pytest.raises(ValueError, match="MAGNETAR_R2_ENDPOINT_URL"):
        build_stream_argv(r2_uri, env={})


def test_fifo_tee_caching_and_multi_lane_streaming(tmp_path):
    # 1. Single-stream tee caching: consumer reads FIFO AND local cache file is atomically saved
    cache_file = tmp_path / "cached_r1.fq"
    payload = "@r1\nACGTACGT\n+\nIIIIIIII\n"
    with open_streamed_fifo(
        "gs://mock/r1.fq",
        work_dir=tmp_path,
        tee_to=cache_file,
        stream_cmd_override=["python3", "-c", f"import sys; sys.stdout.write({payload!r})"],
    ) as fifo_p:
        assert fifo_p.read_text(encoding="utf-8") == payload
    assert cache_file.is_file()
    assert cache_file.read_text(encoding="utf-8") == payload

    # Failed stream must NOT leave behind a partial cache file
    bad_cache = tmp_path / "bad_cache.fq"
    with pytest.raises(RuntimeError, match="Streaming download failed"), open_streamed_fifo(
        "gs://mock/broken.fq",
        work_dir=tmp_path,
        tee_to=bad_cache,
        stream_cmd_override=["python3", "-c", "import sys; sys.stdout.write('PARTIAL'); sys.exit(1)"],
    ) as bad_fifo:
        _ = bad_fifo.read_text(encoding="utf-8")
    assert not bad_cache.exists()

    # 2. Multi-lane / multi-SMRT-cell sequential FIFO concatenation + tee cache
    lane1 = tmp_path / "L001.fq"
    lane2 = tmp_path / "L002.fq"
    lane3 = tmp_path / "L003.fq"
    lane1.write_text("@read1\nAAAA\n+\nIIII\n", encoding="utf-8")
    lane2.write_text("@read2\nCCCC\n+\nIIII\n", encoding="utf-8")
    lane3.write_text("@read3\nGGGG\n+\nIIII\n", encoding="utf-8")
    merged_cache = tmp_path / "merged_lanes.fq"
    with open_streamed_multi_fifo(
        [str(lane1), str(lane2), str(lane3)],
        work_dir=tmp_path,
        tee_to=merged_cache,
    ) as mfifo:
        got = mfifo.read_text(encoding="utf-8")
    expected = lane1.read_text(encoding="utf-8") + lane2.read_text(encoding="utf-8") + lane3.read_text(encoding="utf-8")
    assert got == expected
    assert merged_cache.read_text(encoding="utf-8") == expected


def test_colo829_manifest_mirrors_multilane_and_variable_cohort_template(tmp_path):
    colo_payload = {
        "patient_id": "COLO829",
        "species": "human",
        "genome_build": "GRCh38",
        "cancer_type": "SKCM",
        "specimen_type": "cell_line",
        "reference_fasta": "gs://igi-colo829/ref/GRCh38.fa",
        "annotation_gtf": "gs://igi-colo829/ref/gencode.v46.gtf",
        "truth_somatic_vcf": "gs://igi-colo829/truth/COLO829.nygc.somatic.vcf.gz",
        "truth_sv_vcf": "gs://igi-colo829/truth/COLO829.valle_inclan.sv.vcf.gz",
        "truth_regions_bed": "gs://igi-colo829/truth/GRCh38.highconf.bed",
        "storage_mirrors": {
            "r2": {"gs://igi-colo829/": "https://pub-colo829.r2.dev/"},
            "r2_s3": {"gs://igi-colo829/": "r2://igi-colo829/"},
        },
        "assays": [
            {
                "assay_id": "ilmn_wgs_t",
                "platform": "illumina",
                "assay_type": "wgs",
                "role": "tumor",
                "aliquot_id": "COLO829",
                "fastq_1": [
                    "gs://igi-colo829/ilmn/COLO829_L001_R1.fq.gz",
                    "gs://igi-colo829/ilmn/COLO829_L002_R1.fq.gz",
                ],
                "fastq_2": [
                    "gs://igi-colo829/ilmn/COLO829_L001_R2.fq.gz",
                    "gs://igi-colo829/ilmn/COLO829_L002_R2.fq.gz",
                ],
            },
            {
                "assay_id": "ilmn_wgs_n",
                "platform": "illumina",
                "assay_type": "wgs",
                "role": "normal",
                "aliquot_id": "COLO829BL",
                "fastq_1": "gs://igi-colo829/ilmn/COLO829BL_R1.fq.gz",
                "fastq_2": "gs://igi-colo829/ilmn/COLO829BL_R2.fq.gz",
            },
            {
                "assay_id": "pb_wgs_t",
                "platform": "pacbio_hifi",
                "assay_type": "wgs",
                "role": "tumor",
                "fastq_1": [
                    "gs://igi-colo829/pb/smrt1.hifi.fq.gz",
                    "gs://igi-colo829/pb/smrt2.hifi.fq.gz",
                ],
            },
            {
                "assay_id": "pb_wgs_n",
                "platform": "pacbio_hifi",
                "assay_type": "wgs",
                "role": "normal",
                "fastq_1": "gs://igi-colo829/pb/normal.hifi.fq.gz",
            },
            {
                "assay_id": "bulk_rna_t",
                "platform": "illumina",
                "assay_type": "bulk_rna",
                "role": "tumor",
                "fastq_1": "gs://igi-colo829/rna/COLO829_R1.fq.gz",
                "fastq_2": "gs://igi-colo829/rna/COLO829_R2.fq.gz",
            },
        ],
    }
    colo_path = tmp_path / "colo829.json"
    colo_path.write_text(json.dumps(colo_payload, indent=2), encoding="utf-8")
    loaded = load_patient_manifest(colo_path)
    assert loaded.specimen_type == "cell_line"
    assert len(loaded.assays[0].all_fastq_1) == 2
    assert loaded.assays[0].is_multi_file is True
    assert validate_manifest_uris(loaded) == ()

    # Round-trip save preserves multi-lane lists
    saved = save_patient_manifest(loaded, tmp_path / "colo829_roundtrip.json")
    reloaded = load_patient_manifest(saved)
    assert reloaded.assays[0].all_fastq_1 == loaded.assays[0].all_fastq_1

    # Switch entire manifest from GCP -> Cloudflare R2 mirror with one call
    r2_manifest = loaded.with_mirror("r2")
    assert r2_manifest.reference_fasta == "https://pub-colo829.r2.dev/ref/GRCh38.fa"
    assert r2_manifest.truth_somatic_vcf == "https://pub-colo829.r2.dev/truth/COLO829.nygc.somatic.vcf.gz"
    assert r2_manifest.assays[0].all_fastq_1 == (
        "https://pub-colo829.r2.dev/ilmn/COLO829_L001_R1.fq.gz",
        "https://pub-colo829.r2.dev/ilmn/COLO829_L002_R1.fq.gz",
    )

    # Variable multi-site / multi-timepoint clinical patient compiled by the SAME PipelineTemplate!
    multisite = PatientManifest(
        patient_id="IGI_CLIN_042",
        cancer_type="LUAD",
        specimen_type="tissue",
        assays=(
            AssayInput("primary_t0_wgs", "illumina", "wgs", "tumor", site="lung_primary", timepoint="baseline", bam="gs://igi/p_t0.bam"),
            AssayInput("liver_t1_wgs", "illumina", "wgs", "tumor", site="liver_met", timepoint="relapse", bam="gs://igi/p_t1.bam"),
            AssayInput("normal_wgs", "illumina", "wgs", "normal", bam="gs://igi/p_norm.bam"),
        ),
    )

    template = PipelineTemplate(
        backend="slurm",
        use_gpu=True,
        gpu_model="A100",
        use_parabricks_gpu_rna=True,
    )
    wf_colo = template.compile(loaded, output="/shared/COLO829", mirror="r2")
    wf_clin = template.compile(multisite, output="/shared/IGI_CLIN_042")

    # COLO829 workflow uses R2 mirror URLs, Parabricks GPU RNA, and includes benchmark_truth convergence!
    colo_stages = wf_colo.stage_map()
    assert colo_stages["align_illumina_wgs"].inputs["tumor_r1"].startswith("https://pub-colo829.r2.dev/")
    assert colo_stages["star_bulk_rna_t"].tool == "parabricks"
    assert colo_stages["star_bulk_rna_t"].command_template[:2] == ("pbrun", "rna_fq2bam")
    assert "benchmark_truth" in colo_stages
    assert wf_colo.metadata["specimen_type"] == "cell_line"
    assert wf_colo.metadata["mirror"] == "r2"
    ast.parse(wf_colo.render_runplz())

    # Multi-site/multi-timepoint patient produces collision-free distinct stages for BOTH timepoints!
    clin_stages = wf_clin.stage_map()
    assert "snv_illumina_wgs_primary_t0_wgs" in clin_stages
    assert "snv_illumina_wgs_liver_t1_wgs" in clin_stages
    assert "sv_manta_illumina_wgs_primary_t0_wgs" in clin_stages
    assert "sv_manta_illumina_wgs_liver_t1_wgs" in clin_stages
    ast.parse(wf_clin.render_runplz())

    # Cohort compilation over heterogeneous manifests
    cohort_wfs = template.compile_cohort([colo_path, multisite], output_root="/shared/cohort")
    assert [w.patient_id for w in cohort_wfs] == ["COLO829", "IGI_CLIN_042"]


def test_star_pass1_tee_streaming_e2e_shim(tmp_path, monkeypatch):
    """Verify STAR Pass 1 streams remote cloud FASTQ via tee-FIFO and Pass 2 reads cached local FASTQ."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    remote_src = tmp_path / "remote_r1.fq"
    remote_src.write_text("@read1\nACGTACGTACGT\n+\nIIIIIIIIIIII\n", encoding="utf-8")
    star_invocations = tmp_path / "star_calls.jsonl"

    _make_shim(
        bin_dir,
        "gcloud",
        f"""
import pathlib, sys
assert sys.argv[1:3] == ["storage", "cat"], sys.argv
sys.stdout.write(pathlib.Path({str(remote_src)!r}).read_text())
""",
    )
    _make_shim(
        bin_dir,
        "samtools",
        """
import pathlib, sys
if sys.argv[1] == "index":
    pathlib.Path(sys.argv[-1] + ".bai").write_bytes(b"BAI")
""",
    )
    _make_shim(
        bin_dir,
        "STAR",
        f"""
import json, pathlib, stat, sys
args = sys.argv[1:]
r_in = args[args.index("--readFilesIn") + 1]
pref = args[args.index("--outFileNamePrefix") + 1]
is_fifo = stat.S_ISFIFO(pathlib.Path(r_in).stat().st_mode)
content = pathlib.Path(r_in).read_text()
with open({str(star_invocations)!r}, "a") as fh:
    fh.write(json.dumps({{"is_fifo": is_fifo, "pass2_sj": "--sjdbFileChrStartEnd" in args, "len": len(content)}}) + "\\n")
if "--outSAMtype" in args and args[args.index("--outSAMtype") + 1] == "None":
    pathlib.Path(pref + "SJ.out.tab").write_text("chr1\\t100\\t200\\t1\\t1\\t0\\t10\\t0\\t30\\n")
else:
    pathlib.Path(pref + "Aligned.sortedByCoord.out.bam").write_bytes(b"STAR_BAM")
""",
    )

    monkeypatch.setenv("PATH", f"{bin_dir}:{os.environ.get('PATH', '')}")
    star_idx = tmp_path / "star_idx"
    star_idx.mkdir()
    out_dir = tmp_path / "star_stream_out"

    plan = build_plan(
        PipelineInputs(
            sample="COLO829",
            rna_fastq_1="gs://igi-colo829/rna/COLO829_R1.fq",
            star_index=str(star_idx),
            stream_inputs=True,
        ),
        output=str(out_dir),
        tools=("star",),
        backend="local",
    )
    res = run_pipeline(plan, execute=True, fail_fast=True)
    assert res.returncode == 0
    calls = [json.loads(line) for line in star_invocations.read_text(encoding="utf-8").splitlines()]
    assert len(calls) == 2
    assert calls[0]["is_fifo"] is True and calls[0]["pass2_sj"] is False
    assert calls[1]["is_fifo"] is False and calls[1]["pass2_sj"] is True
    assert calls[0]["len"] == calls[1]["len"] > 0
    manifest_json = json.loads((out_dir / "magnetar_manifest.json").read_text(encoding="utf-8"))
    assert manifest_json["stages"]["star"]["input_mode"] == "stream_pass1_tee"


def test_cell_line_sleuth_and_truth_set_benchmarking_cli(tmp_path, capsys):
    # 1. Pure COLO829 melanoma cell line expression (high MLANA/PMEL/TYR, ~0 immune/stroma)
    expr_pure = tmp_path / "colo829_expr.tsv"
    expr_pure.write_text(
        _lines(
            "gene_id\tgene_symbol\ttpm",
            "ENSG1\tMLANA\t500.0",
            "ENSG2\tPMEL\t450.0",
            "ENSG3\tTYR\t210.0",
            "ENSG4\tSOX10\t120.0",
            "ENSG5\tMITF\t80.0",
            "ENSG6\tDCT\t140.0",
            "ENSG7\tCD3D\t0.0",
            "ENSG8\tCOL1A1\t0.1",
            "ENSG9\tHLA-A\t150.0",
            "ENSG10\tB2M\t300.0",
        ),
        encoding="utf-8",
    )
    rep_cell = run_holistic_sleuth(
        sample="COLO829",
        annotated_cancer_type="SKCM",
        specimen_type="cell_line",
        gene_expression_tsv=expr_pure,
    )
    assert any(f.code == "CELL_LINE_PURE_PROFILE" for f in rep_cell.findings)
    scores = rep_cell.rna_sleuthing["expression_sleuthing"]["microenvironment"]
    assert scores["score_method"] == "mean_top_k_log2_tpm_plus_one"
    assert scores["max_markers"] == 6 and scores["cell_line_warning_threshold"] == 2.5
    assert "purity ~1.0" not in rep_cell.render_markdown()
    assert any(f.code == "CANCER_TYPE_CONFIRMED" for f in rep_cell.findings)

    # 2. SNV + SV truth-set benchmarking (with high-confidence BED filter)
    called_snv = tmp_path / "called.snv.vcf"
    truth_snv = tmp_path / "truth.snv.vcf"
    bed_path = tmp_path / "highconf.bed"
    called_snv.write_text(
        _lines(
            "##fileformat=VCFv4.2",
            "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO",
            "chr7\t140753336\t.\tA\tT\t.\tPASS\t.",  # TP (inside BED)
            "chr1\t5000\t.\tC\tG\t.\tPASS\t.",       # FP (inside BED)
            "chr9\t999999\t.\tG\tA\t.\tPASS\t.",     # outside BED -> excluded
        ),
        encoding="utf-8",
    )
    truth_snv.write_text(
        _lines(
            "##fileformat=VCFv4.2",
            "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO",
            "chr7\t140753336\t.\tA\tT\t.\tPASS\t.",  # TP
            "chr1\t6000\t.\tT\tC\t.\tPASS\t.",       # FN (inside BED)
        ),
        encoding="utf-8",
    )
    bed_path.write_text("chr1\t0\t10000\nchr7\t140700000\t140800000\n", encoding="utf-8")

    bm_snv = benchmark_against_truth(called_snv, truth_snv, truth_regions_bed=bed_path, label="COLO829_ILMN")
    assert bm_snv.tp == 1 and bm_snv.fp == 1 and bm_snv.fn == 1
    assert bm_snv.precision == 0.5 and bm_snv.recall == 0.5 and bm_snv.f1 == 0.5

    # SV truth benchmark via CLI
    called_sv = tmp_path / "called.sv.vcf"
    truth_sv = tmp_path / "truth.sv.vcf"
    called_sv.write_text(
        _lines(
            "##fileformat=VCFv4.2",
            "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO",
            "chr1\t10020\tS1\tN\t<DEL>\t.\tPASS\tSVTYPE=DEL;END=15010;SVLEN=-4990",
        ),
        encoding="utf-8",
    )
    truth_sv.write_text(
        _lines(
            "##fileformat=VCFv4.2",
            "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO",
            "chr1\t10000\tT1\tN\t<DEL>\t.\tPASS\tSVTYPE=DEL;END=15000;SVLEN=-5000",
        ),
        encoding="utf-8",
    )
    rc = cli_main(["benchmark", str(called_sv), str(truth_sv), "--sv", "--label", "COLO829_SV", "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["schema"] == TRUTH_BENCHMARK_SCHEMA
    assert payload["tp"] == 1 and payload["fp"] == 0 and payload["fn"] == 0 and payload["f1"] == 1.0
