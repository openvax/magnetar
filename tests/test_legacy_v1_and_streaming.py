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

"""Tests for ``magnetar compare``, preset comparisons, and FIFO cloud streaming."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

from magnetar import (
    PipelineInputs,
    build_plan,
    build_stream_shell_cmd,
    can_stream_uri,
    compare_pipeline_runs,
    get_preset,
    open_streamed_fifo,
    plan_streaming_for_stage,
    render_runplz_script,
)
from magnetar.cli import main as cli_main


def _lines(*rows: str) -> str:
    return "\n".join(rows) + "\n"


def test_openvax_bwa_preset_and_streaming_planning():
    bwa_preset = get_preset("openvax-bwa")
    assert "bwa-mem2" in bwa_preset.tools
    assert "strelka2" in bwa_preset.tools
    assert "piscem" in bwa_preset.tools
    assert "mutect2" not in bwa_preset.tools
    assert "lilac" not in bwa_preset.tools

    plan = build_plan(
        PipelineInputs(
            sample="BWA_CHECK",
            tumor_dna_fastq_1="s3://igi-data/t_R1.fq.gz",
            tumor_dna_fastq_2="s3://igi-data/t_R2.fq.gz",
            normal_dna_fastq_1="s3://igi-data/n_R1.fq.gz",
            normal_dna_fastq_2="s3://igi-data/n_R2.fq.gz",
            rna_fastq_1="gs://igi-data/rna_R1.fq.gz",
            rna_fastq_2="gs://igi-data/rna_R2.fq.gz",
            stream_inputs=True,
        ),
        preset="openvax-bwa",
        backend="slurm",
    )
    assert "bwa-mem2" in plan.tool_names
    assert "strelka2" in plan.tool_names
    assert "piscem" in plan.tool_names
    assert any("POSIX FIFOs" in n and "bwa-mem2" in n for n in plan.notes)

    script = render_runplz_script(plan)
    ast.parse(script)
    assert "open_streamed_input" in script

    plan_nostream = build_plan(
        PipelineInputs(
            sample="BWA_NOSTREAM",
            tumor_dna_fastq_1="s3://igi-data/t_R1.fq.gz",
            stream_inputs=False,
        ),
        tools=("bwa-mem2",),
        backend="local",
    )
    assert not any("POSIX FIFOs" in n for n in plan_nostream.notes)


def test_streaming_decisions_and_real_posix_fifo(tmp_path):
    assert can_stream_uri("s3://bucket/reads.fq.gz") is True
    assert can_stream_uri("gs://bucket/reads.fq.gz") is True
    assert can_stream_uri("https://example.org/reads.fq.gz") is True
    assert can_stream_uri("/local/reads.fq.gz") is False
    assert "aws s3 cp" in build_stream_shell_cmd("s3://b/x.fq.gz")
    assert "gcloud storage cat" in build_stream_shell_cmd("gs://b/x.fq.gz")

    p_mm2 = plan_streaming_for_stage("minimap2", ["gs://igi/pb.fq.gz"], stream_enabled=True)
    assert p_mm2.mode == "stream_fifo"
    p_star = plan_streaming_for_stage("star", ["gs://igi/rna.fq.gz"], stream_enabled=True)
    assert p_star.mode == "stream_pass1_tee"
    assert "Pass 1" in p_star.reason
    p_hifi = plan_streaming_for_stage("hifiasm", ["gs://igi/norm.hifi.fq.gz"], stream_enabled=True)
    assert p_hifi.mode == "staged_download"

    # Real POSIX FIFO streaming test: producer streams FASTQ text straight to consumer
    payload = "@r1\nACGTACGT\n+\nIIIIIIII\n"
    with open_streamed_fifo(
        "s3://mock/r1.fq",
        work_dir=tmp_path,
        stream_cmd_override=["python3", "-c", f"import sys; sys.stdout.write({payload!r})"],
    ) as fifo_p:
        assert fifo_p.exists()
        received = fifo_p.read_text(encoding="utf-8")
    assert received == payload

    # Streamer failure MUST raise RuntimeError rather than silently succeeding on truncated input
    with pytest.raises(RuntimeError, match="Streaming download failed"), open_streamed_fifo(
        "s3://mock/broken.fq",
        work_dir=tmp_path,
        stream_cmd_override=["python3", "-c", "import sys; sys.stderr.write('403 Denied'); sys.exit(1)"],
    ) as bad_fifo:
        _ = bad_fifo.read_text(encoding="utf-8")


def test_compare_modern_vs_openvax_v1_runs_and_cli(tmp_path, capsys):
    modern = tmp_path / "modern_run"
    v1 = tmp_path / "v1_run"
    for root in (modern, v1):
        (root / "mutect2").mkdir(parents=True)
        (root / "manta").mkdir(parents=True)

    (modern / "mutect2" / "PT1.mutect2.somatic_snv_indel.vcf").write_text(
        _lines(
            "##fileformat=VCFv4.2",
            "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tPT1_T",
            "chr7\t140753336\t.\tA\tT\t.\tPASS\t.\tGT:AF:DP\t0/1:0.32:80",
            "chr12\t25245350\t.\tC\tA\t.\tPASS\t.\tGT:AF:DP\t0/1:0.25:70",
            "chr17\t7674220\t.\tG\tA\t.\tPASS\t.\tGT:AF:DP\t0/1:0.41:90",
        ),
        encoding="utf-8",
    )
    (v1 / "mutect2" / "PT1.mutect2.somatic_snv_indel.vcf").write_text(
        _lines(
            "##fileformat=VCFv4.2",
            "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tPT1_T",
            "chr7\t140753336\t.\tA\tT\t.\tPASS\t.\tGT:AF:DP\t0/1:0.31:75",
            "chr12\t25245350\t.\tC\tA\t.\tPASS\t.\tGT:AF:DP\t0/1:0.24:68",
            "chr17\t7674220\t.\tG\tA\t.\tPASS\t.\tGT:AF:DP\t0/1:0.40:88",
        ),
        encoding="utf-8",
    )
    (modern / "manta" / "PT1.manta.somaticSV.vcf").write_text(
        _lines(
            "##fileformat=VCFv4.2",
            "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO",
            "chr1\t10000\tS1\tN\t<DEL>\t.\tPASS\tSVTYPE=DEL;END=15000;SVLEN=-5000",
        ),
        encoding="utf-8",
    )
    (v1 / "manta" / "PT1.manta.somaticSV.vcf").write_text(
        _lines(
            "##fileformat=VCFv4.2",
            "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO",
            "chr1\t10050\tS1\tN\t<DEL>\t.\tPASS\tSVTYPE=DEL;END=15040;SVLEN=-4990",
        ),
        encoding="utf-8",
    )
    (modern / "gene_expression.tsv").write_text(
        _lines("gene_id\tgene_symbol\ttpm", "ENSG0001\tTP53\t50.0", "ENSG0002\tBRAF\t12.0", "ENSG0003\tEGFR\t120.0"),
        encoding="utf-8",
    )
    (v1 / "gene_expression.tsv").write_text(
        _lines("gene_id\tgene_symbol\ttpm", "ENSG0001\tTP53\t48.0", "ENSG0002\tBRAF\t11.5", "ENSG0003\tEGFR\t118.0"),
        encoding="utf-8",
    )
    (modern / "mhc_alleles.txt").write_text("HLA-A*02:01\nHLA-B*07:02\n", encoding="utf-8")
    (v1 / "mhc_alleles.txt").write_text("HLA-A*02:01\nHLA-B*07:02\n", encoding="utf-8")

    rep = compare_pipeline_runs(modern, v1)
    assert rep.verdict == "AGREE"
    assert rep.snv_metrics["jaccard"] == 1.0
    assert rep.snv_metrics["vaf_pearson_r"] > 0.99
    assert rep.sv_metrics["jaccard"] == 1.0
    assert rep.expression_metrics["log2_pearson_r"] > 0.99
    assert rep.hla_metrics["jaccard"] == 1.0

    md_path = tmp_path / "compare.md"
    rc = cli_main(["compare", str(modern), str(v1), "--output-md", str(md_path), "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["verdict"] == "AGREE"
    assert Path(md_path).is_file()
    assert "Magnetar Run Comparison" in md_path.read_text(encoding="utf-8")
