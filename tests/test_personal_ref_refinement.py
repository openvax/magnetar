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

"""Tests for personal diploid normal (hifiasm) + HPRC minigraph Q3/Q4 refinement (#104)."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from magnetar import (
    GLOBAL_STATS_SCHEMA,
    PERSONAL_REF_SCHEMA,
    AssayInput,
    BackendRuntimeConfig,
    CompetitiveRealignmentEvidence,
    GlobalAlignmentStats,
    LocusSignals,
    PatientManifest,
    PersonalRefConfig,
    ReadPartitionPolicy,
    SubsetContractViolation,
    build_hifiasm_diploid_normal_command,
    build_hifiasm_gfa_to_fasta_commands,
    build_minigraph_pangenome_commands,
    build_q3_q4_refinement_regions,
    compile_manifest_to_workflow,
    compute_global_alignment_stats,
    evaluate_competitive_realignment_filter,
    extract_indivisible_mhc_reads,
    extract_personal_mhc_contigs,
    partition_genome_quadrants,
)
from magnetar.cloud_pipeline import remote as colo_launch


def test_hifiasm_enforces_full_reads_and_minigraph_plan():
    cmd = build_hifiasm_diploid_normal_command("normal.hifi.fq.gz", "normal.asm", threads=32)
    assert cmd == ("hifiasm", "-t", "32", "-o", "normal.asm", "normal.hifi.fq.gz")
    gfas = build_hifiasm_gfa_to_fasta_commands("normal.asm")
    assert gfas[0] == ("normal.asm.bp.hap1.p_ctg.gfa", "normal.asm.hap1.fa")
    assert gfas[1] == ("normal.asm.bp.hap2.p_ctg.gfa", "normal.asm.hap2.fa")

    with pytest.raises(SubsetContractViolation, match="hifiasm"):
        build_hifiasm_diploid_normal_command("subset.fq", "normal.asm", input_kind="hard_locus_full_pileup")
    with pytest.raises(SubsetContractViolation, match="sa_only_reads"):
        build_hifiasm_diploid_normal_command("sa.fq", "normal.asm", input_kind="sa_only_reads")

    mg = build_minigraph_pangenome_commands("q3q4.fq", "hprc-v1.1.gfa", "q3q4.gaf", threads=24)
    assert mg.argv == ("minigraph", "-cx", "lr", "--ds", "-t", "24", "hprc-v1.1.gfa", "q3q4.fq")
    assert mg.out_gaf == "q3q4.gaf"
    assert PersonalRefConfig().enable_personal_normal is False


def test_q3_q4_refinement_regions_enforce_paralog_guard_multisample_union_and_indivisible_mhc(tmp_path: Path):
    loci = [
        LocusSignals(chrom="chr1", start=0, end=200_000),  # Q1 clean diploid
        LocusSignals(chrom="chr2", start=0, end=300_000),  # Q1 clean diploid
        LocusSignals(chrom="chr3", start=50_000, end=60_000, normal_low_mapq_fraction=0.45),  # Q3 segdup
    ]
    part = partition_genome_quadrants(
        loci,
        policy=ReadPartitionPolicy(mode="two_tier_loci", sv_pad_bp=10_000, snv_pad_bp=500),
    )
    vcf_t1 = tmp_path / "specimen_t1.vcf"
    vcf_t1.write_text(
        "##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n"
        "chr1\t100000\tsnv_t1\tA\tG\t60\tPASS\t.\n",
        encoding="utf-8",
    )
    vcf_t2 = tmp_path / "specimen_t2.vcf"
    vcf_t2.write_text(
        "##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n"
        "chr2\t200000\tsnv_t2\tC\tT\t60\tPASS\t.\n",
        encoding="utf-8",
    )
    gstats = GlobalAlignmentStats(
        schema=GLOBAL_STATS_SCHEMA,
        sample_id="P1",
        source_alignment="tumor.bam",
        total_reads=1000,
        mapped_reads=990,
        unmapped_count=10,
        median_depth=35.0,
        per_contig_depth={"chr1": 35.0},
        contig_lengths={"chr1": 248_956_422},
    )

    regions = build_q3_q4_refinement_regions(
        part,
        candidate_somatic_vcfs=[vcf_t1, vcf_t2],
        paralog_guard_pad_bp=500,
        global_stats=gstats,
    )
    # High-MAPQ paralog guard + longitudinal multi-sample union across both specimens
    assert any(c == "chr1" and s <= 99_499 and e >= 100_500 for c, s, e in regions)
    assert any(c == "chr2" and s <= 199_499 and e >= 200_500 for c, s, e in regions)
    # Q3 segdup padded by ±10 kb
    assert any(c == "chr3" and s <= 40_000 and e >= 70_000 for c, s, e in regions)
    # Indivisible chr6p MHC superlocus always intact
    assert any(c == "chr6" and s <= 28_500_000 and e >= 33_600_000 for c, s, e in regions)

    # Enforces >=500 bp paralog guard padding contract
    with pytest.raises(SubsetContractViolation, match="pad_bp"):
        build_q3_q4_refinement_regions(
            part,
            candidate_somatic_vcfs=[vcf_t1],
            paralog_guard_pad_bp=100,
            global_stats=gstats,
        )


def test_extract_personal_mhc_contigs_from_diploid_hifiasm_paf_and_fasta(tmp_path: Path):
    paf = tmp_path / "normal_asm.paf"
    paf.write_text(
        "h1tg000012l\t6000000\t0\t5400000\t+\tchr6\t170805979\t28400000\t33800000\t5300000\t5400000\t60\n"
        "h2tg000034l\t4500000\t0\t4100000\t-\tchr6\t170805979\t29100000\t33200000\t4050000\t4100000\t60\n"
        "h1tg_lowq\t50000\t0\t50000\t+\tchr6\t170805979\t30000000\t30050000\t45000\t50000\t5\n"
        "h1tg_chr1\t8000000\t0\t8000000\t+\tchr1\t248956422\t1000000\t9000000\t7900000\t8000000\t60\n",
        encoding="utf-8",
    )
    asm_fa = tmp_path / "normal.diploid.fa"
    asm_fa.write_text(
        ">h1tg000012l hap1_mhc\nACGTACGT\nGGGGAAAA\n"
        ">h2tg000034l hap2_mhc\nTTTTCCCC\n"
        ">h1tg_lowq\nAAAAAAAA\n"
        ">h1tg_chr1\nCCCCCCCC\n",
        encoding="utf-8",
    )
    out_fa = tmp_path / "personal_mhc.fa"
    hits = extract_personal_mhc_contigs(paf, asm_fa, out_fa, genome_build="GRCh38", min_mapq=20, min_overlap_bp=5_000)
    assert [h.contig_name for h in hits] == ["h1tg000012l", "h2tg000034l"]
    out_text = out_fa.read_text(encoding="utf-8")
    assert ">h1tg000012l" in out_text and "GGGGAAAA" in out_text
    assert ">h2tg000034l" in out_text and "TTTTCCCC" in out_text
    assert "h1tg_lowq" not in out_text and "h1tg_chr1" not in out_text


def test_competitive_realignment_filter_paralog_vs_true_somatic_and_germline_cn_guard():
    evidences = [
        # 1. GRCh38 paralog false positive resolved cleanly by personal diploid normal
        CompetitiveRealignmentEvidence(
            variant_id="fp_paralog",
            chrom="chr1",
            pos=100_000,
            ref="A",
            alt="G",
            quadrant="Q1",
            grch38_alignment_score=200,
            personal_normal_alignment_score=245,
            grch38_mapq=60,
            personal_normal_mapq=60,
            normal_supporting_reads_personal=14,
            present_in_personal_normal_assembly=True,
        ),
        # 2. Canonical true somatic BRAF V600E in diploid Q1 locus
        CompetitiveRealignmentEvidence(
            variant_id="braf_v600e",
            chrom="chr7",
            pos=140_753_336,
            ref="A",
            alt="T",
            quadrant="Q1",
            grch38_alignment_score=250,
            personal_normal_alignment_score=240,
            grch38_mapq=60,
            personal_normal_mapq=60,
            normal_supporting_reads_personal=0,
            normal_cn=2,
        ),
        # 3. True somatic SNV inside a Q3 germline-duplicated segdup (normal_cn=4 -> exclude from CCF fit, keep in VCF!)
        CompetitiveRealignmentEvidence(
            variant_id="segdup_somatic_cn4",
            chrom="chr6",
            pos=31_355_000,
            ref="C",
            alt="T",
            quadrant="Q3",
            grch38_alignment_score=240,
            personal_normal_alignment_score=242,
            grch38_mapq=45,
            personal_normal_mapq=55,
            normal_supporting_reads_personal=0,
            normal_cn=4,
        ),
        # 4. Unresolved low-MAPQ segdup on both GRCh38 and personal normal
        CompetitiveRealignmentEvidence(
            variant_id="ambig_segdup",
            chrom="chr19",
            pos=54_500_000,
            ref="G",
            alt="A",
            quadrant="Q3",
            grch38_alignment_score=180,
            personal_normal_alignment_score=182,
            grch38_mapq=4,
            personal_normal_mapq=6,
            normal_supporting_reads_personal=0,
        ),
    ]
    report = evaluate_competitive_realignment_filter(evidences, paralog_score_margin=10)
    assert report.schema == PERSONAL_REF_SCHEMA
    assert report.total_candidates == 4
    assert report.confirmed_somatic == 2
    assert report.germline_paralog_artifacts == 1
    assert report.ambiguous_segdups == 1
    assert report.flagged_exclude_from_clonal_ccf == 3

    by_id = {c.variant_id: c for c in report.calls}
    assert by_id["fp_paralog"].status == "germline_paralog_artifact"
    assert by_id["fp_paralog"].exclude_from_clonal_ccf_fit is True
    assert by_id["braf_v600e"].status == "confirmed_somatic"
    assert by_id["braf_v600e"].exclude_from_clonal_ccf_fit is False
    assert by_id["segdup_somatic_cn4"].status == "confirmed_somatic"
    assert by_id["segdup_somatic_cn4"].exclude_from_clonal_ccf_fit is True
    assert by_id["ambig_segdup"].status == "ambiguous_segdup"


def test_workflow_and_launch_remote_opt_in_personal_normal_and_pangenome():
    manifest = PatientManifest(
        patient_id="COLO829",
        genome_build="GRCh38",
        reference_fasta="ref.fa",
        assays=(
            AssayInput(assay_id="pb_tumor", assay_type="wgs", role="tumor", platform="pacbio_hifi", fastq_1="t.fq.gz"),
            AssayInput(assay_id="pb_normal", assay_type="wgs", role="normal", platform="pacbio_hifi", fastq_1="n.fq.gz"),
        ),
    )
    default_wf = compile_manifest_to_workflow(manifest, runtime=BackendRuntimeConfig(backend="local"))
    default_ids = {s.stage_id for s in default_wf.stages}
    assert not any(sid.startswith(("hifiasm_normal_", "minigraph_pangenome_", "personal_ref_refine_")) for sid in default_ids)

    opt_wf = compile_manifest_to_workflow(
        manifest,
        runtime=BackendRuntimeConfig(
            backend="local",
            personal_normal_refine=True,
            pangenome_gfa="gs://hprc/hprc-v1.1-mc-grch38.gfa",
        ),
    )
    opt_stages = {s.stage_id: s for s in opt_wf.stages}
    assert "hifiasm_normal_pacbio_hifi_wgs" in opt_stages
    assert "minigraph_pangenome_pacbio_hifi_wgs" in opt_stages
    assert "personal_ref_refine_pacbio_hifi_wgs" in opt_stages
    ref_stage = opt_stages["personal_ref_refine_pacbio_hifi_wgs"]
    assert "hifiasm_normal_pacbio_hifi_wgs" in ref_stage.depends_on
    assert "minigraph_pangenome_pacbio_hifi_wgs" in ref_stage.depends_on

    # Cloud runner launcher rejects unwired personal-normal/pangenome options loudly (#146).
    launch_args = colo_launch.build_parser().parse_args([
        "--manifest", "patient.yaml",
        "--project", "p", "--subnet", "s", "--storage", "gs://b/p",
        "--personal-normal-refine", "--pangenome-gfa", "gs://hprc/hprc.gfa",
    ])
    with pytest.raises(ValueError, match="not wired into the cloud runner DAG"):
        colo_launch.build_cloud_workflow_command(launch_args)


@pytest.mark.skipif(shutil.which("samtools") is None, reason="samtools not installed")
def test_extract_indivisible_mhc_reads_real_bam(tmp_path: Path):
    hdr = (
        "@HD\tVN:1.6\tSO:coordinate\n"
        "@SQ\tSN:chr1\tLN:100000\n"
        "@SQ\tSN:chr6\tLN:40000000\n"
        "@SQ\tSN:HLA-B*08:01\tLN:10000\n"
    )
    s50 = "ACGT" * 12 + "AC"
    q50 = "I" * 50
    sam = (
        hdr
        + f"off_chr1\t0\tchr1\t50000\t60\t50M\t*\t0\t0\t{s50}\t{q50}\n"
        + f"off_chr6_p\t0\tchr6\t10000\t60\t50M\t*\t0\t0\t{s50}\t{q50}\n"
        + f"mhc_hla_a\t0\tchr6\t29942000\t60\t50M\t*\t0\t0\t{s50}\t{q50}\n"
        + f"mhc_pseudogene\t0\tchr6\t29890000\t10\t50M\t*\t0\t0\t{s50}\t{q50}\n"
        + f"hla_alt_decoy\t0\tHLA-B*08:01\t1000\t60\t50M\t*\t0\t0\t{s50}\t{q50}\n"
        + f"unmapped_mhc\t4\t*\t0\t0\t*\t*\t0\t0\t{s50}\t{q50}\n"
    )
    raw_bam = tmp_path / "raw.bam"
    in_bam = tmp_path / "in.bam"
    subprocess.run(["samtools", "view", "-bS", "-"], input=sam, text=True, stdout=raw_bam.open("wb"), check=True)
    subprocess.run(["samtools", "sort", "-o", str(in_bam), str(raw_bam)], check=True)
    subprocess.run(["samtools", "index", str(in_bam)], check=True)

    gstats = compute_global_alignment_stats(in_bam, sample_id="P1")
    art = extract_indivisible_mhc_reads(in_bam, tmp_path / "mhc_unit.bam", global_stats=gstats, genome_build="GRCh38")
    assert art.read_count == 4
    kept = {
        line.split("\t")[0]
        for line in subprocess.check_output(["samtools", "view", art.path], text=True).splitlines()
    }
    assert kept == {"mhc_hla_a", "mhc_pseudogene", "hla_alt_decoy", "unmapped_mhc"}
