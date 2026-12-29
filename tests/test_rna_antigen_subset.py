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

"""Tests for opt-in semantics-preserving antigen-locus RNA subsetting (#106)."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from magnetar import (
    GLOBAL_STATS_SCHEMA,
    RNA_SUBSET_SCHEMA,
    GlobalAlignmentStats,
    RnaSubsetPolicy,
    SubsetContractViolation,
    build_antigen_locus_rna_subset,
    cigar_reference_span,
    classify_rna_read_retention,
    collect_antigen_rna_target_intervals,
    compute_global_alignment_stats,
    is_canonical_human_contig,
    load_partition_receipt,
    load_sv_and_fusion_partner_intervals,
    validate_consumer_subset_input,
    verify_rna_subset_equivalence,
)
from magnetar.cli import main as cli_main
from magnetar.cloud_pipeline import remote as colo_launch


def test_target_intervals_and_pure_python_read_classifier_cover_all_five_classes(tmp_path: Path):
    somatic_vcf = tmp_path / "somatic.vcf"
    somatic_vcf.write_text(
        "##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n"
        "chr7\t140753336\tbraf_v600e\tA\tT\t60\tPASS\t.\n",
        encoding="utf-8",
    )
    gtf = tmp_path / "genes.gtf"
    gtf.write_text(
        'chr7\tHAVANA\tgene\t140719327\t140924929\t.\t-\t.\tgene_id "ENSG00000157764"; gene_name "BRAF";\n'
        'chr1\tHAVANA\tgene\t10000\t20000\t.\t+\t.\tgene_id "ENSG00000999999"; gene_name "OFFTARGET";\n',
        encoding="utf-8",
    )
    sv_vcf = tmp_path / "sv.vcf"
    sv_vcf.write_text(
        "##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n"
        "chr9\t130854000\tbnd1\tA\tA[chr22:23290000[\t60\tPASS\tSVTYPE=BND;MATEID=bnd2\n",
        encoding="utf-8",
    )
    arriba_tsv = tmp_path / "fusions.tsv"
    arriba_tsv.write_text(
        "#gene1\tgene2\tbreakpoint1\tbreakpoint2\n"
        "EML4\tALK\tchr2:42295000\tchr2:29223000\n",
        encoding="utf-8",
    )
    pbfusion_bedpe = tmp_path / "pbfusion.breakpoints.groups.bed"
    pbfusion_bedpe.write_text("chr3\t50000\t50100\tchr11\t90000\t90100\tfusion_1\t50\t+\t+\n", encoding="utf-8")

    # Verify both arriba TSV and pbfusion BEDPE capture both chrA AND chrB
    fus_bedpe = load_sv_and_fusion_partner_intervals(fusions_path=pbfusion_bedpe, pad_bp=1000)
    assert any(c == "chr3" for c, _, _ in fus_bedpe)
    assert any(c == "chr11" for c, _, _ in fus_bedpe)

    cats = collect_antigen_rna_target_intervals(
        policy=RnaSubsetPolicy(somatic_pad_bp=500, sv_fusion_pad_bp=5000, genome_build="GRCh38"),
        somatic_vcf=somatic_vcf,
        sv_vcf=sv_vcf,
        fusions_path=arriba_tsv,
        annotation_gtf=gtf,
    )
    merged = cats["merged"]
    # Class 1: BRAF full gene span expanded beyond ±500 bp around V600E
    assert any(c == "chr7" and s <= 140719326 and e >= 140924929 for c, s, e in merged)
    # Class 2: Both halves of BCR-ABL BND (chr9 & chr22) AND both halves of EML4-ALK (chr2)
    assert any(c == "chr9" and s <= 130854000 <= e for c, s, e in merged)
    assert any(c == "chr22" and s <= 23290000 <= e for c, s, e in merged)
    assert any(c == "chr2" and s <= 42295000 <= e for c, s, e in merged)
    assert any(c == "chr2" and s <= 29223000 <= e for c, s, e in merged)
    # Class 4: Indivisible MHC superlocus (chr6:28.5-33.6M) + B2M (chr15)
    assert any(c == "chr6" and s <= 28_500_000 and e >= 33_600_000 for c, s, e in merged)
    assert any(c == "chr15" and s <= 44_711_477 and e >= 44_718_877 for c, s, e in merged)

    # Class 3 contig classifier
    assert is_canonical_human_contig("chr1") is True
    assert is_canonical_human_contig("chrM") is True
    assert is_canonical_human_contig("chrEBV") is False
    assert is_canonical_human_contig("HPV16") is False
    assert is_canonical_human_contig("HLA-A*01:01:01:01") is False

    # CIGAR reference span handles spliced introns (N) and soft-clips (S)
    assert cigar_reference_span("25S50M10000N50M15S") == 10100

    # Pure-Python read retention classifier
    idx = {}
    for c, s, e in merged:
        st, en = idx.setdefault(c, ([], []))
        st.append(s)
        en.append(e)
    assert classify_rna_read_retention(4, "*", 0, "*", False, idx) == "unmapped"
    assert classify_rna_read_retention(0, "HPV16", 500, "100M", False, idx) == "viral_or_nonhuman_contig"
    assert classify_rna_read_retention(0, "chr1", 15000, "50M50S", True, idx) == "sa_split_read"
    # Spliced soft-clipped read bridging into BRAF gene span
    assert classify_rna_read_retention(0, "chr7", 140718000, "30S50M2000N50M", False, idx) == "target_locus_overlap"
    # Distant off-target housekeeping gene on chr1 is excluded
    assert classify_rna_read_retention(0, "chr1", 15000, "100M", False, idx) is None


def test_rna_subset_blocks_missing_global_expression_and_oarfish_subset(tmp_path: Path):
    fake_bam = tmp_path / "rna.bam"
    fake_bam.write_bytes(b"placeholder")
    gstats = GlobalAlignmentStats(
        schema=GLOBAL_STATS_SCHEMA,
        sample_id="P1",
        source_alignment=str(fake_bam),
        total_reads=100,
        mapped_reads=95,
        unmapped_count=5,
        median_depth=10.0,
        per_contig_depth={"chr1": 10.0},
        contig_lengths={"chr1": 100_000},
    )
    missing_expr = tmp_path / "missing_expression.tsv"
    with pytest.raises(SubsetContractViolation, match="100%-RNA"):
        build_antigen_locus_rna_subset(
            fake_bam,
            tmp_path / "sub.bam",
            expression_tsv=missing_expr,
            global_stats=gstats,
        )
    # Recomputing TPM via oarfish on rna_antigen_subset is explicitly blocked by contract
    with pytest.raises(SubsetContractViolation, match="oarfish"):
        validate_consumer_subset_input("oarfish", input_kind="rna_antigen_subset", global_stats=gstats)


def test_verify_rna_subset_equivalence_and_opt_in_cli_flag(tmp_path: Path):
    iso_full = tmp_path / "full_isovar.csv"
    iso_sub = tmp_path / "sub_isovar.csv"
    rk_full = tmp_path / "full_ranked.csv"
    rk_sub = tmp_path / "sub_ranked.csv"
    iso_txt = "variant,protein_sequence,num_alt_reads\nchr7:140753336 A>T,LATEKSRWS,42\n"
    rk_txt = "amino_acids,score\nLATEKSRWS,0.95\n"
    iso_full.write_text(iso_txt, encoding="utf-8")
    iso_sub.write_text(iso_txt, encoding="utf-8")
    rk_full.write_text(rk_txt, encoding="utf-8")
    rk_sub.write_text(rk_txt, encoding="utf-8")

    eq = verify_rna_subset_equivalence(iso_full, iso_sub, full_ranked_csv=rk_full, subset_ranked_csv=rk_sub)
    assert eq["ok"] is True and eq["isovar_exact_match"] is True and eq["ranked_exact_match"] is True

    iso_sub.write_text("variant,protein_sequence,num_alt_reads\nchr7:140753336 A>T,LATEKSRWS,41\n", encoding="utf-8")
    eq_bad = verify_rna_subset_equivalence(iso_full, iso_sub)
    assert eq_bad["ok"] is False

    launch_args = colo_launch.build_parser().parse_args([
        "--manifest", "patient.yaml",
        "--project", "p", "--subnet", "s", "--storage", "gs://b/p", "--rna-antigen-subset",
    ])
    assert "--rna-antigen-subset" in colo_launch.build_cloud_workflow_command(launch_args)


@pytest.mark.skipif(shutil.which("samtools") is None, reason="samtools not installed")
def test_build_antigen_locus_rna_subset_real_bam_and_cram_v31(tmp_path: Path):
    # Create compact multi-contig reference including primary human + viral + HLA-alt contigs
    ref_fa = tmp_path / "ref.fa"
    seq_20k = "ACGT" * 5_000
    seq_5k = "TGCA" * 1_250
    ref_fa.write_text(
        f">chr1\n{seq_20k}\n>chr2\n{seq_20k}\n>chr15\n{seq_20k}\n>chrEBV\n{seq_5k}\n>HLA-A*01:01\n{seq_5k}\n",
        encoding="utf-8",
    )
    subprocess.run(["samtools", "faidx", str(ref_fa)], check=True)

    somatic_vcf = tmp_path / "somatic.vcf"
    somatic_vcf.write_text(
        "##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n"
        "chr1\t5000\tsnv1\tA\tG\t60\tPASS\t.\n",
        encoding="utf-8",
    )
    sv_vcf = tmp_path / "sv.vcf"
    sv_vcf.write_text(
        "##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n"
        "chr1\t15000\tbnd_a\tA\tA[chr2:12000[\t60\tPASS\tSVTYPE=BND;MATEID=bnd_b\n",
        encoding="utf-8",
    )
    expr_tsv = tmp_path / "expression.tsv"
    expr_tsv.write_text("gene_id\tgene_symbol\ttpm\nENSG000001\tBRAF\t120.5\n", encoding="utf-8")

    # Build a real RNA BAM with all 5 mandatory read classes + 10 distant off-target reads on chr2:1000
    hdr = (
        "@HD\tVN:1.6\tSO:coordinate\n"
        "@SQ\tSN:chr1\tLN:20000\n"
        "@SQ\tSN:chr2\tLN:20000\n"
        "@SQ\tSN:chr15\tLN:20000\n"
        "@SQ\tSN:chrEBV\tLN:5000\n"
        "@SQ\tSN:HLA-A*01:01\tLN:5000\n"
    )
    s80 = "ACGT" * 20
    q80 = "I" * 80
    reads = [
        # Class 1: soft-clipped + spliced read overlapping somatic SNV at chr1:5000
        f"softclip_snv\t0\tchr1\t4980\t60\t20S40M100N20M\t*\t0\t0\t{s80}\t{q80}\n",
        # Class 2a: partner breakend A (chr1:15000) & partner breakend B (chr2:12000)
        f"fus_partner_a\t0\tchr1\t15010\t60\t80M\t*\t0\t0\t{s80}\t{q80}\n",
        f"fus_partner_b\t0\tchr2\t11980\t60\t80M\t*\t0\t0\t{s80}\t{q80}\n",
        # Class 2b: distant chimeric SA:Z: read outside all BED windows
        f"chimeric_sa\t0\tchr2\t500\t60\t40M40S\t*\t0\t0\t{s80}\t{q80}\tSA:Z:chr1,800,+,40S40M,60,0;\n",
        # Class 3a: unmapped read
        f"unmapped_foreign\t4\t*\t0\t0\t*\t*\t0\t0\t{s80}\t{q80}\n",
        # Class 3b: viral (chrEBV) & HLA alt contig reads
        f"ebv_viral\t0\tchrEBV\t500\t60\t80M\t*\t0\t0\t{s80}\t{q80}\n",
        f"hla_alt_read\t0\tHLA-A*01:01\t500\t60\t80M\t*\t0\t0\t{s80}\t{q80}\n",
    ]
    # 10 off-target background reads on chr2:1000..1500 (far from chr2:12000 ±5kb)
    for i in range(10):
        reads.append(f"bg_offtarget_{i}\t0\tchr2\t{1000 + i * 30}\t60\t80M\t*\t0\t0\t{s80}\t{q80}\n")

    rna_bam = tmp_path / "rna.bam"
    raw_bam = tmp_path / "rna.raw.bam"
    subprocess.run(["samtools", "view", "-bS", "-"], input=hdr + "".join(reads), text=True, stdout=raw_bam.open("wb"), check=True)
    subprocess.run(["samtools", "sort", "-o", str(rna_bam), str(raw_bam)], check=True)
    subprocess.run(["samtools", "index", str(rna_bam)], check=True)

    gstats = compute_global_alignment_stats(rna_bam, sample_id="COLO829_rna", reference_fasta=ref_fa)

    # 1. Test BAM output via Python API
    sub_bam = tmp_path / "rna_antigen_subset.bam"
    receipt_p = tmp_path / "rna_receipt.json"
    res_bam = build_antigen_locus_rna_subset(
        rna_bam,
        sub_bam,
        expression_tsv=expr_tsv,
        global_stats=gstats,
        policy=RnaSubsetPolicy(somatic_pad_bp=500, sv_fusion_pad_bp=2000, out_format="bam"),
        somatic_vcf=somatic_vcf,
        sv_vcf=sv_vcf,
        reference_fasta=ref_fa,
        patient_id="COLO829",
        receipt_out=receipt_p,
    )
    assert res_bam.schema == RNA_SUBSET_SCHEMA
    assert res_bam.total_input_reads == 17
    assert res_bam.total_retained_reads == 7  # exact 7 mandatory reads, 10 background dropped!
    assert res_bam.retained_by_class["unmapped"] == 1
    assert res_bam.retained_by_class["viral_or_nonhuman_contig"] == 2
    assert res_bam.retained_by_class["sa_split_read"] == 1
    assert res_bam.retained_by_class["target_locus_overlap"] == 3
    assert Path(f"{sub_bam}.bai").is_file()

    kept_qnames = {
        line.split("\t")[0]
        for line in subprocess.check_output(["samtools", "view", str(sub_bam)], text=True).splitlines()
    }
    assert kept_qnames == {
        "softclip_snv",
        "fus_partner_a",
        "fus_partner_b",
        "chimeric_sa",
        "unmapped_foreign",
        "ebv_viral",
        "hla_alt_read",
    }
    loaded_receipt = load_partition_receipt(receipt_p)
    assert loaded_receipt.patient_id == "COLO829"
    assert loaded_receipt.artifacts[0].input_kind == "rna_antigen_subset"

    # 2. Test reference-backed CRAM v3.1 output via `magnetar rna-subset` CLI!
    sub_cram = tmp_path / "rna_antigen_subset.cram"
    rc = cli_main([
        "rna-subset",
        "--rna-bam", str(rna_bam),
        "--expression-tsv", str(expr_tsv),
        "--output", str(sub_cram),
        "--somatic-vcf", str(somatic_vcf),
        "--sv-vcf", str(sv_vcf),
        "--reference-fasta", str(ref_fa),
        "--sv-fusion-pad-bp", "2000",
        "--patient", "COLO829",
        "--json",
    ])
    assert rc == 0
    assert sub_cram.is_file() and Path(f"{sub_cram}.crai").is_file()
    cram_qnames = {
        line.split("\t")[0]
        for line in subprocess.check_output(["samtools", "view", "-T", str(ref_fa), str(sub_cram)], text=True).splitlines()
    }
    assert cram_qnames == kept_qnames
    # Also verify compute_global_alignment_stats works on real CRAM v3.1 with reference_fasta!
    cram_stats = compute_global_alignment_stats(sub_cram, sample_id="COLO829_cram", reference_fasta=ref_fa)
    assert cram_stats.total_reads == 7
    assert json.dumps(cram_stats.to_dict())

    # 3. Regression (#264): single-pass inline GlobalAlignmentStats + binary pysam path
    # matches two-pass samtools-only fallback bit-for-bit.
    import sys
    from unittest import mock

    from magnetar.read_router import load_global_stats

    inline_stats_p = tmp_path / "inline_global_stats.json"
    inline_bam = tmp_path / "inline_subset.bam"
    res_inline = build_antigen_locus_rna_subset(
        rna_bam,
        inline_bam,
        expression_tsv=expr_tsv,
        global_stats=None,
        global_stats_out=inline_stats_p,
        sample_id="COLO829_rna",
        policy=RnaSubsetPolicy(somatic_pad_bp=500, sv_fusion_pad_bp=2000, out_format="bam"),
        somatic_vcf=somatic_vcf,
        sv_vcf=sv_vcf,
        reference_fasta=ref_fa,
        patient_id="COLO829",
    )
    inline_gstats = load_global_stats(inline_stats_p)
    assert inline_gstats.to_dict() == gstats.to_dict()
    assert res_inline.retained_by_class == res_bam.retained_by_class
    assert res_inline.total_input_reads == res_bam.total_input_reads
    assert res_inline.total_retained_reads == res_bam.total_retained_reads
    inline_qnames = {
        line.split("\t")[0]
        for line in subprocess.check_output(["samtools", "view", str(inline_bam)], text=True).splitlines()
    }
    assert inline_qnames == kept_qnames

    # Force samtools-only fallback (pysam=None) and assert identical global stats & subset reads.
    fb_stats_p = tmp_path / "fallback_global_stats.json"
    fb_bam = tmp_path / "fallback_subset.bam"
    with mock.patch.dict(sys.modules, {"pysam": None}):
        fb_gstats_direct = compute_global_alignment_stats(
            rna_bam, sample_id="COLO829_rna", reference_fasta=ref_fa
        )
        res_fb = build_antigen_locus_rna_subset(
            rna_bam,
            fb_bam,
            expression_tsv=expr_tsv,
            global_stats=None,
            global_stats_out=fb_stats_p,
            sample_id="COLO829_rna",
            policy=RnaSubsetPolicy(somatic_pad_bp=500, sv_fusion_pad_bp=2000, out_format="bam"),
            somatic_vcf=somatic_vcf,
            sv_vcf=sv_vcf,
            reference_fasta=ref_fa,
            patient_id="COLO829",
        )
    assert fb_gstats_direct.to_dict() == gstats.to_dict()
    assert load_global_stats(fb_stats_p).to_dict() == gstats.to_dict()
    assert res_fb.retained_by_class == res_bam.retained_by_class
    fb_qnames = {
        line.split("\t")[0]
        for line in subprocess.check_output(["samtools", "view", str(fb_bam)], text=True).splitlines()
    }
    assert fb_qnames == kept_qnames
