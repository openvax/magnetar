"""Regression tests for Astra Batch 3 fixes (#129, #130, #131, #136, #137, #138, #139, #154, #174)."""

from __future__ import annotations

import gzip
import importlib.util
import json
import shutil
import subprocess
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from magnetar.genomics_interpretation import compute_variant_qc_and_tmb
from magnetar.parakeet_clonality import ParakeetClonalityConfig, run_parakeet_clonality_fit
from magnetar.postprocess import prefilter_germline_near_somatic, prefilter_vcf_to_bed
from magnetar.read_router import GLOBAL_STATS_SCHEMA, GlobalAlignmentStats, save_global_stats
from magnetar.rna_subset import RnaSubsetPolicy, build_antigen_locus_rna_subset
from magnetar.sample_report import (
    build_sample_report,
    load_vaxrank_ranked_candidates,
    write_sample_report,
)
from magnetar.tumor_profiler import (
    CopyNumberLohResult,
    CopyNumberSegment,
    DepthBin,
    build_clonality_matrix_from_somatic_vcf,
    profile_hla_and_apm,
    resolve_vcf_tumor_sample_index,
    validate_cn_depth_bins,
)
from magnetar.yaml_io import read_yaml, write_yaml

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_colo829_module(name: str):
    mapped = {"benchmark": "runner", "launch_remote": "remote", "evidence": "pins"}.get(name, name)
    return importlib.import_module(f"magnetar.cloud_pipeline.{mapped}")


def _read_vcf_records(path: Path) -> list[list[str]]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as fh:
        return [ln.rstrip("\r\n").split("\t") for ln in fh if ln.strip() and not ln.startswith("#")]


def test_prefilter_half_open_boundaries_and_bgzf_parity(tmp_path: Path):
    """#154: Exact half-open BED overlap excludes touching endpoints and keeps BGZF/bcftools parity."""
    vcf_text = (
        "##fileformat=VCFv4.2\n"
        "##contig=<ID=chr1,length=10000>\n"
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n"
        "chr1\t1\t.\tA\tG\t50\tPASS\t.\n"          # [0,1) overlaps BED [0,1)
        "chr1\t99\t.\tACG\tA\t50\tPASS\t.\n"       # [98,101) indel spans left boundary of [100,101)
        "chr1\t100\t.\tA\tG\t50\tPASS\t.\n"        # [99,100) ONLY touches [100,101) on left -> EXCLUDE
        "chr1\t101\t.\tA\tG\t50\tPASS\t.\n"        # [100,101) overlaps [100,101) -> KEEP
        "chr1\t102\t.\tA\tG\t50\tPASS\t.\n"        # [101,102) ONLY touches [100,101) on right -> EXCLUDE
    )
    bed_path = tmp_path / "targets.bed"
    bed_path.write_text("chr1\t0\t1\nchr1\t100\t101\n", encoding="utf-8")

    src_vcf = tmp_path / "in.vcf"
    src_vcf.write_text(vcf_text, encoding="utf-8")

    py_out, kept_py, total_py = prefilter_vcf_to_bed(
        src_vcf, bed_path, tmp_path / "out_py.vcf.gz", backend="python", require_index=bool(shutil.which("bgzip") and shutil.which("tabix"))
    )
    assert total_py == 5
    assert kept_py == 3
    py_positions = [int(r[1]) for r in _read_vcf_records(py_out)]
    assert py_positions == [1, 99, 101]

    # Compare against bcftools view -R when bgzip/tabix/bcftools are available
    if shutil.which("bgzip") and shutil.which("tabix") and shutil.which("bcftools"):
        gz_in = tmp_path / "in.vcf.gz"
        with gz_in.open("wb") as ofh:
            subprocess.run(["bgzip", "-c", str(src_vcf)], stdout=ofh, check=True)
        subprocess.run(["tabix", "-p", "vcf", str(gz_in)], check=True)
        bcf_out, kept_bcf, total_bcf = prefilter_vcf_to_bed(
            gz_in, bed_path, tmp_path / "out_bcf.vcf.gz", backend="bcftools", require_index=True
        )
        assert total_bcf == 5
        assert kept_bcf == kept_py
        assert [int(r[1]) for r in _read_vcf_records(bcf_out)] == py_positions
        assert Path(f"{py_out}.tbi").is_file()
        assert Path(f"{bcf_out}.tbi").is_file()

    # Zero-padding germline window must not add an extra +1 bp on upper bound (#154)
    som_vcf = tmp_path / "som.vcf"
    som_vcf.write_text(
        "##fileformat=VCFv4.2\n"
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n"
        "chr1\t100\t.\tA\tG\t50\tPASS\t.\n",
        encoding="utf-8",
    )
    germ_vcf = tmp_path / "germ.vcf"
    germ_vcf.write_text(
        "##fileformat=VCFv4.2\n"
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tNORMAL\n"
        "chr1\t100\t.\tA\tT\t50\tPASS\t.\tGT\t0|1\n"   # exact pos -> KEEP (different alt)
        "chr1\t101\t.\tC\tG\t50\tPASS\t.\tGT\t0|1\n",  # [100,101) touches [99,100) -> EXCLUDE with pad_bp=0
        encoding="utf-8",
    )
    res0 = prefilter_germline_near_somatic(germ_vcf, som_vcf, tmp_path / "germ0.vcf", pad_bp=0)
    assert res0.kept_count == 1
    assert [int(r[1]) for r in _read_vcf_records(res0.vcf_out)] == [100]


def test_prefilter_multiallelic_overlap_preserves_independent_allele_and_long_intron_gene_span(tmp_path: Path):
    """#131: Prune only matching ALT at multiallelic overlaps and preserve long-intron gene context via GTF."""
    som = tmp_path / "somatic.vcf"
    som.write_text(
        "##fileformat=VCFv4.2\n"
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n"
        "chr1\t100\t.\tA\tG\t50\tPASS\t.\n"
        "chr1\t199\t.\tCA\tCG\t50\tPASS\t.\n"  # padded equivalent of chr1:200 A->G
        "chr1\t1000\t.\tC\tT\t50\tPASS\t.\n",
        encoding="utf-8",
    )
    germ = tmp_path / "germline.vcf"
    germ.write_text(
        "##fileformat=VCFv4.2\n"
        "##INFO=<ID=AC,Number=A,Type=Integer,Description=\"Allele count\">\n"
        "##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\">\n"
        "##FORMAT=<ID=AD,Number=R,Type=Integer,Description=\"Allelic depths\">\n"
        "##FORMAT=<ID=PL,Number=G,Type=Integer,Description=\"Phred likelihoods\">\n"
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tNORMAL\n"
        "chr1\t100\t.\tA\tG,T\t60\tPASS\tAC=1,1\tGT:AD:PL\t1|2:10,20,25:99,50,80,40,0,70\n"
        "chr1\t200\t.\tA\tG\t60\tPASS\tAC=1\tGT:AD:PL\t0|1:15,15:40,0,50\n"
        "chr1\t45000\t.\tG\tA\t60\tPASS\tAC=1\tGT:AD:PL\t0|1:12,14:35,0,45\n",  # 44 kb away in same gene
        encoding="utf-8",
    )
    gtf = tmp_path / "genes.gtf"
    gtf.write_text(
        'chr1\ttest\tgene\t900\t50000\t.\t+\t.\tgene_id "ENSG000001"; gene_name "LONGINT";\n',
        encoding="utf-8",
    )

    # Without GTF: fixed ±10 kb drops chr1:45000, still preserves T allele at chr1:100 and drops padded chr1:200
    fixed = prefilter_germline_near_somatic(germ, som, tmp_path / "fixed.vcf", pad_bp=10_000)
    assert fixed.scope_mode == "fixed_window"
    assert fixed.kept_count == 1
    assert fixed.trimmed_multiallelic_overlap_count == 1
    assert fixed.dropped_somatic_overlap_count == 1
    recs_fixed = _read_vcf_records(fixed.vcf_out)
    assert len(recs_fixed) == 1
    r100 = recs_fixed[0]
    assert r100[1] == "100" and r100[4] == "T"
    assert r100[7] == "AC=1"
    assert r100[9] == "0|1:10,25:99,40,70"

    # With GTF: full gene span retains phased exon variant 44 kb downstream across long intron!
    with_gtf = prefilter_germline_near_somatic(
        germ, som, tmp_path / "gene_span.vcf", annotation_gtf=gtf, pad_bp=10_000
    )
    assert with_gtf.scope_mode == "gene_span_plus_pad"
    assert with_gtf.kept_count == 2
    assert [int(r[1]) for r in _read_vcf_records(with_gtf.vcf_out)] == [100, 45000]


def test_vcf_tumor_sample_resolution_invariant_to_column_order_and_multiallelic(tmp_path: Path):
    """#136: Reversing tumor/normal VCF columns yields identical AD, VAF, HLA somatic, and clonality outputs."""
    seg_b2m = CopyNumberSegment(
        chrom="chr15", start=0, end=100_000_000, log2_ratio=0.0, minor_baf=0.5,
        n_bins=10, n_het_snps=50, total_cn_continuous=2.0, total_cn=2, major_cn=1, minor_cn=1,
        is_loh=False, is_homozygous_deletion=False, is_amplification=False,
    )
    seg_chr1 = CopyNumberSegment(
        chrom="chr1", start=0, end=100_000_000, log2_ratio=0.0, minor_baf=0.5,
        n_bins=10, n_het_snps=50, total_cn_continuous=2.0, total_cn=2, major_cn=1, minor_cn=1,
        is_loh=False, is_homozygous_deletion=False, is_amplification=False,
    )
    cn = CopyNumberLohResult(
        patient_id="P1", specimen_id="TUMOR", genome_build="GRCh38",
        purity=0.8, purity_lower=0.75, purity_upper=0.85, ploidy=2.0, ploidy_lower=1.9, ploidy_upper=2.1,
        fit_score=-1.0, backend_used="python", segments=(seg_chr1, seg_b2m),
        loh_fraction=0.0, wgd_detected=False, wall_seconds=0.01,
    )

    def _write_pair(path: Path, s1: str, s2: str, reverse_cols: bool) -> Path:
        rows = [
            ("chr1", "100", "A", "T", "0/0:20,0", "0/1:12,8"),
            # Multiallelic site in B2M (chr15:44711500): second ALT allele carries somatic reads!
            ("chr15", "44711500", "C", "G,A", "0/0:30,0,0", "0/2:18,0,12"),
        ]
        lines = [
            "##fileformat=VCFv4.2",
            f"#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\t{s1}\t{s2}",
        ]
        for c, p, r, a, norm_f, tum_f in rows:
            c1, c2 = (tum_f, norm_f) if reverse_cols else (norm_f, tum_f)
            lines.append(f"{c}\t{p}\t.\t{r}\t{a}\t60\tPASS\t.\tGT:AD\t{c1}\t{c2}")
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return path

    vcf_nt = _write_pair(tmp_path / "nt.vcf", "NORMAL", "TUMOR", reverse_cols=False)
    vcf_tn = _write_pair(tmp_path / "tn.vcf", "TUMOR", "NORMAL", reverse_cols=True)
    vcf_nonlit = _write_pair(tmp_path / "nonlit.vcf", "PT_BX", "PT_CTRL", reverse_cols=True)

    # Exact Astra reproduction: both NORMAL,TUMOR and TUMOR,NORMAL yield identical clonality matrix
    m_nt = build_clonality_matrix_from_somatic_vcf(vcf_nt, patient_id="P1", sample_id="TUMOR", copy_number=cn)
    m_tn = build_clonality_matrix_from_somatic_vcf(vcf_tn, patient_id="P1", sample_id="TUMOR", copy_number=cn)
    m_nl = build_clonality_matrix_from_somatic_vcf(
        vcf_nonlit, patient_id="P1", sample_id="P1", copy_number=cn, tumor_sample="PT_BX",
    )
    assert m_nt is not None and m_tn is not None and m_nl is not None
    assert [(r.mutation_id, r.ref_counts, r.alt_counts) for r in m_nt.rows] == [
        (r.mutation_id, r.ref_counts, r.alt_counts) for r in m_tn.rows
    ]
    assert [(r.mutation_id, r.ref_counts, r.alt_counts) for r in m_nt.rows] == [
        (r.mutation_id, r.ref_counts, r.alt_counts) for r in m_nl.rows
    ]
    # Both chr1:100 A>T AND the second ALT allele chr15:44711500 C>A were captured!
    assert len(m_nt.rows) == 2
    assert any(r.mutation_id == "chr15:44711500:C:A" and r.alt_counts == 12 for r in m_nt.rows)

    # Variant QC & TMB identical regardless of column order
    qc_nt = compute_variant_qc_and_tmb(vcf_nt, tumor_sample="TUMOR")
    qc_tn = compute_variant_qc_and_tmb(vcf_tn, tumor_sample="TUMOR")
    qc_nl = compute_variant_qc_and_tmb(vcf_nonlit, tumor_sample="PT_BX")
    assert qc_nt.to_dict() == qc_tn.to_dict() == qc_nl.to_dict()

    # HLA/APM somatic extraction identical regardless of column order
    hla_nt = profile_hla_and_apm(patient_id="P1", copy_number=cn, somatic_vcf=vcf_nt, tumor_sample="TUMOR")
    hla_tn = profile_hla_and_apm(patient_id="P1", copy_number=cn, somatic_vcf=vcf_tn, tumor_sample="TUMOR")
    assert hla_nt.somatic_variants == hla_tn.somatic_variants
    assert any(v.gene == "B2M" and v.alt == "A" and v.tumor_vaf == pytest.approx(0.4) for v in hla_nt.somatic_variants)

    # Ambiguous nonliteral multi-sample VCF without explicit tumor_sample MUST fail loudly
    with pytest.raises(ValueError, match="Ambiguous multi-sample VCF"):
        resolve_vcf_tumor_sample_index(["S1", "S2"])


def test_missing_cn_evidence_marks_hla_unassessed_and_never_fabricates_diploid(tmp_path: Path):
    """#137: Empty/missing CN segments or absent allelic counts produce unassessed HLA, never retained/intact."""
    tpm = tmp_path / "expr.tsv"
    tpm.write_text("gene_id\tgene_symbol\ttpm\nENSG00000234745\tHLA-B\t400.0\n", encoding="utf-8")

    # Exact Astra reproduction: empty CN + two heterozygous HLA-B alleles + gene TPM only (no allelic counts)
    hla_no_cn = profile_hla_and_apm(
        patient_id="COLO829",
        copy_number=None,
        typed_alleles=("HLA-B*08:01", "HLA-B*40:02"),
        gene_expression_tsv=tpm,
    )
    assert hla_no_cn.cn_evidence_available is False
    assert hla_no_cn.chr6p_mhc_loh is None
    assert hla_no_cn.b2m_loh is None
    assert hla_no_cn.retained_alleles == ()
    assert hla_no_cn.loh_alleles == ()
    assert set(hla_no_cn.unassessed_alleles) == {"HLA-B*08:01", "HLA-B*40:02"}
    for obs in hla_no_cn.allele_statuses:
        assert obs.status == "unassessed"
        assert obs.loh_lost is None
        assert obs.allele_estimated_tpm is None  # no fabricated equal gene TPM split

    # Shard CN bin validation catches missing chr6 shard, empty bins, error shard, and coarse resolution
    worker = _load_colo829_module("worker")
    sh0 = tmp_path / "cn_bins_shard_00.json"
    sh0.write_text(json.dumps({
        "schema": "magnetar.cn_bins_shard.v1",
        "status": "ok",
        "shard_id": "shard_00",
        "expected_chroms": ["chr1"],
        "bin_size_bp": 1_000_000,
        "bins": [{"chrom": "chr1", "start": 0, "end": 1_000_000, "tumor_depth": 30.0, "normal_depth": 30.0}],
    }))
    sh1_err = tmp_path / "cn_bins_shard_01.json"
    sh1_err.write_text(json.dumps({
        "schema": "magnetar.cn_bins_shard.v1",
        "status": "error",
        "shard_id": "shard_01",
        "expected_chroms": ["chr6"],
        "error": "samtools failed",
        "bins": [],
    }))
    _bins, val = worker.load_and_validate_shard_cn_bins([sh0, sh1_err], expected_chroms=["chr1", "chr6"])
    assert val["valid"] is False
    assert any("missing_chr6p_mhc_bins" in x for x in val["issues"])
    assert any("shard_01" in x for x in val["shard_errors"])

    # Coarse whole-chromosome bin (>2 Mb) rejected by validate_cn_depth_bins
    coarse = [DepthBin(chrom="chr6", start=0, end=170_000_000, tumor_depth=30.0, normal_depth=30.0)]
    c_val = validate_cn_depth_bins(coarse, max_bin_size_bp=2_000_000, require_chr6p_mhc=True)
    assert c_val["valid"] is False
    assert any("coarse_bin_resolution" in x for x in c_val["issues"])


def test_clonality_matrix_contig_order_invariant_and_reports_exclusions(tmp_path: Path):
    """#138: Genome-wide stratified sampling removes genomic-order bias and reports all exclusions."""
    segs = (
        CopyNumberSegment(
            chrom="chr1", start=0, end=250_000_000, log2_ratio=0.0, minor_baf=0.5,
            n_bins=10, n_het_snps=50, total_cn_continuous=2.0, total_cn=2, major_cn=1, minor_cn=1,
            is_loh=False, is_homozygous_deletion=False, is_amplification=False,
        ),
        CopyNumberSegment(
            chrom="chr22", start=0, end=50_000_000, log2_ratio=0.0, minor_baf=0.5,
            n_bins=10, n_het_snps=50, total_cn_continuous=2.0, total_cn=2, major_cn=1, minor_cn=1,
            is_loh=False, is_homozygous_deletion=False, is_amplification=False,
        ),
    )
    cn = CopyNumberLohResult(
        patient_id="P_CLONE", specimen_id="TUMOR", genome_build="GRCh38",
        purity=0.80, purity_lower=0.75, purity_upper=0.85, ploidy=2.0, ploidy_lower=1.9, ploidy_upper=2.1,
        fit_score=-1.0, backend_used="python", segments=segs,
        loh_fraction=0.0, wgd_detected=False, wall_seconds=0.01,
    )
    chr1_lines = [f"chr1\t{1000 + i * 100}\t.\tA\tG\t50\tPASS\t.\tGT:AD\t0/1:30,20" for i in range(40)]
    chr22_lines = [f"chr22\t{1000 + i * 100}\t.\tC\tT\t50\tPASS\t.\tGT:AD\t0/1:42,8" for i in range(40)]
    excluded_lines = [
        "chr1\t500\t.\tA\tG\t50\tLowQual\t.\tGT:AD\t0/1:30,20",     # non_pass_filter
        "chr1\t510\t.\tAT\tA\t50\tPASS\t.\tGT:AD\t0/1:30,20",       # non_snv
        "chrM\t100\t.\tA\tG\t50\tPASS\t.\tGT:AD\t0/1:30,20",        # mitochondrial
        "chr1\t520\t.\tA\tG\t50\tPASS\t.\tGT:AD\t0/1:4,2",          # low_depth
        "chr1\t530\t.\tA\tG\t50\tPASS\t.\tGT:AD\t0/1:30,1",         # low_alt_count
        "chr1\t540\t.\tA\tG\t50\tPASS\t.\tGT\t0/1",                 # missing_counts
    ]
    hdr = "##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tTUMOR\n"
    vcf_fwd = tmp_path / "fwd.vcf"
    vcf_rev = tmp_path / "rev.vcf"
    vcf_fwd.write_text(hdr + "\n".join(chr1_lines + chr22_lines + excluded_lines) + "\n", encoding="utf-8")
    vcf_rev.write_text(hdr + "\n".join(chr22_lines + excluded_lines + chr1_lines) + "\n", encoding="utf-8")

    m_fwd = build_clonality_matrix_from_somatic_vcf(
        vcf_fwd, patient_id="P_CLONE", sample_id="TUMOR", copy_number=cn, max_snvs=40
    )
    m_rev = build_clonality_matrix_from_somatic_vcf(
        vcf_rev, patient_id="P_CLONE", sample_id="TUMOR", copy_number=cn, max_snvs=40
    )
    assert m_fwd is not None and m_rev is not None
    assert m_fwd.retained_mutation_ids == m_rev.retained_mutation_ids
    assert m_fwd.rows == m_rev.rows
    assert m_fwd.callable_site_summary["total_union_loci"] == 86
    assert m_fwd.callable_site_summary["eligible_loci"] == 80
    assert m_fwd.callable_site_summary["callable_loci"] == 40
    assert m_fwd.callable_site_summary["excluded_loci"] == 46
    ret_by_c = m_fwd.callable_site_summary["retention_by_chrom"]
    assert ret_by_c["chr1"]["retained"] == 20 and ret_by_c["chr22"]["retained"] == 20
    assert m_fwd.exclusion_counts_by_reason["subsampled_genome_wide"] == 40
    assert m_fwd.exclusion_counts_by_reason["non_pass_filter"] == 1
    assert m_fwd.exclusion_counts_by_reason["non_snv"] == 1
    assert m_fwd.exclusion_counts_by_reason["non_nuclear_contig"] == 1
    assert m_fwd.exclusion_counts_by_reason["low_depth"] == 1
    assert m_fwd.exclusion_counts_by_reason["low_alt_count"] == 1
    assert m_fwd.exclusion_counts_by_reason["missing_coverage_uncalled"] == 1

    # Downstream clonality fit is also invariant to contig order!
    cfg = ParakeetClonalityConfig(num_clusters=4, num_restarts=2, num_grid_points=30, seed=7, backend="python")
    fit_fwd = run_parakeet_clonality_fit(m_fwd, config=cfg)
    fit_rev = run_parakeet_clonality_fit(m_rev, config=cfg)
    assert fit_fwd.active_clusters == fit_rev.active_clusters
    assert fit_fwd.elbo == pytest.approx(fit_rev.elbo)


def test_load_vaxrank_ranked_candidates_v3140_schema_to_dossier_html_and_json(tmp_path: Path):
    """#139: Shared schema-aware reader loads Vaxrank 3.140.1 CSV columns and joins epitope HLA alleles."""
    ranked_csv = tmp_path / "ranked.csv"
    ranked_csv.write_text(
        "source_identifier,chr,pos,ref,alt,gene_name,amino_acids,score,num_alt_reads\n"
        "chr7:140753336 A>T,chr7,140753336,A,T,BRAF,GLATEKSRWSGSHQFEQLSGSILWM,42.7,18\n",
        encoding="utf-8",
    )
    ep_tsv = tmp_path / "epitopes.tsv.gz"
    with gzip.open(ep_tsv, "wt", encoding="utf-8") as efh:
        efh.write("source_identifier\tpeptide\tallele\tic50\n")
        efh.write("chr7:140753336 A>T\tLATEKSRWS\tHLA-A*01:01\t24.0\n")
        efh.write("chr7:140753336 A>T\tATEKSRWSG\tHLA-C*03:04\t55.0\n")

    cands = load_vaxrank_ranked_candidates(ranked_csv, epitopes_tsv=ep_tsv, limit=25)
    assert len(cands) == 1
    assert cands[0].peptide == "GLATEKSRWSGSHQFEQLSGSILWM"
    assert cands[0].gene == "BRAF"
    assert cands[0].mutation == "chr7:140753336 A>T"
    assert cands[0].source_identifier == "chr7:140753336 A>T"
    assert cands[0].presenting_hla == "HLA-A*01:01,HLA-C*03:04"
    assert cands[0].mutant_rna_reads == 18

    sample_rep = build_sample_report(patient_id="COLO829", vaccine_candidates=cands)
    out_paths = write_sample_report(sample_rep, tmp_path / "rep")
    doc = read_yaml(out_paths["yaml"])
    html_txt = out_paths["html"].read_text(encoding="utf-8")
    assert doc["vaccine_candidates"][0]["peptide"] == "GLATEKSRWSGSHQFEQLSGSILWM"
    assert "GLATEKSRWSGSHQFEQLSGSILWM" in html_txt
    assert "HLA-A*01:01,HLA-C*03:04" in html_txt

    # Without epitope file -> explicitly marks presenting_hla unavailable
    cands_no_ep = load_vaxrank_ranked_candidates(ranked_csv, epitopes_tsv=None, limit=25)
    assert cands_no_ep[0].presenting_hla == "unavailable"

    # Missing peptide sequence column fails visibly
    bad_csv = tmp_path / "bad.csv"
    bad_csv.write_text("gene_name,chr,pos\nBRAF,chr7,140753336\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing a required peptide sequence column"):
        load_vaxrank_ranked_candidates(bad_csv)


def test_colo829_ranking_contract_rna_subset_barrier_and_publication_budget(tmp_path: Path, monkeypatch):
    """#129, #130, #174: Verify ranking contract, delayed-SV RNA subset barrier, scratch isolation, and full outputs."""
    bench = _load_colo829_module("benchmark")
    worker = _load_colo829_module("worker")

    # #129 & #174: RNA binds pbfusion groups and rank_unified requires all promised patient deliverables under vaxrank/
    assert "pbfusion.breakpoints.groups.bed" in bench.FILES["rna"]
    for req in ("vaxrank/tumor_board_report.yaml", "vaxrank/antigens.json", "vaxrank/passing.csv", "vaxrank/report.json"):
        assert req in bench.FILES["rank_unified"]
    for req in ("vaxrank/dossier.json", "vaxrank/antigens.json", "vaxrank/passing.csv", "vaxrank/report.json"):
        assert req in bench.FILES["rank"]

    # #129: Ranking contract explicitly documents baseline vs comprehensive SV/fusion scope & HLA/purity sources
    sv_file = tmp_path / "sv.vcf.gz"
    sv_file.write_bytes(b"SV")
    fus_file = tmp_path / "pbfusion.breakpoints.groups.bed"
    fus_file.write_text("chr1\t100\t200\tchr2\t300\t400\n", encoding="utf-8")
    base_contract = worker.build_ranking_contract(
        coding_vcf="coding.vcf.gz",
        germline_context_vcf="germline-context.vcf",
        rna_bam="rna.bam",
        expression_tsv="expression.tsv",
        include_sv_fusion_candidates=False,
        sv_vcf=sv_file,
        fusions_bed=fus_file,
        cn_measured=False,
    )
    assert base_contract["scope"] == "coding_small_variants_baseline"
    assert len(base_contract["unranked_evidence_artifacts"]) == 2
    comp_contract = worker.build_ranking_contract(
        coding_vcf="coding.vcf.gz",
        germline_context_vcf="germline-context.vcf",
        rna_bam="rna.bam",
        expression_tsv="expression.tsv",
        include_sv_fusion_candidates=True,
        sv_vcf=sv_file,
        sanitized_sv_vcf=sv_file,
        fusions_bed=fus_file,
        cn_measured=True,
    )
    assert comp_contract["scope"] == "small_variants_and_sv"
    assert any(s["kind"] == "somatic_sv" and s["ranked"] for s in comp_contract["candidate_sources"])
    assert any(s["kind"] == "rna_fusions" and not s["ranked"] for s in comp_contract["unranked_evidence_artifacts"])
    full_contract = worker.build_ranking_contract(
        coding_vcf="coding.vcf.gz",
        germline_context_vcf="germline-context.vcf",
        rna_bam="rna.bam",
        expression_tsv="expression.tsv",
        include_sv_fusion_candidates=True,
        sv_vcf=sv_file,
        sanitized_sv_vcf=sv_file,
        fusions_bed=fus_file,
        fusions_ranked=True,
        cn_measured=True,
    )
    assert full_contract["scope"] == "comprehensive_small_variant_sv_fusion"

    # #174: Publication output verifier catches missing report AND near-limit overflow once metrics.yaml is counted
    pub_dir = tmp_path / "pub"
    pub_dir.mkdir()
    (pub_dir / "a.txt").write_bytes(b"x" * 900)
    with pytest.raises(RuntimeError, match="vaxrank/tumor_board_report.yaml"):
        worker.verify_stage_publication_outputs(
            pub_dir, role="rank_unified", required_files=["a.txt", "vaxrank/tumor_board_report.yaml"]
        )
    with pytest.raises(ValueError, match="exceeds the per-stage publication budget"):
        worker.verify_stage_publication_outputs(
            pub_dir,
            role="rank_unified",
            required_files=["a.txt"],
            metrics_payload={"big": "y" * 300},
            budget_bytes=1000,
        )

    # #130: Missing required SV/fusion targets raise explicitly in build_antigen_locus_rna_subset
    fake_bam = tmp_path / "rna.bam"
    fake_bam.write_bytes(b"BAM")
    expr = tmp_path / "expression.tsv"
    expr.write_text("gene_id\tgene_symbol\ttpm\nG1\tBRAF\t100.0\n", encoding="utf-8")
    gstats = save_global_stats(
        GlobalAlignmentStats(
            schema=GLOBAL_STATS_SCHEMA,
            sample_id="S1",
            source_alignment=str(fake_bam),
            total_reads=10,
            mapped_reads=10,
            unmapped_count=0,
            median_depth=1.0,
            per_contig_depth={"chr1": 1.0},
            contig_lengths={"chr1": 10000},
        ),
        tmp_path / "gstats.json",
    )
    with pytest.raises(FileNotFoundError, match="Required SV targets missing"):
        build_antigen_locus_rna_subset(
            fake_bam,
            tmp_path / "sub.bam",
            expression_tsv=expr,
            global_stats=gstats,
            policy=RnaSubsetPolicy(),
            sv_vcf=tmp_path / "missing_sv.vcf.gz",
            require_sv_targets=True,
        )

    # #130 + #174: rank_unified waits for delayed sv_future BEFORE building RNA subset and keeps subset BAM in scratch
    work = tmp_path / "rank_work"
    out = tmp_path / "rank_out"
    work.mkdir()
    out.mkdir()
    monkeypatch.chdir(work)
    (work / "somatic_shard_00.vcf.gz").write_bytes(b"s")
    (work / "germline_shard_00.vcf.gz").write_bytes(b"g")
    (work / "phased_shard_00.vcf.gz").write_bytes(b"p")
    (work / "sv_shard_00.vcf.gz").write_bytes(b"v")
    (work / "rna.bam").write_bytes(b"R")
    (work / "expression.tsv").write_text("gene_id\tgene_symbol\ttpm\nG1\tBRAF\t100.0\n", encoding="utf-8")
    (work / "pbfusion.breakpoints.groups.bed").write_text("chr1\t10\t20\tchr2\t30\t40\n", encoding="utf-8")

    timeline: list[str] = []

    def fake_gather_vcf(name, vcfs, out_d, cpus, pass_only=False):
        vcf_bytes = gzip.compress(b"##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tCOLO829\n")
        (out_d / f"{name}.vcf.gz").write_bytes(vcf_bytes)
        (work / f"{name}.vcf.gz").write_bytes(vcf_bytes)
        return 1

    started = threading.Event()
    filtered = threading.Event()

    def concurrent_filter(od):
        assert started.wait(5), "SV work should start before coding selection completes"
        (od / "coding.vcf.gz").write_bytes(gzip.compress(b"##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n"))
        (od / "germline-context.vcf").write_text("##fileformat=VCFv4.2\n")
        filtered.set()
        return {}

    def delayed_sv_gather(out_d, cpus, recover_translocations=False, shard_chrom_map=None, **_kw):
        started.set()
        assert filtered.wait(5)
        (out_d / "sv.vcf.gz").write_bytes(
            gzip.compress(b"##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n")
        )
        timeline.append("sv_ready")
        return 1, None

    def fake_subset(rna_in, out_bam, **kw):
        timeline.append(f"subset_saw_sv={kw['sv_vcf'] is not None and Path(kw['sv_vcf']).is_file()}")
        timeline.append(f"subset_in_out={Path(out_bam).resolve().is_relative_to(out.resolve())}")
        Path(out_bam).write_bytes(b"SUBSET_BAM")
        return SimpleNamespace(
            artifact=SimpleNamespace(path=str(out_bam)),
            total_input_reads=100,
            total_retained_reads=10,
            retention_fraction=0.1,
            retained_by_class={"target_locus_overlap": 10},
            sv_targets_included=True,
            fusion_targets_included=True,
            expression_sha256="abc",
        )

    def fake_run(*argv, **kw):
        args_s = [str(x) for x in argv]
        if "--output-csv" in args_s:
            od = Path(args_s[args_s.index("--output-csv") + 1]).parent
            (od / "ranked.csv").write_text(
                "source_identifier,chr,pos,ref,alt,gene_name,amino_acids,score\n"
                "chr7:140753336 A>T,chr7,140753336,A,T,BRAF,XAELLLLHGGAQLX,50.0\n",
                encoding="utf-8",
            )
            write_yaml({"candidate_count": 1, "candidates": []}, od / "tumor_board_report.yaml")
            if "--external-input" not in args_s:
                (od / "isovar.csv").write_text(
                    "protein_sequence,predicted_effect_mutant_protein_sequence\nXAELLLLHGGAQLX,XAELLLLHGGAQLX\n",
                    encoding="utf-8",
                )
                with gzip.open(od / "epitopes.tsv.gz", "wt") as gz:
                    gz.write("source_identifier\tpeptide\tallele\nchr7:140753336 A>T\tAELLLLHGGAQL\tHLA-A*01:01\n")

    import magnetar.read_router as rr_mod
    import magnetar.rna_subset as rs_mod
    import magnetar.sleuth as sleuth_mod

    monkeypatch.setattr(worker, "_gather_vcf_family", fake_gather_vcf)
    monkeypatch.setattr(worker, "somatic_fingerprint", lambda p, c: {"count": c, "records_sha256": "0" * 64})
    monkeypatch.setattr(worker, "gather_ultra_sv_and_translocations", delayed_sv_gather)
    monkeypatch.setattr(worker, "filter_for_evidence", concurrent_filter)
    monkeypatch.setattr(worker, "run", fake_run)
    monkeypatch.setattr(rr_mod, "compute_global_alignment_stats", lambda *a, **k: GlobalAlignmentStats(
        schema=GLOBAL_STATS_SCHEMA,
        sample_id="COLO829_rna",
        source_alignment="rna.bam",
        total_reads=100,
        mapped_reads=100,
        unmapped_count=0,
        median_depth=1.0,
        per_contig_depth={"chr1": 1.0},
        contig_lengths={"chr1": 10000},
    ))
    monkeypatch.setattr(rs_mod, "build_antigen_locus_rna_subset", fake_subset)
    monkeypatch.setattr(sleuth_mod, "run_holistic_sleuth", lambda **kw: SimpleNamespace(verdict="PASS", check_statuses={}))

    patient_cfg = {
        "patient_id": "PT_DEMO",
        "cancer_type": "SKCM",
        "hla_alleles": ["HLA-A*01:01", "HLA-B*08:01", "HLA-B*40:02", "HLA-C*03:04", "HLA-C*07:01"],
    }
    # Default rank_unified fails loudly when correctness gates fail while still persisting audit.yaml (#219)
    with pytest.raises(RuntimeError, match="PT_DEMO correctness gates failed"):
        worker.rank_unified(
            out,
            {"cpus": 8, "rna_antigen_subset": True, "retain_rna_subset": False, "patient": patient_cfg},
            {"pbfusion.breakpoints.groups.bed": {}},
        )
    assert (out / "audit.yaml").is_file()
    # SV barrier completed BEFORE RNA subset started, saw sv.vcf.gz, and kept subset BAM OUTSIDE out/!
    assert timeline == ["sv_ready", "subset_saw_sv=True", "subset_in_out=False"]
    # Re-run cleanly with allow_failed_correctness_gates=True on this synthetic 1-row mock fixture
    shutil.rmtree(out / "vaxrank", ignore_errors=True)
    for gathered in ("somatic.vcf.gz", "germline.vcf.gz", "phased.vcf.gz", "sv.vcf.gz"):
        (work / gathered).unlink(missing_ok=True)
        (out / gathered).unlink(missing_ok=True)
    timeline.clear()
    started.clear()
    filtered.clear()
    rows = worker.rank_unified(
        out,
        {
            "cpus": 8,
            "rna_antigen_subset": True,
            "retain_rna_subset": False,
            "allow_failed_correctness_gates": True,
            "patient": patient_cfg,
        },
        {"pbfusion.breakpoints.groups.bed": {}},
    )
    assert rows == 1
    # SV barrier completed BEFORE RNA subset started, saw sv.vcf.gz, and kept subset BAM OUTSIDE out/!
    assert timeline == ["sv_ready", "subset_saw_sv=True", "subset_in_out=False"]
    assert not (out / "rna_antigen_subset.bam").exists()
    audit = read_yaml(out / "audit.yaml")
    assert audit["copy_number_loh"]["status"] == "unavailable"
    assert audit["parakeet_clonality"]["status"] == "skipped"
    assert audit["hla_apm_summary"]["retained_alleles"] == []
    assert len(audit["hla_apm_summary"]["unassessed_alleles"]) == 5
    # Sample report loaded real Vaxrank candidate peptide + presenting HLA allele in YAML!
    rep_yaml = read_yaml(out / "sample_report.yaml")
    assert rep_yaml["vaccine_candidates"][0]["peptide"] == "XAELLLLHGGAQLX"
    assert rep_yaml["vaccine_candidates"][0]["presenting_hla"] == "HLA-A*01:01"


def test_evaluate_ranking_audit_gates_parakeet_clonality_collapse_and_rna_args_wiring():
    """#314: Correctness gates reject 1/K clonality collapse, and rna_args wires CN/purity/clonality without conflicts."""
    worker = _load_colo829_module("worker")

    base_audit = {
        "vaxrank/ranked.csv": {"rows": 10},
        "vaxrank/isovar.csv": {"rows": 20},
        "vaxrank/epitopes.parquet": {"rows": 500},
        "final": "PASS",
        "sleuth_checks": {
            "rna_expression": {"status": "passed", "inferred_cancer_type": "SKCM"},
            "sample_swap": {"status": "passed"},
            "somatic_drivers": {"status": "passed"},
        },
        "copy_number_loh": {"purity": 0.95, "ploidy": 3.0, "num_segments": 70, "inferred_sex": "XY"},
        "parakeet_clonality": {
            "active_clusters": 1,
            "fit_health": {
                "healthy": False,
                "symmetry_collapse": True,
                "median_assignment_prob": 0.127,
                "issues": ["posterior_symmetry_collapse(median_prob=0.1270 <= 0.1875 for K=8)"],
            },
        },
    }
    res_bad = worker.evaluate_ranking_audit(base_audit, expected_cancer_type="SKCM")
    assert res_bad["passed"] is False
    assert "parakeet_clonality_health" in res_bad["failed_gates"]
    assert res_bad["checks"]["copy_number_sanity"]["passed"] is True

    healthy_audit = {
        **base_audit,
        "parakeet_clonality": {
            "active_clusters": 3,
            "fit_health": {
                "healthy": True,
                "symmetry_collapse": False,
                "median_assignment_prob": 0.99,
                "issues": [],
            },
        },
    }
    res_ok = worker.evaluate_ranking_audit(healthy_audit, expected_cancer_type="SKCM")
    assert res_ok["passed"] is True
    assert res_ok["checks"]["parakeet_clonality_health"]["passed"] is True

    # rna_args enforces mutual exclusivity between --tumor-purity and --purity-evidence while forwarding CN & clonality
    args_override = [
        str(x)
        for x in worker.rna_args(
            "coding.vcf.gz",
            "context.vcf",
            hla_alleles=("HLA-A*01:01",),
            tumor_purity=1.0,
            purity_evidence="p.json",
            cn_segments="cn.tsv",
            clonality_input="clone.tsv",
        )
    ]
    assert "--tumor-purity" in args_override and "--purity-evidence" not in args_override
    assert "--cn-segments" in args_override and "cn.tsv" in args_override
    assert "--clonality-input" in args_override and "clone.tsv" in args_override

    args_measured = [
        str(x)
        for x in worker.rna_args(
            "coding.vcf.gz",
            "context.vcf",
            hla_alleles=("HLA-A*01:01",),
            tumor_purity=None,
            purity_evidence="p.json",
            cn_segments="cn.tsv",
            clonality_input="clone.tsv",
        )
    ]
    assert "--purity-evidence" in args_measured and "--tumor-purity" not in args_measured
    assert "--cn-segments" in args_measured and "--clonality-input" in args_measured
