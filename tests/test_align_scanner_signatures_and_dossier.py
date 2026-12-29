"""Tests for single-pass BAM/CRAM scanner, COSMIC v3.4 signatures, persistent GPU context & Sample Dossier (#95, #97, #99)."""

from __future__ import annotations

import importlib
import shutil
import subprocess
from pathlib import Path

import pytest

from magnetar import (
    ALIGN_SCAN_SCHEMA,
    COSMIC_V34_SBS96,
    SAMPLE_REPORT_SCHEMA,
    SBS96_CHANNELS,
    CopyNumberSegment,
    DepthBin,
    PersistentTumorRankingContext,
    TumorProfilerConfig,
    VaccineCandidateRow,
    annotate_drivers_and_biallelic,
    build_clonality_matrix_from_scan,
    build_sample_report,
    canonicalize_sbs96_channel,
    compute_hrd_scar_scores,
    compute_variant_qc_and_tmb,
    decompose_mutational_signatures,
    detect_htslib_compile_flags,
    ensure_align_profile_scan,
    extract_depth_bins_from_idxstats_and_vcf,
    extract_sbs96_spectrum_from_vcf,
    render_sample_report_html,
    run_unified_tumor_profile,
    scan_alignments_single_pass,
    write_sample_report,
    write_scan_tables_parquet,
    write_scan_tables_tsv,
)
from magnetar.cli import main as cli_main
from magnetar.yaml_io import read_yaml


def _build_synthetic_reference_and_alignments(tmp_path: Path) -> dict[str, Path]:
    """Create a realistic mini reference FASTA + BAM and CRAM v3.0 alignments for tumor/normal/RNA."""
    ref_fa = tmp_path / "mini_ref.fa"
    # 5 contigs: chr1 (2000 bp), chr6 (2000 bp, LOH in tumor), chrX (1000 bp), chrY (1000 bp), chrEBV (1000 bp)
    seq_c1 = ("ACGTACGTAC" * 200)
    seq_c6 = ("TGCATGCATG" * 200)
    seq_cx = ("AACCGGTTAA" * 100)
    seq_cy = ("GGCCAATTGG" * 100)
    seq_ebv = ("ATATATATAT" * 100)
    ref_fa.write_text(
        f">chr1\n{seq_c1}\n>chr6\n{seq_c6}\n>chrX\n{seq_cx}\n>chrY\n{seq_cy}\n>chrEBV\n{seq_ebv}\n",
        encoding="utf-8",
    )
    subprocess.run(["samtools", "faidx", str(ref_fa)], check=True)

    header = (
        "@HD\tVN:1.6\tSO:coordinate\n"
        "@SQ\tSN:chr1\tLN:2000\n"
        "@SQ\tSN:chr6\tLN:2000\n"
        "@SQ\tSN:chrX\tLN:1000\n"
        "@SQ\tSN:chrY\tLN:1000\n"
        "@SQ\tSN:chrEBV\tLN:1000\n"
    )

    # Germline het SNPs: 6 sites on chr1 (diploid ~50% BAF in both) + 2 sites on chr6 (LOH: 10% BAF in tumor, 50% in normal)
    # 1-based positions inside [200..700]
    het_sites = [
        ("chr1", 201, seq_c1[200], "T" if seq_c1[200] != "T" else "G"),
        ("chr1", 251, seq_c1[250], "T" if seq_c1[250] != "T" else "G"),
        ("chr1", 301, seq_c1[300], "T" if seq_c1[300] != "T" else "G"),
        ("chr1", 351, seq_c1[350], "T" if seq_c1[350] != "T" else "G"),
        ("chr1", 401, seq_c1[400], "T" if seq_c1[400] != "T" else "G"),
        ("chr1", 451, seq_c1[450], "T" if seq_c1[450] != "T" else "G"),
        ("chr6", 201, seq_c6[200], "A" if seq_c6[200] != "A" else "C"),
        ("chr6", 301, seq_c6[300], "A" if seq_c6[300] != "A" else "C"),
    ]
    # Clonal somatic SNVs on chr1 (4 sites at pos 601, 651, 701, 751)
    som_sites = [
        ("chr1", 601, seq_c1[600], "G" if seq_c1[600] != "G" else "A"),
        ("chr1", 651, seq_c1[650], "G" if seq_c1[650] != "G" else "A"),
        ("chr1", 701, seq_c1[700], "G" if seq_c1[700] != "G" else "A"),
        ("chr1", 751, seq_c1[750], "G" if seq_c1[750] != "G" else "A"),
    ]

    germline_vcf = tmp_path / "germline.vcf"
    g_lines = [
        "##fileformat=VCFv4.2",
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tNORMAL",
    ]
    for c, p, r, a in het_sites:
        g_lines.append(f"{c}\t{p}\t.\t{r}\t{a}\t60\tPASS\t.\tGT\t0|1")
    germline_vcf.write_text("\n".join(g_lines) + "\n", encoding="utf-8")

    somatic_vcf = tmp_path / "somatic.vcf"
    s_lines = [
        "##fileformat=VCFv4.2",
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tTUMOR",
    ]
    for c, p, r, a in som_sites:
        s_lines.append(f"{c}\t{p}\t.\t{r}\t{a}\t60\tPASS\t.\tGT:AD:VAF\t0/1:10,10:0.50")
    somatic_vcf.write_text("\n".join(s_lines) + "\n", encoding="utf-8")

    def _mutate_seq(base_seq: str, start0: int, length: int, edits: dict[int, str]) -> str:
        chars = list(base_seq[start0 : start0 + length])
        for pos1, base in edits.items():
            idx = (pos1 - 1) - start0
            if 0 <= idx < length:
                chars[idx] = base
        return "".join(chars)

    def _make_bam_and_cram(
        name: str,
        *,
        chr1_het_alt_frac: float,
        chr6_het_alt_frac: float,
        som_alt_frac: float,
        chr_y_reads: int,
        ebv_reads: int,
        swap_chr1_hom_alt: bool = False,
    ) -> tuple[Path, Path]:
        recs: list[str] = []
        rid = 0
        # 20x coverage across chr1 [150..850] (700 bp reads)
        n_c1 = 20
        for i in range(n_c1):
            edits: dict[int, str] = {}
            for c, p, _r, a in het_sites:
                if c != "chr1":
                    continue
                if swap_chr1_hom_alt or i < int(n_c1 * chr1_het_alt_frac):
                    edits[p] = a
            for c, p, _r, a in som_sites:
                if c == "chr1" and i < int(n_c1 * som_alt_frac):
                    edits[p] = a
            s = _mutate_seq(seq_c1, 150, 700, edits)
            recs.append(f"{name}_c1_{rid}\t0\tchr1\t151\t60\t700M\t*\t0\t0\t{s}\t{'I' * 700}")
            rid += 1
        # 20x coverage across chr6 [150..450]
        n_c6 = 20
        for i in range(n_c6):
            edits = {}
            for c, p, _r, a in het_sites:
                if c == "chr6" and i < int(n_c6 * chr6_het_alt_frac):
                    edits[p] = a
            s = _mutate_seq(seq_c6, 150, 300, edits)
            recs.append(f"{name}_c6_{rid}\t0\tchr6\t151\t60\t300M\t*\t0\t0\t{s}\t{'I' * 300}")
            rid += 1
        # chrX coverage (~10x)
        for i in range(10):
            recs.append(f"{name}_cx_{rid}\t0\tchrX\t1\t60\t1000M\t*\t0\t0\t{seq_cx}\t{'I' * 1000}")
            rid += 1
        # chrY coverage
        for i in range(chr_y_reads):
            recs.append(f"{name}_cy_{rid}\t0\tchrY\t1\t60\t1000M\t*\t0\t0\t{seq_cy}\t{'I' * 1000}")
            rid += 1
        # EBV oncoviral reads
        for i in range(ebv_reads):
            recs.append(f"{name}_ebv_{rid}\t0\tchrEBV\t1\t60\t100M\t*\t0\t0\t{seq_ebv[:100]}\t{'I' * 100}")
            rid += 1

        sam_p = tmp_path / f"{name}.sam"
        sam_p.write_text(header + "\n".join(recs) + "\n", encoding="utf-8")
        bam_p = tmp_path / f"{name}.bam"
        cram_p = tmp_path / f"{name}.cram"
        subprocess.run(["samtools", "sort", "-o", str(bam_p), str(sam_p)], check=True)
        subprocess.run(["samtools", "index", str(bam_p)], check=True)
        subprocess.run(["samtools", "view", "-C", "-T", str(ref_fa), "-o", str(cram_p), str(bam_p)], check=True)
        subprocess.run(["samtools", "index", str(cram_p)], check=True)
        return bam_p, cram_p

    t_bam, t_cram = _make_bam_and_cram(
        "tumor", chr1_het_alt_frac=0.5, chr6_het_alt_frac=0.1, som_alt_frac=0.5, chr_y_reads=0, ebv_reads=8
    )
    n_bam, n_cram = _make_bam_and_cram(
        "normal", chr1_het_alt_frac=0.5, chr6_het_alt_frac=0.5, som_alt_frac=0.0, chr_y_reads=6, ebv_reads=0
    )
    n_tin_bam, _ = _make_bam_and_cram(
        "normal_tin", chr1_het_alt_frac=0.5, chr6_het_alt_frac=0.5, som_alt_frac=0.10, chr_y_reads=6, ebv_reads=0
    )
    n_swap_bam, _ = _make_bam_and_cram(
        "normal_swap", chr1_het_alt_frac=0.0, chr6_het_alt_frac=0.0, som_alt_frac=0.0, chr_y_reads=6, ebv_reads=0
    )
    t_swap_bam, _ = _make_bam_and_cram(
        "tumor_swap", chr1_het_alt_frac=1.0, chr6_het_alt_frac=0.0, som_alt_frac=0.5, chr_y_reads=6, ebv_reads=0, swap_chr1_hom_alt=True
    )
    r_bam, r_cram = _make_bam_and_cram(
        "rna", chr1_het_alt_frac=0.5, chr6_het_alt_frac=0.1, som_alt_frac=0.6, chr_y_reads=0, ebv_reads=6
    )
    return {
        "ref": ref_fa,
        "germline_vcf": germline_vcf,
        "somatic_vcf": somatic_vcf,
        "t_bam": t_bam,
        "t_cram": t_cram,
        "n_bam": n_bam,
        "n_cram": n_cram,
        "n_tin_bam": n_tin_bam,
        "n_swap_bam": n_swap_bam,
        "t_swap_bam": t_swap_bam,
        "r_bam": r_bam,
        "r_cram": r_cram,
    }


def test_align_profile_scan_bam_and_cram_parity_and_qc_alerts(tmp_path: Path):
    if detect_htslib_compile_flags() is None or shutil.which("samtools") is None:
        pytest.skip("htslib headers or samtools unavailable")
    scanner = ensure_align_profile_scan(build_dir=tmp_path / "native-bin")
    assert scanner is not None and scanner.is_file()

    fx = _build_synthetic_reference_and_alignments(tmp_path)

    # 1. Single-pass scan on BAMs
    rep_bam = scan_alignments_single_pass(
        fx["t_bam"],
        normal_align=fx["n_bam"],
        rna_align=fx["r_bam"],
        phased_germline_vcf=fx["germline_vcf"],
        somatic_vcf=fx["somatic_vcf"],
        bin_size_bp=1000,
        threads=2,
        scanner_binary=scanner,
    )
    assert rep_bam.schema == ALIGN_SCAN_SCHEMA
    assert rep_bam.io_mode == "htslib"
    assert not rep_bam.identity.swap_alert
    assert rep_bam.identity.tumor_normal_rate == pytest.approx(1.0)
    assert not rep_bam.tumor_in_normal.tin_alert
    assert rep_bam.tumor_in_normal.median_tin_fraction == pytest.approx(0.0)
    # Normal is XY (chrY depth ~6, chrX ~10), tumor lost chrY -> somatic chrY loss detected!
    assert rep_bam.karyotype.normal_inferred_sex == "XY"
    assert rep_bam.karyotype.tumor_inferred_sex == "XX"
    assert rep_bam.karyotype.somatic_chr_y_loss is True
    assert rep_bam.tumor_oncoviruses == {"EBV": 8}
    assert rep_bam.rna_oncoviruses == {"EBV": 6}

    # Check chr1 vs chr6 minor BAF (chr6 has LOH at ~0.10, chr1 diploid at ~0.50)
    by_region = {(b.chrom, b.start): b for b in rep_bam.bins}
    assert by_region[("chr1", 0)].minor_baf == pytest.approx(0.5, abs=0.05)
    assert by_region[("chr6", 0)].minor_baf == pytest.approx(0.1, abs=0.05)

    # Check somatic counts across tumor, normal, and RNA
    assert len(rep_bam.somatic_counts) == 4
    s0 = rep_bam.somatic_counts[0]
    assert s0.tumor_ref == 10 and s0.tumor_alt == 10
    assert s0.normal_ref == 20 and s0.normal_alt == 0
    assert s0.rna_alt == 12 and s0.rna_ref == 8

    # 2. Identical single-pass scan directly on CRAM v3.0 files!
    rep_cram = scan_alignments_single_pass(
        fx["t_cram"],
        normal_align=fx["n_cram"],
        rna_align=fx["r_cram"],
        reference_fasta=fx["ref"],
        phased_germline_vcf=fx["germline_vcf"],
        somatic_vcf=fx["somatic_vcf"],
        bin_size_bp=1000,
        threads=2,
        scanner_binary=scanner,
    )
    assert [(b.chrom, b.start, b.minor_baf) for b in rep_cram.bins] == [
        (b.chrom, b.start, b.minor_baf) for b in rep_bam.bins
    ]
    assert [(s.tumor_ref, s.tumor_alt, s.rna_alt) for s in rep_cram.somatic_counts] == [
        (s.tumor_ref, s.tumor_alt, s.rna_alt) for s in rep_bam.somatic_counts
    ]

    # 3. Tumor-in-Normal (TiN) leakage detection (normal has 10% VAF vs tumor 50% -> TiN = 0.20)
    rep_tin = scan_alignments_single_pass(
        fx["t_bam"],
        normal_align=fx["n_tin_bam"],
        somatic_vcf=fx["somatic_vcf"],
        bin_size_bp=1000,
        scanner_binary=scanner,
    )
    assert rep_tin.tumor_in_normal.tin_alert is True
    assert rep_tin.tumor_in_normal.median_tin_fraction == pytest.approx(0.20, abs=0.02)

    # 4. Sample swap detection (hom-ref normal vs hom-alt tumor at 6 chr1 sites)
    rep_swap = scan_alignments_single_pass(
        fx["t_swap_bam"],
        normal_align=fx["n_swap_bam"],
        phased_germline_vcf=fx["germline_vcf"],
        bin_size_bp=1000,
        scanner_binary=scanner,
    )
    assert rep_swap.identity.swap_alert is True
    assert rep_swap.identity.tumor_normal_rate < 0.5

    # 5. extract_depth_bins_from_idxstats_and_vcf seamlessly uses native scanner on CRAM
    bins_via_profiler = extract_depth_bins_from_idxstats_and_vcf(
        tumor_bam=fx["t_cram"],
        normal_bam=fx["n_cram"],
        phased_germline_vcf=fx["germline_vcf"],
        bin_size_bp=1000,
        reference_fasta=fx["ref"],
    )
    assert len(bins_via_profiler) == len(rep_cram.bins)

    # 6. Stdlib TSV + optional columnar Parquet export + clonality matrix from scan
    tsv_out = write_scan_tables_tsv(rep_cram, tmp_path / "tsv_out")
    assert tsv_out["depth_bins_tsv"].is_file()
    assert tsv_out["somatic_counts_tsv"].is_file()
    if importlib.util.find_spec("pyarrow") is not None:
        pq_out = write_scan_tables_parquet(rep_cram, tmp_path / "pq_out")
        assert pq_out["depth_bins_parquet"].is_file()
        assert pq_out["somatic_counts_parquet"].is_file()

    profile = run_unified_tumor_profile(
        rep_cram.bins,
        patient_id="PT01",
        config=TumorProfilerConfig(backend="python", run_clonality=False, min_segment_bins=1),
    )
    mat = build_clonality_matrix_from_scan(
        rep_cram,
        patient_id="PT01",
        sample_id="PT01_T",
        copy_number=profile.copy_number,
    )
    assert mat is not None and len(mat.rows) == 4


def test_cosmic_v34_uv_melanoma_positive_control_and_apobec_separation(tmp_path: Path):
    # Canonical pyrimidine normalization check (G>A at GGA -> reverse-complement T[C>T]C!)
    assert canonicalize_sbs96_channel("TCC", "C", "T") == "T[C>T]C"
    assert canonicalize_sbs96_channel("GGA", "G", "A") == "T[C>T]C"
    assert canonicalize_sbs96_channel("AAA", "A", "A") is None

    # Build a realistic UV-driven melanoma somatic VCF + reference FASTA matching COSMIC v3.4
    # SBS7a/SBS7b dipyrimidine peaks (T[C>T]C, T[C>T]A, T[C>T]T, C[C>T]C, C[C>T]T, C[C>T]A + CC>TT DBS1)
    motif = "AAATCCAAATCAATCTAAACCCAAACCTAAACCAAAACCCAAA"  # len 43
    chrom_seq = motif * 40
    ref_fa = tmp_path / "uv_ref.fa"
    ref_fa.write_text(f">chr1\n{chrom_seq}\n", encoding="utf-8")

    vcf = tmp_path / "uv_melanoma.vcf"
    lines = ["##fileformat=VCFv4.2", "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tTUMOR"]
    channel_counts = [(5, 32), (11, 18), (15, 14), (21, 16), (27, 11), (33, 9)]
    for off, n_rep in channel_counts:
        for rep in range(n_rep):
            pos1 = rep * len(motif) + off
            assert chrom_seq[pos1 - 1] == "C"
            lines.append(f"chr1\t{pos1}\t.\tC\tT\t60\tPASS\t.\tGT:AD:VAF\t0/1:15,15:0.50")
    for rep in range(15):
        pos_dbs = rep * len(motif) + 39
        assert chrom_seq[pos_dbs - 1 : pos_dbs + 1] == "CC"
        lines.append(f"chr1\t{pos_dbs}\t.\tCC\tTT\t60\tPASS\t.\tGT:AD:VAF\t0/1:15,15:0.50")
    vcf.write_text("\n".join(lines) + "\n", encoding="utf-8")

    counts_96, n_snvs, uv_dbs1 = extract_sbs96_spectrum_from_vcf(vcf, ref_fa)
    assert n_snvs == 100
    assert uv_dbs1 == 15
    sig_rep = decompose_mutational_signatures(counts_96, uv_dbs1_count=uv_dbs1)
    assert sig_rep.cosine_similarity >= 0.95
    top_names = {e.signature for e in sig_rep.exposures[:2]}
    assert top_names <= {"SBS7a", "SBS7b"}
    uv_frac = sum(e.fraction for e in sig_rep.exposures if e.signature in ("SBS7a", "SBS7b"))
    assert uv_frac >= 0.95

    # Verify APOBEC (SBS2 + SBS13) mixture separation via NNLS
    apobec_counts = {
        ch: round(500 * COSMIC_V34_SBS96["SBS2"][i] + 500 * COSMIC_V34_SBS96["SBS13"][i])
        for i, ch in enumerate(SBS96_CHANNELS)
    }
    apobec_rep = decompose_mutational_signatures(apobec_counts)
    assert apobec_rep.cosine_similarity >= 0.99
    assert {e.signature for e in apobec_rep.exposures[:2]} == {"SBS2", "SBS13"}

    # Callable-territory TMB & Ti/Tv check on the UV VCF
    vqc = compute_variant_qc_and_tmb(vcf, callable_genome_bp=10_000_000, callable_coding_bp=1_000_000)
    assert vqc.snv_count == 100
    assert vqc.median_vaf == pytest.approx(0.50)
    assert vqc.genome_tmb_per_mb == pytest.approx(10.0)


def test_cosmic_v34_real_colo829_melanoma_spectrum_recovers_uv_without_false_mmr():
    """Real-data positive control on COLO829's 41,428 somatic SNVs (PacBio HiFi WGS)."""
    colo829_counts_96 = {
        "A[C>A]A": 151, "A[C>A]C": 78, "A[C>A]G": 22, "A[C>A]T": 68,
        "C[C>A]A": 1967, "C[C>A]C": 272, "C[C>A]G": 306, "C[C>A]T": 818,
        "G[C>A]A": 89, "G[C>A]C": 40, "G[C>A]G": 13, "G[C>A]T": 64,
        "T[C>A]A": 198, "T[C>A]C": 162, "T[C>A]G": 25, "T[C>A]T": 257,
        "A[C>G]A": 75, "A[C>G]C": 47, "A[C>G]G": 20, "A[C>G]T": 57,
        "C[C>G]A": 56, "C[C>G]C": 44, "C[C>G]G": 32, "C[C>G]T": 51,
        "G[C>G]A": 18, "G[C>G]C": 35, "G[C>G]G": 10, "G[C>G]T": 27,
        "T[C>G]A": 96, "T[C>G]C": 64, "T[C>G]G": 17, "T[C>G]T": 186,
        "A[C>T]A": 171, "A[C>T]C": 839, "A[C>T]G": 126, "A[C>T]T": 369,
        "C[C>T]A": 2285, "C[C>T]C": 2980, "C[C>T]G": 461, "C[C>T]T": 2326,
        "G[C>T]A": 98, "G[C>T]C": 521, "G[C>T]G": 125, "G[C>T]T": 457,
        "T[C>T]A": 4766, "T[C>T]C": 8524, "T[C>T]G": 2186, "T[C>T]T": 3515,
        "A[T>A]A": 143, "A[T>A]C": 68, "A[T>A]G": 81, "A[T>A]T": 368,
        "C[T>A]A": 45, "C[T>A]C": 82, "C[T>A]G": 43, "C[T>A]T": 156,
        "G[T>A]A": 43, "G[T>A]C": 23, "G[T>A]G": 62, "G[T>A]T": 80,
        "T[T>A]A": 179, "T[T>A]C": 83, "T[T>A]G": 41, "T[T>A]T": 315,
        "A[T>C]A": 186, "A[T>C]C": 61, "A[T>C]G": 116, "A[T>C]T": 196,
        "C[T>C]A": 90, "C[T>C]C": 134, "C[T>C]G": 96, "C[T>C]T": 389,
        "G[T>C]A": 79, "G[T>C]C": 67, "G[T>C]G": 73, "G[T>C]T": 430,
        "T[T>C]A": 290, "T[T>C]C": 118, "T[T>C]G": 108, "T[T>C]T": 216,
        "A[T>G]A": 77, "A[T>G]C": 54, "A[T>G]G": 70, "A[T>G]T": 126,
        "C[T>G]A": 29, "C[T>G]C": 66, "C[T>G]G": 75, "C[T>G]T": 501,
        "G[T>G]A": 37, "G[T>G]C": 37, "G[T>G]G": 97, "G[T>G]T": 190,
        "T[T>G]A": 84, "T[T>G]C": 67, "T[T>G]G": 60, "T[T>G]T": 283,
    }
    rep = decompose_mutational_signatures(colo829_counts_96, uv_dbs1_count=533)
    assert rep.cosine_similarity >= 0.99
    sig_map = {e.signature: e.fraction for e in rep.exposures}
    assert sig_map.get("SBS7a", 0.0) >= 0.45
    assert sig_map.get("SBS7b", 0.0) >= 0.25
    assert sig_map.get("SBS38", 0.0) >= 0.10
    assert sig_map.get("SBS7a", 0.0) + sig_map.get("SBS7b", 0.0) + sig_map.get("SBS38", 0.0) >= 0.95
    assert "SBS44" not in sig_map
    assert "SBS2" not in sig_map


def test_hrd_scars_drivers_biallelic_and_persistent_gpu_context(tmp_path: Path):
    # High-scar HRD chromosome vs quiet diploid chromosome
    segs = (
        # chr1: 20Mb telomeric allelic imbalance + 25Mb interstitial LOH + 20Mb LST transition
        CopyNumberSegment("chr1", 0, 20_000_000, 0.2, 0.25, 20, 40, 3.0, 3, 2, 1, False, False, False),
        CopyNumberSegment("chr1", 20_000_000, 45_000_000, 0.0, 0.05, 25, 50, 2.0, 2, 2, 0, True, False, False),
        CopyNumberSegment("chr1", 45_000_000, 70_000_000, -0.5, 0.08, 25, 50, 1.0, 1, 1, 0, True, False, False),
        CopyNumberSegment("chr1", 70_000_000, 120_000_000, 0.0, 0.48, 50, 100, 2.0, 2, 1, 1, False, False, False),
        # chr15: B2M homozygous deletion
        CopyNumberSegment("chr15", 40_000_000, 50_000_000, -3.0, 0.0, 10, 0, 0.0, 0, 0, 0, True, True, False),
    )
    hrd = compute_hrd_scar_scores(segs)
    assert hrd.hrd_loh >= 2
    assert hrd.lst >= 3
    assert hrd.tai >= 1
    assert hrd.hrd_sum == hrd.hrd_loh + hrd.lst + hrd.tai

    drivers = annotate_drivers_and_biallelic(
        [
            {"gene": "BRAF", "chrom": "chr7", "pos": 140753336, "protein_change": "p.V600E", "consequence": "missense", "vaf": 0.45, "ccf": 1.0},
            {"gene": "TP53", "chrom": "chr1", "pos": 25_000_000, "protein_change": "p.R175*", "consequence": "nonsense", "vaf": 0.82, "ccf": 0.98},
            {"gene": "B2M", "chrom": "chr15", "pos": 44_715_000, "protein_change": "homdel", "consequence": "homdel", "vaf": 0.95},
            {"gene": "NOT_A_DRIVER", "chrom": "chr1", "pos": 1000, "protein_change": "p.A1V", "consequence": "missense"},
        ],
        segments=segs,
        gene_tpm={"BRAF": 42.0, "TP53": 12.5, "B2M": 1.2},
    )
    by_gene = {d.gene: d for d in drivers}
    assert "NOT_A_DRIVER" not in by_gene
    assert by_gene["BRAF"].hotspot_note is not None
    assert by_gene["TP53"].biallelic_inactivation is True
    assert by_gene["B2M"].biallelic_inactivation is True

    # Persistent single-context GPU/accelerator pipeline: loads model ONCE across two HLA policies!
    loads = [0]

    class _FakePredictor:
        def predict(self, peptides, alleles, verbose=0):
            return [
                {
                    "peptide": p,
                    "allele": a,
                    "presentation_score": 0.95 if ("A*01:01" in a and p.startswith("AE")) else 0.35,
                }
                for p in peptides
                for a in alleles
            ]

    def _loader():
        loads[0] += 1
        return _FakePredictor()

    bins = [
        DepthBin("chr1", i * 1_000_000, (i + 1) * 1_000_000, 60.0, 30.0, minor_baf=0.48, n_het_snps=10)
        for i in range(6)
    ] + [
        DepthBin("chr6", i * 1_000_000, (i + 1) * 1_000_000, 45.0, 30.0, minor_baf=0.10, n_het_snps=10)
        for i in range(28, 35)
    ]

    ctx = PersistentTumorRankingContext(backend="python", predictor_loader=_loader)
    profile, summary = ctx.run_profile_and_policies(
        bins,
        patient_id="COLO829",
        peptides=["AELLLLHGGAQL", "FIDSEPALV"],
        typed_alleles=("HLA-A*01:01", "HLA-B*08:01", "HLA-C*07:06"),
        hla_policies={
            "all-five": ("HLA-A*01:01", "HLA-B*08:01", "HLA-C*07:06"),
            "hla-loh": ("HLA-A*01:01", "HLA-B*08:01"),
        },
        config=TumorProfilerConfig(backend="python", run_clonality=False),
    )
    assert loads[0] == 1
    assert summary.model_load_count == 1
    assert set(summary.policy_results) == {"all-five", "hla-loh"}
    assert summary.policy_results["all-five"].top_predictions[0]["peptide"] == "AELLLLHGGAQL"

    # Unified Sample Report HTML (zero-JS) + YAML + CLI smoke
    sample_rep = build_sample_report(
        patient_id="COLO829",
        cancer_type="SKCM",
        tumor_profile=profile,
        cn_segments=segs,
        hrd=hrd,
        drivers=drivers,
        vaccine_candidates=[
            VaccineCandidateRow(
                rank=1,
                peptide="AELLLLHGGAQL",
                gene="BRAF",
                mutation="p.V600E",
                ccf=1.0,
                driver_status="hotspot",
                mutant_rna_reads=42,
                presenting_hla="HLA-A*01:01",
                hla_status="intact",
                presentation_score=0.95,
                self_proteome_distance=2,
            )
        ],
        rna_purity_estimate=0.88,
        run_report={
            "run_id": "colo829-r9",
            "wall_clock_s": 2100.0,
            "estimated_total_usd": 19.50,
            "bandwidth_and_stalls": [
                {
                    "stage_id": "call_phase_shard_00",
                    "gcs_read_mib_s": 420.5,
                    "gcs_write_mib_s": 310.0,
                    "mean_cpu_pct": 78.2,
                    "mean_gpu_pct": 64.5,
                    "estimated_io_stall_pct": 12.1,
                    "dominant_tier": "compute_bound",
                }
            ],
        },
    )
    html_str = render_sample_report_html(sample_rep)
    assert "<script" not in html_str.lower()
    assert "<svg" in html_str
    assert "COLO829" in html_str
    assert "AELLLLHGGAQL" in html_str
    assert "BRAF" in html_str
    assert "call_phase_shard_00" in html_str

    written = write_sample_report(sample_rep, tmp_path / "report_out")
    assert written["html"].is_file()
    doc = read_yaml(written["yaml"])
    assert doc["schema"] == SAMPLE_REPORT_SCHEMA

    # CLI `magnetar sample-report` smoke
    cli_out = tmp_path / "cli_report"
    rc = cli_main(["sample-report", "--patient", "COLO829", "--cancer-type", "SKCM", "-o", str(cli_out), "--json"])
    assert rc == 0
    assert (cli_out / "sample_report.html").is_file()
    assert (cli_out / "sample_report.yaml").is_file()
