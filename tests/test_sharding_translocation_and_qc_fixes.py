"""Regression tests for Astra Batch 4 fixes (#132, #133, #134, #156, #157, #173)."""

from __future__ import annotations

import gzip
import importlib.util
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from magnetar.assemble import rollup_oarfish_quant_to_gene_tsv
from magnetar.read_router import compute_global_alignment_stats, load_global_stats, save_global_stats
from magnetar.translocation_recovery import (
    discover_cross_shard_breakend_windows,
    infer_local_breakend_positions,
    merge_sharded_and_translocation_sv_vcfs,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_colo829_module(name: str):
    mod_path = REPO_ROOT / "examples" / "colo829" / f"{name}.py"
    colo_dir = str(mod_path.parent)
    if colo_dir not in sys.path:
        sys.path.insert(0, colo_dir)
    spec = importlib.util.spec_from_file_location(f"colo829_{name}_b4", mod_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _sam_to_indexed_bam(sam_text: str, out_bam: Path) -> Path:
    sam_p = out_bam.with_suffix(".sam")
    sam_p.write_text(sam_text, encoding="utf-8")
    subprocess.run(["samtools", "sort", "-o", str(out_bam), str(sam_p)], check=True)
    subprocess.run(["samtools", "index", str(out_bam)], check=True)
    sam_p.unlink(missing_ok=True)
    return out_bam


@pytest.mark.skipif(not shutil.which("samtools"), reason="requires samtools")
def test_chr_shard_reconciliation_accounts_for_all_classes_and_catches_missing_chrom(tmp_path: Path):
    """#132: Whole-chromosome sharding reconciles primary, split, chrM, viral, decoy, and unmapped reads."""
    worker = _load_colo829_module("worker")
    seq50 = "A" * 50
    q50 = "I" * 50
    sam = "\n".join([
        "@HD\tVN:1.6\tSO:coordinate",
        "@SQ\tSN:chr1\tLN:5000",
        "@SQ\tSN:chr2\tLN:5000",
        "@SQ\tSN:chrM\tLN:16569",
        "@SQ\tSN:HPV16\tLN:7906",
        # 2 primary mapped reads on chr1 + 1 supplementary segment on chr1 (must NOT inflate primary count!)
        f"r1\t0\tchr1\t100\t60\t50M\t*\t0\t0\t{seq50}\t{q50}",
        f"r1\t2048\tchr1\t900\t60\t50M\t*\t0\t0\t{seq50}\t{q50}",
        f"r2\t0\tchr1\t200\t60\t50M\t*\t0\t0\t{seq50}\t{q50}",
        # 1 primary mapped read on chr2
        f"r3\t0\tchr2\t300\t60\t50M\t*\t0\t0\t{seq50}\t{q50}",
        # 1 chrM read, 1 viral read, 1 unmapped read -> explicitly accounted as excluded!
        f"r4\t0\tchrM\t50\t60\t50M\t*\t0\t0\t{seq50}\t{q50}",
        f"r5\t0\tHPV16\t50\t60\t50M\t*\t0\t0\t{seq50}\t{q50}",
        f"r6\t4\t*\t0\t0\t*\t*\t0\t0\t{seq50}\t{q50}",
    ]) + "\n"
    src_bam = _sam_to_indexed_bam(sam, tmp_path / "source.bam")
    sh0 = tmp_path / "sh0.bam"
    sh1 = tmp_path / "sh1.bam"
    subprocess.run(["samtools", "view", "-b", "-o", str(sh0), str(src_bam), "chr1"], check=True)
    subprocess.run(["samtools", "index", str(sh0)], check=True)
    subprocess.run(["samtools", "view", "-b", "-o", str(sh1), str(src_bam), "chr2"], check=True)
    subprocess.run(["samtools", "index", str(sh1)], check=True)

    emit_shards = [("shard_00", [("chr1", 0, 5000)]), ("shard_01", [("chr2", 0, 5000)])]
    rec = worker.reconcile_chr_shard_alignments(
        [src_bam],
        {"shard_00": sh0, "shard_01": sh1},
        emit_shards,
        expected_input_primary=6,
    )
    assert rec["reconciled"] is True
    assert rec["input_primary_total"] == 6
    assert rec["shard_primary_counts"] == {"shard_00": 2, "shard_01": 1}
    assert rec["excluded_unmapped_primary"] == 1
    assert rec["excluded_noncanonical_primary"] == 2
    assert rec["excluded_noncanonical_by_contig"] == {"HPV16": 1, "chrM": 1}

    # Missing chromosome / empty shard when source had chr2 reads MUST fail loudly
    empty_sh1 = _sam_to_indexed_bam(
        "@HD\tVN:1.6\tSO:coordinate\n@SQ\tSN:chr1\tLN:5000\n@SQ\tSN:chr2\tLN:5000\n",
        tmp_path / "empty_sh1.bam",
    )
    with pytest.raises(ValueError, match="Whole-chromosome shard reconciliation mismatch"):
        worker.reconcile_chr_shard_alignments(
            [src_bam],
            {"shard_00": sh0, "shard_01": empty_sh1},
            emit_shards,
            expected_input_primary=6,
        )

    # Overlapping shard ownership MUST fail loudly
    with pytest.raises(ValueError, match="Overlapping chromosome shard ownership"):
        worker.reconcile_chr_shard_alignments(
            [src_bam],
            {"shard_00": sh0, "shard_01": sh1},
            [("shard_00", [("chr1", 0, 5000)]), ("shard_01", [("chr1", 0, 5000)])],
            expected_input_primary=6,
        )


@pytest.mark.skipif(not shutil.which("samtools"), reason="requires samtools")
def test_translocation_windows_anchor_at_clipped_breakend_not_read_start(tmp_path: Path):
    """#133: Long HiFi split reads ending at chr1:20000 cluster at 20000 even with widely separated starts."""
    # Exact Astra reproduction: read1 starts 501 (19500M100S), read2 starts 1001 (19000M100S) -> both end at 20000!
    assert infer_local_breakend_positions(500, 0, "19500M100S") == (20000,)
    assert infer_local_breakend_positions(1000, 0, "19000M100S") == (20000,)
    # Leading-clipped read on mate side anchors at left end
    assert infer_local_breakend_positions(30000, 0, "100S15000M") == (30000,)
    # Double-clipped segment with mate query coordinates picks exact strand-aware breakend
    assert infer_local_breakend_positions(
        5000, 16, "50S1000M50S", mate_strand="+", mate_cigar="1050S500M"
    ) == (5000,)

    # Real samtools BAM with starts > 6 kb apart (1001 vs 8001) both ending at 20000!
    seq_a = "A" * 19100
    q_a = "I" * 19100
    seq_b = "A" * 12100
    q_b = "I" * 12100
    sam = "\n".join([
        "@HD\tVN:1.6\tSO:coordinate",
        "@SQ\tSN:chr1\tLN:50000",
        "@SQ\tSN:chr2\tLN:50000",
        f"rd1\t0\tchr1\t1001\t60\t19000M100S\t*\t0\t0\t{seq_a}\t{q_a}\tSA:Z:chr2,5000,+,19000S100M,60,0;",
        f"rd2\t0\tchr1\t8001\t60\t12000M100S\t*\t0\t0\t{seq_b}\t{q_b}\tSA:Z:chr2,5000,+,12000S100M,60,0;",
    ]) + "\n"
    bam = _sam_to_indexed_bam(sam, tmp_path / "split.bam")
    clusters, windows = discover_cross_shard_breakend_windows(bam, ["chr1"], min_sa_reads=2, pad_bp=10_000)
    assert len(clusters) == 1
    assert clusters[0].start == 20000
    assert windows == (("chr1", 10000, 30001),)


def test_sv_merge_rejects_missing_shard_orphans_nonreciprocal_and_sample_mismatch(tmp_path: Path):
    """#134: SV merge requires complete inputs, matching samples, namespaces IDs, and enforces reciprocal BND mates."""
    hdr = (
        "##fileformat=VCFv4.2\n"
        "##contig=<ID=chr1,length=50000>\n"
        "##contig=<ID=chr2,length=50000>\n"
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tTUMOR\tNORMAL\n"
    )
    sh0 = tmp_path / "sv_shard_00.vcf"
    sh1 = tmp_path / "sv_shard_01.vcf"
    sh0.write_text(hdr + "chr1\t1000\tSeverus_0\tA\t<DEL>\t50\tPASS\tSVTYPE=DEL;END=1500\tGT\t0/1\t0/0\n")
    sh1.write_text(hdr + "chr2\t2000\tSeverus_0\tC\t<DEL>\t50\tPASS\tSVTYPE=DEL;END=2500\tGT\t0/1\t0/0\n")
    smap = {"chr1": "shard_00", "chr2": "shard_01"}

    # 1. Missing shard fails loudly
    with pytest.raises(FileNotFoundError, match="Missing expected shard SV VCF"):
        merge_sharded_and_translocation_sv_vcfs([sh0, tmp_path / "missing.vcf"], None, tmp_path / "o1.vcf", shard_chrom_map=smap)

    # 2. Orphan BND mate fails loudly (exact Astra reproduction)
    orphan = tmp_path / "orphan.vcf"
    orphan.write_text(
        hdr + "chr1\t5000\te1\tA\tA]chr2:8000]\t50\tPASS\tSVTYPE=BND;MATE_ID=e2\tGT\t0/1\t0/0\n"
    )
    with pytest.raises(ValueError, match="orphan/non-reciprocal"):
        merge_sharded_and_translocation_sv_vcfs([sh0, sh1], orphan, tmp_path / "o2.vcf", shard_chrom_map=smap)

    # 3. Non-reciprocal mate (e1->e2, e2->e3, e3->e2) fails loudly
    nonrecip = tmp_path / "nonrecip.vcf"
    nonrecip.write_text(
        hdr
        + "chr1\t5000\te1\tA\tA]chr2:8000]\t50\tPASS\tSVTYPE=BND;MATEID=e2\tGT\t0/1\t0/0\n"
        + "chr2\t8000\te2\tG\tG]chr1:9000]\t50\tPASS\tSVTYPE=BND;MATEID=e3\tGT\t0/1\t0/0\n"
        + "chr1\t9000\te3\tT\tT]chr2:8000]\t50\tPASS\tSVTYPE=BND;MATEID=e2\tGT\t0/1\t0/0\n"
    )
    with pytest.raises(ValueError, match="non_reciprocal"):
        merge_sharded_and_translocation_sv_vcfs([sh0, sh1], nonrecip, tmp_path / "o3.vcf", shard_chrom_map=smap)

    # 4. Reversed sample column order fails loudly
    sh_bad_samples = tmp_path / "sv_bad_samples.vcf"
    sh_bad_samples.write_text(
        hdr.replace("TUMOR\tNORMAL", "NORMAL\tTUMOR")
        + "chr2\t2000\tSeverus_0\tC\t<DEL>\t50\tPASS\tSVTYPE=DEL;END=2500\tGT\t0/0\t0/1\n"
    )
    with pytest.raises(ValueError, match="Incompatible sample columns"):
        merge_sharded_and_translocation_sv_vcfs([sh0, sh_bad_samples], None, tmp_path / "o4.vcf", shard_chrom_map=smap)

    # 5. Valid reciprocal cross-shard BND + legitimate single breakend + duplicate shard IDs merge cleanly!
    valid_tx = tmp_path / "valid_tx.vcf"
    valid_tx.write_text(
        hdr
        + "chr1\t5000\tSeverus_0\tA\tA]chr2:8000]\t50\tPASS\tSVTYPE=BND;MATEID=Severus_1\tGT\t0/1\t0/0\n"
        + "chr2\t8000\tSeverus_1\tG\tG]chr1:5000]\t50\tPASS\tSVTYPE=BND;MATEID=Severus_0\tGT\t0/1\t0/0\n"
        + "chr1\t9500\tSeverus_sb\tC\t.C\t50\tPASS\tSVTYPE=BND\tGT\t0/1\t0/0\n"
    )
    out_ok = tmp_path / "merged_ok.vcf"
    stats = merge_sharded_and_translocation_sv_vcfs([sh0, sh1], valid_tx, out_ok, shard_chrom_map=smap, require_transloc_vcf=True)
    assert stats["intra_and_same_shard_records"] == 2
    assert stats["cross_shard_bnd_records"] == 3
    assert stats["single_breakend_records"] == 1
    assert stats["mate_pairs_intact"] == 1
    assert stats["cross_shard_bnd_scope"] == "recovered"
    rows = [ln.split("\t") for ln in out_ok.read_text().splitlines() if not ln.startswith("#")]
    ids = [r[2] for r in rows]
    assert len(ids) == len(set(ids)) == 5  # namespaced IDs eliminate Severus_0 collisions!


@pytest.mark.skipif(not shutil.which("samtools"), reason="requires samtools")
def test_global_alignment_stats_measures_primary_reads_and_aligned_bases(tmp_path: Path):
    """#156: Distinguish primary reads from supplementary segments and measure actual aligned bases (no 15 kb bias)."""
    # 1 primary read (200M spliced across 500N = 200 aligned bp) + 2 supplementary segments (each 100M) on 1000 bp contig
    seq200 = "A" * 200
    q200 = "I" * 200
    seq100 = "A" * 100
    q100 = "I" * 100
    sam = "\n".join([
        "@HD\tVN:1.6\tSO:coordinate",
        "@SQ\tSN:chr1\tLN:1000",
        "@SQ\tSN:chr2\tLN:1000",  # unsampled contig with 0 reads
        f"rna_1\t0\tchr1\t10\t60\t100M500N100M\t*\t0\t0\t{seq200}\t{q200}",
        f"rna_1\t2048\tchr1\t10\t60\t100M\t*\t0\t0\t{seq100}\t{q100}",
        f"rna_1\t2048\tchr1\t700\t60\t100M\t*\t0\t0\t{seq100}\t{q100}",
    ]) + "\n"
    bam = _sam_to_indexed_bam(sam, tmp_path / "rna_short.bam")
    st = compute_global_alignment_stats(bam, sample_id="RNA_S1", scope="whole_sample")
    assert st.primary_reads == 1
    assert st.mapped_primary_reads == 1
    assert st.supplementary_segments == 2
    assert st.mapped_aligned_bases == 200
    assert st.measured_mean_read_length_bp == pytest.approx(200.0)
    assert st.per_contig_depth["chr1"] == pytest.approx(0.2)  # 200 / 1000, NOT 3 * 15000 / 1000 = 45x!
    assert st.contigs_evaluated == ("chr1",)
    assert st.depth_basis == "aligned_bases_primary"
    # Round-trip save/load preserves all new provenance fields
    saved = save_global_stats(st, tmp_path / "g.json")
    loaded = load_global_stats(saved)
    assert loaded == st


def test_oarfish_rollup_rejects_unmapped_nonfinite_and_preserves_par_y_and_symbolless_genes(tmp_path: Path):
    """#157: Reject partially unmapped/nonfinite Oarfish counts and preserve _PAR_Y + symbolless known genes."""
    tx_map = {
        "ENST000001.1": ("ENSG000001.1", "BRAF"),
        "ENST000002.1_PAR_Y": ("ENSG000002.1_PAR_Y", "CSF2RA"),
        "ENST000003.1": ("ENSG000003.1", ""),  # valid known gene without symbol
    }

    # 1. Mixed known + unknown positive reads MUST fail loudly (never publish 990k TPM for unknown transcript!)
    q_bad = tmp_path / "mixed.quant"
    q_bad.write_text("tname\tlen\tnum_reads\nENST000001.1\t1000\t1\nUNKNOWN_TX_99\t1000\t99\n")
    with pytest.raises(ValueError, match="unmapped transcript"):
        rollup_oarfish_quant_to_gene_tsv(q_bad, tmp_path / "out_bad.tsv", transcript_to_gene=tx_map)

    # 2. Non-finite count fails loudly
    q_nan = tmp_path / "nan.quant"
    q_nan.write_text("tname\tlen\tnum_reads\nENST000001.1\t1000\tNaN\n")
    with pytest.raises(ValueError, match="non-finite"):
        rollup_oarfish_quant_to_gene_tsv(q_nan, tmp_path / "out_nan.tsv", transcript_to_gene=tx_map)

    # 3. Zero total reads fails loudly
    q_zero = tmp_path / "zero.quant"
    q_zero.write_text("tname\tlen\tnum_reads\nENST000001.1\t1000\t0\n")
    with pytest.raises(ValueError, match="No positive mapped transcript counts"):
        rollup_oarfish_quant_to_gene_tsv(q_zero, tmp_path / "out_zero.tsv", transcript_to_gene=tx_map)

    # 4. Valid mix: versioned, _PAR_Y, symbolless known gene, and zero-read unknown transcript passes cleanly!
    q_ok = tmp_path / "ok.quant"
    q_ok.write_text(
        "tname\tlen\tnum_reads\n"
        "ENST000001.1\t1000\t50\n"
        "ENST000002.1_PAR_Y\t1000\t30\n"
        "ENST000003.1\t1000\t20\n"
        "UNKNOWN_ZERO\t1000\t0\n"
    )
    out_tsv = tmp_path / "expression.tsv"
    summary = rollup_oarfish_quant_to_gene_tsv(q_ok, out_tsv, transcript_to_gene=tx_map)
    assert summary["genes_expressed"] == 3
    assert summary["symbolless_genes_expressed"] == 1
    assert summary["unmapped_zero_read_transcripts"] == 1
    lines = [ln.split("\t") for ln in out_tsv.read_text().splitlines()[1:]]
    by_gid = {r[0]: (r[1], float(r[2])) for r in lines}
    assert by_gid["ENSG000001"] == ("BRAF", pytest.approx(500_000.0))
    assert by_gid["ENSG000002_PAR_Y"] == ("CSF2RA", pytest.approx(300_000.0))
    assert by_gid["ENSG000003"] == ("", pytest.approx(200_000.0))


def test_production_ultra_gather_and_plan_time_translocation_resolution(tmp_path: Path, monkeypatch):
    """#173: Resolve recover_translocations once at plan time and fail loudly on missing recovery sidecars."""
    bench = _load_colo829_module("benchmark")
    worker = _load_colo829_module("worker")

    # Plan with recover_translocations=True publishes separate tumor/normal global stats & translocation-recovery.json
    args = SimpleNamespace(
        mode="plan",
        pipeline_profile="ultra",
        accelerator="auto",
        preferred_gpu="G4",
        project="demo-proj",
        zone="us-east1-b",
        subnet="priv-sub",
        storage="gs://demo-bucket/prefix",
        h100_subnet="central-sub",
        g4_provisioning="flex_start",
        h100_provisioning="flex_start",
        colocate_dna_region=False,
        gpu_align=False,
        wgs_format="bam",
        recover_translocations=True,
        overlap_hiphase=True,
        internal_ssh=True,
        image="ubuntu:24.04",
    )
    spec = bench.build(tmp_path, bench.ultra_roles(2), args, {"run_id": "b4-plan"})
    smap = {s.stage_id: s for s in spec.stages}
    sh0_outs = set(smap["call_phase_shard_00"].outputs.values())
    assert "tumor_global_stats_shard_00.json" in sh0_outs
    assert "normal_global_stats_shard_00.json" in sh0_outs
    assert "global_stats_shard_00.json" not in sh0_outs
    assert "translocation-recovery.json" in set(smap["rank_unified"].outputs.values())

    # Production gather_ultra_sv_and_translocations fails loudly when recovery enabled but sidecars missing!
    work = tmp_path / "gather_fail"
    out = tmp_path / "gather_out"
    work.mkdir()
    out.mkdir()
    monkeypatch.chdir(work)
    (work / "sv_shard_00.vcf.gz").write_bytes(
        gzip.compress(b"##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n")
    )
    with pytest.raises(FileNotFoundError, match="requires paired sidecar BAMs"):
        worker.gather_ultra_sv_and_translocations(out, cpus=2, recover_translocations=True)
