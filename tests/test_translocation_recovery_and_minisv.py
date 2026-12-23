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

"""Tests for cross-shard translocation recovery and lh3/minisv SV truth benchmarking (#102)."""

from __future__ import annotations

import argparse
import gzip
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from examples.colo829 import benchmark as colo_bench
from examples.colo829 import launch_remote as colo_launch
from magnetar import (
    GLOBAL_STATS_SCHEMA,
    SV_BENCHMARK_SCHEMA,
    GlobalAlignmentStats,
    SubsetContractViolation,
    benchmark_sv_vcf_against_truth,
    build_minisv_tier_commands,
    compute_global_alignment_stats,
    discover_cross_shard_breakend_windows,
    extract_full_pileup_window_sidecar,
    format_sv_benchmark_markdown_table,
    is_cross_shard_interchromosomal_bnd,
    merge_sharded_and_translocation_sv_vcfs,
    merge_translocation_sidecar_bams,
    parse_sv_mate_chrom,
    save_global_stats,
)


def _write_indexed_bam(sam_text: str, out_bam: Path) -> Path:
    subprocess.run(["samtools", "view", "-bS", "-"], input=sam_text, text=True, stdout=out_bam.open("wb"), check=True)
    sorted_bam = out_bam.with_suffix(".sorted.bam")
    subprocess.run(["samtools", "sort", "-o", str(sorted_bam), str(out_bam)], check=True)
    sorted_bam.replace(out_bam)
    subprocess.run(["samtools", "index", str(out_bam)], check=True)
    return out_bam


def _write_ref_fa(path: Path) -> Path:
    seq = "ACGT" * 15_000  # 60 kb per contig
    path.write_text(f">chr1\n{seq}\n>chr2\n{seq}\n>chr3\n{seq}\n", encoding="utf-8")
    subprocess.run(["samtools", "faidx", str(path)], check=True)
    return path


@pytest.mark.skipif(shutil.which("samtools") is None, reason="samtools not installed")
def test_discover_and_extract_full_pileup_translocation_sidecar_both_shards(tmp_path: Path):
    ref_fa = _write_ref_fa(tmp_path / "ref.fa")
    hdr = "@HD\tVN:1.6\tSO:coordinate\n@SQ\tSN:chr1\tLN:60000\n@SQ\tSN:chr2\tLN:60000\n@SQ\tSN:chr3\tLN:60000\n"
    seq100 = "A" * 100
    qual100 = "I" * 100

    # Shard 00 (owns chr1, chr3): 4 primary split SA reads at chr1:25000 -> chr2:30000,
    # 6 non-split spanning reference reads at chr1:24950..25050 with HP tags,
    # 1 isolated single-read SA noise hit at chr1:55000 (< min_sa_reads=2),
    # 4 distant background reads at chr1:2000 (outside ±10 kb window).
    s0_lines = [hdr]
    for i in range(4):
        s0_lines.append(
            f"tx_read_{i}\t0\tchr1\t{25000 + i * 5}\t60\t50M50S\t*\t0\t0\t{seq100}\t{qual100}"
            f"\tSA:Z:chr2,{30000 + i * 5},+,50S50M,60,0;\tHP:i:1\tPS:i:1000\n"
        )
    for i in range(6):
        hp = 1 if i < 3 else 2
        s0_lines.append(
            f"span_chr1_{i}\t0\tchr1\t{24950 + i * 20}\t60\t100M\t*\t0\t0\t{seq100}\t{qual100}"
            f"\tHP:i:{hp}\tPS:i:1000\n"
        )
    s0_lines.append(
        f"noise_sa_0\t0\tchr1\t55000\t60\t50M50S\t*\t0\t0\t{seq100}\t{qual100}\tSA:Z:chr2,4000,+,50S50M,60,0;\n"
    )
    for i in range(4):
        s0_lines.append(f"bg_chr1_{i}\t0\tchr1\t{2000 + i * 50}\t60\t100M\t*\t0\t0\t{seq100}\t{qual100}\tHP:i:2\n")

    # Shard 01 (owns chr2): 4 SUPPLEMENTARY (0x800) split reads at chr2:30000 -> chr1:25000,
    # 6 non-split spanning reference reads at chr2:29950..30050 with HP tags,
    # 4 distant background reads at chr2:2000.
    s1_lines = [hdr]
    for i in range(4):
        s1_lines.append(
            f"tx_read_{i}\t2048\tchr2\t{30000 + i * 5}\t60\t50S50M\t*\t0\t0\t{seq100}\t{qual100}"
            f"\tSA:Z:chr1,{25000 + i * 5},+,50M50S,60,0;\tHP:i:1\tPS:i:5000\n"
        )
    for i in range(6):
        hp = 1 if i < 3 else 2
        s1_lines.append(
            f"span_chr2_{i}\t0\tchr2\t{29950 + i * 20}\t60\t100M\t*\t0\t0\t{seq100}\t{qual100}"
            f"\tHP:i:{hp}\tPS:i:5000\n"
        )
    for i in range(4):
        s1_lines.append(f"bg_chr2_{i}\t0\tchr2\t{2000 + i * 50}\t60\t100M\t*\t0\t0\t{seq100}\t{qual100}\tHP:i:1\n")

    s0_bam = _write_indexed_bam("".join(s0_lines), tmp_path / "tumor_shard_00.ht.bam")
    s1_bam = _write_indexed_bam("".join(s1_lines), tmp_path / "tumor_shard_01.ht.bam")

    g0 = compute_global_alignment_stats(s0_bam, sample_id="COLO829_s0", reference_fasta=ref_fa)
    g0_path = save_global_stats(g0, tmp_path / "global_stats_s0.json")
    g1 = compute_global_alignment_stats(s1_bam, sample_id="COLO829_s1", reference_fasta=ref_fa)
    g1_path = save_global_stats(g1, tmp_path / "global_stats_s1.json")

    c0, w0 = discover_cross_shard_breakend_windows(s0_bam, ["chr1", "chr3"], pad_bp=10_000, reference_fasta=ref_fa)
    c1, w1 = discover_cross_shard_breakend_windows(s1_bam, ["chr2"], pad_bp=10_000, reference_fasta=ref_fa)

    # Both primary shard (chr1) and supplementary 0x800 shard (chr2) discover their breakend!
    assert len(c0) == 1
    assert c0[0].chrom == "chr1"
    assert c0[0].mate_chrom == "chr2"
    assert c0[0].supporting_reads == 4
    # Breakend is at right clip (24999 + 50 = 25049), not read start 24999 (#133)
    assert w0 == (("chr1", 15049, 35065),)

    assert len(c1) == 1
    assert c1[0].chrom == "chr2"
    assert c1[0].mate_chrom == "chr1"
    assert c1[0].supporting_reads == 4
    assert w1 == (("chr2", 19999, 40015),)

    art0 = extract_full_pileup_window_sidecar(
        s0_bam, w0, tmp_path / "tumor_transloc_shard_00.bam",
        global_stats=g0_path, pad_bp=10_000, post_hiphase=True, reference_fasta=ref_fa,
    )
    art1 = extract_full_pileup_window_sidecar(
        s1_bam, w1, tmp_path / "tumor_transloc_shard_01.bam",
        global_stats=g1_path, pad_bp=10_000, post_hiphase=True, reference_fasta=ref_fa,
    )
    assert art0.read_count == 10  # 4 split SA + 6 non-split spanning reads (background & noise excluded!)
    assert art1.read_count == 10

    # Empty-window shard produces a valid non-empty header-only BAM + BAI
    empty_art = extract_full_pileup_window_sidecar(
        s0_bam, (), tmp_path / "tumor_transloc_shard_02.bam",
        global_stats=g0_path, pad_bp=10_000, post_hiphase=True, reference_fasta=ref_fa,
    )
    assert empty_art.read_count == 0
    assert empty_art.size_bytes > 0
    assert Path(f"{empty_art.path}.bai").stat().st_size > 0

    merged_bam, merged_reads = merge_translocation_sidecar_bams(
        [art0.path, art1.path, empty_art.path],
        tmp_path / "tumor_transloc_merged.bam",
        reference_fasta=ref_fa,
    )
    assert merged_reads == 20
    sam_out = subprocess.check_output(["samtools", "view", str(merged_bam)], text=True).splitlines()
    qnames = [line.split("\t")[0] for line in sam_out]
    assert sum(1 for q in qnames if q.startswith("span_chr1_")) == 6
    assert sum(1 for q in qnames if q.startswith("span_chr2_")) == 6
    assert sum(1 for q in qnames if q.startswith("tx_read_")) == 8
    assert not any(q.startswith(("bg_", "noise_")) for q in qnames)
    assert all("HP:i:" in line for line in sam_out)


def test_translocation_sidecar_enforces_subset_safety_contracts(tmp_path: Path):
    bam = tmp_path / "t.bam"
    bam.write_bytes(b"placeholder")
    gstats = GlobalAlignmentStats(
        schema=GLOBAL_STATS_SCHEMA,
        sample_id="S1",
        source_alignment=str(bam),
        total_reads=100,
        mapped_reads=98,
        unmapped_count=2,
        median_depth=30.0,
        per_contig_depth={"chr1": 30.0},
        contig_lengths={"chr1": 60_000},
    )

    with pytest.raises(SubsetContractViolation, match="pad_bp"):
        extract_full_pileup_window_sidecar(
            bam, [("chr1", 500, 1500)], tmp_path / "bad_pad.bam",
            global_stats=gstats, pad_bp=1000, post_hiphase=True,
        )
    with pytest.raises(SubsetContractViolation, match="post-HiPhase"):
        extract_full_pileup_window_sidecar(
            bam, [("chr1", 500, 1500)], tmp_path / "bad_hp.bam",
            global_stats=gstats, pad_bp=10_000, post_hiphase=False,
        )


def test_merge_sharded_and_translocation_sv_vcfs_keeps_cross_shard_bnds_and_mates(tmp_path: Path):
    vcf_hdr = (
        "##fileformat=VCFv4.2\n"
        "##contig=<ID=chr1,length=60000>\n"
        "##contig=<ID=chr2,length=60000>\n"
        "##contig=<ID=chr3,length=60000>\n"
        '##INFO=<ID=SVTYPE,Number=1,Type=String,Description="SV type">\n'
        '##INFO=<ID=END,Number=1,Type=Integer,Description="End">\n'
        '##INFO=<ID=MATEID,Number=1,Type=String,Description="Mate ID">\n'
        '##INFO=<ID=DV,Number=1,Type=Integer,Description="Variant reads">\n'
        '##INFO=<ID=DR,Number=1,Type=Integer,Description="Reference reads">\n'
        '##INFO=<ID=VAF,Number=1,Type=Float,Description="Variant allele fraction">\n'
        '##INFO=<ID=HP,Number=1,Type=Integer,Description="Haplotype">\n'
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n"
    )
    s0 = tmp_path / "sv_shard_00.vcf"
    s0.write_text(
        vcf_hdr
        + "chr1\t24800\tdel_chr1\tA\t<DEL>\t60\tPASS\tSVTYPE=DEL;END=25100;DV=15;DR=20\n"
        + "chr1\t10000\tsame_shard_a\tA\tA[chr3:12000[\t60\tPASS\tSVTYPE=BND;MATEID=same_shard_b;DV=10;DR=20\n"
        + "chr3\t12000\tsame_shard_b\tC\t]chr1:10000]C\t60\tPASS\tSVTYPE=BND;MATEID=same_shard_a;DV=10;DR=20\n",
        encoding="utf-8",
    )
    s1 = tmp_path / "sv_shard_01.vcf"
    s1.write_text(
        vcf_hdr + "chr2\t15000\tins_chr2\tG\t<INS>\t60\tPASS\tSVTYPE=INS;END=15001;DV=18;DR=22\n",
        encoding="utf-8",
    )
    transloc = tmp_path / "severus_transloc.vcf"
    transloc.write_text(
        vcf_hdr
        + "chr1\t24800\tdup_intra_del\tA\t<DEL>\t60\tPASS\tSVTYPE=DEL;END=25100;DV=15;DR=20\n"
        + "chr1\t10000\tdup_same_shard\tA\tA[chr3:12000[\t60\tPASS\tSVTYPE=BND;MATEID=dup_same_shard_b;DV=10;DR=20\n"
        + "chr1\t25000\tsv_bnd_1\tA\tA[chr2:30000[\t60\tPASS\tSVTYPE=BND;MATEID=sv_bnd_2;DV=12;DR=18;VAF=0.40;HP=1\n"
        + "chr2\t30000\tsv_bnd_2\tT\t]chr1:25000]T\t60\tPASS\tSVTYPE=BND;MATEID=sv_bnd_1;DV=11;DR=19;VAF=0.37;HP=1\n"
        + "chr1\t40000\tlowq_bnd\tA\tA[chr2:45000[\t10\tLOW_QUAL\tSVTYPE=BND;MATEID=lowq_bnd_2;DV=2;DR=30\n",
        encoding="utf-8",
    )

    shard_chrom_map = {"chr1": "shard_00", "chr3": "shard_00", "chr2": "shard_01"}
    assert parse_sv_mate_chrom("chr1", "A[chr2:30000[", "SVTYPE=BND") == ("chr2", 30000)
    # SMaHT 4-tech consensus encodes inter-chr BNDs as ALT=<BND> with bracket mate in INFO/END=...
    assert parse_sv_mate_chrom("chr7", "<BND>", "SVTYPE=BND;END=N[chr15:84141972[;CHR2=chr15") == ("chr15", 84141972)
    assert is_cross_shard_interchromosomal_bnd("chr1", "A[chr2:30000[", "SVTYPE=BND", shard_chrom_map) is True
    assert is_cross_shard_interchromosomal_bnd("chr1", "A[chr3:12000[", "SVTYPE=BND", shard_chrom_map) is False

    out_vcf = tmp_path / "sv.vcf.gz"
    stats = merge_sharded_and_translocation_sv_vcfs(
        [s0, s1], transloc, out_vcf, shard_chrom_map=shard_chrom_map, pass_only=True,
    )
    assert stats["intra_and_same_shard_records"] == 4
    assert stats["cross_shard_bnd_records"] == 2
    assert stats["total_merged_records"] == 6
    assert stats["mate_pairs_intact"] == 1
    assert out_vcf.is_file()

    with gzip.open(out_vcf, "rt", encoding="utf-8") as fh:
        body = [line.strip() for line in fh if not line.startswith("#")]
    ids = [line.split("\t")[2] for line in body]
    assert ids == [
        "sh00_same_shard_a",
        "sh00_del_chr1",
        "tx_sv_bnd_1",
        "sh01_ins_chr2",
        "tx_sv_bnd_2",
        "sh00_same_shard_b",
    ]
    bnd_line = next(line for line in body if "\ttx_sv_bnd_1\t" in line)
    assert "MATEID=tx_sv_bnd_2" in bnd_line and "DV=12" in bnd_line and "DR=18" in bnd_line and "VAF=0.40" in bnd_line and "HP=1" in bnd_line


def test_minisv_tier_plans_and_sv_truth_benchmark(tmp_path: Path):
    t1 = build_minisv_tier_commands(1, tumor_grch38_paf="t.paf", normal_grch38_paf="n.paf", out_prefix="colo829")
    assert t1.tier == 1 and not t1.requires_pangenome and not t1.requires_hifiasm
    assert t1.commands[0][:3] == ("k8", "minisv.js", "extract")

    t2 = build_minisv_tier_commands(
        2,
        tumor_grch38_paf="t.38.paf",
        normal_grch38_paf="n.38.paf",
        tumor_chm13_paf="t.13.paf",
        normal_chm13_paf="n.13.paf",
        tumor_pangenome_gaf="t.gaf",
        normal_pangenome_gaf="n.gaf",
        out_prefix="colo829",
    )
    assert t2.tier == 2 and t2.requires_pangenome and not t2.requires_hifiasm
    assert "t.gaf" in t2.commands[0]

    t3 = build_minisv_tier_commands(
        3,
        tumor_grch38_paf="t.38.paf",
        normal_grch38_paf="n.38.paf",
        tumor_chm13_paf="t.13.paf",
        normal_chm13_paf="n.13.paf",
        tumor_pangenome_gaf="t.gaf",
        normal_pangenome_gaf="n.gaf",
        tumor_self_paf="t.self.paf",
        normal_self_paf="n.self.paf",
        out_prefix="colo829",
    )
    assert t3.tier == 3 and t3.requires_hifiasm
    assert "t.self.paf" in t3.commands[0]

    with pytest.raises(ValueError, match="Tier 2 requires"):
        build_minisv_tier_commands(2, tumor_grch38_paf="t.paf", normal_grch38_paf="n.paf", out_prefix="x")

    hdr = "##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n"
    truth_vcf = tmp_path / "truth.vcf"
    truth_vcf.write_text(
        hdr
        + "chr1\t24800\tt1\tA\t<DEL>\t60\tPASS\tSVTYPE=DEL;END=25100\n"
        + "chr2\t15000\tt2\tG\t<INS>\t60\tPASS\tSVTYPE=INS;END=15001\n"
        + "chr1\t25000\tt3a\tA\tA[chr2:30000[\t60\tPASS\tSVTYPE=BND;MATEID=t3b\n"
        + "chr2\t30000\tt3b\tT\t]chr1:25000]T\t60\tPASS\tSVTYPE=BND;MATEID=t3a\n",
        encoding="utf-8",
    )
    sharded_only = tmp_path / "sharded_only.vcf"
    sharded_only.write_text(
        hdr
        + "chr1\t24810\tc1\tA\t<DEL>\t60\tPASS\tSVTYPE=DEL;END=25110\n"
        + "chr2\t15005\tc2\tG\t<INS>\t60\tPASS\tSVTYPE=INS;END=15006\n",
        encoding="utf-8",
    )
    recovered = tmp_path / "recovered.vcf"
    recovered.write_text(
        sharded_only.read_text(encoding="utf-8")
        + "chr1\t25020\tc3a\tA\tA[chr2:30010[\t60\tPASS\tSVTYPE=BND;MATEID=c3b\n"
        + "chr2\t30010\tc3b\tT\t]chr1:25020]T\t60\tPASS\tSVTYPE=BND;MATEID=c3a\n",
        encoding="utf-8",
    )

    r_base = benchmark_sv_vcf_against_truth(sharded_only, truth_vcf, method_name="ultra sharded (no sidecar)", wall_seconds=120.0)
    r_rec = benchmark_sv_vcf_against_truth(recovered, truth_vcf, method_name="ultra sharded + sidecar", wall_seconds=126.0)
    assert r_base.schema == SV_BENCHMARK_SCHEMA
    assert r_base.truth_total == 3  # reciprocal BND pair counted as 1 canonical inter-chr event
    assert r_base.interchr_bnd_recall == 0.0
    assert r_rec.interchr_bnd_recall == 1.0
    assert r_rec.f1 == 1.0

    md = format_sv_benchmark_markdown_table([r_base, r_rec])
    assert "ultra sharded + sidecar" in md and "1.0000 (1/1)" in md


def test_colo829_recover_translocations_opt_in_wiring(tmp_path: Path):
    base_args = argparse.Namespace(
        mode="plan",
        pipeline_profile="ultra",
        accelerator="auto",
        preferred_gpu="G4",
        project="proj",
        zone="us-east1-b",
        subnet="sub",
        storage="gs://bucket/prefix",
        image="ubuntu:24.04",
        wgs_format="bam",
        recover_translocations=False,
    )
    roles = colo_bench.ultra_roles(2)
    spec_default = colo_bench.build(tmp_path, roles, base_args, {"run_id": "test"})
    cp0_default = next(s for s in spec_default.stages if s.stage_id == "call_phase_shard_00")
    assert "tumor_transloc_shard_00.bam" not in cp0_default.outputs

    opt_in_args = argparse.Namespace(**{**vars(base_args), "recover_translocations": True})
    spec_opt = colo_bench.build(tmp_path, roles, opt_in_args, {"run_id": "test"})
    cp0_opt = next(s for s in spec_opt.stages if s.stage_id == "call_phase_shard_00")
    rank_opt = next(s for s in spec_opt.stages if s.stage_id == "rank_unified")
    assert "tumor_transloc_shard_00.bam" in cp0_opt.outputs
    assert "normal_transloc_shard_00.bam" in cp0_opt.outputs
    assert "tumor_global_stats_shard_00.json" in cp0_opt.outputs
    assert "normal_global_stats_shard_00.json" in cp0_opt.outputs
    assert "tumor_transloc_shard_00.bam" in rank_opt.inputs
    cmap = json.loads(rank_opt.params["shard_chrom_map_json"])
    assert "chr1" in cmap and "chr2" in cmap

    launch_args = colo_launch.build_parser().parse_args([
        "--project", "p", "--subnet", "s", "--storage", "gs://b/p",
        "--pipeline-profile", "ultra", "--recover-translocations",
    ])
    cmd = colo_launch.build_colo829_workflow_command(launch_args)
    assert "--recover-translocations" in cmd


def test_sv_truth_benchmark_handles_valle_inclan_unprefixed_bnds_and_severus_mate_id(tmp_path: Path):
    """Real COLO829 regression: Valle-Inclan unprefixed paired-BND truth vs chr-prefixed Severus MATE_ID."""
    hdr = "##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n"
    truth = tmp_path / "valle_inclan.vcf"
    truth.write_text(
        hdr
        + "X\t34041661\ttruth_del_1\tC\tC[X:34044588[\t.\tPASS\tSVLEN=2927;SVTYPE=DEL\n"
        + "X\t34044588\ttruth_del_2\tG\t]X:34041661]C\t.\tPASS\tSVLEN=2927;SVTYPE=DEL\n"
        + "15\t23440461\ttruth_bnd_1\tT\t[20:38645825[C\t.\tPASS\tSVLEN=0;SVTYPE=BND\n"
        + "20\t38645825\ttruth_bnd_2\tC\t[15:23440461[C\t.\tPASS\tSVLEN=0;SVTYPE=BND\n",
        encoding="utf-8",
    )
    severus = tmp_path / "severus.vcf"
    severus.write_text(
        hdr
        + "chrX\t34041665\tsev_del\tN\t<DEL>\t60\tPASS\tSVTYPE=DEL;END=34044590\n"
        + "chr15\t23440470\tsev_bnd_1\tN\t[chr20:38645820[N\t60\tPASS\tSVTYPE=BND;MATE_ID=sev_bnd_2\n"
        + "chr20\t38645820\tsev_bnd_2\tN\t[chr15:23440470[N\t60\tPASS\tSVTYPE=BND;MATE_ID=sev_bnd_1\n",
        encoding="utf-8",
    )
    res = benchmark_sv_vcf_against_truth(severus, truth, method_name="Severus 1.7")
    assert res.truth_total == 2
    assert res.called_total == 2
    assert res.tp == 2
    assert res.f1 == 1.0
    assert res.interchr_bnd_recall == 1.0

    # Also verify Severus MATE_ID= (underscore) is counted intact by merge_sharded_and_translocation_sv_vcfs
    merged = tmp_path / "merged.vcf"
    stats = merge_sharded_and_translocation_sv_vcfs(
        [], severus, merged, shard_chrom_map={"chr15": "shard_04", "chr20": "shard_02"},
    )
    assert stats["cross_shard_bnd_records"] == 2
    assert stats["mate_pairs_intact"] == 1

