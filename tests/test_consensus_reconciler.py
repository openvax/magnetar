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

"""Tests for pure-Python cross-modality somatic SNV/indel and SV consensus reconciliation."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

from magnetar import (
    assemble_vaxrank_inputs,
    classify_assay_platform,
    normalize_allele,
    reconcile_somatic_vcfs,
    reconcile_sv_vcfs,
)
from magnetar.cli import main as cli_main


def _vcf_text(*lines: str) -> str:
    return "\n".join(lines) + "\n"


def test_allele_normalization_and_platform_classification():
    assert normalize_allele("chr1", 100, "ACG", "ATG") == ("chr1", 101, "C", "T")
    assert normalize_allele("chr7", 500, "GAA", "GA") == ("chr7", 500, "GA", "G")
    assert normalize_allele("chr9", 1000, "N", "<DEL>") == ("chr9", 1000, "N", "<DEL>")
    assert classify_assay_platform("ILMN_WES") == "illumina"
    assert classify_assay_platform("PB_HIFI_WGS") == "pacbio"
    assert classify_assay_platform("ONT_PROMETHION") == "ont"
    assert classify_assay_platform("SEVERUS_SV") == "longread"


def test_reconcile_somatic_vcfs_across_four_igi_modalities(tmp_path):
    # 1. Illumina WES (Mutect2 format): shared BRAF V600E (untrimmed representation!) + deep low-VAF subclone
    ilmn_wes = tmp_path / "ilmn_wes.mutect2.vcf"
    ilmn_wes.write_text(
        _vcf_text(
            "##fileformat=VCFv4.2",
            "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tPT1_TUMOR\tPT1_NORMAL",
            "chr7\t140753335\t.\tCAC\tCTC\t.\tPASS\t.\tGT:AD:AF:DP\t0/1:70,30:0.30:100\t0/0:80,0:0.0:80",
            "chr1\t2000\t.\tG\tA\t.\tPASS\t.\tGT:AD:AF:DP\t0/1:141,9:0.06:150\t0/0:120,0:0.0:120",
        ),
        encoding="utf-8",
    )

    # 2. Illumina WGS (Strelka2 format: NORMAL col 0, TUMOR col 1, AU/CU/GU/TU counts)
    ilmn_wgs = tmp_path / "ilmn_wgs.strelka2.vcf"
    ilmn_wgs.write_text(
        _vcf_text(
            "##fileformat=VCFv4.2",
            "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tNORMAL\tTUMOR",
            "chr7\t140753336\t.\tA\tT\t.\tPASS\t.\tDP:AU:CU:GU:TU\t40:40,40:0,0:0,0:0,0\t50:35,35:0,0:0,0:15,15",
            "chr12\t25245350\t.\tC\tA\t.\tPASS\t.\tDP:AU:CU:GU:TU\t40:0,0:40,40:0,0:0,0\t40:10,10:30,30:0,0:0,0",
        ),
        encoding="utf-8",
    )

    # 3. PacBio HiFi WGS (DeepSomatic gzipped VCF): shared BRAF + dark-region LR-only call
    pb_wgs = tmp_path / "pb_wgs.deepsomatic.vcf.gz"
    with gzip.open(pb_wgs, "wt", encoding="utf-8") as oh:
        oh.write(
            _vcf_text(
                "##fileformat=VCFv4.2",
                "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tPT1_PB_TUMOR",
                "chr7\t140753336\t.\tA\tT\t42.0\tPASS\t.\tGT:DP:AD:VAF\t0/1:40:28,12:0.30",
                "chr22\t19000100\t.\tG\tT\t35.0\tPASS\t.\tGT:DP:AD:VAF\t0/1:32:22,10:0.3125",
            )
        )

    # 4. ONT WGS (ClairS VCF): shared BRAF + filtered LowQual call that should be dropped
    ont_wgs = tmp_path / "ont_wgs.clairs.vcf"
    ont_wgs.write_text(
        _vcf_text(
            "##fileformat=VCFv4.2",
            "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tPT1_ONT",
            "chr7\t140753336\t.\tA\tT\t28.5\tPASS\t.\tGT:AF:DP\t0/1:0.28:36",
            "chr2\t500\t.\tC\tT\t5.0\tLowQual\t.\tGT:AF:DP\t0/1:0.05:20",
        ),
        encoding="utf-8",
    )

    out_vcf = tmp_path / "PT1.consensus.somatic_snv_indel.vcf"
    summary = reconcile_somatic_vcfs(
        {
            "ILMN_WES": ilmn_wes,
            "ILMN_WGS": ilmn_wgs,
            "PB_WGS": pb_wgs,
            "ONT_WGS": ont_wgs,
        },
        out_vcf,
        sample="PT1",
    )
    assert summary.total_variants == 4
    assert summary.multi_platform_variants == 1
    assert summary.multi_assay_variants == 1
    assert summary.single_lr_variants == 1
    assert summary.single_sr_variants == 2
    assert summary.tier_counts == {
        "MULTI_PLATFORM": 1,
        "SINGLE_ASSAY": 1,
        "SINGLE_LR": 1,
        "SINGLE_SR_DEEP": 1,
    }

    records = [line for line in out_vcf.read_text(encoding="utf-8").splitlines() if not line.startswith("#")]
    assert len(records) == 4
    by_key = {(r.split("\t")[0], int(r.split("\t")[1]), r.split("\t")[3], r.split("\t")[4]): r for r in records}

    # BRAF V600E normalized across all 4 assays (3 distinct platforms: illumina, pacbio, ont)
    braf_info = by_key[("chr7", 140753336, "A", "T")].split("\t")[7]
    assert "ASSAY_SUPPORT=ILMN_WES,ILMN_WGS,ONT_WGS,PB_WGS" in braf_info
    assert "N_ASSAYS=4" in braf_info
    assert "N_PLATFORMS=3" in braf_info
    assert "CONSENSUS_TIER=MULTI_PLATFORM" in braf_info
    assert "SR_SUPPORTED" in braf_info
    assert "LR_SUPPORTED" in braf_info
    assert "MAX_DP=100" in braf_info

    # Deep WES low-VAF subclone tagged SINGLE_SR_DEEP
    wes_subclone = by_key[("chr1", 2000, "G", "A")].split("\t")[7]
    assert "CONSENSUS_TIER=SINGLE_SR_DEEP" in wes_subclone
    assert "SR_SUPPORTED" in wes_subclone
    assert "LR_SUPPORTED" not in wes_subclone

    # Dark-region PacBio call tagged SINGLE_LR
    pb_dark = by_key[("chr22", 19000100, "G", "T")].split("\t")[7]
    assert "CONSENSUS_TIER=SINGLE_LR" in pb_dark
    assert "LR_SUPPORTED" in pb_dark

    # Strict min_assays=2 filter retains only the multi-assay BRAF call
    strict_vcf = tmp_path / "strict.vcf"
    strict_sum = reconcile_somatic_vcfs(
        {"ILMN_WES": ilmn_wes, "PB_WGS": pb_wgs},
        strict_vcf,
        min_assays=2,
    )
    assert strict_sum.total_variants == 1


def test_reconcile_sv_vcfs_prioritizes_longread_breakpoints(tmp_path):
    pb_severus = tmp_path / "severus.vcf"
    pb_severus.write_text(
        _vcf_text(
            "##fileformat=VCFv4.2",
            "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO",
            "chr1\t10000\tSEV_DEL_1\tN\t<DEL>\t60\tPASS\tSVTYPE=DEL;END=15000;SVLEN=-5000",
            "chr9\t130854000\tSEV_BND_1\tG\tG[chr22:23290413[\t55\tPASS\tSVTYPE=BND",
            "chr3\t50000\tSEV_INS_1\tA\tACGTACGTACGT\t50\tPASS\tSVTYPE=INS;SVLEN=11",
        ),
        encoding="utf-8",
    )
    pb_minisv = tmp_path / "minisv.vcf"
    pb_minisv.write_text(
        _vcf_text(
            "##fileformat=VCFv4.2",
            "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO",
            "chr1\t10012\tMSV_DEL_1\tN\t<DEL>\t.\tPASS\tSVTYPE=DEL;END=15010;SVLEN=-4998",
        ),
        encoding="utf-8",
    )
    ilmn_manta = tmp_path / "manta.vcf"
    ilmn_manta.write_text(
        _vcf_text(
            "##fileformat=VCFv4.2",
            "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO",
            "chr1\t10085\tMANTA_DEL_1\tN\t<DEL>\t40\tPASS\tSVTYPE=DEL;END=15090;SVLEN=-5005",
            "chr9\t130854050\tMANTA_BND_1\tG\tG[chr22:23290450[\t45\tPASS\tSVTYPE=BND",
            "chr5\t80000\tMANTA_DUP_1\tN\t<DUP>\t35\tPASS\tSVTYPE=DUP;END=90000;SVLEN=10000",
        ),
        encoding="utf-8",
    )

    out_sv = tmp_path / "PT1.consensus.somatic_sv.vcf"
    sv_sum = reconcile_sv_vcfs(
        {"PB_SEVERUS": pb_severus, "PB_MINISV": pb_minisv, "ILMN_MANTA": ilmn_manta},
        out_sv,
    )
    assert sv_sum.total_events == 4
    assert sv_sum.multi_platform_events == 2
    assert sv_sum.longread_anchored_events == 3
    assert sv_sum.shortread_only_events == 1

    recs = [line for line in out_sv.read_text(encoding="utf-8").splitlines() if not line.startswith("#")]
    del_rec = next(r for r in recs if r.startswith("chr1\t"))
    # Long-read breakpoint chosen (PB_MINISV at 10012 or PB_SEVERUS at 10000, NOT Manta at 10085)
    assert int(del_rec.split("\t")[1]) in (10000, 10012)
    assert "ASSAY_SUPPORT=ILMN_MANTA,PB_MINISV,PB_SEVERUS" in del_rec
    assert "N_ASSAYS=3" in del_rec
    assert "N_PLATFORMS=2" in del_rec
    assert "SR_SUPPORTED" in del_rec
    assert "LR_SUPPORTED" in del_rec

    bnd_rec = next(r for r in recs if r.startswith("chr9\t"))
    assert int(bnd_rec.split("\t")[1]) == 130854000
    assert "PREF_BREAKPOINT_SOURCE=PB_SEVERUS" in bnd_rec
    assert "ASSAY_SUPPORT=ILMN_MANTA,PB_SEVERUS" in bnd_rec


def test_cli_consensus_and_assemble_reconcile_vcfs(tmp_path, capsys):
    # Prepare multi-caller output dir
    run_out = tmp_path / "run_out"
    (run_out / "mutect2").mkdir(parents=True)
    (run_out / "deepsomatic").mkdir(parents=True)
    (run_out / "manta").mkdir(parents=True)
    (run_out / "severus").mkdir(parents=True)

    m2 = run_out / "mutect2" / "PT9.mutect2.somatic_snv_indel.vcf"
    ds = run_out / "deepsomatic" / "PT9.deepsomatic.somatic_snv_indel.vcf"
    m2.write_text("##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tT\nchr1\t500\t.\tA\tG\t.\tPASS\t.\tGT:AF:DP\t0/1:0.25:60\n", encoding="utf-8")
    ds.write_text("##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tT\nchr1\t500\t.\tA\tG\t.\tPASS\t.\tGT:AF:DP\t0/1:0.28:40\n", encoding="utf-8")

    manta_sv = run_out / "manta" / "PT9.manta.somaticSV.vcf"
    sev_sv = run_out / "severus" / "PT9.severus.somatic_sv.vcf"
    manta_sv.write_text("##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\nchr2\t1000\tM1\tN\t<DEL>\t.\tPASS\tSVTYPE=DEL;END=2000;SVLEN=-1000\n", encoding="utf-8")
    sev_sv.write_text("##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\nchr2\t995\tS1\tN\t<DEL>\t.\tPASS\tSVTYPE=DEL;END=1998;SVLEN=-1003\n", encoding="utf-8")

    # 1. CLI `magnetar consensus`
    cons_dir = tmp_path / "cons_cli"
    rc = cli_main([
        "consensus",
        "--somatic", f"ILMN_M2={m2}",
        "--somatic", f"PB_DS={ds}",
        "--sv", f"ILMN_MANTA={manta_sv}",
        "--sv", f"PB_SEVERUS={sev_sv}",
        "--sample", "PT9",
        "--output-dir", str(cons_dir),
        "--json",
    ])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["somatic"]["multi_platform_variants"] == 1
    assert payload["sv"]["multi_platform_events"] == 1
    assert Path(payload["summary_path"]).is_file()

    # 2. `assemble_vaxrank_inputs(..., reconcile_multi_assay=True)` idempotently emits consensus VCFs
    assembled = assemble_vaxrank_inputs(run_out, sample="PT9", reconcile_multi_assay=True)
    assert len(assembled.vcf_paths) == 1
    assert assembled.vcf_paths[0].endswith("PT9.consensus.somatic_snv_indel.vcf")
    assert assembled.sv_vcf_path is not None
    assert assembled.sv_vcf_path.endswith("PT9.consensus.somatic_sv.vcf")

    # Running a second time stays idempotent (does not double-ingest consensus/)
    assembled_2 = assemble_vaxrank_inputs(run_out, sample="PT9", reconcile_multi_assay=True)
    assert assembled_2.vcf_paths == assembled.vcf_paths
    assert assembled_2.sv_vcf_path == assembled.sv_vcf_path


def test_sv_reconcile_and_benchmark_normalize_chr_prefixes_and_hartwig_bnd_dels(tmp_path):
    """Real COLO829 regression: Hartwig unprefixed contigs (X/14) + BND-encoded DELs match chrX/chr14 ONT SVs."""
    from magnetar.compare import benchmark_against_truth

    ont_sv = tmp_path / "ont_sv.vcf"
    ont_sv.write_text(
        _vcf_text(
            "##fileformat=VCFv4.2",
            "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO",
            "chrX\t34041665\tONT_DEL1\tN\t<DEL>\t.\tPASS\tSVTYPE=DEL;END=34044590;SVLEN=-2925",
            "chr1\t33053495\tONT_BND1\tA\tAAA[CHR6:2919923[\t.\tPASS\tSVTYPE=BND",
        ),
        encoding="utf-8",
    )
    hartwig_sv = tmp_path / "hartwig_sv.vcf"
    hartwig_sv.write_text(
        _vcf_text(
            "##fileformat=VCFv4.2",
            "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO",
            "X\t34041661\ttruth_68_1\tC\tC[X:34044588[\t.\tPASS\tSVLEN=2927;SVTYPE=DEL",
            "1\t33053500\ttruth_bnd_1\tA\tA[6:2919930[\t.\tPASS\tSVLEN=0;SVTYPE=BND",
        ),
        encoding="utf-8",
    )
    sv_cons = reconcile_sv_vcfs({"ONT_SV": ont_sv, "HARTWIG_ILMN": hartwig_sv}, tmp_path / "sv_cons.vcf")
    assert sv_cons.total_events == 2
    assert sv_cons.multi_platform_events == 2

    bench = benchmark_against_truth(ont_sv, hartwig_sv, is_sv=True, label="COLO829_SV")
    assert bench.tp == 2
    assert bench.fp == 0
    assert bench.fn == 0
    assert bench.f1 == 1.0
