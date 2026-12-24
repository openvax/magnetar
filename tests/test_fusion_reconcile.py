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

"""End-to-end tests for DNA SV + RNA fusion reconciliation and CDS translation (#222)."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

from magnetar.assemble import assemble_vaxrank_inputs
from magnetar.fusion_reconcile import (
    FUSION_RECONCILIATION_SCHEMA,
    filter_sv_vcf_excluding_ids,
    reconcile_and_translate_fusions,
    reverse_complement,
)


def _write_synthetic_reference_and_gtf(root: Path) -> tuple[Path, Path]:
    """Create a 3-contig reference FASTA and GTF with +, -, and stop-control genes."""
    # chr1: GENE1 (+), two exons:
    #   exon 1: 1..12 -> ATG GCT AAA GAT (M A K D = 12 nt)
    #   exon 2: 21..32 -> GAA TTC TGC TAG (E F C * = 12 nt)
    #   also at 13..20: intron AAAAAAAA
    g1_e1 = "ATGGCTAAAGAT"
    g1_intron = "AAAAAAAA"
    g1_e2 = "GAATTCTGCTAG"
    # Premature-stop gene STOP5 (+) at 41..52: ATG TAA GCT AAA (M * A K)
    stop5 = "ATGTAAGCTAAA"
    chr1 = g1_e1 + g1_intron + g1_e2 + ("C" * 8) + stop5 + ("G" * 20)

    # chr2: GENE2 (+), exon 1: 1..15 (CDS 1..15 = ATG GGC CCC TTT TAG -> M G P F *)
    #                  exon 2 (3' UTR for frameshift translation): 16..36 -> GCTGCTGCTGCTGCTTAGAAA
    #   At bp2=4 (skipping ATG = 3 nt, phase 0):
    #     - in-frame with GENE1 bp1=12 (12 nt, phase 0): MAKD|GPF*
    #     - out-of-frame with GENE1 bp1=13 -> wait, 13 is intron! Cut GENE1 at exon2 bp1=22 (12+2=14 nt, phase 2: MAKD + GA):
    #       GA + GGC CCC TTT TAG GCTGCTGCTGCTGCTTAG -> GAG(E) GCC(A) CCT(P) TTT(F) AGG(R) CTG(L) CTG(L) CTG(L) CTG(L) CTT(L) AGA(R) AA
    #       Let's include a clean chimeric stop TAA inside 3' UTR: GGC CCC TTT TAG TTA A -> G+GC=GGC? Wait:
    #       With 14 nt left (phase 2 = GA) + right starting at pos 4 (GGCCCCTTTTAG):
    #       codon 5 = GAG (E), codon 6 = GCC (A), codon 7 = CCT (P), codon 8 = TTT (F), codon 9 = AGG (R),
    #       then add TAA at 16..18 -> Wait: right[0..12] = GGCCCCTTTTAG (12 nt). 2 + 12 = 14 nt -> 4 codons + AG left over!
    #       If chr2[16..18] = 'CTA' -> AG+C = AGC (S), then 'TAA' at 19..21 -> stop codon *!
    g2_cds = "ATGGGCCCCTTTTAG"  # 1..15
    g2_utr = "CTAATAAAAAA"  # 16..26 (GA + GGCCCCTTTTAG + C -> EAPFS, then TAA stop!)
    chr2 = g2_cds + g2_utr + ("T" * 30)

    # chr3: GENE3 (-) reverse-complement gene spanning 11..25 (15 nt):
    #   5'->3' coding sequence: ATG TGC CAC TGG TGA (M C H W * = 15 nt)
    #   On '-' strand, genomic 11..25 = reverse_complement("ATGTGCCACTGGTGA")
    #   Wait: if we start 3' partner at genomic pos 21 (5'->3' skips first 4 bases 'ATGT', leaving 11 nt 'GCCACTGGTGA'):
    #     native prefix = 4 nt (phase 1!).
    #     Pair with GENE1 exon 2 cut at bp1=21 (12 + 1 = 13 nt -> phase 1!):
    #     left_phase (1) == right_native_phase (1) -> IN-FRAME with split_codon=True!
    #     13 nt = ATGGCTAAAGAT (MAKD) + G; right = GCCACTGGTGA -> G+GC=GGC(G), CAC(H), TGG(W), TGA(*) -> MAKD|gHW* !
    g3_coding = "ATGTGCCACTGGTGA"
    g3_genomic = reverse_complement(g3_coding)
    chr3 = ("A" * 10) + g3_genomic + ("C" * 30)

    fasta = root / "ref.fa"
    fasta.write_text(f">chr1\n{chr1}\n>chr2\n{chr2}\n>chr3\n{chr3}\n", encoding="utf-8")
    if shutil.which("samtools"):
        subprocess.run(["samtools", "faidx", str(fasta)], check=True)

    gtf = root / "genes.gtf"
    gtf.write_text(
        'chr1\tTEST\texon\t1\t12\t.\t+\t.\tgene_id "ENSG000001.1"; gene_name "GENE1"; transcript_id "ENST000001.1";\n'
        'chr1\tTEST\tCDS\t1\t12\t.\t+\t0\tgene_id "ENSG000001.1"; gene_name "GENE1"; transcript_id "ENST000001.1";\n'
        'chr1\tTEST\texon\t21\t32\t.\t+\t.\tgene_id "ENSG000001.1"; gene_name "GENE1"; transcript_id "ENST000001.1";\n'
        'chr1\tTEST\tCDS\t21\t32\t.\t+\t0\tgene_id "ENSG000001.1"; gene_name "GENE1"; transcript_id "ENST000001.1";\n'
        'chr1\tTEST\texon\t41\t52\t.\t+\t.\tgene_id "ENSG000009.1"; gene_name "STOP5"; transcript_id "ENST000009.1";\n'
        'chr1\tTEST\tCDS\t41\t52\t.\t+\t0\tgene_id "ENSG000009.1"; gene_name "STOP5"; transcript_id "ENST000009.1";\n'
        'chr2\tTEST\texon\t1\t26\t.\t+\t.\tgene_id "ENSG000002.1"; gene_name "GENE2"; transcript_id "ENST000002.1";\n'
        'chr2\tTEST\tCDS\t1\t15\t.\t+\t0\tgene_id "ENSG000002.1"; gene_name "GENE2"; transcript_id "ENST000002.1";\n'
        'chr3\tTEST\texon\t11\t25\t.\t-\t.\tgene_id "ENSG000003.1"; gene_name "GENE3"; transcript_id "ENST000003.1";\n'
        'chr3\tTEST\tCDS\t11\t25\t.\t-\t0\tgene_id "ENSG000003.1"; gene_name "GENE3"; transcript_id "ENST000003.1";\n',
        encoding="utf-8",
    )
    return fasta, gtf


def test_pbfusion_inframe_splitcodon_and_frameshift_with_real_vaxrank(tmp_path: Path) -> None:
    fasta, gtf = _write_synthetic_reference_and_gtf(tmp_path)
    pbf_bed = tmp_path / "pbfusion.breakpoints.groups.bed"
    pbf_bed.write_text(
        "#chr1\tstart1\tend1\tchr2\tstart2\tend2\tid\tscore\tstrand1\tstrand2\tinfo\n"
        # 1. In-frame +/+ fusion (bp1=12, bp2=4): MAKD|GPF*
        "chr1\t11\t12\tchr2\t3\t4\tfus_inframe\tHIGH\t+\t+\tRC=14;GN=GENE1,GENE2;GI=ENSG000001,ENSG000002\n"
        # 2. Split-codon in-frame +/- fusion (bp1=21, bp2=21 on minus strand): MAKD|gHW*
        "chr1\t20\t21\tchr3\t20\t21\tfus_minus_split\tHIGH\t+\t-\tRC=11;GN=GENE1,GENE3;GI=ENSG000001,ENSG000003\n"
        # 3. Out-of-frame +/+ frameshift (bp1=22, bp2=4): MAKD|eAPFRS*
        "chr1\t21\t22\tchr2\t3\t4\tfus_frameshift\tMEDIUM\t+\t+\tRC=7;GN=GENE1,GENE2;GI=ENSG000001,ENSG000002\n",
        encoding="utf-8",
    )

    sv_vcf = tmp_path / "somatic.sv.vcf"
    sv_vcf.write_text(
        "##fileformat=VCFv4.3\n"
        '##INFO=<ID=SVTYPE,Number=1,Type=String,Description="SV type">\n'
        '##INFO=<ID=MATEID,Number=1,Type=String,Description="Mate ID">\n'
        '##INFO=<ID=SUPPORT,Number=1,Type=Integer,Description="Supporting reads">\n'
        '##INFO=<ID=END,Number=1,Type=Integer,Description="End position">\n'
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n"
        # Paired BND matching chr1<->chr2 fusions
        "chr1\t18\tSV_BND_1a\tA\tA[chr2:2[\t.\tPASS\tSVTYPE=BND;MATEID=SV_BND_1b;SUPPORT=22\n"
        "chr2\t2\tSV_BND_1b\tT\t]chr1:18]T\t.\tPASS\tSVTYPE=BND;MATEID=SV_BND_1a;SUPPORT=22\n"
        # DNA-only deletion with no RNA fusion partner
        "chr3\t5\tSV_DNA_ONLY\tA\t<DEL>\t.\tPASS\tSVTYPE=DEL;END=9;SUPPORT=15\n",
        encoding="utf-8",
    )

    res = reconcile_and_translate_fusions(
        (pbf_bed,),
        dna_sv_vcf=sv_vcf,
        reference_fasta=fasta,
        annotation_gtf=gtf,
        out_dir=tmp_path / "reconciled",
        sample_id="CASE1",
        specimen_id="SPEC_T0",
    )

    assert res.schema == FUSION_RECONCILIATION_SCHEMA
    assert res.translated_tsv_path is not None
    assert res.report_json_path is not None
    assert res.counts["dna_rna_concordant"] == 2
    assert res.counts["rna_only"] == 1
    assert res.counts["dna_only"] == 1
    assert res.counts["translatable_count"] == 3
    assert res.counts["untranslatable_count"] == 0
    assert res.deduplicated_dna_sv_ids == ("SV_BND_1a",)

    by_id = {r.fusion_id: r for r in res.records}
    assert by_id["fus_inframe"].peptide_sequence == "MAKD|GPF*"
    assert by_id["fus_inframe"].reading_frame == "in-frame"
    assert by_id["fus_inframe"].split_codon is False
    assert by_id["fus_inframe"].reconciliation_status == "DNA_RNA_CONCORDANT"
    assert by_id["fus_inframe"].orientation_compatible is True
    assert by_id["fus_inframe"].source_protein_completeness == "complete"

    assert by_id["fus_minus_split"].peptide_sequence == "MAKD|gHW*"
    assert by_id["fus_minus_split"].reading_frame == "in-frame"
    assert by_id["fus_minus_split"].split_codon is True
    assert by_id["fus_minus_split"].reconciliation_status == "RNA_ONLY"
    assert by_id["fus_minus_split"].discordance_reason == "no_matching_dna_sv_within_window"

    assert by_id["fus_frameshift"].peptide_sequence == "MAKD|eAPFS*"
    assert by_id["fus_frameshift"].reading_frame == "out-of-frame"
    assert by_id["fus_frameshift"].split_codon is True

    assert by_id["dna_sv:SV_DNA_ONLY"].reconciliation_status == "DNA_ONLY"
    assert by_id["dna_sv:SV_DNA_ONLY"].discordance_reason == "no_matching_rna_fusion"

    # Deduplicating matched DNA SV removes both BND mates while keeping SV_DNA_ONLY.
    dedup_vcf, excluded, retained = filter_sv_vcf_excluding_ids(
        sv_vcf, res.deduplicated_dna_sv_ids, tmp_path / "dedup.sv.vcf"
    )
    assert excluded == 2
    assert retained == 1
    dedup_text = dedup_vcf.read_text(encoding="utf-8")
    assert "SV_DNA_ONLY" in dedup_text
    assert "SV_BND_1a" not in dedup_text
    assert "SV_BND_1b" not in dedup_text

    # Real Vaxrank 3.156.0 ingestion check (runs whenever optional vaxrank is installed)
    try:
        from vaxrank.fusion_input import load_fusion_input
    except ImportError:
        load_fusion_input = None
    if load_fusion_input is not None:
        ds = load_fusion_input(res.translated_tsv_path)
        assert len(ds.antigens) == 3
        by_aa = {ag.amino_acids: ag for ag in ds.antigens.values()}
        assert set(by_aa) == {"MAKDGPF", "MAKDGHW", "MAKDEAPFS"}
        assert by_aa["MAKDGPF"].targetable_mask.intervals[0].start == 4
        assert by_aa["MAKDGPF"].targetable_mask.intervals[0].end == 4
        assert by_aa["MAKDGHW"].targetable_mask.intervals[0].start == 4
        assert by_aa["MAKDGHW"].targetable_mask.intervals[0].end == 5
        assert by_aa["MAKDEAPFS"].targetable_mask.intervals[0].start == 4
        assert by_aa["MAKDEAPFS"].targetable_mask.intervals[0].end == 9
        assert all(ag.tumor_specificity.status == "admitted" for ag in by_aa.values())


def test_untranslatable_and_wrong_specimen_controls_are_explicit(tmp_path: Path) -> None:
    fasta, gtf = _write_synthetic_reference_and_gtf(tmp_path)
    pbf_bed = tmp_path / "pbfusion.breakpoints.groups.bed"
    pbf_bed.write_text(
        "#chr1\tstart1\tend1\tchr2\tstart2\tend2\tid\tscore\tstrand1\tstrand2\tinfo\n"
        # Premature stop before junction (STOP5 has TAA at codon 2)
        "chr1\t51\t52\tchr2\t3\t4\tfus_stop\tHIGH\t+\t+\tRC=10;GN=STOP5,GENE2\n"
        # Intergenic unresolved partner
        "chr1\t11\t12\tchr9\t100\t101\tfus_intergenic\tHIGH\t+\t+\tRC=8;GN=GENE1,UNKNOWN9\n"
        # Strand mismatch on 3' partner
        "chr1\t11\t12\tchr2\t3\t4\tfus_badstrand\tHIGH\t+\t-\tRC=8;GN=GENE1,GENE2\n"
        # Below min supporting reads
        "chr1\t11\t12\tchr2\t3\t4\tfus_lowreads\tLOW\t+\t+\tRC=1;GN=GENE1,GENE2\n",
        encoding="utf-8",
    )

    res = reconcile_and_translate_fusions(
        (pbf_bed,),
        reference_fasta=fasta,
        annotation_gtf=gtf,
        out_dir=tmp_path / "untrans",
        min_supporting_reads=3,
    )
    assert res.translated_tsv_path is None
    assert res.counts["translatable_count"] == 0
    assert res.counts["untranslatable_count"] == 4
    reasons = {r.fusion_id: r.rejection_reason for r in res.records}
    assert reasons["fus_stop"] == "premature_stop_before_or_at_junction"
    assert reasons["fus_intergenic"] == "3p_no_coding_transcript_on_chromosome"
    assert reasons["fus_badstrand"] == "3p_strand_mismatch_with_annotation"
    assert reasons["fus_lowreads"].startswith("below_min_supporting_reads")

    # Wrong-specimen DNA SV must NEVER be paired with RNA fusion from a different biopsy.
    good_bed = tmp_path / "good.breakpoints.groups.bed"
    good_bed.write_text(
        "#chr1\tstart1\tend1\tchr2\tstart2\tend2\tid\tscore\tstrand1\tstrand2\tinfo\n"
        "chr1\t11\t12\tchr2\t3\t4\tfus_ok\tHIGH\t+\t+\tRC=12;GN=GENE1,GENE2\n",
        encoding="utf-8",
    )
    sv_vcf = tmp_path / "other_biopsy.sv.vcf"
    sv_vcf.write_text(
        "##fileformat=VCFv4.3\n"
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n"
        "chr1\t15\tSV_OTHER\tA\tA[chr2:3[\t.\tPASS\tSVTYPE=BND;SUPPORT=20\n",
        encoding="utf-8",
    )
    mismatch = reconcile_and_translate_fusions(
        (good_bed,),
        dna_sv_vcf=sv_vcf,
        reference_fasta=fasta,
        annotation_gtf=gtf,
        dna_specimen_id="BIOPSY_LIVER_T0",
        rna_specimen_id="BIOPSY_LUNG_T1",
    )
    assert mismatch.counts["dna_rna_concordant"] == 0
    assert mismatch.counts["specimen_mismatches"] == 1
    assert mismatch.deduplicated_dna_sv_ids == ()
    by_id = {r.fusion_id: r for r in mismatch.records}
    assert by_id["fus_ok"].reconciliation_status == "RNA_ONLY"
    assert by_id["fus_ok"].discordance_reason == "specimen_mismatch"
    assert by_id["dna_sv:SV_OTHER"].reconciliation_status == "DNA_ONLY"
    assert by_id["dna_sv:SV_OTHER"].discordance_reason == "specimen_mismatch"


def test_assemble_translates_pbfusion_and_reconciles_arriba_for_vaxrank(tmp_path: Path) -> None:
    fasta, gtf = _write_synthetic_reference_and_gtf(tmp_path)

    # Case A: Long-read pbfusion BED + somatic SNV + DNA SV -> translated TSV + deduplicated SV + Vaxrank input-manifest
    lr_dir = tmp_path / "pacbio_case"
    (lr_dir / "deepsomatic").mkdir(parents=True)
    (lr_dir / "severus").mkdir(parents=True)
    (lr_dir / "pbfusion").mkdir(parents=True)
    (lr_dir / "deepsomatic" / "somatic.vcf").write_text(
        "##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n"
        "chr1\t5\t.\tC\tT\t50\tPASS\t.\n",
        encoding="utf-8",
    )
    (lr_dir / "severus" / "sv.vcf").write_text(
        "##fileformat=VCFv4.3\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n"
        "chr1\t15\tSV_MATCH\tA\tA[chr2:3[\t.\tPASS\tSVTYPE=BND;SUPPORT=18\n"
        "chr3\t5\tSV_EXTRA\tA\t<DEL>\t.\tPASS\tSVTYPE=DEL;END=9;SUPPORT=10\n",
        encoding="utf-8",
    )
    (lr_dir / "pbfusion" / "pbfusion.breakpoints.groups.bed").write_text(
        "#chr1\tstart1\tend1\tchr2\tstart2\tend2\tid\tscore\tstrand1\tstrand2\tinfo\n"
        "chr1\t11\t12\tchr2\t3\t4\tfus_pb1\tHIGH\t+\t+\tRC=14;GN=GENE1,GENE2\n",
        encoding="utf-8",
    )
    (lr_dir / "rna.bam").write_bytes(b"BAM")

    assembled = assemble_vaxrank_inputs(
        lr_dir,
        sample="CASE_LR",
        reference_fasta=fasta,
        annotation_gtf=gtf,
        specimen_id="SPEC_LR",
    )
    assert assembled.fusions_path is not None
    assert assembled.fusions_path.endswith("reconciled_fusions.translated.tsv")
    assert assembled.fusion_reconciliation_path is not None
    assert assembled.deduplicated_sv_vcf_path is not None
    assert assembled.vaxrank_input_manifest_path is not None
    assert "--input-manifest" in assembled.recommended_vaxrank_flags
    assert assembled.deduplicated_sv_vcf_path in assembled.recommended_vaxrank_flags
    assert str((lr_dir / "severus" / "sv.vcf").resolve()) not in assembled.recommended_vaxrank_flags

    # Verify real Vaxrank 3.156.0 accepts both the input manifest and translated fusion table when installed.
    try:
        from vaxrank.fusion_input import load_fusion_input
        from vaxrank.input_scope import read_input_manifest
    except ImportError:
        load_fusion_input = None
        read_input_manifest = None
    if load_fusion_input is not None and read_input_manifest is not None:
        specs, _ = read_input_manifest(assembled.vaxrank_input_manifest_path, include_direct=True)
        assert len(specs) == 1
        assert specs[0][0] == "fusions"
        ds = load_fusion_input(specs[0][1])
        assert len(ds.antigens) == 1

    # Case B: Short-read Arriba arriba.fusions.tsv + DNA SV -> discovered, reconciled, deduplicated.
    sr_dir = tmp_path / "illumina_case"
    (sr_dir / "star").mkdir(parents=True)
    (sr_dir / "manta").mkdir(parents=True)
    (sr_dir / "star" / "arriba.fusions.tsv").write_text(
        "#gene1\tgene2\tstrand1(gene/fusion)\tstrand2(gene/fusion)\tbreakpoint1\tbreakpoint2\t"
        "split_reads1\tsplit_reads2\tdiscordant_mates\tconfidence\treading_frame\tpeptide_sequence\n"
        "GENE1\tGENE2\t+/+\t+/+\tchr1:12\tchr2:4\t10\t8\t5\thigh\tin-frame\tMAKD|GPF*\n",
        encoding="utf-8",
    )
    (sr_dir / "manta" / "sv.vcf").write_text(
        "##fileformat=VCFv4.3\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n"
        "chr1\t14\tMANTA_1\tA\tA[chr2:4[\t.\tPASS\tSVTYPE=BND;SUPPORT=12\n",
        encoding="utf-8",
    )
    sr_asm = assemble_vaxrank_inputs(sr_dir, sample="CASE_SR", specimen_id="SPEC_SR")
    assert sr_asm.fusions_path is not None
    assert sr_asm.fusions_path.endswith("arriba.fusions.tsv")
    assert sr_asm.fusion_reconciliation_path is not None
    rec_doc = json.loads(Path(sr_asm.fusion_reconciliation_path).read_text(encoding="utf-8"))
    assert rec_doc["counts"]["dna_rna_concordant"] == 1
    assert rec_doc["deduplicated_dna_sv_ids"] == ["MANTA_1"]
    # Since MANTA_1 was the only SV record and it was deduplicated, it should not be duplicated as --vcf.
    assert "--vcf" not in sr_asm.recommended_vaxrank_flags
    assert "--fusions" in sr_asm.recommended_vaxrank_flags


def test_colo829_ranking_contract_reports_translated_fusions_truthfully(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    colo_dir = str(repo_root / "examples" / "colo829")
    if colo_dir not in sys.path:
        sys.path.insert(0, colo_dir)
    import worker as colo_worker

    coding = tmp_path / "coding.vcf.gz"
    context = tmp_path / "context.vcf.gz"
    rna = tmp_path / "rna.bam"
    expr = tmp_path / "expression.tsv"
    sv = tmp_path / "sv.vcf.gz"
    sv_san = tmp_path / "sv_san.vcf.gz"
    bed = tmp_path / "pbfusion.breakpoints.groups.bed"
    translated = tmp_path / "reconciled_fusions.translated.tsv"
    report = tmp_path / "reconciled_fusions.json"
    for p in (coding, context, rna, expr, sv, sv_san, bed, translated, report):
        p.write_text("ok\n", encoding="utf-8")

    # Truthful comprehensive scope when translated fusions are actually passed to Vaxrank
    ranked_contract = colo_worker.build_colo829_ranking_contract(
        coding_vcf=coding,
        germline_context_vcf=context,
        rna_bam=rna,
        expression_tsv=expr,
        include_sv_fusion_candidates=True,
        sv_vcf=sv,
        sanitized_sv_vcf=sv_san,
        sv_passed_to_vaxrank=True,
        sv_record_count=5,
        fusions_bed=bed,
        translated_fusions_tsv=translated,
        fusion_reconciliation_path=report,
        translated_fusion_count=2,
        dna_rna_concordant_count=1,
        deduplicated_dna_sv_count=1,
        fusions_ranked=True,
        cn_measured=True,
    )
    assert ranked_contract["scope"] == "comprehensive_small_variant_sv_fusion"
    fus_src = next(c for c in ranked_contract["candidate_sources"] if c["kind"] == "rna_fusions")
    assert fus_src["ranked"] is True
    assert fus_src["passed_to_vaxrank"] is True
    assert fus_src["translated_fusion_count"] == 2
    assert fus_src["dna_rna_concordant_count"] == 1

    # Truthful unranked scope when reconciliation ran and found zero translatable fusions
    zero_contract = colo_worker.build_colo829_ranking_contract(
        coding_vcf=coding,
        germline_context_vcf=context,
        rna_bam=rna,
        expression_tsv=expr,
        include_sv_fusion_candidates=True,
        sv_vcf=sv,
        sanitized_sv_vcf=sv_san,
        sv_passed_to_vaxrank=True,
        sv_record_count=5,
        fusions_bed=bed,
        fusion_reconciliation_path=report,
        translated_fusion_count=0,
        fusions_ranked=False,
    )
    assert zero_contract["scope"] == "small_variants_and_sv"
    unranked_fus = next(u for u in zero_contract["unranked_evidence_artifacts"] if u["kind"] == "rna_fusions")
    assert unranked_fus["ranked"] is False
    assert unranked_fus["reason"] == "zero_translatable_fusions_from_pbfusion"
