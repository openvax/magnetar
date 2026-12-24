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

"""Comprehensive tests for long-read scRNA DNA-confirmed allele counting (#39)."""

from __future__ import annotations

import csv
import gzip
import json
import struct
import zlib
from pathlib import Path
from typing import Any

import pytest

from magnetar import (
    DNA_CCF_SEPARATION_NOTE,
    SCRNA_ALLELE_COUNTS_SCHEMA,
    VAXRANK_TUMOR_SINGLE_CELL_SCHEMA,
    AlignmentRecord,
    AlleleCountingConfig,
    BulkInputRejectedError,
    CellAnnotation,
    CellAnnotationTable,
    DnaConfirmedSnv,
    LibraryAlignmentInput,
    SingleCellAssayContract,
    TruncatedStreamError,
    audit_kinnex_isoseq_commands,
    count_alleles_in_records,
    count_alleles_parallel,
    count_alleles_sequential,
    evaluate_with_vaxrank_estimator,
    exact_binomial_two_sided_pvalue,
    export_vaxrank_tumor_single_cell_report,
    iter_bam_records,
    iter_sam_records,
    load_cell_annotations_tsv,
    load_dna_confirmed_snvs_vcf,
    normalize_snv_locus,
    parse_cigar,
    validate_prepared_scrna_bam,
    wilson_score_interval,
)

_BGZF_EOF_BLOCK = bytes.fromhex(
    "1f8b08040000000000ff0600424302001b0003000000000000000000"
)
_CIGAR_OP_TO_CODE = {ch: idx for idx, ch in enumerate("MIDNSHP=X")}
_SEQ_BASE_TO_CODE = {ch: idx for idx, ch in enumerate("=ACMGRSVTWYHKDBN")}


def _bgzf_block(payload: bytes) -> bytes:
    """Wrap raw payload bytes in one RFC1952 BGZF block (BC subfield)."""
    comp = zlib.compressobj(level=6, method=zlib.DEFLATED, wbits=-15)
    cdata = comp.compress(payload) + comp.flush()
    crc = zlib.crc32(payload) & 0xFFFFFFFF
    isize = len(payload) & 0xFFFFFFFF
    bsize = 18 + 8 + len(cdata) - 1  # total block size minus 1
    header = (
        b"\x1f\x8b\x08\x04"
        + struct.pack("<I", 0)
        + b"\x00\xff"
        + struct.pack("<H", 6)
        + b"BC"
        + struct.pack("<HH", 2, bsize)
    )
    return header + cdata + struct.pack("<II", crc, isize)


def _encode_bam_tag(tag: str, val: Any) -> bytes:
    tb = tag.encode("ascii")
    if isinstance(val, int) and not isinstance(val, bool):
        return tb + b"i" + struct.pack("<i", val)
    if isinstance(val, float):
        return tb + b"f" + struct.pack("<f", val)
    s = str(val)
    if tag in ("ts", "XS") and len(s) == 1 and s in ("+", "-"):
        return tb + b"A" + s.encode("ascii")
    return tb + b"Z" + s.encode("utf-8") + b"\x00"


def _write_test_bam(
    path: Path,
    refs: list[tuple[str, int]],
    records: list[AlignmentRecord],
    *,
    include_eof: bool = True,
) -> Path:
    """Write a genuine BGZF-compressed BAM file using pure Python stdlib."""
    header_lines = ["@HD\tVN:1.6\tSO:coordinate"]
    for rname, rlen in refs:
        header_lines.append(f"@SQ\tSN:{rname}\tLN:{rlen}")
    header_bytes = ("\n".join(header_lines) + "\n").encode("utf-8")

    ref_to_idx = {rname: idx for idx, (rname, _rlen) in enumerate(refs)}
    chunks = [b"BAM\x01", struct.pack("<i", len(header_bytes)), header_bytes, struct.pack("<i", len(refs))]
    for rname, rlen in refs:
        nb = rname.encode("ascii") + b"\x00"
        chunks.append(struct.pack("<I", len(nb)) + nb + struct.pack("<I", rlen))

    for rec in records:
        ref_id = ref_to_idx.get(rec.contig, -1)
        pos_0 = rec.pos - 1 if rec.pos > 0 else -1
        qname_b = rec.qname.encode("ascii") + b"\x00"
        ops = parse_cigar(rec.cigar) if rec.cigar not in ("", "*") else ()
        cigar_b = b"".join(struct.pack("<I", (length << 4) | _CIGAR_OP_TO_CODE[op]) for length, op in ops)
        if rec.seq == "*":
            l_seq = 0
            seq_b = b""
            qual_b = b""
        else:
            l_seq = len(rec.seq)
            packed = bytearray((l_seq + 1) // 2)
            for i, ch in enumerate(rec.seq.upper()):
                code = _SEQ_BASE_TO_CODE.get(ch, 15)
                if (i & 1) == 0:
                    packed[i >> 1] |= code << 4
                else:
                    packed[i >> 1] |= code
            seq_b = bytes(packed)
            if rec.qual == "*":
                qual_b = b"\xff" * l_seq
            else:
                qual_b = bytes(max(0, ord(c) - 33) for c in rec.qual)
        aux_b = b"".join(_encode_bam_tag(k, v) for k, v in rec.tags.items())
        core = struct.pack(
            "<iiBBHHHiiii",
            ref_id,
            pos_0,
            len(qname_b),
            rec.mapq,
            0,
            len(ops),
            rec.flag,
            l_seq,
            -1,
            -1,
            0,
        )
        body = core + qname_b + cigar_b + seq_b + qual_b + aux_b
        chunks.append(struct.pack("<I", len(body)) + body)

    raw_bam = b"".join(chunks)
    out_bytes = _bgzf_block(raw_bam) + (_BGZF_EOF_BLOCK if include_eof else b"")
    path.write_bytes(out_bytes)
    return path


def _make_read(
    qname: str,
    *,
    contig: str = "chr7",
    pos: int = 100,
    seq: str = "ACGTACGTAC",
    qual: str | None = None,
    cigar: str | None = None,
    flag: int = 0,
    mapq: int = 60,
    tags: dict[str, Any] | None = None,
) -> AlignmentRecord:
    return AlignmentRecord(
        qname=qname,
        flag=flag,
        contig=contig,
        pos=pos,
        mapq=mapq,
        cigar=cigar if cigar is not None else f"{len(seq)}M",
        seq=seq,
        qual=qual if qual is not None else ("I" * len(seq)),
        tags=dict(tags or {}),
    )


def _snv_seq(base: str, length: int = 10, offset: int = 4) -> str:
    chars = ["A"] * length
    chars[offset] = base
    return "".join(chars)


# ---------------------------------------------------------------------------
# 1. Assay Contract, Bulk Rejection, Cell QC & Malignant Assignment Tests
# ---------------------------------------------------------------------------


def test_contracts_reject_bulk_uncorrected_and_missing_tags():
    # Kinnex & ONT factories round-trip cleanly
    kinnex = SingleCellAssayContract.kinnex(sample_id="PT01_T1", library_id="lib_kinnex")
    assert kinnex.assay_platform == "long_read_pacbio"
    assert kinnex.barcode_tag == "CB" and kinnex.umi_tag == "XM"
    assert SingleCellAssayContract.from_dict(kinnex.to_dict()) == kinnex

    ont = SingleCellAssayContract.ont(sample_id="PT01_T1", library_id="lib_ont")
    assert ont.assay_platform == "long_read_ont"
    assert ont.barcode_tag == "CB" and ont.umi_tag == "UB"

    # COLO829 bulk FLNC or any is_single_cell=False contract is rejected for cell-fraction estimation
    bulk_flnc = SingleCellAssayContract(
        sample_id="COLO829",
        library_id="colo829_bulk_flnc",
        assay_platform="bulk_flnc",
        is_single_cell=False,
    )
    assert bulk_flnc.is_bulk is True
    with pytest.raises(BulkInputRejectedError, match="no single-cell denominator"):
        bulk_flnc.validate_for_cell_fraction()

    # Passing bulk contract into count_alleles_in_records also fails loudly
    snv = DnaConfirmedSnv(contig="chr7", pos=104, ref="A", alt="T", gene_name="BRAF")
    anns = CellAnnotationTable(
        annotations=(CellAnnotation("BC1", "colo829_bulk_flnc", "malignant", passed_qc=True),),
        assignment_method="infercnv+markers",
        validated=True,
    )
    with pytest.raises(BulkInputRejectedError):
        count_alleles_in_records([], targets=[snv], contract=bulk_flnc, annotations=anns)

    # Uncorrected single-cell barcodes rejected
    uncorrected = SingleCellAssayContract.kinnex(
        sample_id="PT01", library_id="lib_raw", is_barcode_corrected=False
    )
    with pytest.raises(ValueError, match="is_barcode_corrected=False"):
        uncorrected.validate_for_cell_fraction()

    # Missing or colliding barcode/UMI tags rejected
    with pytest.raises(ValueError, match="barcode_tag"):
        SingleCellAssayContract(sample_id="PT01", library_id="lib1", barcode_tag="", umi_tag="XM")
    with pytest.raises(ValueError, match="distinct"):
        SingleCellAssayContract(sample_id="PT01", library_id="lib1", barcode_tag="CB", umi_tag="CB")


def test_cell_annotation_validation_and_separate_buckets():
    # CD45-negative sort alone is NOT a validated malignant-cell assignment
    with pytest.raises(ValueError, match="CD45-negative sort"):
        CellAnnotationTable(
            annotations=(CellAnnotation("BC1", "lib1", "malignant", passed_qc=True),),
            assignment_method="cd45_negative_sort",
            validated=True,
        )

    # Unvalidated assignment rejected when counting
    contract = SingleCellAssayContract.kinnex(sample_id="PT01", library_id="lib1")
    snv = DnaConfirmedSnv(contig="chr7", pos=104, ref="A", alt="T", gene_name="BRAF")
    unvalidated = CellAnnotationTable(
        annotations=(CellAnnotation("BC1", "lib1", "malignant", passed_qc=True),),
        assignment_method="preliminary_clustering",
        validated=False,
    )
    with pytest.raises(ValueError, match="validated=False"):
        count_alleles_in_records([], targets=[snv], contract=contract, annotations=unvalidated)

    # Duplicate (library_id, cell_barcode) rejected
    with pytest.raises(ValueError, match="Duplicate cell annotation"):
        CellAnnotationTable(
            annotations=(
                CellAnnotation("BC1", "lib1", "malignant", passed_qc=True),
                CellAnnotation("BC1", "lib1", "doublet", passed_qc=True),
            ),
            assignment_method="infercnv+scrublet",
        )

    # Indeterminate, doublet, non-malignant, QC-failed, and unannotated cells stay strictly separate
    anns = CellAnnotationTable(
        annotations=(
            CellAnnotation("MAL1", "lib1", "malignant", passed_qc=True),
            CellAnnotation("MAL2", "lib1", "malignant", passed_qc=True),
            CellAnnotation("MAL_UNCOV", "lib1", "malignant", passed_qc=True),
            CellAnnotation("MAL_QCFAIL", "lib1", "malignant", passed_qc=False, qc_failure_reasons=("high_mt",)),
            CellAnnotation("INDET1", "lib1", "indeterminate", passed_qc=True),
            CellAnnotation("INDET2", "lib1", "indeterminate", passed_qc=True),
            CellAnnotation("DOUB1", "lib1", "doublet", passed_qc=True),
            CellAnnotation("NORM1", "lib1", "non_malignant", passed_qc=True),
        ),
        assignment_method="infercnv+scrublet+marker_panel",
        validated=True,
        qc_summary="min_genes=500,max_mt=0.15,doublet_finder=scrublet",
    )
    records = [
        _make_read("r1", seq=_snv_seq("T"), tags={"CB": "MAL1", "XM": "U1"}),
        _make_read("r2", seq=_snv_seq("A"), tags={"CB": "MAL2", "XM": "U2"}),
        _make_read("r3", seq=_snv_seq("T"), tags={"CB": "MAL_QCFAIL", "XM": "U3"}),
        _make_read("r4", seq=_snv_seq("T"), tags={"CB": "INDET1", "XM": "U4"}),
        _make_read("r5", seq=_snv_seq("T"), tags={"CB": "DOUB1", "XM": "U5"}),
        _make_read("r6", seq=_snv_seq("T"), tags={"CB": "NORM1", "XM": "U6"}),
        _make_read("r7", seq=_snv_seq("T"), tags={"CB": "UNANNOTATED_BC", "XM": "U7"}),
    ]
    report = count_alleles_in_records(records, targets=[snv], contract=contract, annotations=anns)
    summary = report.target_summaries[0]

    assert summary.all_malignant_cells == 3  # MAL_QCFAIL excluded!
    assert summary.callable_malignant_cells == 2  # MAL1, MAL2 only!
    assert summary.unassessed_malignant_cells == 1  # MAL_UNCOV
    assert summary.alt_positive_malignant_cells == 1  # MAL1
    assert summary.ref_only_malignant_cells == 1  # MAL2

    # Indeterminate & doublet preserved explicitly in dedicated buckets
    assert summary.all_indeterminate_cells == 2
    assert summary.indeterminate_callable_cells == 1
    assert summary.indeterminate_alt_positive_cells == 1
    assert summary.all_doublet_cells == 1
    assert summary.doublet_callable_cells == 1
    assert summary.doublet_alt_positive_cells == 1
    assert summary.all_non_malignant_cells == 1
    assert summary.non_malignant_callable_cells == 1
    assert summary.non_malignant_alt_positive_cells == 1
    assert summary.qc_failed_cells_seen == 1
    assert summary.unannotated_barcodes_seen == 1
    assert "alt_molecules_observed_in_non_malignant_cells" in summary.caveats


# ---------------------------------------------------------------------------
# 2. Barcode Collisions Across Libraries Never Merged
# ---------------------------------------------------------------------------


def test_bare_barcode_and_umi_collisions_stay_distinct_across_libraries():
    lib1 = SingleCellAssayContract.kinnex(sample_id="PT01_T1", library_id="lib_kinnex_1")
    lib2 = SingleCellAssayContract.ont(sample_id="PT01_T1", library_id="lib_ont_2")
    snv = DnaConfirmedSnv(contig="chr7", pos=104, ref="A", alt="T", gene_name="BRAF")

    # Identical bare barcode 'AAACCCAAGAAACACT-1' AND identical UMI 'TTTTTTTTTTTT' in both libraries!
    # Plus identical bare barcode 'CCCAAAGGGTTT-1' that is malignant in lib1 and doublet in lib2.
    anns = CellAnnotationTable(
        annotations=(
            CellAnnotation("AAACCCAAGAAACACT-1", "lib_kinnex_1", "malignant", passed_qc=True),
            CellAnnotation("CCCAAAGGGTTT-1", "lib_kinnex_1", "malignant", passed_qc=True),
            CellAnnotation("AAACCCAAGAAACACT-1", "lib_ont_2", "malignant", passed_qc=True),
            CellAnnotation("CCCAAAGGGTTT-1", "lib_ont_2", "doublet", passed_qc=True),
        ),
        assignment_method="copykat+markers",
        validated=True,
    )
    recs_lib1 = [
        _make_read("k1", seq=_snv_seq("T"), tags={"CB": "AAACCCAAGAAACACT-1", "XM": "TTTTTTTTTTTT"}),
        _make_read("k2", seq=_snv_seq("T"), tags={"CB": "CCCAAAGGGTTT-1", "XM": "GGGGGGGGGGGG"}),
    ]
    recs_lib2 = [
        _make_read("o1", seq=_snv_seq("A"), tags={"CB": "AAACCCAAGAAACACT-1", "UB": "TTTTTTTTTTTT"}),
        _make_read("o2", seq=_snv_seq("T"), tags={"CB": "CCCAAAGGGTTT-1", "UB": "GGGGGGGGGGGG"}),
    ]
    report = count_alleles_sequential(
        [
            LibraryAlignmentInput(contract=lib1, records=recs_lib1),
            LibraryAlignmentInput(contract=lib2, records=recs_lib2),
        ],
        targets=[snv],
        annotations=anns,
    )
    s = report.target_summaries[0]
    # 3 distinct QC-passing malignant cells across the two libraries (NOT merged by bare barcode!)
    assert s.all_malignant_cells == 3
    assert s.callable_malignant_cells == 3
    assert s.alt_positive_malignant_cells == 2
    assert s.ref_only_malignant_cells == 1
    assert s.pseudobulk_conflicting_molecules == 0  # Same UMI across libs is NOT a conflict!
    assert s.all_doublet_cells == 1
    assert s.doublet_callable_cells == 1
    assert s.doublet_alt_positive_cells == 1

    # Vaxrank allele map uses library-qualified keys
    vmap = report.to_vaxrank_allele_count_maps()[snv.target_id]
    assert vmap == {
        "lib_kinnex_1::AAACCCAAGAAACACT-1": (1, 0),
        "lib_kinnex_1::CCCAAAGGGTTT-1": (1, 0),
        "lib_ont_2::AAACCCAAGAAACACT-1": (0, 1),
    }


# ---------------------------------------------------------------------------
# 3. Locus Normalization, CIGAR Walking, Splicing, Orientation & Filtering
# ---------------------------------------------------------------------------


def test_locus_normalization_and_single_pass_cigar_filters():
    # Minimal representation: chr7:103 GA>GT normalizes to chr7:104 A>T
    assert normalize_snv_locus("chr7", 103, "GA", "GT") == ("chr7", 104, "A", "T")
    snv1 = DnaConfirmedSnv(contig="chr7", pos=103, ref="GA", alt="GT", gene_name="BRAF")
    snv2 = DnaConfirmedSnv(contig="7", pos=250, ref="C", alt="G", gene_name="BRAF")
    assert snv1.pos == 104 and snv1.ref == "A" and snv1.alt == "T"

    # Indels & non-DNA-confirmed targets rejected
    with pytest.raises(ValueError, match="single-nucleotide"):
        DnaConfirmedSnv(contig="chr7", pos=100, ref="AT", alt="A")
    with pytest.raises(ValueError, match="dna_confirmed=False"):
        DnaConfirmedSnv(contig="chr7", pos=104, ref="A", alt="T", dna_confirmed=False)

    contract = SingleCellAssayContract.kinnex(sample_id="PT01", library_id="lib1")
    anns = CellAnnotationTable(
        annotations=tuple(
            CellAnnotation(f"C{i}", "lib1", "malignant", passed_qc=True) for i in range(1, 10)
        ),
        assignment_method="infercnv",
        validated=True,
    )

    # Complex long-read CIGAR cases:
    # C1: Soft-clip + insertion + match + 140N intron + match covering BOTH snv1 (104=T) and snv2 (250=G)!
    #     pos=100: 3S (q=0..2), 2M (ref 100..101, q=3..4), 2I (q=5..6), 8M (ref 102..109, q=7..14 -> pos 104 is q=9),
    #     135N (ref 110..244), 10M (ref 245..254, q=15..24 -> pos 250 is q=20)
    c1_seq = list("A" * 25)
    c1_seq[9] = "T"   # snv1 alt
    c1_seq[20] = "G"  # snv2 alt
    r_c1 = _make_read(
        "c1_spliced_two_targets",
        contig="7",  # Tests chr7 <-> 7 contig normalization
        pos=100,
        cigar="3S2M2I8M135N10M",
        seq="".join(c1_seq),
        tags={"CB": "C1", "XM": "U1", "XS": "+"},  # STAR/HISAT2 char splice strand tag must NOT trigger XS>=AS!
    )

    # C2: Spliced ref-skip N directly across snv1 (pos=104 lies inside 50N intron 102..151) -> NOT covered!
    r_c2_intron_skip = _make_read(
        "c2_ref_skip",
        contig="chr7",
        pos=100,
        cigar="2M50N8M",
        seq="A" * 10,
        tags={"CB": "C2", "XM": "U2"},
    )

    # C3: Deletion (3D) covering snv1 (pos=104 inside ref 103..105) + hard clip 4H -> counted as 'other'!
    r_c3_del = _make_read(
        "c3_del",
        contig="chr7",
        pos=100,
        cigar="4H3M3D5M",
        seq="A" * 8,
        tags={"CB": "C3", "XM": "U3"},
    )

    # C4: Reverse-oriented read with extended CIGAR (= and X) calling ref ('A') at 104
    r_c4_rev = _make_read(
        "c4_rev",
        contig="chr7",
        pos=100,
        flag=0x10,
        cigar="4=1=5=",
        seq=_snv_seq("A"),
        tags={"CB": "C4", "XM": "U4"},
    )

    # C5: Base quality too low at pos 104 (BQ=10 < 20) -> filtered!
    low_bq_qual = "IIII+IIIII"  # '+' is ASCII 43 -> BQ=10 at offset 4
    r_c5_low_bq = _make_read(
        "c5_low_bq",
        contig="chr7",
        pos=100,
        seq=_snv_seq("T"),
        qual=low_bq_qual,
        tags={"CB": "C5", "XM": "U5"},
    )

    # Filtered alignments: unmapped, secondary, supplementary, qc-fail, dup, low-MAPQ, NH=2, XS>=AS, s2>=s1
    filtered_reads = [
        _make_read("unmapped", flag=0x4, contig="*", pos=0, cigar="*", seq="ACGT", tags={"CB": "C6", "XM": "U6"}),
        _make_read("secondary", flag=0x100, seq=_snv_seq("T"), tags={"CB": "C6", "XM": "U7"}),
        _make_read("supplementary", flag=0x800, seq=_snv_seq("T"), tags={"CB": "C6", "XM": "U8"}),
        _make_read("qc_fail", flag=0x200, seq=_snv_seq("T"), tags={"CB": "C6", "XM": "U9"}),
        _make_read("duplicate", flag=0x400, seq=_snv_seq("T"), tags={"CB": "C6", "XM": "U10"}),
        _make_read("low_mapq", mapq=10, seq=_snv_seq("T"), tags={"CB": "C6", "XM": "U11"}),
        _make_read("nh_multimap", seq=_snv_seq("T"), tags={"CB": "C6", "XM": "U12", "NH": 2}),
        _make_read("xs_tie", seq=_snv_seq("T"), tags={"CB": "C6", "XM": "U13", "AS": 100, "XS": 100}),
        _make_read("minimap2_s2_tie", seq=_snv_seq("T"), tags={"CB": "C6", "XM": "U14", "s1": 90, "s2": 90}),
        _make_read("missing_bc", seq=_snv_seq("T"), tags={"XM": "U15"}),
        _make_read("missing_umi", seq=_snv_seq("T"), tags={"CB": "C6"}),
    ]

    report = count_alleles_in_records(
        [r_c1, r_c2_intron_skip, r_c3_del, r_c4_rev, r_c5_low_bq, *filtered_reads],
        targets=[snv1, snv2],
        contract=contract,
        annotations=anns,
    )
    by_t = report.summary_by_target()
    s1 = by_t[snv1.target_id]
    s2 = by_t[snv2.target_id]

    assert s1.callable_malignant_cells == 2  # C1 (alt) and C4 (ref)
    assert s1.alt_positive_malignant_cells == 1
    assert s1.ref_only_malignant_cells == 1
    assert s1.other_only_malignant_cells == 1  # C3 deletion
    assert s2.callable_malignant_cells == 1  # C1 (alt)
    assert s2.alt_positive_malignant_cells == 1
    # C1 splice junction signature attached to BOTH targets on the same read
    assert "SJ:110-244" in s1.isoform_molecule_counts
    assert "SJ:110-244" in s2.isoform_molecule_counts

    # Verify filter stats recorded every rejection class accurately
    fs = report.read_filter_stats
    assert fs.unmapped == 1
    assert fs.secondary == 1
    assert fs.supplementary == 1
    assert fs.qc_fail == 1
    assert fs.duplicate_flag == 1
    assert fs.low_mapq == 1
    assert fs.ambiguous_multimap == 3
    assert fs.missing_barcode == 1
    assert fs.missing_umi == 1
    assert fs.ref_skip_spliced == 1
    assert fs.low_base_quality == 1

    # Verify reverse-read tracking on C4
    c4_row = next(r for r in report.sparse_counts if r.cell_barcode == "C4")
    assert c4_row.reverse_reads == 1 and c4_row.forward_reads == 0


def test_transcript_strand_orientation_filtering():
    contract = SingleCellAssayContract.kinnex(
        sample_id="PT01", library_id="lib1", library_strandedness="forward"
    )
    snv_plus = DnaConfirmedSnv(
        contig="chr7", pos=104, ref="A", alt="T", expected_transcript_strand="+"
    )
    anns = CellAnnotationTable(
        annotations=(
            CellAnnotation("C1", "lib1", "malignant", passed_qc=True),
            CellAnnotation("C2", "lib1", "malignant", passed_qc=True),
            CellAnnotation("C3", "lib1", "malignant", passed_qc=True),
        ),
        assignment_method="infercnv",
        validated=True,
    )
    records = [
        # Forward read with ts:+ -> genomic '+' (matches)
        _make_read("sense_fwd", flag=0, seq=_snv_seq("T"), tags={"CB": "C1", "XM": "U1", "ts": "+"}),
        # Reverse read with ts:- -> genomic '+' (matches per minimap2 spec)
        _make_read("sense_rev", flag=0x10, seq=_snv_seq("T"), tags={"CB": "C2", "XM": "U2", "ts": "-"}),
        # Reverse read with ts:+ -> genomic '-' (antisense -> rejected when enforced)
        _make_read("antisense_rev", flag=0x10, seq=_snv_seq("T"), tags={"CB": "C3", "XM": "U3", "ts": "+"}),
    ]
    report = count_alleles_in_records(
        records,
        targets=[snv_plus],
        contract=contract,
        annotations=anns,
        config=AlleleCountingConfig(enforce_transcript_strand=True),
    )
    assert report.target_summaries[0].callable_malignant_cells == 2
    assert report.read_filter_stats.wrong_orientation == 1


# ---------------------------------------------------------------------------
# 4. Repeated UMIs, Explicit Conflict Preservation, Isoform & Phased Haplotypes
# ---------------------------------------------------------------------------


def test_umi_dedup_conflicts_isoform_and_phased_haplotype_support():
    contract = SingleCellAssayContract.kinnex(sample_id="PT01", library_id="lib1")
    snv = DnaConfirmedSnv(contig="chr7", pos=104, ref="A", alt="T", gene_name="BRAF")
    anns = CellAnnotationTable(
        annotations=(
            CellAnnotation("C1", "lib1", "malignant", passed_qc=True),
            CellAnnotation("C2", "lib1", "malignant", passed_qc=True),
        ),
        assignment_method="infercnv+markers",
        validated=True,
    )
    records = [
        # C1 / UMI_ALT: 3 identical alt reads -> collapses to 1 alt molecule with ENST_A + PS1000:HP1
        _make_read("r1", seq=_snv_seq("T"), tags={"CB": "C1", "XM": "UMI_ALT", "TX": "ENST000001", "HP": 1, "PS": 1000}),
        _make_read("r2", seq=_snv_seq("T"), tags={"CB": "C1", "XM": "UMI_ALT", "TX": "ENST000001", "HP": 1, "PS": 1000}),
        _make_read("r3", seq=_snv_seq("T"), tags={"CB": "C1", "XM": "UMI_ALT", "TX": "ENST000001", "HP": 1, "PS": 1000}),
        # C1 / UMI_REF: 2 identical ref reads -> collapses to 1 ref molecule with ENST_B + PS1000:HP2
        _make_read("r4", seq=_snv_seq("A"), tags={"CB": "C1", "XM": "UMI_REF", "TX": "ENST000002", "HP": 2, "PS": 1000}),
        _make_read("r5", seq=_snv_seq("A"), tags={"CB": "C1", "XM": "UMI_REF", "TX": "ENST000002", "HP": 2, "PS": 1000}),
        # C1 / UMI_CONFLICT: 3 alt reads + 1 ref read sharing same UMI -> NEVER majority-voted! Ambiguous conflict!
        _make_read("r6", seq=_snv_seq("T"), tags={"CB": "C1", "XM": "UMI_CONFLICT", "TX": "ENST000001", "HP": 1, "PS": 1000}),
        _make_read("r7", seq=_snv_seq("T"), tags={"CB": "C1", "XM": "UMI_CONFLICT", "TX": "ENST000001", "HP": 1, "PS": 1000}),
        _make_read("r8", seq=_snv_seq("T"), tags={"CB": "C1", "XM": "UMI_CONFLICT", "TX": "ENST000001", "HP": 1, "PS": 1000}),
        _make_read("r9", seq=_snv_seq("A"), tags={"CB": "C1", "XM": "UMI_CONFLICT", "TX": "ENST000002", "HP": 2, "PS": 1000}),
        # C2 / UMI_ONLY_CONFLICT: only a conflicting molecule -> NOT callable!
        _make_read("r10", seq=_snv_seq("T"), tags={"CB": "C2", "XM": "UMI_ONLY_CONFLICT", "TX": "ENST1,ENST2"}),
        _make_read("r11", seq=_snv_seq("C"), tags={"CB": "C2", "XM": "UMI_ONLY_CONFLICT", "TX": "ambiguous"}),
    ]
    report = count_alleles_in_records(records, targets=[snv], contract=contract, annotations=anns)
    c1 = next(r for r in report.sparse_counts if r.cell_barcode == "C1")
    c2 = next(r for r in report.sparse_counts if r.cell_barcode == "C2")

    assert c1.alt_molecules == 1 and c1.ref_molecules == 1
    assert c1.ambiguous_molecules == 1 and c1.conflicting_molecules == 1
    assert c1.total_reads == 9  # Reads and molecules stay strictly distinct!
    assert c1.isoform_support == {
        "ENST000001": {"ref": 0, "alt": 1, "other": 0, "ambiguous": 0},
        "ENST000002": {"ref": 1, "alt": 0, "other": 0, "ambiguous": 0},
    }
    assert c1.haplotype_support == {
        "PS1000:HP1": {"ref": 0, "alt": 1, "other": 0, "ambiguous": 0},
        "PS1000:HP2": {"ref": 1, "alt": 0, "other": 0, "ambiguous": 0},
    }

    assert c2.alt_molecules == 0 and c2.ref_molecules == 0
    assert c2.ambiguous_molecules == 1 and c2.conflicting_molecules == 1
    assert c2.isoform_support == {}  # Ambiguous/multi-isoform tags never attributed

    s = report.target_summaries[0]
    assert s.callable_malignant_cells == 1  # C1 only; C2 has only conflicting molecule
    assert s.ambiguous_only_malignant_cells == 1
    assert s.unassessed_malignant_cells == 1
    assert s.pseudobulk_conflicting_molecules == 2
    assert "conflicting_umi_molecules_preserved_as_ambiguous" in s.caveats


# ---------------------------------------------------------------------------
# 5. Missing Coverage = Unassessed, Power/CI, Subcluster Pseudobulk, ASE & Vaxrank
# ---------------------------------------------------------------------------


def test_missing_coverage_is_unassessed_never_zero_fraction():
    contract = SingleCellAssayContract.ont(sample_id="PT01", library_id="lib_ont")
    snv = DnaConfirmedSnv(contig="chr12", pos=25245350, ref="C", alt="T", gene_name="KRAS")
    anns = CellAnnotationTable(
        annotations=tuple(
            CellAnnotation(f"M{i}", "lib_ont", "malignant", passed_qc=True) for i in range(10)
        ),
        assignment_method="infercnv",
        validated=True,
    )
    report = count_alleles_in_records([], targets=[snv], contract=contract, annotations=anns)
    s = report.target_summaries[0]
    assert s.assessment_status == "unassessed"
    assert s.selected_scale == "unassessed"
    assert s.all_malignant_cells == 10
    assert s.callable_malignant_cells == 0
    assert s.unassessed_malignant_cells == 10
    assert s.detected_alt_cell_fraction is None
    assert s.expressed_fraction_estimate is None
    assert s.detection_power is None
    assert s.pseudobulk_vaf is None
    assert "missing_locus_coverage_unassessed" in s.caveats

    vx = evaluate_with_vaxrank_estimator(report, snv.target_id)
    assert vx["selected_scale"] == "unassessed"
    assert vx["selected_clonality"] is None
    assert vx["used_in_ranking"] is False


def test_subcluster_pseudobulk_fallback_and_vaxrank_export(tmp_path):
    contract = SingleCellAssayContract.ont(
        sample_id="PT01_T1",
        library_id="lib_ont_t1",
        specimen_id="SPEC_T1",
        timepoint="T1",
        timepoint_order=1,
        region_id="primary",
    )
    snv = DnaConfirmedSnv(contig="chr7", pos=104, ref="A", alt="T", gene_name="BRAF")

    # 20 malignant cells across 2 subclusters (subA: 10 cells, subB: 10 cells),
    # each with depth=1 molecule; expected_allelic_fraction=0.25 -> per-cell power=0.25 < 0.50!
    # subA pooled depth=10 -> power = 1 - 0.75^10 = 0.9437 >= 0.90, alt=3 >= 2 -> expressing!
    # subB pooled depth=10 -> power = 0.9437 >= 0.90, alt=0 -> not expressing!
    annotations = []
    records = []
    for i in range(10):
        bc_a = f"SUBA_{i}"
        bc_b = f"SUBB_{i}"
        annotations.append(CellAnnotation(bc_a, "lib_ont_t1", "malignant", passed_qc=True, subcluster="subA"))
        annotations.append(CellAnnotation(bc_b, "lib_ont_t1", "malignant", passed_qc=True, subcluster="subB"))
        base_a = "T" if i < 3 else "A"
        records.append(_make_read(f"ra_{i}", seq=_snv_seq(base_a), tags={"CB": bc_a, "UB": f"UA{i}"}))
        records.append(_make_read(f"rb_{i}", seq=_snv_seq("A"), tags={"CB": bc_b, "UB": f"UB{i}"}))

    anns = CellAnnotationTable(
        annotations=tuple(annotations),
        assignment_method="infercnv+markers",
        validated=True,
    )
    cfg = AlleleCountingConfig(expected_allelic_fraction=0.25)
    report = count_alleles_in_records(
        records, targets=[snv], contract=contract, annotations=anns, config=cfg, patient_id="PT01"
    )
    s = report.target_summaries[0]
    assert s.detection_power == pytest.approx(0.25, abs=1e-4)
    assert s.abundance_confounded is True
    assert s.selected_scale == "subcluster_pseudobulk"
    assert s.assessment_status == "subcluster_pseudobulk_fallback"
    assert s.n_powered_subclusters == 2
    assert s.n_expressing_subclusters == 1
    assert s.subcluster_pseudobulk_fraction == pytest.approx(0.5, abs=1e-4)
    assert s.expressed_fraction_estimate == pytest.approx(0.5, abs=1e-4)
    assert "used_malignant_subcluster_pseudobulk_due_to_per_cell_dropout" in s.caveats

    # Matches Vaxrank's expression estimator parameters cleanly
    vx = evaluate_with_vaxrank_estimator(report, snv.target_id, expected_allelic_fraction=0.25)
    assert vx["selected_scale"] == "subcluster_pseudobulk"
    assert vx["selected_clonality"] == pytest.approx(0.5, abs=1e-4)
    assert vx["n_powered_subclusters"] == 2
    assert vx["n_expressing_subclusters"] == 1
    assert vx["detection_power"] == pytest.approx(0.25, abs=1e-4)

    # Vaxrank TumorSingleCellReport export preserves schema, descriptive separation, and distinct counts
    vrep = export_vaxrank_tumor_single_cell_report(report, expected_visits=["T1"])
    assert vrep["schema"] == VAXRANK_TUMOR_SINGLE_CELL_SCHEMA
    assert vrep["inventory"][0]["used_in_ranking"] is False
    ev = vrep["target_evidence"][0]
    assert ev["used_in_ranking"] is False
    assert ev["estimation_level"] == "subcluster_pseudobulk"
    assert ev["exact_alt_supporting_cells"] == 3
    assert ev["exact_alt_evaluable_cells"] == 20
    assert ev["long_read_reads"] == 20
    assert ev["long_read_molecules"] == 20
    assert ev["long_read_malignant_cells"] == 20
    assert ev["subcluster_pseudobulk_values"] == {"subA": 0.3, "subB": 0.0}

    # TSV and JSON exports write cleanly
    jpath = report.save_json(tmp_path / "alleles.json")
    spath = report.write_sparse_tsv(tmp_path / "sparse.tsv")
    tpath = report.write_summary_tsv(tmp_path / "summary.tsv")
    assert json.loads(jpath.read_text(encoding="utf-8"))["schema"] == SCRNA_ALLELE_COUNTS_SCHEMA
    with spath.open(encoding="utf-8") as fh:
        assert len(list(csv.DictReader(fh, delimiter="\t"))) == 20
    with tpath.open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh, delimiter="\t"))
        assert len(rows) == 1 and rows[0]["used_in_ranking"] == "false"


def test_ase_imbalance_and_descriptive_separation_from_dna_ccf():
    contract = SingleCellAssayContract.kinnex(sample_id="PT01", library_id="lib1")
    # Clonal DNA SNV (reference_dna_ccf=1.0), but severe ref-biased ASE in RNA:
    # 10 malignant cells, each with 10 molecules: 9 ref + 1 alt in 2 cells, 10 ref + 0 alt in 8 cells
    # -> pseudobulk 98 ref vs 2 alt (VAF=0.02), detected cells = 2/10 = 0.20, deep-cell p_alt=0.10
    snv = DnaConfirmedSnv(
        contig="chr17", pos=104, ref="G", alt="A", gene_name="TP53", reference_dna_ccf=1.0
    )
    annotations = tuple(
        CellAnnotation(f"M{i}", "lib1", "malignant", passed_qc=True) for i in range(10)
    )
    records = []
    for i in range(10):
        for u in range(10):
            base = "A" if (i < 2 and u == 0) else "G"
            records.append(
                _make_read(
                    f"r_{i}_{u}",
                    contig="chr17",
                    pos=100,
                    seq=_snv_seq(base),
                    tags={"CB": f"M{i}", "XM": f"U{u}"},
                )
            )
    anns = CellAnnotationTable(annotations=annotations, assignment_method="infercnv", validated=True)
    report = count_alleles_in_records(records, targets=[snv], contract=contract, annotations=anns)
    s = report.target_summaries[0]

    assert s.evidence_type == "scrna_expressed_allele"
    assert s.is_descriptive_only is True
    assert s.used_in_ranking is False
    assert s.distinct_from_dna_ccf is True
    assert s.dna_ccf_note == DNA_CCF_SEPARATION_NOTE
    assert s.reference_dna_ccf == 1.0
    assert s.pseudobulk_ref_molecules == 98
    assert s.pseudobulk_alt_molecules == 2
    assert s.pseudobulk_vaf == pytest.approx(0.02, abs=1e-4)
    assert s.allele_specific_expression_imbalance is True
    assert s.ase_p_value is not None and s.ase_p_value < 1e-6
    assert "allele_specific_expression_skew_ref_biased" in s.caveats
    # Confirm Wilson CI & exact binomial p-value helpers directly
    lo, hi = wilson_score_interval(2, 10)
    assert 0.0 < lo < 0.20 < hi < 1.0
    assert exact_binomial_two_sided_pvalue(2, 100, 0.5) < 1e-6


# ---------------------------------------------------------------------------
# 6. Parallel vs Sequential Equivalence, Shard Boundaries & Spillable Merge
# ---------------------------------------------------------------------------


def test_parallel_sequential_shard_boundary_and_spill_equivalence():
    lib1 = SingleCellAssayContract.kinnex(sample_id="PT01", library_id="lib_kinnex")
    lib2 = SingleCellAssayContract.ont(sample_id="PT01", library_id="lib_ont")
    targets = [
        DnaConfirmedSnv(contig="chr1", pos=104, ref="A", alt="G", gene_name="NRAS"),
        DnaConfirmedSnv(contig="chr7", pos=104, ref="A", alt="T", gene_name="BRAF"),
        DnaConfirmedSnv(contig="chr12", pos=104, ref="C", alt="T", gene_name="KRAS"),
    ]

    annotations = []
    for lib_id in ("lib_kinnex", "lib_ont"):
        for i in range(12):
            status = "malignant" if i < 8 else ("indeterminate" if i < 10 else "doublet")
            sub = "sub1" if i < 4 else ("sub2" if i < 8 else None)
            annotations.append(
                CellAnnotation(f"CELL_{i:02d}", lib_id, status, passed_qc=True, subcluster=sub)
            )
    anns = CellAnnotationTable(annotations=tuple(annotations), assignment_method="infercnv+scrublet", validated=True)

    # Deliberately interleave contigs and split duplicate / conflicting UMIs across many shard boundaries!
    recs_lib1: list[AlignmentRecord] = []
    recs_lib2: list[AlignmentRecord] = []
    contigs = [("chr1", "A", "G"), ("chr7", "A", "T"), ("chr12", "C", "T")]
    for rep in range(3):
        for contig, ref_b, alt_b in contigs:
            for i in range(12):
                bc = f"CELL_{i:02d}"
                # UMI_SHARED repeated across all 3 passes (split across different batches!)
                # For i == 0 on chr7, pass 2 conflicts (ref vs alt) across shard boundary!
                if i == 0 and contig == "chr7" and rep == 2:
                    base = ref_b
                else:
                    base = alt_b if (i % 2 == 0) else ref_b
                recs_lib1.append(
                    _make_read(
                        f"k_{contig}_{i}_{rep}",
                        contig=contig,
                        pos=100,
                        seq=_snv_seq(base),
                        tags={"CB": bc, "XM": f"UMI_{i % 3}", "TX": f"TX_{contig}", "HP": (i % 2) + 1},
                    )
                )
                recs_lib2.append(
                    _make_read(
                        f"o_{contig}_{i}_{rep}",
                        contig=contig,
                        pos=100,
                        seq=_snv_seq(alt_b if i % 3 == 0 else ref_b),
                        tags={"CB": bc, "UB": f"UMI_{i % 3}", "HP": 1, "PS": 500},
                    )
                )
        # Add some non-target contig noise
        recs_lib1.append(_make_read(f"noise_{rep}", contig="chr22", pos=100, seq="ACGTACGTAC", tags={"CB": "CELL_00", "XM": "N1"}))

    def _run_inputs() -> list[LibraryAlignmentInput]:
        return [
            LibraryAlignmentInput(contract=lib1, records=list(recs_lib1)),
            LibraryAlignmentInput(contract=lib2, records=list(recs_lib2)),
        ]

    # 1. Sequential, large batch, no disk spill
    rep_seq_mem = count_alleles_sequential(
        _run_inputs(),
        targets=targets,
        annotations=anns,
        config=AlleleCountingConfig(batch_size=4096, spill_threshold_records=50000),
    )
    assert rep_seq_mem.execution_stats.spill_runs == 0

    # 2. Sequential, tiny batch (2) + aggressive disk spill (5) -> forces many shard boundaries & k-way merge
    rep_seq_spill = count_alleles_sequential(
        _run_inputs(),
        targets=targets,
        annotations=anns,
        config=AlleleCountingConfig(batch_size=2, spill_threshold_records=5),
    )
    assert rep_seq_spill.execution_stats.spill_runs >= 3
    assert rep_seq_spill.execution_stats.batches_processed > rep_seq_mem.execution_stats.batches_processed

    # 3. Parallel (workers=4, thread backend), tiny batch + aggressive disk spill
    rep_par_thread = count_alleles_parallel(
        _run_inputs(),
        targets=targets,
        annotations=anns,
        config=AlleleCountingConfig(batch_size=2, spill_threshold_records=5),
        workers=4,
        parallel_backend="thread",
    )
    assert rep_par_thread.execution_stats.spill_runs >= 3
    assert rep_par_thread.execution_stats.workers == 4

    # 4. Parallel (workers=2, process backend), small batch + spill
    rep_par_proc = count_alleles_parallel(
        _run_inputs(),
        targets=targets,
        annotations=anns,
        config=AlleleCountingConfig(batch_size=3, spill_threshold_records=7),
        workers=2,
        parallel_backend="process",
    )
    assert rep_par_proc.execution_stats.spill_runs >= 2
    assert rep_par_proc.execution_stats.workers == 2

    # Assert exact equivalence across ALL FOUR execution modes!
    def _canonical_payload(rep):
        d = rep.to_dict()
        d.pop("execution_stats")
        return d

    baseline = _canonical_payload(rep_seq_mem)
    assert _canonical_payload(rep_seq_spill) == baseline
    assert _canonical_payload(rep_par_thread) == baseline
    assert _canonical_payload(rep_par_proc) == baseline
    assert rep_seq_mem.execution_stats.unique_molecules_merged == rep_par_proc.execution_stats.unique_molecules_merged

    # Verify cross-shard conflicting UMI for CELL_00 on chr7 in lib_kinnex was preserved!
    c0_chr7 = next(
        r for r in rep_par_proc.sparse_counts
        if r.library_id == "lib_kinnex" and r.cell_barcode == "CELL_00" and r.contig == "chr7"
    )
    assert c0_chr7.conflicting_molecules == 1 and c0_chr7.ambiguous_molecules == 1


# ---------------------------------------------------------------------------
# 7. Pure-Stdlib SAM/BAM Readers, Truncated Streams & Prepared-BAM / Command Audits
# ---------------------------------------------------------------------------


def test_real_bgzf_bam_reading_and_truncated_stream_rejection(tmp_path):
    contract = SingleCellAssayContract.kinnex(sample_id="PT01", library_id="lib_bam")
    snv = DnaConfirmedSnv(contig="chr7", pos=104, ref="A", alt="T", gene_name="BRAF")
    anns = CellAnnotationTable(
        annotations=(
            CellAnnotation("BC1", "lib_bam", "malignant", passed_qc=True),
            CellAnnotation("BC2", "lib_bam", "malignant", passed_qc=True),
        ),
        assignment_method="infercnv",
        validated=True,
    )
    recs = [
        _make_read("b1", contig="chr7", pos=100, seq=_snv_seq("T"), tags={"CB": "BC1", "XM": "U1", "HP": 1, "PS": 100, "TX": "ENST1"}),
        _make_read("b2", contig="chr7", pos=100, seq=_snv_seq("A"), tags={"CB": "BC2", "XM": "U2", "HP": 2, "PS": 100, "TX": "ENST2"}),
    ]
    bam_path = _write_test_bam(tmp_path / "valid.bam", [("chr7", 10000)], recs, include_eof=True)

    # Prepared BAM validation passes on barcoded BAM
    check = validate_prepared_scrna_bam(bam_path, contract)
    assert check.ok is True
    assert check.reads_with_both_tags == 2

    # Round-trip BAM counting matches in-memory counting
    parsed = list(iter_bam_records(bam_path))
    assert len(parsed) == 2
    assert parsed[0].tags["CB"] == "BC1" and parsed[0].tags["XM"] == "U1" and parsed[0].tags["HP"] == 1

    rep_bam = count_alleles_sequential(
        [LibraryAlignmentInput(contract=contract, path=bam_path)],
        targets=[snv],
        annotations=anns,
    )
    assert rep_bam.target_summaries[0].alt_positive_malignant_cells == 1
    assert rep_bam.target_summaries[0].ref_only_malignant_cells == 1

    # Missing 28-byte BGZF EOF block -> TruncatedStreamError
    no_eof_bam = _write_test_bam(tmp_path / "no_eof.bam", [("chr7", 10000)], recs, include_eof=False)
    with pytest.raises(TruncatedStreamError, match="BGZF EOF"):
        count_alleles_sequential(
            [LibraryAlignmentInput(contract=contract, path=no_eof_bam)],
            targets=[snv],
            annotations=anns,
        )

    # Mid-stream truncated BAM -> TruncatedStreamError (even with parallel workers!)
    trunc_bam = tmp_path / "mid_trunc.bam"
    raw = bam_path.read_bytes()
    trunc_bam.write_bytes(raw[: len(raw) // 2])
    with pytest.raises(TruncatedStreamError):
        count_alleles_parallel(
            [LibraryAlignmentInput(contract=contract, path=trunc_bam)],
            targets=[snv],
            annotations=anns,
            workers=2,
            parallel_backend="thread",
        )

    # Prepared BAM without CB/XM tags (e.g. bulk or tag-stripped alignment) fails preflight check
    stripped_recs = [_make_read("s1", contig="chr7", pos=100, seq=_snv_seq("T"), tags={"AS": 50})]
    stripped_bam = _write_test_bam(tmp_path / "stripped.bam", [("chr7", 10000)], stripped_recs, include_eof=True)
    bad_check = validate_prepared_scrna_bam(stripped_bam, contract)
    assert bad_check.ok is False
    assert any("barcode tag" in msg for msg in bad_check.issues)


def test_truncated_sam_streams_and_loaders(tmp_path):
    # Truncated SAM line (< 11 columns)
    with pytest.raises(TruncatedStreamError, match="expected >= 11"):
        list(iter_sam_records(["r1\t0\tchr7\t100\t60\t10M"]))

    # Mismatched CIGAR vs SEQ length (truncated sequence)
    with pytest.raises(TruncatedStreamError, match="CIGAR query length"):
        list(iter_sam_records(["r1\t0\tchr7\t100\t60\t10M\t*\t0\t0\tACGT\tIIII\tCB:Z:BC1\tXM:Z:U1"]))

    # Mismatched QUAL length
    with pytest.raises(TruncatedStreamError, match="QUAL length"):
        list(iter_sam_records(["r1\t0\tchr7\t100\t60\t4M\t*\t0\t0\tACGT\tII\tCB:Z:BC1\tXM:Z:U1"]))

    # Truncated gzipped SAM stream
    sam_gz = tmp_path / "trunc.sam.gz"
    full_gz = gzip.compress(b"@SQ\tSN:chr7\tLN:1000\nr1\t0\tchr7\t100\t60\t4M\t*\t0\t0\tACGT\tIIII\tCB:Z:BC1\tXM:Z:U1\n")
    sam_gz.write_bytes(full_gz[: len(full_gz) - 10])
    with pytest.raises(TruncatedStreamError):
        list(iter_sam_records(sam_gz))

    # VCF & annotation TSV loaders
    vcf = tmp_path / "somatic.vcf"
    vcf.write_text(
        "##fileformat=VCFv4.2\n"
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n"
        "chr7\t104\t.\tA\tT\t.\tPASS\tGENE=BRAF\n"
        "chr7\t104\t.\tA\tT\t.\tPASS\tGENE=BRAF\n"  # duplicate deduplicated
        "chr7\t200\t.\tAT\tA\t.\tPASS\tGENE=BRAF\n"  # indel skipped
        "chr1\t500\t.\tC\tG\t.\tLowQual\tGENE=NRAS\n",  # non-PASS skipped
        encoding="utf-8",
    )
    snvs = load_dna_confirmed_snvs_vcf(vcf)
    assert len(snvs) == 1 and snvs[0].gene_name == "BRAF" and snvs[0].pos == 104

    tsv = tmp_path / "cells.tsv"
    tsv.write_text(
        "library_id\tcell_barcode\tstatus\tpassed_qc\tsubcluster\n"
        "lib1\tBC1\tmalignant\ttrue\tsub1\n"
        "lib1\tBC2\tindeterminate\ttrue\t\n"
        "lib1\tBC3\tdoublet\ttrue\t\n"
        "lib1\tBC4\tmalignant\tfalse\t\n",
        encoding="utf-8",
    )
    table = load_cell_annotations_tsv(tsv, assignment_method="infercnv+scrublet")
    totals = table.status_totals(["lib1"])
    assert totals == {
        "total_annotated_barcodes": 4,
        "qc_failed": 1,
        "malignant": 1,
        "non_malignant": 0,
        "indeterminate": 1,
        "doublet": 1,
    }


def test_audit_kinnex_isoseq_commands_catches_tag_stripping():
    # Current samtools fastq | minimap2 without -T / -y strips CB/XM tags!
    bad_cmds = [
        "skera split raw.bam mas_adapters.fasta seg.bam",
        "isoseq correct --barcodes whitelist.txt fltnc.bam corr.bam",
        "isoseq groupdedup corr.bam dedup.bam",
        "samtools fastq -@ 8 dedup.bam | minimap2 -ax splice:hq -uf --secondary=no ref.fa - | samtools sort -o aligned.bam -",
    ]
    findings = audit_kinnex_isoseq_commands(bad_cmds)
    codes = {f.code for f in findings if f.severity == "error"}
    assert "SAMTOOLS_FASTQ_MISSING_TAG_COPY" in codes
    assert "MINIMAP2_MISSING_TAG_PROPAGATION" in codes

    # Fixed pipeline with -T CB,XM and minimap2 -y passes cleanly
    good_cmds = [
        "skera split raw.bam mas_adapters.fasta seg.bam",
        "isoseq correct --barcodes whitelist.txt fltnc.bam corr.bam",
        "isoseq groupdedup corr.bam dedup.bam",
        "samtools fastq -@ 8 -T CB,XM dedup.bam | minimap2 -ax splice:hq -uf -y --secondary=no ref.fa - | samtools sort -o aligned.bam -",
    ]
    good_findings = audit_kinnex_isoseq_commands(good_cmds)
    assert not [f for f in good_findings if f.severity == "error"]

    # Validate the currently generated magnetar scrna-kinnex runplz script separately (#39)
    from magnetar import PipelineInputs, build_plan, render_runplz_script

    plan = build_plan(
        PipelineInputs(
            sample="PT_KINNEX_AUDIT",
            rna_bam="/data/kinnex.bam",
            reference_fasta="/ref/GRCh38.fa",
            annotation_gtf="/ref/genes.gtf",
            transcriptome_fasta="/ref/cdna.fa",
            long_reads=True,
        ),
        output="/tmp/kinnex_audit",
        preset="scrna-kinnex",
        backend="local",
    )
    script = render_runplz_script(plan)
    assert set(plan.missing_resources) == {"--kinnex-adapters", "--isoseq-primers", "--barcode-whitelist"}
    script_findings = audit_kinnex_isoseq_commands([script.replace("{shlex.quote(str(mm_bin))}", "minimap2")])
    assert not [f for f in script_findings if f.severity == "error"]


def test_duplicate_loci_missing_library_annotations_missing_bq_and_estimator_overrides():
    lib1 = SingleCellAssayContract.kinnex(
        sample_id="PT01", library_id="lib1", fallback_umi_tags=("UB",)
    )
    lib2 = SingleCellAssayContract.ont(sample_id="PT01", library_id="lib2")
    anns_lib1_only = CellAnnotationTable(
        annotations=tuple(
            CellAnnotation(f"C{i}", "lib1", "malignant", passed_qc=True, subcluster="sub1" if i < 5 else "sub2")
            for i in range(10)
        ),
        assignment_method="infercnv",
        validated=True,
    )
    snv_a = DnaConfirmedSnv(contig="chr7", pos=104, ref="A", alt="T", target_id="t_a")
    snv_dup = DnaConfirmedSnv(contig="7", pos=103, ref="GA", alt="GT", target_id="t_dup")

    # Duplicate normalized locus rejected
    with pytest.raises(ValueError, match="Duplicate normalized SNV locus"):
        count_alleles_in_records([], targets=[snv_a, snv_dup], contract=lib1, annotations=anns_lib1_only)

    # Missing annotations for lib2 rejected (never reuses lib1 barcodes!)
    with pytest.raises(ValueError, match="No cell annotations found for library_id='lib2'"):
        count_alleles_sequential(
            [
                LibraryAlignmentInput(contract=lib1, records=[]),
                LibraryAlignmentInput(contract=lib2, records=[]),
            ],
            targets=[snv_a],
            annotations=anns_lib1_only,
        )

    # Missing base quality ('*') rejected by default, allowed when allow_missing_base_quality=True
    recs = [
        _make_read(
            f"r{i}",
            seq=_snv_seq("T" if i < 6 else "A"),
            qual="*",
            tags={"CB": f"C{i}", "UB": f"U{i}"},  # exercises fallback_umi_tags=("UB",)
        )
        for i in range(10)
    ]
    rep_strict = count_alleles_in_records(recs, targets=[snv_a], contract=lib1, annotations=anns_lib1_only)
    assert rep_strict.target_summaries[0].assessment_status == "unassessed"
    assert rep_strict.read_filter_stats.missing_base_quality == 10

    rep_allow = count_alleles_in_records(
        recs,
        targets=[snv_a],
        contract=lib1,
        annotations=anns_lib1_only,
        config=AlleleCountingConfig(allow_missing_base_quality=True),
    )
    assert rep_allow.target_summaries[0].callable_malignant_cells == 10
    assert rep_allow.target_summaries[0].alt_positive_malignant_cells == 6

    # evaluate_with_vaxrank_estimator honors custom power/covered-cell thresholds dynamically
    vx_per_cell = evaluate_with_vaxrank_estimator(
        rep_allow, snv_a.target_id, expected_allelic_fraction=0.60, min_scrna_detection_power=0.50
    )
    assert vx_per_cell["selected_scale"] == "per_cell"
    vx_sub = evaluate_with_vaxrank_estimator(
        rep_allow, snv_a.target_id, expected_allelic_fraction=0.40, min_scrna_detection_power=0.50
    )
    assert vx_sub["selected_scale"] == "subcluster_pseudobulk"
    vx_un = evaluate_with_vaxrank_estimator(
        rep_allow, snv_a.target_id, expected_allelic_fraction=0.10, min_scrna_detection_power=0.50
    )
    assert vx_un["selected_scale"] == "unassessed"

    # workers=1 delegates cleanly to sequential
    rep_w1 = count_alleles_parallel(
        [LibraryAlignmentInput(contract=lib1, records=recs)],
        targets=[snv_a],
        annotations=anns_lib1_only,
        config=AlleleCountingConfig(allow_missing_base_quality=True),
        workers=1,
    )
    assert rep_w1.execution_stats.mode == "sequential"
    assert rep_w1.target_summaries[0].alt_positive_malignant_cells == 6

