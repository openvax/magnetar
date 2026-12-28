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

"""Specimen-scoped DNA SV and RNA fusion reconciliation and CDS translation.

Connects somatic structural variant breakends (``sv.vcf.gz``) to RNA fusion
junctions (``pbfusion.breakpoints.groups.bed``, Arriba ``fusions.tsv``,
STAR-Fusion coding-effect tables), translates coding fusion junctions from a
reference FASTA and GTF annotation into Vaxrank/Topiary-compatible chimeric
peptides, preserves explicit untranslatable and discordant records for audit,
and reports DNA SV identifiers deduplicated against translated RNA fusions.
"""

from __future__ import annotations

import csv
import gzip
import json
import re
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Self, TextIO

from .consensus import canonical_chrom

FUSION_RECONCILIATION_SCHEMA = "magnetar.fusion_reconciliation.v1"

STANDARD_CODON_TABLE: dict[str, str] = {
    "TTT": "F", "TTC": "F", "TTA": "L", "TTG": "L",
    "TCT": "S", "TCC": "S", "TCA": "S", "TCG": "S",
    "TAT": "Y", "TAC": "Y", "TAA": "*", "TAG": "*",
    "TGT": "C", "TGC": "C", "TGA": "*", "TGG": "W",
    "CTT": "L", "CTC": "L", "CTA": "L", "CTG": "L",
    "CCT": "P", "CCC": "P", "CCA": "P", "CCG": "P",
    "CAT": "H", "CAC": "H", "CAA": "Q", "CAG": "Q",
    "CGT": "R", "CGC": "R", "CGA": "R", "CGG": "R",
    "ATT": "I", "ATC": "I", "ATA": "I", "ATG": "M",
    "ACT": "T", "ACC": "T", "ACA": "T", "ACG": "T",
    "AAT": "N", "AAC": "N", "AAA": "K", "AAG": "K",
    "AGT": "S", "AGC": "S", "AGA": "R", "AGG": "R",
    "GTT": "V", "GTC": "V", "GTA": "V", "GTG": "V",
    "GCT": "A", "GCC": "A", "GCA": "A", "GCG": "A",
    "GAT": "D", "GAC": "D", "GAA": "E", "GAG": "E",
    "GGT": "G", "GGC": "G", "GGA": "G", "GGG": "G",
}

_COMPLEMENT_TABLE = str.maketrans("ACGTNacgtn", "TGCANtgcan")
_BND_RE = re.compile(r"^(?P<pre>[ACGTN.]*)(?P<br1>[\[\]])(?P<chrom>[^:\[\]]+):(?P<pos>\d+)(?P<br2>[\[\]])(?P<post>[ACGTN.]*)$", re.IGNORECASE)
_GTF_ATTR_RE = re.compile(r'([A-Za-z0-9_]+)\s+"([^"]*)"')
_NULL_TOKENS = frozenset({"", ".", "na", "n/a", "nan", "none", "null", "-"})

# Exact HGNC/IMGT adaptive immune receptor V/D/J/C gene segment patterns.
# Anchored carefully so unrelated genes (e.g. IGHMBP2, IGLL1, TRAF1, TRDN) never match.
_IMMUNE_RECEPTOR_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("IGH", re.compile(r"^IGH(?:[VDJ](?:[0-9]|OR|$)|[GAE][0-9P]*$|M$|D$|C[A-Z0-9-]*$)")),
    ("IGK", re.compile(r"^IGK(?:[VJ](?:[0-9]|D|OR|$)|C$)")),
    ("IGL", re.compile(r"^IGL(?:[VJ](?:[0-9]|OR|$)|C[0-9P]*$)")),
    # TRD sits physically inside the TRA locus on chr14q11 and physiologically recombines with TRA.
    ("TRA/TRD", re.compile(r"^(?:TRA(?:[VJ](?:[0-9]|DV|$)|C$)|TRD(?:[VDJ][0-9]|C$))")),
    ("TRB", re.compile(r"^TRB(?:[VDJ](?:[0-9]|OR|$)|C[12P]?$)")),
    ("TRG", re.compile(r"^TRG(?:[VJ](?:[0-9]|P|$)|C[12]?$)")),
)


def immune_receptor_locus(gene_symbol: str) -> str | None:
    """Return the adaptive immune receptor locus name if ``gene_symbol`` is an IG/TCR V/D/J/C segment.

    Parameters
    ----------
    gene_symbol : str
        HGNC gene symbol (for example ``"IGHV3-43"``, ``"IGKC"``, or ``"TRBV20-1"``).

    Returns
    -------
    str or None
        One of ``"IGH"``, ``"IGK"``, ``"IGL"``, ``"TRA/TRD"``, ``"TRB"``, ``"TRG"``,
        or ``None`` for non-receptor genes (including ``IGHMBP2``, ``IGLL1``, ``TRAF1``).
    """
    token = clean_fusion_text(gene_symbol).upper()
    if not token:
        return None
    for locus, pattern in _IMMUNE_RECEPTOR_PATTERNS:
        if pattern.match(token):
            return locus
    return None


def is_physiological_immune_receptor_rearrangement(gene1: str, gene2: str) -> bool:
    """Return True when both fusion partners are V/D/J/C segments of the same IG or TCR locus.

    Physiological B-cell immunoglobulin and T-cell receptor V(D)J recombination in
    infiltrating lymphocytes or B-lymphoblastoid lines creates high-read spliced RNA
    junctions that are not somatic tumor fusions. Cross-locus oncogenic translocations
    pairing a non-receptor gene with an IG/TCR enhancer (such as ``MYC--IGHM`` or
    ``BCL2--IGHJ6``) return ``False`` and remain eligible for translation.
    """
    tokens1 = [tok for tok in (clean_fusion_text(t) for t in str(gene1 or "").split(",")) if tok]
    tokens2 = [tok for tok in (clean_fusion_text(t) for t in str(gene2 or "").split(",")) if tok]
    if not tokens1 or not tokens2:
        return False
    loci1 = {immune_receptor_locus(t) for t in tokens1}
    loci2 = {immune_receptor_locus(t) for t in tokens2}
    if None in loci1 or None in loci2:
        return False
    return len(loci1) == 1 and loci1 == loci2

TRANSLATED_FUSION_TSV_COLUMNS: tuple[str, ...] = (
    "gene1",
    "gene2",
    "gene_id1",
    "gene_id2",
    "transcript_id1",
    "transcript_id2",
    "breakpoint1",
    "breakpoint2",
    "strand1",
    "strand2",
    "reading_frame",
    "peptide_sequence",
    "junction_position",
    "split_codon",
    "confidence",
    "junction_reads",
    "spanning_fragments",
    "caller",
    "dna_reconciliation_status",
    "dna_sv_id",
    "dna_sv_type",
    "dna_distance_bp",
    "specimen_id",
    "sequence_provenance",
    "source_protein_completeness",
)


def reverse_complement(seq: str) -> str:
    """Return the DNA reverse complement of ``seq``."""
    return seq.translate(_COMPLEMENT_TABLE)[::-1]


def open_maybe_gzip_text(path: str | Path) -> TextIO:
    """Open a plain or gzip/bgzip text file in UTF-8 mode."""
    p = Path(path)
    with p.open("rb") as probe:
        magic = probe.read(2)
    if p.suffix.lower() == ".gz" or magic == b"\x1f\x8b":
        return gzip.open(p, "rt", encoding="utf-8", errors="replace", newline="")
    return p.open("r", encoding="utf-8", errors="replace", newline="")


def clean_fusion_text(value: Any) -> str:
    """Normalize optional tabular tokens, mapping sentinel nulls to ``''``."""
    if value is None:
        return ""
    text = str(value).strip()
    return "" if text.lower() in _NULL_TOKENS else text


def parse_strand(value: Any) -> str:
    """Parse an explicit genomic strand token (``+`` or ``-``), preserving minus strand."""
    if value is None:
        return ""
    text = str(value).strip()
    return text if text in ("+", "-") else ""


def parse_safe_int(value: Any) -> int | None:
    """Parse a nonnegative integer from a tabular or INFO field value."""
    text = clean_fusion_text(value)
    if not text:
        return None
    try:
        return int(float(text))
    except ValueError:
        return None


def strip_ensembl_version(identifier: str) -> str:
    """Strip an Ensembl ``.version`` suffix from ``ENSG``/``ENST`` IDs."""
    text = clean_fusion_text(identifier)
    if text.upper().startswith(("ENSG", "ENST", "ENSP")) and "." in text:
        return text.split(".", 1)[0]
    return text


def normalize_fusion_confidence(raw: str | None, *, support_reads: int | None = None) -> str:
    """Normalize caller confidence labels into Topiary/Vaxrank ``high``/``medium``/``low``."""
    tok = clean_fusion_text(raw).lower()
    if tok in ("high", "medium", "low"):
        return tok
    if tok in ("pass", "tier1", "strong"):
        return "high"
    if tok in ("tier2", "moderate"):
        return "medium"
    if tok in ("tier3", "weak", "filter"):
        return "low"
    if support_reads is not None:
        if support_reads >= 5:
            return "high"
        if support_reads >= 3:
            return "medium"
        return "low"
    return "medium"


@dataclass(frozen=True)
class DnaSvBreakpoint:
    """Parsed somatic structural variant breakpoint pair from a DNA SV VCF."""

    sv_id: str
    sv_type: str
    chrom1: str
    pos1: int
    chrom2: str
    pos2: int
    orientation: str = ""
    support_reads: int | None = None
    filt: str = "PASS"
    specimen_id: str = ""
    source_path: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RnaFusionJunction:
    """Parsed RNA fusion junction from pbfusion, Arriba, STAR-Fusion, or generic TSV."""

    fusion_id: str
    caller: str
    gene1: str
    gene2: str
    chrom1: str
    pos1: int | None
    strand1: str
    chrom2: str
    pos2: int | None
    strand2: str
    gene_id1: str = ""
    gene_id2: str = ""
    transcript_id1: str = ""
    transcript_id2: str = ""
    junction_reads: int | None = None
    spanning_fragments: int | None = None
    confidence: str = "medium"
    reading_frame: str = ""
    peptide_sequence: str = ""
    junction_position: int | None = None
    split_codon: bool = False
    specimen_id: str = ""
    source_path: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class TranscriptModel:
    """Coding transcript exon and CDS structure parsed from a GTF annotation."""

    transcript_id: str
    gene_id: str
    gene_name: str
    chrom: str
    strand: str
    cds_exons: tuple[tuple[int, int, int], ...]  # (1-based start, 1-based end, frame)
    exons: tuple[tuple[int, int], ...]  # (1-based start, 1-based end)

    @property
    def cds_length(self) -> int:
        return sum(end - start + 1 for start, end, _ in self.cds_exons)


@dataclass(frozen=True)
class TranslatedFusionPeptide:
    """Translated chimeric fusion peptide ready for Vaxrank/Topiary ingestion."""

    peptide_sequence: str
    junction_position: int
    split_codon: bool
    reading_frame: str
    transcript_id1: str
    transcript_id2: str
    gene_id1: str
    gene_id2: str
    source_protein_completeness: str
    sequence_provenance: str
    stop_codon_found: bool
    gene_name1: str = ""
    gene_name2: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ReconciledFusionRecord:
    """Reconciled DNA SV and RNA fusion record with translation and audit metadata."""

    fusion_id: str
    gene1: str
    gene2: str
    gene_id1: str
    gene_id2: str
    transcript_id1: str
    transcript_id2: str
    breakpoint1: str
    breakpoint2: str
    strand1: str
    strand2: str
    caller: str
    specimen_id: str
    junction_reads: int | None
    spanning_fragments: int | None
    confidence: str
    reconciliation_status: str  # DNA_RNA_CONCORDANT | RNA_ONLY | DNA_ONLY
    discordance_reason: str
    dna_sv_id: str
    dna_sv_type: str
    dna_breakpoint1: str
    dna_breakpoint2: str
    dna_orientation: str
    dna_distance_bp: int | None
    dna_support_reads: int | None
    orientation_compatible: bool | None
    translatable: bool
    rejection_reason: str
    reading_frame: str
    peptide_sequence: str
    junction_position: int | None
    split_codon: bool
    sequence_provenance: str
    source_protein_completeness: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_vaxrank_tsv_row(self) -> dict[str, str]:
        """Format this translatable fusion as a Vaxrank/Topiary TSV row."""
        return {
            "gene1": self.gene1,
            "gene2": self.gene2,
            "gene_id1": self.gene_id1,
            "gene_id2": self.gene_id2,
            "transcript_id1": self.transcript_id1,
            "transcript_id2": self.transcript_id2,
            "breakpoint1": self.breakpoint1,
            "breakpoint2": self.breakpoint2,
            "strand1": self.strand1,
            "strand2": self.strand2,
            "reading_frame": self.reading_frame,
            "peptide_sequence": self.peptide_sequence,
            "junction_position": "" if self.junction_position is None else str(self.junction_position),
            "split_codon": "true" if self.split_codon else "false",
            "confidence": self.confidence,
            "junction_reads": "" if self.junction_reads is None else str(self.junction_reads),
            "spanning_fragments": "" if self.spanning_fragments is None else str(self.spanning_fragments),
            "caller": self.caller,
            "dna_reconciliation_status": self.reconciliation_status,
            "dna_sv_id": self.dna_sv_id,
            "dna_sv_type": self.dna_sv_type,
            "dna_distance_bp": "" if self.dna_distance_bp is None else str(self.dna_distance_bp),
            "specimen_id": self.specimen_id,
            "sequence_provenance": self.sequence_provenance,
            "source_protein_completeness": self.source_protein_completeness,
        }


@dataclass(frozen=True)
class FusionReconciliationResult:
    """Complete output of specimen-scoped DNA SV and RNA fusion reconciliation."""

    schema: str
    sample_id: str
    specimen_id: str
    dna_specimen_id: str
    rna_specimen_id: str
    records: tuple[ReconciledFusionRecord, ...]
    translated_tsv_path: str | None
    report_json_path: str | None
    deduplicated_dna_sv_ids: tuple[str, ...]
    counts: dict[str, int]
    warnings: tuple[str, ...] = ()

    @property
    def translatable_records(self) -> tuple[ReconciledFusionRecord, ...]:
        return tuple(rec for rec in self.records if rec.translatable)

    @property
    def untranslatable_records(self) -> tuple[ReconciledFusionRecord, ...]:
        return tuple(
            rec for rec in self.records if rec.reconciliation_status != "DNA_ONLY" and not rec.translatable
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "sample_id": self.sample_id,
            "specimen_id": self.specimen_id,
            "dna_specimen_id": self.dna_specimen_id,
            "rna_specimen_id": self.rna_specimen_id,
            "translated_tsv_path": self.translated_tsv_path,
            "report_json_path": self.report_json_path,
            "deduplicated_dna_sv_ids": list(self.deduplicated_dna_sv_ids),
            "counts": dict(self.counts),
            "warnings": list(self.warnings),
            "records": [rec.to_dict() for rec in self.records],
        }


class IndexedFastaReader:
    """Fast random-access DNA sequence reader supporting ``.fai`` or plain FASTA.

    Parameters
    ----------
    fasta_path : str or pathlib.Path
        Path to a plain uncompressed reference FASTA file. If a companion
        ``<fasta>.fai`` index exists, intervals are fetched with ``O(1)`` file
        seeks; otherwise sequences are loaded into memory on first use.
    """

    def __init__(self, fasta_path: str | Path) -> None:
        self.path = Path(fasta_path).expanduser().resolve()
        if not self.path.is_file():
            raise FileNotFoundError(f"Reference FASTA not found: {self.path}")
        self._fai: dict[str, tuple[int, int, int, int]] = {}
        self._alias_map: dict[str, str] = {}
        self._fh = None
        self._seqs: dict[str, str] | None = None
        fai_path = Path(f"{self.path}.fai")
        if fai_path.is_file():
            with fai_path.open("r", encoding="utf-8") as handle:
                for line in handle:
                    cols = line.rstrip("\r\n").split("\t")
                    if len(cols) >= 5:
                        name = cols[0]
                        self._fai[name] = (int(cols[1]), int(cols[2]), int(cols[3]), int(cols[4]))
                        self._alias_map.setdefault(canonical_chrom(name), name)

    def __enter__(self) -> Self:
        if self._fai and self._fh is None:
            self._fh = self.path.open("rb")
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def close(self) -> None:
        if self._fh is not None:
            self._fh.close()
            self._fh = None

    def _load_plain(self) -> None:
        if self._seqs is not None:
            return
        seqs: dict[str, list[str]] = {}
        cur: str | None = None
        with open_maybe_gzip_text(self.path) as fh:
            for raw in fh:
                line = raw.strip()
                if not line:
                    continue
                if line.startswith(">"):
                    cur = line[1:].split()[0]
                    seqs[cur] = []
                    self._alias_map.setdefault(canonical_chrom(cur), cur)
                elif cur is not None:
                    seqs[cur].append(line.upper())
        self._seqs = {k: "".join(v) for k, v in seqs.items()}

    def resolve_contig(self, chrom: str) -> str | None:
        """Resolve ``chrom`` to the FASTA contig name, matching ``chr`` aliases."""
        if self._fai:
            if chrom in self._fai:
                return chrom
            return self._alias_map.get(canonical_chrom(chrom))
        self._load_plain()
        assert self._seqs is not None
        if chrom in self._seqs:
            return chrom
        return self._alias_map.get(canonical_chrom(chrom))

    def fetch(self, chrom: str, start_1based: int, end_1based: int) -> str:
        """Fetch 1-based inclusive sequence ``[start_1based, end_1based]``."""
        if start_1based < 1 or end_1based < start_1based:
            raise ValueError(f"Invalid 1-based FASTA interval {chrom}:{start_1based}-{end_1based}")
        resolved = self.resolve_contig(chrom)
        if resolved is None:
            raise KeyError(f"Contig {chrom!r} not found in reference FASTA {self.path.name}")
        if self._fai:
            length, offset, line_bases, line_bytes = self._fai[resolved]
            if end_1based > length:
                raise ValueError(
                    f"Interval {resolved}:{start_1based}-{end_1based} exceeds contig length {length}"
                )
            start0 = start_1based - 1
            end0 = end_1based
            start_line, start_col = divmod(start0, line_bases)
            end_line, end_col = divmod(end0 - 1, line_bases)
            byte_start = offset + start_line * line_bytes + start_col
            byte_end = offset + end_line * line_bytes + end_col + 1
            fh = self._fh if self._fh is not None else self.path.open("rb")
            close_after = self._fh is None
            try:
                fh.seek(byte_start)
                raw = fh.read(byte_end - byte_start)
            finally:
                if close_after:
                    fh.close()
            return re.sub(rb"\s+", b"", raw).decode("ascii").upper()
        self._load_plain()
        assert self._seqs is not None
        seq = self._seqs[resolved]
        if end_1based > len(seq):
            raise ValueError(
                f"Interval {resolved}:{start_1based}-{end_1based} exceeds contig length {len(seq)}"
            )
        return seq[start_1based - 1 : end_1based]


def parse_bnd_alt(alt: str) -> tuple[str, int, str] | None:
    """Parse a VCF 4.3 BND ``ALT`` allele into ``(mate_chrom, mate_pos, orientation)``."""
    match = _BND_RE.match(alt.strip())
    if not match:
        return None
    pre = match.group("pre")
    br1 = match.group("br1")
    br2 = match.group("br2")
    post = match.group("post")
    if br1 != br2:
        return None
    mate_chrom = match.group("chrom")
    mate_pos = int(match.group("pos"))
    if pre and not post:
        orient = "+/-" if br1 == "[" else "+/+"
    elif post and not pre:
        orient = "-/-" if br1 == "[" else "-/+"
    else:
        orient = ""
    return mate_chrom, mate_pos, orient


def parse_vcf_info(info_str: str) -> dict[str, str]:
    """Parse a VCF INFO string into key -> value pairs."""
    parsed: dict[str, str] = {}
    if not info_str or info_str == ".":
        return parsed
    for tok in info_str.split(";"):
        if not tok:
            continue
        if "=" in tok:
            k, v = tok.split("=", 1)
            parsed[k] = v
        else:
            parsed[tok] = "1"
    return parsed


def parse_dna_sv_breakpoints(
    sv_vcf: str | Path,
    *,
    specimen_id: str = "",
    pass_only: bool = True,
) -> list[DnaSvBreakpoint]:
    """Parse DNA structural variant breakpoints from a VCF/VCF.GZ file.

    Parameters
    ----------
    sv_vcf : str or pathlib.Path
        Somatic structural variant VCF (plain or bgzip/gzip).
    specimen_id : str, default ""
        Specimen identifier carried on every returned breakpoint record.
    pass_only : bool, default True
        Keep only ``PASS`` or ``.`` records when True.

    Returns
    -------
    list of DnaSvBreakpoint
        Deduplicated breakend pairs with orientation and read support.
    """
    path = Path(sv_vcf).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"DNA SV VCF not found: {path}")

    breakpoints: list[DnaSvBreakpoint] = []
    seen_bnd_ids: set[str] = set()
    seen_pairs: set[tuple[str, int, str, int, str]] = set()

    with open_maybe_gzip_text(path) as fh:
        for line in fh:
            if not line or line.startswith("#"):
                continue
            cols = line.rstrip("\r\n").split("\t")
            if len(cols) < 8:
                continue
            chrom1 = cols[0]
            pos1 = parse_safe_int(cols[1])
            if pos1 is None:
                continue
            sv_id = clean_fusion_text(cols[2]) or f"{chrom1}:{pos1}"
            alt_str = cols[4].split(",")[0].strip()
            filt = clean_fusion_text(cols[6]) or "."
            if pass_only and filt not in ("PASS", "."):
                continue
            info = parse_vcf_info(cols[7])
            sv_type = clean_fusion_text(info.get("SVTYPE")).upper()
            if not sv_type:
                if alt_str.startswith("<") and alt_str.endswith(">"):
                    sv_type = alt_str[1:-1].split(":", 1)[0].upper()
                elif "[" in alt_str or "]" in alt_str:
                    sv_type = "BND"

            support = None
            for key in ("SUPPORT", "DV", "SR", "PR", "RE"):
                val = parse_safe_int(info.get(key))
                if val is not None:
                    support = val
                    break
            if support is None and len(cols) >= 10:
                fmt_keys = cols[8].split(":")
                fmt_vals = cols[9].split(":")
                fmt = dict(zip(fmt_keys, fmt_vals, strict=False))
                for key in ("DV", "SR", "PR", "RV", "AD"):
                    raw_val = fmt.get(key)
                    if not raw_val or raw_val == ".":
                        continue
                    parts = [parse_safe_int(p) for p in raw_val.split(",")]
                    nums = [p for p in parts if p is not None]
                    if nums:
                        support = nums[-1] if key in ("SR", "PR", "AD") else nums[0]
                        break

            mate_id = clean_fusion_text(info.get("MATEID"))
            bnd_parsed = parse_bnd_alt(alt_str)
            if bnd_parsed is not None:
                chrom2, pos2, orientation = bnd_parsed
                if sv_id in seen_bnd_ids:
                    continue
                if mate_id:
                    seen_bnd_ids.add(mate_id)
                seen_bnd_ids.add(sv_id)
                sv_type = sv_type or "BND"
            else:
                chrom2 = clean_fusion_text(info.get("CHR2")) or chrom1
                pos2 = parse_safe_int(info.get("END"))
                if pos2 is None:
                    svlen = parse_safe_int(info.get("SVLEN"))
                    pos2 = pos1 + abs(svlen) if svlen is not None else pos1
                orientation = {
                    "DEL": "+/-",
                    "DUP": "-/+",
                    "INV": "+/+",
                    "TRA": "+/-",
                }.get(sv_type, "")

            c1_key = canonical_chrom(chrom1)
            c2_key = canonical_chrom(chrom2)
            pair_key = (
                min((c1_key, pos1), (c2_key, pos2))[0],
                min((c1_key, pos1), (c2_key, pos2))[1],
                max((c1_key, pos1), (c2_key, pos2))[0],
                max((c1_key, pos1), (c2_key, pos2))[1],
                sv_type,
            )
            if pair_key in seen_pairs:
                continue
            seen_pairs.add(pair_key)

            breakpoints.append(
                DnaSvBreakpoint(
                    sv_id=sv_id,
                    sv_type=sv_type or "SV",
                    chrom1=chrom1,
                    pos1=pos1,
                    chrom2=chrom2,
                    pos2=pos2,
                    orientation=orientation,
                    support_reads=support,
                    filt=filt,
                    specimen_id=specimen_id,
                    source_path=str(path),
                )
            )
    return breakpoints


def _parse_pbfusion_info(raw_info: str) -> dict[str, str]:
    parsed: dict[str, str] = {}
    for tok in raw_info.split(";"):
        tok = tok.strip()
        if not tok:
            continue
        if "=" in tok:
            k, v = tok.split("=", 1)
            parsed[k.strip().upper()] = v.strip()
        else:
            parsed[tok.upper()] = "1"
    return parsed


def _split_pair_field(raw: str) -> tuple[str, str]:
    text = clean_fusion_text(raw)
    if not text:
        return "", ""
    for sep in ("--", "::"):
        if sep in text:
            p1, p2 = text.split(sep, 1)
            return clean_fusion_text(p1), clean_fusion_text(p2)
    if "," in text:
        tokens = [clean_fusion_text(tok) for tok in text.split(",")]
        p1 = tokens[0]
        rest = [tok for tok in tokens[1:] if tok]
        # Preserve multi-gene partner lists cleanly without null/N/A sentinels.
        dedup_rest = list(dict.fromkeys(rest))
        return p1, ",".join(dedup_rest)
    if "/" in text:
        p1, p2 = text.split("/", 1)
        return clean_fusion_text(p1), clean_fusion_text(p2)
    return text, ""


def parse_pbfusion_breakpoints(
    bed_path: str | Path,
    *,
    specimen_id: str = "",
) -> list[RnaFusionJunction]:
    """Parse ``pbfusion.breakpoints.groups.bed`` BEDPE rows into ``RnaFusionJunction`` records.

    Parameters
    ----------
    bed_path : str or pathlib.Path
        Path to a ``pbfusion`` breakpoint groups BED/BEDPE file (plain or ``.gz``).
    specimen_id : str, default ""
        Specimen identifier propagated onto each returned junction record.

    Returns
    -------
    list of RnaFusionJunction
    """
    path = Path(bed_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"pbfusion breakpoint file not found: {path}")

    junctions: list[RnaFusionJunction] = []
    with open_maybe_gzip_text(path) as fh:
        for row_idx, raw_line in enumerate(fh, start=1):
            line = raw_line.rstrip("\r\n")
            if not line or line.startswith(("#", "track ", "browser ")):
                continue
            cols = line.split("\t")
            if len(cols) < 6:
                continue
            chrom1 = cols[0].strip()
            s1 = parse_safe_int(cols[1])
            e1 = parse_safe_int(cols[2])
            chrom2 = cols[3].strip()
            s2 = parse_safe_int(cols[4])
            e2 = parse_safe_int(cols[5])
            if s1 is None or e1 is None or s2 is None or e2 is None:
                continue
            fusion_id = clean_fusion_text(cols[6]) if len(cols) > 6 else f"pbfusion_{row_idx}"
            raw_score = clean_fusion_text(cols[7]) if len(cols) > 7 else ""
            strand1 = parse_strand(cols[8]) if len(cols) > 8 else ""
            strand2 = parse_strand(cols[9]) if len(cols) > 9 else ""
            info_raw = cols[10] if len(cols) > 10 else ""
            extra_raw = cols[11] if len(cols) > 11 else ""
            info = _parse_pbfusion_info(info_raw)
            if extra_raw:
                for k, v in _parse_pbfusion_info(extra_raw).items():
                    info.setdefault(k, v)

            # In BEDPE 0-based half-open coordinates:
            # - 5' partner on '+' cuts at exon end == 1-based end (e1); on '-' cuts at lower coord (s1 + 1).
            # - 3' partner on '+' starts at exon start == 1-based start (s2 + 1); on '-' starts at higher coord (e2).
            pos1 = (s1 + 1) if strand1 == "-" else max(s1 + 1, e1)
            pos2 = max(s2 + 1, e2) if strand2 == "-" else (s2 + 1)

            gene1, gene2 = _split_pair_field(info.get("GN") or info.get("GENE") or info.get("GENES") or "")
            gene_id1, gene_id2 = _split_pair_field(info.get("GI") or info.get("GENE_ID") or "")
            tx1, tx2 = _split_pair_field(info.get("TI") or info.get("TRANSCRIPT") or info.get("TRANSCRIPT_ID") or "")
            rc = parse_safe_int(info.get("RC") or info.get("READS") or info.get("SUPPORT"))
            if rc is None and raw_score.isdigit():
                rc = int(raw_score)
            # In pbfusion BEDPE, cols[7] (raw_score) carries quality tier (HIGH/MEDIUM/LOW),
            # whereas INFO CL= carries event classification (e.g. Readthrough, Overlap, SenseAntisense).
            # Never let a classification label shadow raw_score or promote LOW/artifact calls to high (#268).
            raw_cl = clean_fusion_text(info.get("CL"))
            cl_lower = raw_cl.lower()
            artifact_classes = {"readthrough", "overlap", "senseantisense", "antisense"}
            is_artifact_class = any(tok in cl_lower for tok in artifact_classes)
            if raw_score and not raw_score.isdigit():
                conf = normalize_fusion_confidence(raw_score, support_reads=rc)
            elif is_artifact_class:
                conf = "low"
            else:
                conf = normalize_fusion_confidence(raw_cl or raw_score, support_reads=rc)
            if is_artifact_class and conf == "high":
                conf = "low"

            junctions.append(
                RnaFusionJunction(
                    fusion_id=fusion_id or f"pbfusion_{row_idx}",
                    caller="pbfusion",
                    gene1=gene1,
                    gene2=gene2,
                    gene_id1=gene_id1,
                    gene_id2=gene_id2,
                    transcript_id1=tx1,
                    transcript_id2=tx2,
                    chrom1=chrom1,
                    pos1=pos1,
                    strand1=strand1 if strand1 in ("+", "-") else "",
                    chrom2=chrom2,
                    pos2=pos2,
                    strand2=strand2 if strand2 in ("+", "-") else "",
                    junction_reads=rc,
                    spanning_fragments=rc,
                    confidence=conf,
                    specimen_id=specimen_id,
                    source_path=str(path),
                )
            )
    return junctions


def _parse_breakpoint_coord(raw: str) -> tuple[str, int | None, str]:
    text = clean_fusion_text(raw)
    if not text:
        return "", None, ""
    parts = text.split(":")
    if len(parts) >= 3 and parts[1].isdigit() and parts[2] in ("+", "-"):
        return parts[0], int(parts[1]), parts[2]
    if len(parts) >= 2 and parts[1].isdigit():
        return parts[0], int(parts[1]), ""
    return "", None, ""


def _parse_arriba_strand(raw: str) -> str:
    text = str(raw or "").strip()
    if "/" in text:
        _, _, fusion_strand = text.partition("/")
        if fusion_strand in ("+", "-"):
            return fusion_strand
        gene_strand, _, _ = text.partition("/")
        if gene_strand in ("+", "-"):
            return gene_strand
    return parse_strand(text)


def parse_rna_fusion_table(
    path: str | Path,
    *,
    specimen_id: str = "",
) -> list[RnaFusionJunction]:
    """Parse Arriba, STAR-Fusion, or generic translated fusion tables.

    Parameters
    ----------
    path : str or pathlib.Path
        Path to a fusion TSV/CSV file (plain or ``.gz``) or pbfusion BEDPE.
    specimen_id : str, default ""
        Specimen identifier carried on each returned record.

    Returns
    -------
    list of RnaFusionJunction
    """
    fpath = Path(path).expanduser().resolve()
    name_l = fpath.name.lower()
    if name_l.endswith((".breakpoints.groups.bed", ".breakpoints.groups.bed.gz", ".bed", ".bed.gz")):
        return parse_pbfusion_breakpoints(fpath, specimen_id=specimen_id)

    junctions: list[RnaFusionJunction] = []
    with open_maybe_gzip_text(fpath) as fh:
        first = fh.readline()
        if not first.strip():
            return junctions
        delim = "\t" if "\t" in first else ","
        raw_headers = next(csv.reader([first], delimiter=delim))
        headers = [h.lstrip("#").strip() for h in raw_headers]
        reader = csv.DictReader(fh, fieldnames=headers, delimiter=delim)
        header_set = {h.lower() for h in headers}

        is_star = "fusionname" in header_set and bool(
            header_set & {"fusion_transl", "leftgene", "rightgene", "junctionreadcount"}
        )
        is_arriba = {"gene1", "gene2"} <= header_set and bool(
            header_set & {"split_reads1", "split_reads2", "discordant_mates", "strand1(gene/fusion)"}
        )

        for idx, row in enumerate(reader, start=1):
            lower = {str(k).lstrip("#").strip().lower(): v for k, v in row.items() if k is not None}
            if is_star:
                fname = clean_fusion_text(lower.get("fusionname"))
                lg = clean_fusion_text(lower.get("leftgene"))
                rg = clean_fusion_text(lower.get("rightgene"))
                gene1, gene_id1 = (lg.split("^", 1) + [""])[:2] if "^" in lg else (lg, "")
                gene2, gene_id2 = (rg.split("^", 1) + [""])[:2] if "^" in rg else (rg, "")
                if (not gene1 or not gene2) and "--" in fname:
                    p1, p2 = fname.split("--", 1)
                    gene1 = gene1 or clean_fusion_text(p1)
                    gene2 = gene2 or clean_fusion_text(p2)
                c1, p1_pos, st1 = _parse_breakpoint_coord(lower.get("leftbreakpoint") or "")
                c2, p2_pos, st2 = _parse_breakpoint_coord(lower.get("rightbreakpoint") or "")
                j_reads = parse_safe_int(lower.get("junctionreadcount"))
                s_frags = parse_safe_int(lower.get("spanningfragcount"))
                total_frags = (
                    (j_reads or 0) + s_frags
                    if (j_reads is not None or s_frags is not None) and s_frags is not None
                    else j_reads
                )
                raw_pep = clean_fusion_text(lower.get("fusion_transl")).replace("^", "|")
                cds_left_range = clean_fusion_text(lower.get("cds_left_range"))
                j_idx: int | None = None
                sc = False
                if "-" in cds_left_range:
                    a_s, _, b_s = cds_left_range.partition("-")
                    if a_s.isdigit() and b_s.isdigit() and int(b_s) >= int(a_s):
                        j_idx, rem = divmod(int(b_s) - int(a_s) + 1, 3)
                        sc = bool(rem)
                rf = clean_fusion_text(lower.get("prot_fusion_type"))
                tx1 = clean_fusion_text(lower.get("cds_left_id"))
                tx2 = clean_fusion_text(lower.get("cds_right_id"))
                caller = "star_fusion"
                conf = normalize_fusion_confidence(None, support_reads=j_reads)
            elif is_arriba:
                gene1 = clean_fusion_text(lower.get("gene1"))
                gene2 = clean_fusion_text(lower.get("gene2"))
                gene_id1 = clean_fusion_text(lower.get("gene_id1"))
                gene_id2 = clean_fusion_text(lower.get("gene_id2"))
                tx1 = clean_fusion_text(lower.get("transcript_id1"))
                tx2 = clean_fusion_text(lower.get("transcript_id2"))
                c1, p1_pos, st1_bp = _parse_breakpoint_coord(lower.get("breakpoint1") or "")
                c2, p2_pos, st2_bp = _parse_breakpoint_coord(lower.get("breakpoint2") or "")
                st1 = _parse_arriba_strand(lower.get("strand1(gene/fusion)") or "") or st1_bp
                st2 = _parse_arriba_strand(lower.get("strand2(gene/fusion)") or "") or st2_bp
                sr1 = parse_safe_int(lower.get("split_reads1"))
                sr2 = parse_safe_int(lower.get("split_reads2"))
                dm = parse_safe_int(lower.get("discordant_mates"))
                j_reads = None if (sr1 is None and sr2 is None) else (sr1 or 0) + (sr2 or 0)
                total_frags = None if (j_reads is None and dm is None) else (j_reads or 0) + (dm or 0)
                raw_pep = clean_fusion_text(lower.get("peptide_sequence"))
                rf = clean_fusion_text(lower.get("reading_frame"))
                j_idx = None
                sc = False
                caller = "arriba"
                conf = normalize_fusion_confidence(lower.get("confidence"), support_reads=j_reads)
            else:
                gene1 = clean_fusion_text(lower.get("gene1") or lower.get("5p_gene") or lower.get("left_gene"))
                gene2 = clean_fusion_text(lower.get("gene2") or lower.get("3p_gene") or lower.get("right_gene"))
                gene_id1 = clean_fusion_text(lower.get("gene_id1") or lower.get("5p_gene_id"))
                gene_id2 = clean_fusion_text(lower.get("gene_id2") or lower.get("3p_gene_id"))
                tx1 = clean_fusion_text(lower.get("transcript_id1") or lower.get("5p_transcript_id"))
                tx2 = clean_fusion_text(lower.get("transcript_id2") or lower.get("3p_transcript_id"))
                c1, p1_pos, st1_bp = _parse_breakpoint_coord(lower.get("breakpoint1") or lower.get("5p_breakpoint") or "")
                c2, p2_pos, st2_bp = _parse_breakpoint_coord(lower.get("breakpoint2") or lower.get("3p_breakpoint") or "")
                st1 = parse_strand(lower.get("strand1")) or st1_bp
                st2 = parse_strand(lower.get("strand2")) or st2_bp
                j_reads = parse_safe_int(
                    lower.get("junction_reads")
                    or lower.get("split_reads")
                    or lower.get("supporting_reads")
                    or lower.get("n_rna_alt_reads")
                )
                total_frags = parse_safe_int(lower.get("spanning_fragments") or lower.get("n_rna_alt_fragments"))
                raw_pep = clean_fusion_text(
                    lower.get("peptide_sequence")
                    or lower.get("protein_sequence")
                    or lower.get("fusion_protein")
                    or lower.get("fusion_transl")
                    or lower.get("sequence")
                )
                rf = clean_fusion_text(lower.get("reading_frame") or lower.get("effect_type"))
                j_idx = parse_safe_int(lower.get("junction_position") or lower.get("junction_aa"))
                sc = clean_fusion_text(lower.get("split_codon")).lower() in ("true", "1", "yes")
                caller = clean_fusion_text(lower.get("caller") or lower.get("fusion_caller")) or "generic"
                conf = normalize_fusion_confidence(lower.get("confidence"), support_reads=j_reads)

            fid = f"{caller}_{idx}_{gene1 or c1}_{gene2 or c2}"
            junctions.append(
                RnaFusionJunction(
                    fusion_id=fid,
                    caller=caller,
                    gene1=gene1,
                    gene2=gene2,
                    gene_id1=gene_id1,
                    gene_id2=gene_id2,
                    transcript_id1=tx1,
                    transcript_id2=tx2,
                    chrom1=c1,
                    pos1=p1_pos,
                    strand1=st1 if st1 in ("+", "-") else "",
                    chrom2=c2,
                    pos2=p2_pos,
                    strand2=st2 if st2 in ("+", "-") else "",
                    junction_reads=j_reads,
                    spanning_fragments=total_frags,
                    confidence=conf,
                    reading_frame=rf,
                    peptide_sequence=raw_pep,
                    junction_position=j_idx,
                    split_codon=sc,
                    specimen_id=specimen_id,
                    source_path=str(fpath),
                )
            )
    return junctions


def load_gtf_coding_transcripts(
    gtf_path: str | Path,
    *,
    target_genes: Iterable[str] | None = None,
    target_transcripts: Iterable[str] | None = None,
    target_chroms: Iterable[str] | None = None,
) -> list[TranscriptModel]:
    """Load coding transcript exon and CDS models from a GTF/GTF.GZ file.

    Parameters
    ----------
    gtf_path : str or pathlib.Path
        Gene annotation GTF (plain or gzipped).
    target_genes : iterable of str, optional
        Optional filter limiting parsing to matching gene names or Ensembl gene IDs.
    target_transcripts : iterable of str, optional
        Optional filter limiting parsing to matching transcript IDs.
    target_chroms : iterable of str, optional
        Optional filter limiting parsing to matching canonical chromosomes.

    Returns
    -------
    list of TranscriptModel
        Coding transcripts containing at least one ``CDS`` record.
    """
    path = Path(gtf_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Annotation GTF not found: {path}")

    gene_filter: set[str] | None = None
    if target_genes:
        gset = {
            strip_ensembl_version(tok).upper()
            for raw in target_genes
            for tok in str(raw or "").split(",")
            if clean_fusion_text(tok)
        }
        gene_filter = gset or None
    tx_filter: set[str] | None = None
    if target_transcripts:
        tset = {
            strip_ensembl_version(tok).upper()
            for raw in target_transcripts
            for tok in str(raw or "").split(",")
            if clean_fusion_text(tok)
        }
        tx_filter = tset or None
    chrom_filter = {canonical_chrom(c) for c in target_chroms if clean_fusion_text(c)} if target_chroms else None

    cds_by_tx: dict[str, list[tuple[int, int, int]]] = {}
    exons_by_tx: dict[str, list[tuple[int, int]]] = {}
    meta_by_tx: dict[str, tuple[str, str, str, str]] = {}

    with open_maybe_gzip_text(path) as fh:
        for line in fh:
            if not line or line[0] == "#":
                continue
            if "\tCDS\t" not in line and "\texon\t" not in line:
                continue
            if chrom_filter is not None:
                tab0 = line.find("\t")
                if tab0 == -1 or canonical_chrom(line[:tab0]) not in chrom_filter:
                    continue
            if gene_filter is not None or tx_filter is not None:
                # O(1) hash-set pre-filter on standard GTF quoted attributes (falls back to
                # regex parsing only when non-standard whitespace separates key and value).
                fast_matched = False
                saw_standard_attr = False
                need_fallback = False
                if gene_filter is not None:
                    i_gn = line.find('gene_name "')
                    if i_gn != -1:
                        saw_standard_attr = True
                        j_gn = line.find('"', i_gn + 11)
                        if j_gn != -1 and line[i_gn + 11 : j_gn].upper() in gene_filter:
                            fast_matched = True
                    elif "gene_name" in line:
                        need_fallback = True
                    if not fast_matched:
                        i_gi = line.find('gene_id "')
                        if i_gi != -1:
                            saw_standard_attr = True
                            j_gi = line.find('"', i_gi + 9)
                            if j_gi != -1:
                                raw_gid = line[i_gi + 9 : j_gi]
                                dot = raw_gid.find(".")
                                gid_key = (
                                    raw_gid[:dot]
                                    if (dot != -1 and raw_gid.upper().startswith(("ENSG", "ENST", "ENSP")))
                                    else raw_gid
                                ).upper()
                                if gid_key in gene_filter:
                                    fast_matched = True
                        elif "gene_id" in line:
                            need_fallback = True
                if not fast_matched and tx_filter is not None:
                    i_tx = line.find('transcript_id "')
                    if i_tx != -1:
                        saw_standard_attr = True
                        j_tx = line.find('"', i_tx + 15)
                        if j_tx != -1:
                            raw_tx = line[i_tx + 15 : j_tx]
                            dot = raw_tx.find(".")
                            tx_key = (
                                raw_tx[:dot]
                                if (dot != -1 and raw_tx.upper().startswith(("ENSG", "ENST", "ENSP")))
                                else raw_tx
                            ).upper()
                            if tx_key in tx_filter:
                                fast_matched = True
                    elif "transcript_id" in line:
                        need_fallback = True
                if not fast_matched and saw_standard_attr and not need_fallback:
                    continue
            cols = line.rstrip("\r\n").split("\t")
            if len(cols) < 9:
                continue
            feature = cols[2]
            if feature not in ("CDS", "exon"):
                continue
            chrom = cols[0]
            if chrom_filter is not None and canonical_chrom(chrom) not in chrom_filter:
                continue
            strand = cols[6]
            if strand not in ("+", "-"):
                continue
            attr_raw = cols[8]
            attrs = dict(_GTF_ATTR_RE.findall(attr_raw))
            tx_id = clean_fusion_text(attrs.get("transcript_id"))
            if not tx_id:
                continue
            gene_id = clean_fusion_text(attrs.get("gene_id"))
            gene_name = clean_fusion_text(attrs.get("gene_name")) or gene_id
            if gene_filter is not None or tx_filter is not None:
                matched = False
                if tx_filter is not None and strip_ensembl_version(tx_id).upper() in tx_filter:
                    matched = True
                if gene_filter is not None and (
                    strip_ensembl_version(gene_id).upper() in gene_filter
                    or gene_name.upper() in gene_filter
                ):
                    matched = True
                if not matched:
                    continue
            start = int(cols[3])
            end = int(cols[4])
            meta_by_tx.setdefault(tx_id, (gene_id, gene_name, chrom, strand))
            if feature == "CDS":
                frame = int(cols[7]) if cols[7] in ("0", "1", "2") else 0
                cds_by_tx.setdefault(tx_id, []).append((start, end, frame))
            else:
                exons_by_tx.setdefault(tx_id, []).append((start, end))

    models: list[TranscriptModel] = []
    for tx_id, cds_list in cds_by_tx.items():
        gene_id, gene_name, chrom, strand = meta_by_tx[tx_id]
        sorted_cds = tuple(sorted(cds_list, key=lambda item: (item[0], item[1])))
        raw_exons = exons_by_tx.get(tx_id) or [(s, e) for s, e, _ in sorted_cds]
        sorted_exons = tuple(sorted(set(raw_exons), key=lambda item: (item[0], item[1])))
        models.append(
            TranscriptModel(
                transcript_id=tx_id,
                gene_id=gene_id,
                gene_name=gene_name,
                chrom=chrom,
                strand=strand,
                cds_exons=sorted_cds,
                exons=sorted_exons,
            )
        )
    return models


def _select_partner_transcript(
    transcripts: Sequence[TranscriptModel],
    *,
    chrom: str,
    pos: int | None,
    strand: str,
    gene_name: str,
    gene_id: str,
    transcript_id: str,
    is_five_prime: bool,
) -> tuple[TranscriptModel | None, str]:
    if not chrom or pos is None:
        return None, "unresolved_breakpoint_coordinate"
    canon_c = canonical_chrom(chrom)
    tx_norms = {
        strip_ensembl_version(tok).upper()
        for tok in str(transcript_id or "").split(",")
        if clean_fusion_text(tok)
    }
    gid_norms = {
        strip_ensembl_version(tok).upper()
        for tok in str(gene_id or "").split(",")
        if clean_fusion_text(tok)
    }
    gname_norms = {
        clean_fusion_text(tok).upper()
        for tok in str(gene_name or "").split(",")
        if clean_fusion_text(tok)
    }

    chrom_matches = [t for t in transcripts if canonical_chrom(t.chrom) == canon_c]
    if not chrom_matches:
        return None, "no_coding_transcript_on_chromosome"

    # Prefer explicit transcript_id, then gene_id/gene_name, then genomic span overlap.
    pool: list[TranscriptModel] = []
    if tx_norms:
        pool = [t for t in chrom_matches if strip_ensembl_version(t.transcript_id).upper() in tx_norms]
    if not pool and (gid_norms or gname_norms):
        pool = [
            t
            for t in chrom_matches
            if (gid_norms and strip_ensembl_version(t.gene_id).upper() in gid_norms)
            or (gname_norms and t.gene_name.upper() in gname_norms)
        ]
    if not pool:
        pool = [
            t
            for t in chrom_matches
            if t.exons and (t.exons[0][0] - 5000) <= pos <= (t.exons[-1][1] + 5000)
        ]
    if not pool:
        return None, "no_matching_coding_transcript"

    if strand in ("+", "-"):
        strand_ok = [t for t in pool if t.strand == strand]
        if not strand_ok:
            return None, "strand_mismatch_with_annotation"
        pool = strand_ok

    bp_pos: int = pos

    def _partner_score(t: TranscriptModel) -> tuple[int, int, int, str]:
        # Prefer transcripts where the breakpoint sits cleanly inside or adjacent to CDS exons.
        if t.strand == "+":
            has_cds = any(s <= bp_pos for s, _, _ in t.cds_exons) if is_five_prime else any(e >= bp_pos for _, e, _ in t.cds_exons)
            on_exon = any(s <= bp_pos <= e for s, e in t.exons)
        else:
            has_cds = any(e >= bp_pos for _, e, _ in t.cds_exons) if is_five_prime else any(s <= bp_pos for s, _, _ in t.cds_exons)
            on_exon = any(s <= bp_pos <= e for s, e in t.exons)
        return (1 if has_cds else 0, 1 if on_exon else 0, t.cds_length, t.transcript_id)

    best = max(pool, key=_partner_score)
    if _partner_score(best)[0] == 0:
        return None, "breakpoint_outside_coding_region"
    return best, ""


def _extract_5p_cds_nt(
    tx: TranscriptModel,
    bp: int,
    fasta: IndexedFastaReader,
) -> str:
    """Extract 5' coding nucleotide sequence from CDS start up to inclusive ``bp``."""
    parts: list[str] = []
    ordered_cds = list(tx.cds_exons) if tx.strand == "+" else list(reversed(tx.cds_exons))
    for idx, (start, end, frame) in enumerate(ordered_cds):
        if tx.strand == "+":
            if start > bp:
                break
            clip_end = min(end, bp)
            if clip_end < start:
                continue
            seq = fasta.fetch(tx.chrom, start, clip_end)
        else:
            if end < bp:
                break
            clip_start = max(start, bp)
            if clip_start > end:
                continue
            seq = reverse_complement(fasta.fetch(tx.chrom, clip_start, end))
        if idx == 0 and frame in (1, 2) and len(seq) > frame:
            seq = seq[frame:]
        parts.append(seq)
    return "".join(parts)


def _extract_3p_transcript_nt(
    tx: TranscriptModel,
    bp: int,
    fasta: IndexedFastaReader,
) -> tuple[str, int]:
    """Extract 3' nucleotide sequence from inclusive ``bp`` through CDS and 3' UTR.

    Returns ``(downstream_nt, native_cds_prefix_nt_before_bp)`` so callers can
    determine exact in-frame vs out-of-frame phase alignment at ``bp``.
    """
    ordered_cds = list(tx.cds_exons) if tx.strand == "+" else list(reversed(tx.cds_exons))
    prefix_cds_nt = 0
    for idx, (start, end, frame) in enumerate(ordered_cds):
        if tx.strand == "+":
            if end < bp:
                seg_len = end - start + 1
                if idx == 0 and frame in (1, 2):
                    seg_len = max(0, seg_len - frame)
                prefix_cds_nt += seg_len
            elif start < bp <= end:
                seg_len = bp - start
                if idx == 0 and frame in (1, 2):
                    seg_len = max(0, seg_len - frame)
                prefix_cds_nt += seg_len
                break
            else:
                break
        else:
            if start > bp:
                seg_len = end - start + 1
                if idx == 0 and frame in (1, 2):
                    seg_len = max(0, seg_len - frame)
                prefix_cds_nt += seg_len
            elif start <= bp < end:
                seg_len = end - bp
                if idx == 0 and frame in (1, 2):
                    seg_len = max(0, seg_len - frame)
                prefix_cds_nt += seg_len
                break
            else:
                break

    # Walk full transcript exons starting at bp so frameshifted peptides can
    # translate naturally past the native CDS stop into the 3' UTR until a real stop.
    ordered_exons = list(tx.exons) if tx.strand == "+" else list(reversed(tx.exons))
    parts: list[str] = []
    for start, end in ordered_exons:
        if tx.strand == "+":
            if end < bp:
                continue
            clip_start = max(start, bp)
            if clip_start <= end:
                parts.append(fasta.fetch(tx.chrom, clip_start, end))
        else:
            if start > bp:
                continue
            clip_end = min(end, bp)
            if clip_end >= start:
                parts.append(reverse_complement(fasta.fetch(tx.chrom, start, clip_end)))
    return "".join(parts), prefix_cds_nt


def translate_fusion_junction(
    junction: RnaFusionJunction,
    transcripts: Sequence[TranscriptModel],
    fasta: IndexedFastaReader,
    *,
    flank_aa: int | None = 50,
) -> tuple[TranslatedFusionPeptide | None, str]:
    """Translate an RNA fusion junction from GTF coding transcripts and FASTA.

    Parameters
    ----------
    junction : RnaFusionJunction
        RNA fusion breakpoint with 5' and 3' genomic coordinates.
    transcripts : sequence of TranscriptModel
        Coding transcript models parsed from a GTF annotation.
    fasta : IndexedFastaReader
        Reference FASTA sequence reader.
    flank_aa : int or None, default 50
        Maximum wild-type amino acids retained upstream of the junction (and
        downstream for in-frame fusions). Out-of-frame fusions always retain
        the full novel frameshift tail downstream of the junction. Pass
        ``None`` to retain the full-length partner protein sequences.

    Returns
    -------
    tuple of (TranslatedFusionPeptide or None, str)
        The translated peptide and empty reason on success, or ``(None, reason)``
        explaining why the breakpoint could not be translated.
    """
    tx1, err1 = _select_partner_transcript(
        transcripts,
        chrom=junction.chrom1,
        pos=junction.pos1,
        strand=junction.strand1,
        gene_name=junction.gene1,
        gene_id=junction.gene_id1,
        transcript_id=junction.transcript_id1,
        is_five_prime=True,
    )
    if tx1 is None:
        return None, f"5p_{err1}"

    tx2, err2 = _select_partner_transcript(
        transcripts,
        chrom=junction.chrom2,
        pos=junction.pos2,
        strand=junction.strand2,
        gene_name=junction.gene2,
        gene_id=junction.gene_id2,
        transcript_id=junction.transcript_id2,
        is_five_prime=False,
    )
    if tx2 is None:
        return None, f"3p_{err2}"

    assert junction.pos1 is not None and junction.pos2 is not None
    try:
        left_nt = _extract_5p_cds_nt(tx1, junction.pos1, fasta)
        right_nt, right_prefix_cds_nt = _extract_3p_transcript_nt(tx2, junction.pos2, fasta)
    except (KeyError, ValueError) as exc:
        return None, f"reference_fetch_error:{exc}"

    if len(left_nt) < 3:
        return None, "insufficient_5p_cds"
    if len(right_nt) < 3:
        return None, "insufficient_3p_cds"

    chimeric_nt = left_nt + right_nt
    if any(base not in "ACGTN" for base in chimeric_nt):
        return None, "unsupported_nucleotide_characters"

    left_full_codons, left_phase = divmod(len(left_nt), 3)
    right_native_phase = right_prefix_cds_nt % 3
    is_in_frame = left_phase == right_native_phase
    split_codon = left_phase != 0
    reading_frame = "in-frame" if is_in_frame else "out-of-frame"

    residues: list[str] = []
    stop_found = False
    for offset in range(0, len(chimeric_nt) - 2, 3):
        codon = chimeric_nt[offset : offset + 3]
        if "N" in codon:
            aa = "X"
        else:
            aa = STANDARD_CODON_TABLE.get(codon, "X")
        if aa == "*":
            stop_found = True
            break
        residues.append(aa)

    if len(residues) <= left_full_codons:
        return None, "premature_stop_before_or_at_junction"

    left_aa = "".join(residues[:left_full_codons])
    right_aa = "".join(residues[left_full_codons:])
    if not left_aa or not right_aa:
        return None, "empty_fusion_partner_translation"
    canonical_aa = set("ACDEFGHIKLMNPQRSTVWY")
    if any(ch not in canonical_aa for ch in left_aa + right_aa):
        return None, "non_canonical_amino_acids"

    trimmed_left = False
    trimmed_right = False
    if flank_aa is not None and flank_aa > 0:
        if len(left_aa) > flank_aa:
            left_aa = left_aa[-flank_aa:]
            trimmed_left = True
        # For in-frame fusions only junction-spanning peptides are novel, so
        # cap wild-type 3' context too; out-of-frame fusions keep the full novel
        # frameshift tail downstream of the junction.
        if is_in_frame and len(right_aa) > flank_aa:
            right_aa = right_aa[:flank_aa]
            trimmed_right = True

    # Follow Topiary/Arriba mixed-case convention for split-codon boundaries:
    # lowercase first 3' residue immediately after '|' signals split_codon=True.
    if split_codon:
        formatted_right = right_aa[0].lower() + right_aa[1:]
    else:
        formatted_right = right_aa
    emit_stop = stop_found and not trimmed_right
    peptide = f"{left_aa}|{formatted_right}{'*' if emit_stop else ''}"
    completeness = (
        "complete"
        if (not trimmed_left and not trimmed_right and left_aa.startswith("M") and stop_found)
        else "partial"
    )

    return (
        TranslatedFusionPeptide(
            peptide_sequence=peptide,
            junction_position=len(left_aa),
            split_codon=split_codon,
            reading_frame=reading_frame,
            transcript_id1=tx1.transcript_id,
            transcript_id2=tx2.transcript_id,
            gene_id1=tx1.gene_id,
            gene_id2=tx2.gene_id,
            source_protein_completeness=completeness,
            sequence_provenance="reference_gtf_cds_translation",
            stop_codon_found=stop_found,
            gene_name1=tx1.gene_name,
            gene_name2=tx2.gene_name,
        ),
        "",
    )


def _check_orientation_compatibility(
    dna_orient: str,
    strand1: str,
    strand2: str,
    *,
    swapped: bool = False,
) -> bool | None:
    if not dna_orient or strand1 not in ("+", "-") or strand2 not in ("+", "-"):
        return None
    if swapped:
        expected = f"{'+' if strand2 == '-' else '-'}/{'-' if strand1 == '+' else '+'}"
    else:
        # 5' (+) donor leaves downstream (+) and joins 3' (+) acceptor upstream (-).
        expected = f"{strand1}/{'-' if strand2 == '+' else '+'}"
    return dna_orient == expected


def _match_dna_sv_to_rna_junction(
    junction: RnaFusionJunction,
    dna_svs: Sequence[DnaSvBreakpoint],
    *,
    max_distance_bp: int = 50_000,
) -> tuple[DnaSvBreakpoint | None, int | None, bool | None]:
    if not junction.chrom1 or junction.pos1 is None or not junction.chrom2 or junction.pos2 is None:
        return None, None, None
    c1 = canonical_chrom(junction.chrom1)
    c2 = canonical_chrom(junction.chrom2)
    best: tuple[int, DnaSvBreakpoint, bool | None] | None = None
    for sv in dna_svs:
        sc1 = canonical_chrom(sv.chrom1)
        sc2 = canonical_chrom(sv.chrom2)
        if sc1 == c1 and sc2 == c2:
            d = max(abs(sv.pos1 - junction.pos1), abs(sv.pos2 - junction.pos2))
            if d <= max_distance_bp:
                compat = _check_orientation_compatibility(
                    sv.orientation, junction.strand1, junction.strand2, swapped=False
                )
                if best is None or d < best[0]:
                    best = (d, sv, compat)
        if sc1 == c2 and sc2 == c1:
            d = max(abs(sv.pos1 - junction.pos2), abs(sv.pos2 - junction.pos1))
            if d <= max_distance_bp:
                compat = _check_orientation_compatibility(
                    sv.orientation, junction.strand1, junction.strand2, swapped=True
                )
                if best is None or d < best[0]:
                    best = (d, sv, compat)
    if best is None:
        return None, None, None
    return best[1], best[0], best[2]


def _normalize_caller_peptide(
    junction: RnaFusionJunction,
) -> tuple[TranslatedFusionPeptide | None, str]:
    raw_seq = clean_fusion_text(junction.peptide_sequence)
    if not raw_seq:
        return None, "missing_translated_sequence"
    if raw_seq.count("|") > 1:
        return None, "multiple_junction_markers"
    translated, stop, _ = raw_seq.partition("*")
    if stop and "|" in raw_seq and "|" not in translated:
        return None, "premature_stop_before_junction"
    if not translated:
        return None, "empty_translated_sequence"

    split_codon = junction.split_codon
    if "|" in translated:
        left, _, right = translated.partition("|")
        if not left or not right:
            return None, "empty_fusion_partner_translation"
        j_pos = len(left)
        if not translated.islower():
            if right[:1].islower():
                split_codon = True
            elif left[-1:].islower():
                split_codon = True
                j_pos -= 1
    elif junction.junction_position is not None and 0 < junction.junction_position < len(translated):
        j_pos = junction.junction_position
        left = translated[:j_pos]
        right = translated[j_pos:]
        raw_seq = f"{left}|{right}{'*' if stop else ''}"
    else:
        return None, "missing_junction_position"

    canonical_aa = set("ACDEFGHIKLMNPQRSTVWY")
    if any(ch not in canonical_aa for ch in (left + right).upper()):
        return None, "non_canonical_amino_acids"

    rf_raw = clean_fusion_text(junction.reading_frame).lower().replace("_", "-").replace(" ", "-")
    if rf_raw in ("in-frame", "inframe", "inframefusion"):
        rf = "in-frame"
    elif rf_raw in ("out-of-frame", "outofframe", "frameshift", "frameshiftfusion"):
        rf = "out-of-frame"
    else:
        rf = rf_raw or "in-frame"

    completeness = "complete" if (left.upper().startswith("M") and bool(stop)) else "partial"
    return (
        TranslatedFusionPeptide(
            peptide_sequence=raw_seq,
            junction_position=j_pos,
            split_codon=split_codon,
            reading_frame=rf,
            transcript_id1=junction.transcript_id1,
            transcript_id2=junction.transcript_id2,
            gene_id1=junction.gene_id1,
            gene_id2=junction.gene_id2,
            source_protein_completeness=completeness,
            sequence_provenance=f"caller_translated:{junction.caller}",
            stop_codon_found=bool(stop),
        ),
        "",
    )


def filter_sv_vcf_excluding_ids(
    sv_vcf: str | Path,
    exclude_ids: Iterable[str],
    out_vcf: str | Path,
) -> tuple[Path, int, int]:
    """Write a deduplicated SV VCF omitting DNA SVs already ranked as RNA fusions.

    Parameters
    ----------
    sv_vcf : str or pathlib.Path
        Source structural variant VCF (plain or gzipped).
    exclude_ids : iterable of str
        VCF ``ID`` values (and their ``MATEID`` partners) to exclude.
    out_vcf : str or pathlib.Path
        Destination path (plain ``.vcf`` or ``.vcf.gz``).

    Returns
    -------
    tuple of (Path, int, int)
        ``(out_path, excluded_record_count, retained_record_count)``.
    """
    src = Path(sv_vcf).expanduser().resolve()
    dst = Path(out_vcf).expanduser().resolve()
    dst.parent.mkdir(parents=True, exist_ok=True)
    drop = {clean_fusion_text(x) for x in exclude_ids if clean_fusion_text(x)}

    excluded = 0
    retained = 0
    opener = gzip.open if str(dst).lower().endswith(".gz") else open
    with open_maybe_gzip_text(src) as ih, opener(dst, "wt", encoding="utf-8") as oh:
        for line in ih:
            if not line or line.startswith("#"):
                oh.write(line)
                continue
            cols = line.rstrip("\r\n").split("\t")
            sv_id = clean_fusion_text(cols[2]) if len(cols) > 2 else ""
            info = parse_vcf_info(cols[7]) if len(cols) > 7 else {}
            mate_id = clean_fusion_text(info.get("MATEID"))
            if sv_id in drop or (mate_id and mate_id in drop):
                excluded += 1
                continue
            oh.write(line)
            retained += 1
    return dst, excluded, retained


def reconcile_and_translate_fusions(
    rna_fusion_paths: Sequence[str | Path],
    *,
    dna_sv_vcf: str | Path | None = None,
    reference_fasta: str | Path | None = None,
    annotation_gtf: str | Path | None = None,
    out_dir: str | Path | None = None,
    sample_id: str = "patient",
    specimen_id: str = "",
    dna_specimen_id: str | None = None,
    rna_specimen_id: str | None = None,
    max_dna_rna_distance_bp: int = 50_000,
    min_supporting_reads: int = 1,
    flank_aa: int | None = 50,
) -> FusionReconciliationResult:
    """Reconcile specimen-matched DNA SVs with RNA fusions and translate coding junctions.

    Parameters
    ----------
    rna_fusion_paths : sequence of str or pathlib.Path
        RNA fusion inputs (``pbfusion.breakpoints.groups.bed``, Arriba
        ``fusions.tsv``, STAR-Fusion coding-effect tables, or generic TSVs).
    dna_sv_vcf : str or pathlib.Path, optional
        Somatic DNA structural variant VCF for the same specimen.
    reference_fasta : str or pathlib.Path, optional
        Reference genome FASTA used with ``annotation_gtf`` to translate raw
        breakpoint junctions (such as ``pbfusion`` BEDPE files).
    annotation_gtf : str or pathlib.Path, optional
        Gene annotation GTF defining coding exons and transcript structure.
    out_dir : str or pathlib.Path, optional
        When supplied, writes ``reconciled_fusions.json`` and (if at least one
        translatable fusion exists) ``reconciled_fusions.translated.tsv``.
    sample_id : str, default "patient"
        Sample identifier written into the audit report.
    specimen_id : str, default ""
        Default specimen identifier when DNA/RNA specimen IDs are not supplied separately.
    dna_specimen_id : str, optional
        Explicit specimen identifier of ``dna_sv_vcf``; if different from
        ``rna_specimen_id``, DNA/RNA pairing is refused and recorded as
        ``specimen_mismatch``.
    rna_specimen_id : str, optional
        Explicit specimen identifier of ``rna_fusion_paths``.
    max_dna_rna_distance_bp : int, default 50000
        Maximum genomic distance (bp) between intronic DNA SV breakends and
        spliced RNA exon-exon fusion junctions.
    min_supporting_reads : int, default 1
        Minimum RNA junction read support required to emit a fusion as translatable.

    Returns
    -------
    FusionReconciliationResult
    """
    eff_dna_spec = clean_fusion_text(dna_specimen_id if dna_specimen_id is not None else specimen_id)
    eff_rna_spec = clean_fusion_text(rna_specimen_id if rna_specimen_id is not None else specimen_id)
    specimen_mismatch = bool(eff_dna_spec and eff_rna_spec and eff_dna_spec != eff_rna_spec)
    warnings_list: list[str] = []

    dna_svs: list[DnaSvBreakpoint] = []
    if dna_sv_vcf is not None:
        dna_svs = parse_dna_sv_breakpoints(dna_sv_vcf, specimen_id=eff_dna_spec)

    if specimen_mismatch and dna_svs:
        warnings_list.append(
            f"Refused DNA/RNA fusion pairing across mismatched specimens: "
            f"dna_specimen_id={eff_dna_spec!r} != rna_specimen_id={eff_rna_spec!r}."
        )

    rna_junctions: list[RnaFusionJunction] = []
    for raw_path in rna_fusion_paths:
        rna_junctions.extend(parse_rna_fusion_table(raw_path, specimen_id=eff_rna_spec))

    # Load GTF transcripts only if at least one non-V(D)J RNA junction needs reference translation.
    needs_gtf_translation = any(
        not clean_fusion_text(j.peptide_sequence)
        and not is_physiological_immune_receptor_rearrangement(j.gene1, j.gene2)
        for j in rna_junctions
    )
    transcripts: list[TranscriptModel] = []
    fasta_reader: IndexedFastaReader | None = None
    if needs_gtf_translation and reference_fasta is not None and annotation_gtf is not None:
        target_genes = {
            tok
            for j in rna_junctions
            if not is_physiological_immune_receptor_rearrangement(j.gene1, j.gene2)
            for raw in (j.gene1, j.gene2, j.gene_id1, j.gene_id2)
            for tok in str(raw or "").split(",")
            if clean_fusion_text(tok)
        }
        target_txs = {
            tok
            for j in rna_junctions
            if not is_physiological_immune_receptor_rearrangement(j.gene1, j.gene2)
            for raw in (j.transcript_id1, j.transcript_id2)
            for tok in str(raw or "").split(",")
            if clean_fusion_text(tok)
        }
        target_chroms = {
            c
            for j in rna_junctions
            if not is_physiological_immune_receptor_rearrangement(j.gene1, j.gene2)
            for c in (j.chrom1, j.chrom2)
            if clean_fusion_text(c)
        }
        transcripts = load_gtf_coding_transcripts(
            annotation_gtf,
            target_genes=target_genes or None,
            target_transcripts=target_txs or None,
            target_chroms=target_chroms or None,
        )
        fasta_reader = IndexedFastaReader(reference_fasta)
    elif needs_gtf_translation and rna_junctions:
        warnings_list.append(
            "One or more RNA fusion files lack translated protein sequences and reference_fasta/annotation_gtf "
            "were not both provided; those breakpoints remain untranslated in the audit report."
        )

    matched_dna_ids: set[str] = set()
    dedup_dna_ids: list[str] = []
    seen_translated_keys: set[tuple[str, str, str, str, str]] = set()
    records: list[ReconciledFusionRecord] = []

    try:
        if fasta_reader is not None:
            fasta_reader.__enter__()
        for junction in rna_junctions:
            matched_sv: DnaSvBreakpoint | None = None
            dna_dist: int | None = None
            orient_ok: bool | None = None
            if specimen_mismatch and dna_svs:
                rec_status = "RNA_ONLY"
                disc_reason = "specimen_mismatch"
            elif not dna_svs:
                rec_status = "RNA_ONLY"
                disc_reason = "no_dna_sv_input"
            else:
                matched_sv, dna_dist, orient_ok = _match_dna_sv_to_rna_junction(
                    junction,
                    dna_svs,
                    max_distance_bp=max_dna_rna_distance_bp,
                )
                if matched_sv is not None:
                    rec_status = "DNA_RNA_CONCORDANT"
                    disc_reason = ""
                    matched_dna_ids.add(matched_sv.sv_id)
                else:
                    rec_status = "RNA_ONLY"
                    disc_reason = "no_matching_dna_sv_within_window"

            translated: TranslatedFusionPeptide | None = None
            rej_reason = ""
            if is_physiological_immune_receptor_rearrangement(junction.gene1, junction.gene2):
                rej_reason = "physiological_immune_receptor_vdj"
            elif junction.junction_reads is not None and junction.junction_reads < min_supporting_reads:
                rej_reason = f"below_min_supporting_reads({junction.junction_reads}<{min_supporting_reads})"
            elif clean_fusion_text(junction.peptide_sequence):
                translated, rej_reason = _normalize_caller_peptide(junction)
            elif fasta_reader is not None and transcripts:
                translated, rej_reason = translate_fusion_junction(
                    junction, transcripts, fasta_reader, flank_aa=flank_aa
                )
            else:
                rej_reason = "missing_reference_or_gtf_for_translation"

            bp1 = f"{junction.chrom1}:{junction.pos1}" if junction.chrom1 and junction.pos1 is not None else ""
            bp2 = f"{junction.chrom2}:{junction.pos2}" if junction.chrom2 and junction.pos2 is not None else ""
            resolved_gene1 = (
                translated.gene_name1
                if (translated and translated.gene_name1 and (not junction.gene1 or "," in junction.gene1))
                else junction.gene1
            )
            resolved_gene2 = (
                translated.gene_name2
                if (translated and translated.gene_name2 and (not junction.gene2 or "," in junction.gene2))
                else junction.gene2
            )
            is_translatable = translated is not None
            if translated is not None:
                dedup_key = (
                    resolved_gene1.upper(),
                    resolved_gene2.upper(),
                    bp1,
                    bp2,
                    translated.peptide_sequence,
                )
                if dedup_key in seen_translated_keys:
                    continue
                seen_translated_keys.add(dedup_key)
                if matched_sv is not None and matched_sv.sv_id not in dedup_dna_ids:
                    dedup_dna_ids.append(matched_sv.sv_id)

            records.append(
                ReconciledFusionRecord(
                    fusion_id=junction.fusion_id,
                    gene1=resolved_gene1,
                    gene2=resolved_gene2,
                    gene_id1=(translated.gene_id1 if translated and translated.gene_id1 else junction.gene_id1),
                    gene_id2=(translated.gene_id2 if translated and translated.gene_id2 else junction.gene_id2),
                    transcript_id1=(
                        translated.transcript_id1 if translated and translated.transcript_id1 else junction.transcript_id1
                    ),
                    transcript_id2=(
                        translated.transcript_id2 if translated and translated.transcript_id2 else junction.transcript_id2
                    ),
                    breakpoint1=bp1,
                    breakpoint2=bp2,
                    strand1=junction.strand1,
                    strand2=junction.strand2,
                    caller=junction.caller,
                    specimen_id=eff_rna_spec,
                    junction_reads=junction.junction_reads,
                    spanning_fragments=junction.spanning_fragments,
                    confidence=junction.confidence,
                    reconciliation_status=rec_status,
                    discordance_reason=disc_reason,
                    dna_sv_id=matched_sv.sv_id if matched_sv else "",
                    dna_sv_type=matched_sv.sv_type if matched_sv else "",
                    dna_breakpoint1=f"{matched_sv.chrom1}:{matched_sv.pos1}" if matched_sv else "",
                    dna_breakpoint2=f"{matched_sv.chrom2}:{matched_sv.pos2}" if matched_sv else "",
                    dna_orientation=matched_sv.orientation if matched_sv else "",
                    dna_distance_bp=dna_dist,
                    dna_support_reads=matched_sv.support_reads if matched_sv else None,
                    orientation_compatible=orient_ok,
                    translatable=is_translatable,
                    rejection_reason=rej_reason,
                    reading_frame=translated.reading_frame if translated else junction.reading_frame,
                    peptide_sequence=translated.peptide_sequence if translated else "",
                    junction_position=translated.junction_position if translated else None,
                    split_codon=translated.split_codon if translated else False,
                    sequence_provenance=translated.sequence_provenance if translated else "",
                    source_protein_completeness=translated.source_protein_completeness if translated else "",
                )
            )
    finally:
        if fasta_reader is not None:
            fasta_reader.close()

    for sv in dna_svs:
        if sv.sv_id in matched_dna_ids:
            continue
        records.append(
            ReconciledFusionRecord(
                fusion_id=f"dna_sv:{sv.sv_id}",
                gene1="",
                gene2="",
                gene_id1="",
                gene_id2="",
                transcript_id1="",
                transcript_id2="",
                breakpoint1="",
                breakpoint2="",
                strand1="",
                strand2="",
                caller="dna_sv",
                specimen_id=eff_dna_spec,
                junction_reads=None,
                spanning_fragments=None,
                confidence="",
                reconciliation_status="DNA_ONLY",
                discordance_reason="specimen_mismatch" if specimen_mismatch else "no_matching_rna_fusion",
                dna_sv_id=sv.sv_id,
                dna_sv_type=sv.sv_type,
                dna_breakpoint1=f"{sv.chrom1}:{sv.pos1}",
                dna_breakpoint2=f"{sv.chrom2}:{sv.pos2}",
                dna_orientation=sv.orientation,
                dna_distance_bp=None,
                dna_support_reads=sv.support_reads,
                orientation_compatible=None,
                translatable=False,
                rejection_reason="dna_only_no_rna_fusion_transcript",
                reading_frame="",
                peptide_sequence="",
                junction_position=None,
                split_codon=False,
                sequence_provenance="",
                source_protein_completeness="",
            )
        )

    counts = {
        "total_rna_junctions": len(rna_junctions),
        "total_dna_svs": len(dna_svs),
        "dna_rna_concordant": sum(1 for r in records if r.reconciliation_status == "DNA_RNA_CONCORDANT"),
        "rna_only": sum(1 for r in records if r.reconciliation_status == "RNA_ONLY"),
        "dna_only": sum(1 for r in records if r.reconciliation_status == "DNA_ONLY"),
        "translatable_count": sum(1 for r in records if r.translatable),
        "untranslatable_count": sum(
            1 for r in records if r.reconciliation_status != "DNA_ONLY" and not r.translatable
        ),
        "deduplicated_dna_sv_count": len(dedup_dna_ids),
        "specimen_mismatches": 1 if (specimen_mismatch and dna_svs and rna_junctions) else 0,
    }

    translated_tsv_path: str | None = None
    report_json_path: str | None = None
    if out_dir is not None:
        dest = Path(out_dir).expanduser().resolve()
        dest.mkdir(parents=True, exist_ok=True)
        translatable_rows = [r for r in records if r.translatable]
        if translatable_rows:
            tsv_file = dest / "reconciled_fusions.translated.tsv"
            with tsv_file.open("w", encoding="utf-8", newline="") as oh:
                writer = csv.DictWriter(oh, fieldnames=TRANSLATED_FUSION_TSV_COLUMNS, delimiter="\t")
                writer.writeheader()
                for rec in translatable_rows:
                    writer.writerow(rec.to_vaxrank_tsv_row())
            translated_tsv_path = str(tsv_file)
        report_file = dest / "reconciled_fusions.json"
        report_json_path = str(report_file)

    result = FusionReconciliationResult(
        schema=FUSION_RECONCILIATION_SCHEMA,
        sample_id=sample_id,
        specimen_id=eff_rna_spec or eff_dna_spec,
        dna_specimen_id=eff_dna_spec,
        rna_specimen_id=eff_rna_spec,
        records=tuple(records),
        translated_tsv_path=translated_tsv_path,
        report_json_path=report_json_path,
        deduplicated_dna_sv_ids=tuple(dedup_dna_ids),
        counts=counts,
        warnings=tuple(warnings_list),
    )
    if report_json_path is not None:
        Path(report_json_path).write_text(json.dumps(result.to_dict(), indent=2) + "\n", encoding="utf-8")
    return result


__all__ = [
    "FUSION_RECONCILIATION_SCHEMA",
    "STANDARD_CODON_TABLE",
    "TRANSLATED_FUSION_TSV_COLUMNS",
    "DnaSvBreakpoint",
    "FusionReconciliationResult",
    "IndexedFastaReader",
    "ReconciledFusionRecord",
    "RnaFusionJunction",
    "TranscriptModel",
    "TranslatedFusionPeptide",
    "clean_fusion_text",
    "filter_sv_vcf_excluding_ids",
    "immune_receptor_locus",
    "is_physiological_immune_receptor_rearrangement",
    "load_gtf_coding_transcripts",
    "normalize_fusion_confidence",
    "open_maybe_gzip_text",
    "parse_bnd_alt",
    "parse_dna_sv_breakpoints",
    "parse_pbfusion_breakpoints",
    "parse_rna_fusion_table",
    "parse_safe_int",
    "parse_vcf_info",
    "reconcile_and_translate_fusions",
    "reverse_complement",
    "strip_ensembl_version",
    "translate_fusion_junction",
]
