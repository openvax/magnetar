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

"""Opt-in semantics-preserving antigen-locus RNA subsetting for isovar & Vaxrank (#106).

Cuts bulk/Kinnex RNA handoff and ``isovar`` I/O by ~30–50x while strictly preserving all
five biologically mandatory RNA read classes:

1. **Somatic SNV / indel / splice windows**: ``somatic_vcf ⊕ ±500 bp`` plus full genomic
   gene spans of all somatically mutated genes (from GTF), retaining soft-clipped reads and
   spliced reads crossing introns (alignment-span overlap).
2. **Both halves of every SV / BND / fusion**: partner breakends ``chrA`` AND ``chrB`` from
   ``sv.vcf.gz`` and RNA fusion callers (``pbfusion`` BEDPE/BED, ``arriba`` TSV) padded by
   ``±5 kb``, PLUS all chimeric/split reads carrying ``SA:Z:``.
3. **All unmapped & viral / non-human contig reads**: every unmapped read (``flag & 0x4``)
   plus every read mapped to non-canonical contigs (HPV, EBV, HBV, MCPyV, HERV, decoys,
   HLA/alt contigs).
4. **Full indivisible MHC / HLA / APM loci**: entire ``chr6:28.5–33.6M`` MHC superlocus
   plus ``B2M``, ``TAP1``, ``TAP2``, ``TAPBP``, ``NLRC5``, ``CIITA``, ``JAK1``, ``JAK2``,
   ``ERAP1``, ``ERAP2``, and ``CALR`` for exact HLA RNA ASE and APM silencing checks.
5. **Global whole-transcriptome TPM invariant**: ``expression.tsv`` computed from 100% of
   RNA reads is verified and checksummed in the :class:`ReadPartitionReceipt`; recomputing
   TPM from a subset RNA alignment is blocked by :mod:`magnetar.read_router`.
"""

from __future__ import annotations

import bisect
import csv
import gzip
import re
import subprocess
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .read_router import (
    _ALIGN_CIGAR_REF_RE,
    EmittedPartitionArtifact,
    GlobalAlignmentStats,
    ReadPartitionPolicy,
    ReadPartitionReceipt,
    SubsetContractViolation,
    build_global_alignment_stats_from_counts,
    compute_file_sha256,
    load_bed_intervals,
    load_global_stats,
    load_vcf_site_intervals,
    merge_genomic_intervals,
    save_global_stats,
    save_partition_receipt,
    validate_consumer_subset_input,
)
from .translocation_recovery import parse_sv_mate_chrom
from .tumor_profiler import (
    GRCH37_MHC_APM_REGIONS,
    GRCH37_MHC_LOCUS,
    GRCH38_MHC_APM_REGIONS,
    GRCH38_MHC_LOCUS,
)

RNA_SUBSET_SCHEMA = "magnetar.rna_antigen_subset.v1"

_CANONICAL_HUMAN_CONTIGS: frozenset[str] = frozenset(
    {f"chr{i}" for i in range(1, 23)}
    | {"chrX", "chrY", "chrM", "chrMT"}
    | {str(i) for i in range(1, 23)}
    | {"X", "Y", "M", "MT"}
)
_CIGAR_REF_RE = re.compile(r"(\d+)([MDN=X])")
_BP_COORD_RE = re.compile(r"^([^:\s]+):(\d+)(?:-(\d+))?$")


@dataclass(frozen=True)
class RnaSubsetPolicy:
    """Configuration for semantics-preserving antigen-locus RNA subsetting (#106).

    All five mandatory read classes (somatic windows/gene spans with soft-clips, both halves
    of SVs/fusions + all ``SA:Z:`` reads, all unmapped & viral/non-human contigs, full
    indivisible MHC/HLA/APM loci, and 100%-read global ``expression.tsv``) are always enforced.
    """

    somatic_pad_bp: int = 500
    include_full_mutated_gene_spans: bool = True
    sv_fusion_pad_bp: int = 5_000
    mhc_apm_pad_bp: int = 5_000
    genome_build: str = "GRCh38"
    out_format: str = "bam"

    def __post_init__(self) -> None:
        if self.somatic_pad_bp < 0 or self.sv_fusion_pad_bp < 0 or self.mhc_apm_pad_bp < 0:
            raise ValueError("RnaSubsetPolicy padding values must be >= 0")
        if self.out_format not in ("bam", "cram"):
            raise ValueError(f"out_format must be 'bam' or 'cram'; got {self.out_format!r}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RnaSubsetResult:
    """Summary & provenance of an emitted antigen-locus RNA subset BAM or CRAM v3.1."""

    schema: str
    policy: RnaSubsetPolicy
    artifact: EmittedPartitionArtifact
    receipt: ReadPartitionReceipt
    expression_tsv: str
    expression_sha256: str
    total_input_reads: int
    total_retained_reads: int
    retention_fraction: float
    retained_by_class: dict[str, int]
    target_interval_count: int
    target_total_bp: int
    sv_targets_included: bool = False
    fusion_targets_included: bool = False
    missing_targets: tuple[str, ...] = ()
    skipped_resort: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "policy": self.policy.to_dict(),
            "artifact": self.artifact.to_dict(),
            "receipt": self.receipt.to_dict(),
            "expression_tsv": self.expression_tsv,
            "expression_sha256": self.expression_sha256,
            "total_input_reads": self.total_input_reads,
            "total_retained_reads": self.total_retained_reads,
            "retention_fraction": self.retention_fraction,
            "retained_by_class": dict(self.retained_by_class),
            "target_interval_count": self.target_interval_count,
            "target_total_bp": self.target_total_bp,
            "sv_targets_included": self.sv_targets_included,
            "fusion_targets_included": self.fusion_targets_included,
            "missing_targets": list(self.missing_targets),
            "skipped_resort": self.skipped_resort,
        }


def is_coordinate_sorted_alignment(
    align_path: str | Path,
    *,
    reference_fasta: str | Path | None = None,
) -> bool:
    """Return True iff the BAM/CRAM ``@HD`` header declares ``SO:coordinate`` (#162)."""
    cmd = ["samtools", "view", "-H"]
    if reference_fasta and str(align_path).endswith(".cram"):
        cmd.extend(["-T", str(reference_fasta)])
    cmd.append(str(align_path))
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        return False
    for line in proc.stdout.splitlines():
        if line.startswith("@HD\t"):
            return "SO:coordinate" in line.split("\t")
    return False


def extract_rna_exceptional_reads(
    rna_align: str | Path,
    out_align: str | Path,
    *,
    reference_fasta: str | Path | None = None,
    threads: int = 4,
) -> dict[str, Any]:
    """Producer-side single-pass extraction of variant-independent mandatory RNA read classes (#162).

    Retains all unmapped reads, viral/non-human contig reads, and chimeric ``SA:Z:`` split
    reads while preserving coordinate sort order (skipping ``samtools sort`` when input
    declares ``@HD SO:coordinate``) and writing the companion index inline.
    """
    in_p = Path(rna_align)
    if not in_p.is_file():
        raise FileNotFoundError(f"RNA alignment not found: {in_p}")
    out_p = Path(out_align)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    is_cram = out_p.suffix == ".cram"
    if (is_cram or in_p.suffix == ".cram") and not reference_fasta:
        raise ValueError("CRAM input/output requires reference_fasta")
    idx_p = Path(f"{out_p}.{'crai' if is_cram else 'bai'}")
    coord_sorted = is_coordinate_sorted_alignment(in_p, reference_fasta=reference_fasta)
    t_in = str(max(1, threads // 2))
    t_out = str(max(1, threads - max(1, threads // 2)))

    view_cmd = ["samtools", "view", "-h", "-@", t_in]
    if reference_fasta and in_p.suffix == ".cram":
        view_cmd.extend(["-T", str(reference_fasta)])
    view_cmd.append(str(in_p))

    retained_by_class = {"unmapped": 0, "viral_or_nonhuman_contig": 0, "sa_split_read": 0}
    total_input = 0
    total_retained = 0
    empty_index: dict[str, tuple[list[int], list[int]]] = {}

    with tempfile.TemporaryDirectory(prefix="magnetar-rna-except-") as tmpdir:
        if coord_sorted:
            write_cmd = ["samtools", "view", "-@", t_out, "--write-index"]
            if is_cram:
                write_cmd.extend(["-C", "-O", "cram,version=3.1", "-T", str(reference_fasta)])
            else:
                write_cmd.extend(["-b", "-1"])
            write_cmd.extend(["-o", f"{out_p}##idx##{idx_p}", "-"])
        else:
            write_cmd = ["samtools", "sort", "-@", t_out, "--write-index", "-T", str(Path(tmpdir) / "sort")]
            if is_cram:
                write_cmd.extend(["-O", "cram,version=3.1", "--reference", str(reference_fasta)])
            else:
                write_cmd.extend(["-O", "bam", "-l", "1"])
            write_cmd.extend(["-o", f"{out_p}##idx##{idx_p}", "-"])

        with (
            subprocess.Popen(view_cmd, stdout=subprocess.PIPE, text=True, bufsize=1 << 20) as src_proc,
            subprocess.Popen(write_cmd, stdin=subprocess.PIPE, text=True, bufsize=1 << 20) as dst_proc,
        ):
            assert src_proc.stdout is not None
            assert dst_proc.stdin is not None
            for line in src_proc.stdout:
                if line.startswith("@"):
                    dst_proc.stdin.write(line)
                    continue
                total_input += 1
                parts = line.split("\t", 6)
                if len(parts) < 6:
                    continue
                reason = classify_rna_read_retention(
                    flag=int(parts[1]),
                    chrom=parts[2],
                    pos1=int(parts[3]),
                    cigar=parts[5],
                    has_sa_tag=("\tSA:Z:" in line),
                    target_index=empty_index,
                )
                if reason is not None:
                    dst_proc.stdin.write(line)
                    retained_by_class[reason] += 1
                    total_retained += 1
            dst_proc.stdin.close()
            dst_rc = dst_proc.wait()
            src_rc = src_proc.wait()
            if src_rc != 0 or dst_rc != 0:
                raise RuntimeError(f"RNA exceptional-read extraction failed (view rc={src_rc}, write rc={dst_rc})")

    if not idx_p.is_file():
        subprocess.run(["samtools", "index", "-@", str(max(1, threads)), str(out_p)], check=True)
    subprocess.run(["samtools", "quickcheck", "-v", str(out_p)], check=True)
    return {
        "path": str(out_p),
        "index_path": str(idx_p),
        "size_bytes": out_p.stat().st_size,
        "total_input_reads": total_input,
        "total_retained_reads": total_retained,
        "retained_by_class": retained_by_class,
        "skipped_resort": coord_sorted,
    }


def is_canonical_human_contig(contig: str) -> bool:
    """Return ``True`` only for primary nuclear/mitochondrial human chromosomes (1–22, X, Y, M).

    Viral contigs (HPV, EBV, HBV, MCPyV), HERV/transposon contigs, HLA alt haplotypes
    (``HLA-*``, ``chr6_*_alt``), and decoys return ``False`` so 100% of reads mapped to them
    are unconditionally retained in antigen-locus RNA subsets.
    """
    return contig in _CANONICAL_HUMAN_CONTIGS


def cigar_reference_span(cigar: str) -> int:
    """Compute reference-consuming alignment span (``M, D, N, =, X``) from a SAM CIGAR string."""
    if not cigar or cigar == "*":
        return 0
    return sum(int(length) for length, _op in _CIGAR_REF_RE.findall(cigar))


def _open_text_maybe_gz(path: Path):
    return gzip.open(path, "rt", encoding="utf-8", errors="replace") if path.suffix == ".gz" else path.open("r", encoding="utf-8", errors="replace")


def load_sv_and_fusion_partner_intervals(
    sv_vcf: str | Path | None = None,
    fusions_path: str | Path | None = None,
    *,
    pad_bp: int = 5_000,
    pass_only: bool = True,
) -> tuple[tuple[str, int, int], ...]:
    """Extract padded 0-based half-open intervals for BOTH partner breakends (``chrA`` & ``chrB``).

    Supports somatic SV VCFs (``BND``/``TRA``/``DEL``/``DUP``/``INV``/``INS``) as well as
    ``pbfusion`` BEDPE/BED files and ``arriba`` TSV outputs.
    """
    raw: list[tuple[str, int, int]] = []
    if sv_vcf is not None:
        svp = Path(sv_vcf)
        if svp.is_file():
            with _open_text_maybe_gz(svp) as fh:
                for line in fh:
                    if not line or line.startswith("#"):
                        continue
                    cols = line.rstrip("\r\n").split("\t")
                    if len(cols) < 8:
                        continue
                    if pass_only and cols[6] not in ("PASS", "."):
                        continue
                    chrom = cols[0]
                    pos1 = int(cols[1])
                    alt = cols[4]
                    info = cols[7]
                    raw.append((chrom, max(0, pos1 - 1), pos1))
                    mate_c, mate_p = parse_sv_mate_chrom(chrom, alt, info)
                    if mate_c and mate_p is not None:
                        raw.append((mate_c, max(0, mate_p - 1), mate_p))
                    else:
                        for tok in info.split(";"):
                            if tok.startswith("END="):
                                val = tok.split("=", 1)[1].strip()
                                if val.isdigit():
                                    end1 = int(val)
                                    raw.append((chrom, max(0, end1 - 1), end1))
                                break

    if fusions_path is not None:
        fp = Path(fusions_path)
        if fp.is_file():
            with _open_text_maybe_gz(fp) as fh:
                lines = [ln.rstrip("\r\n") for ln in fh if ln.strip()]
            if lines:
                hdr_cols = lines[0].lstrip("#").split("\t")
                lower_hdr = [c.strip().lower() for c in hdr_cols]
                if "breakpoint1" in lower_hdr and "breakpoint2" in lower_hdr:
                    i1 = lower_hdr.index("breakpoint1")
                    i2 = lower_hdr.index("breakpoint2")
                    for ln in lines[1:]:
                        if ln.startswith("#"):
                            continue
                        cols = ln.split("\t")
                        for idx in (i1, i2):
                            if idx < len(cols):
                                m = _BP_COORD_RE.match(cols[idx].strip())
                                if m:
                                    c_name = m.group(1)
                                    p_s = max(0, int(m.group(2)) - 1)
                                    p_e = int(m.group(3)) if m.group(3) else (p_s + 1)
                                    raw.append((c_name, p_s, max(p_s + 1, p_e)))
                else:
                    # pbfusion BEDPE (chr1 s1 e1 chr2 s2 e2 ...) or standard 3-col BED
                    for ln in lines:
                        if ln.startswith(("#", "track ", "browser ")):
                            continue
                        cols = ln.split("\t")
                        if len(cols) >= 6 and cols[1].isdigit() and cols[2].isdigit() and cols[4].isdigit() and cols[5].isdigit():
                            raw.append((cols[0], int(cols[1]), max(int(cols[1]) + 1, int(cols[2]))))
                            raw.append((cols[3], int(cols[4]), max(int(cols[4]) + 1, int(cols[5]))))
                        elif len(cols) >= 3 and cols[1].isdigit() and cols[2].isdigit():
                            raw.append((cols[0], int(cols[1]), max(int(cols[1]) + 1, int(cols[2]))))

    return merge_genomic_intervals(raw, pad_bp=pad_bp)


def _build_chrom_interval_index(
    intervals: Sequence[tuple[str, int, int]],
) -> dict[str, tuple[list[int], list[int]]]:
    """Build sorted disjoint ``(starts, ends)`` lookup arrays per chromosome for O(log N) overlap."""
    merged = merge_genomic_intervals(intervals)
    by_chrom: dict[str, tuple[list[int], list[int]]] = {}
    for c, s, e in merged:
        starts, ends = by_chrom.setdefault(c, ([], []))
        starts.append(s)
        ends.append(e)
    return by_chrom


def _interval_overlaps_index(
    chrom: str,
    start: int,
    end: int,
    index: Mapping[str, tuple[list[int], list[int]]],
) -> bool:
    entry = index.get(chrom)
    if entry is None:
        return False
    starts, ends = entry
    pos = bisect.bisect_right(starts, end - 1) - 1
    if pos >= 0 and ends[pos] > start:
        return True
    nxt = pos + 1
    return nxt < len(starts) and starts[nxt] < end and ends[nxt] > start


def expand_loci_to_gtf_gene_spans(
    loci: Sequence[tuple[str, int, int]],
    annotation_gtf: str | Path,
    *,
    pad_bp: int = 500,
) -> tuple[tuple[str, int, int], ...]:
    """Expand locus intervals to include full genomic spans of any overlapping GTF ``gene`` features."""
    if not loci:
        return ()
    gtf_p = Path(annotation_gtf)
    if not gtf_p.is_file():
        return merge_genomic_intervals(loci, pad_bp=pad_bp)

    idx = _build_chrom_interval_index(loci)
    expanded: list[tuple[str, int, int]] = list(loci)
    with _open_text_maybe_gz(gtf_p) as fh:
        for line in fh:
            if not line or line.startswith("#"):
                continue
            cols = line.split("\t", 6)
            if len(cols) < 5 or cols[2] != "gene":
                continue
            chrom = cols[0]
            if chrom not in idx:
                continue
            g_start = max(0, int(cols[3]) - 1)
            g_end = int(cols[4])
            if _interval_overlaps_index(chrom, g_start, g_end, idx):
                expanded.append((chrom, g_start, g_end))
    return merge_genomic_intervals(expanded, pad_bp=pad_bp)


def collect_antigen_rna_target_intervals(
    *,
    policy: RnaSubsetPolicy | None = None,
    somatic_vcf: str | Path | None = None,
    sv_vcf: str | Path | None = None,
    fusions_path: str | Path | None = None,
    annotation_gtf: str | Path | None = None,
    extra_regions_bed: str | Path | None = None,
    contig_lengths: Mapping[str, int] | None = None,
) -> dict[str, tuple[tuple[str, int, int], ...]]:
    """Build categorized and merged genomic intervals covering all antigen-relevant RNA loci."""
    pol = policy or RnaSubsetPolicy()
    somatic_raw = load_vcf_site_intervals(somatic_vcf, pad_bp=pol.somatic_pad_bp) if somatic_vcf else ()
    if somatic_raw and pol.include_full_mutated_gene_spans and annotation_gtf is not None:
        somatic_iv = expand_loci_to_gtf_gene_spans(somatic_raw, annotation_gtf, pad_bp=pol.somatic_pad_bp)
    else:
        somatic_iv = somatic_raw

    sv_fus_raw = load_sv_and_fusion_partner_intervals(
        sv_vcf=sv_vcf, fusions_path=fusions_path, pad_bp=pol.sv_fusion_pad_bp,
    )
    if sv_fus_raw and pol.include_full_mutated_gene_spans and annotation_gtf is not None:
        sv_fus_iv = expand_loci_to_gtf_gene_spans(sv_fus_raw, annotation_gtf, pad_bp=pol.sv_fusion_pad_bp)
    else:
        sv_fus_iv = sv_fus_raw

    if pol.genome_build.upper() in ("GRCH37", "HG19", "B37"):
        mhc_raw = [GRCH37_MHC_LOCUS, *GRCH37_MHC_APM_REGIONS.values()]
    else:
        mhc_raw = [GRCH38_MHC_LOCUS, *GRCH38_MHC_APM_REGIONS.values()]
    mhc_iv = merge_genomic_intervals(mhc_raw, pad_bp=pol.mhc_apm_pad_bp, contig_lengths=contig_lengths)

    extra_iv = load_bed_intervals(extra_regions_bed) if extra_regions_bed else ()
    merged = merge_genomic_intervals(
        [*somatic_iv, *sv_fus_iv, *mhc_iv, *extra_iv],
        contig_lengths=contig_lengths,
    )
    return {
        "somatic": somatic_iv,
        "sv_and_fusions": sv_fus_iv,
        "mhc_hla_apm": mhc_iv,
        "extra": extra_iv,
        "merged": merged,
    }


def classify_rna_read_retention(
    flag: int,
    chrom: str,
    pos1: int,
    cigar: str,
    has_sa_tag: bool,
    target_index: Mapping[str, tuple[list[int], list[int]]],
) -> str | None:
    """Classify whether a single SAM RNA alignment record must be retained in the antigen subset.

    Returns one of ``"unmapped"``, ``"viral_or_nonhuman_contig"``, ``"sa_split_read"``,
    ``"target_locus_overlap"``, or ``None`` if off-target background.
    """
    if flag & 0x4 or chrom == "*":
        return "unmapped"
    if not is_canonical_human_contig(chrom):
        return "viral_or_nonhuman_contig"
    if has_sa_tag:
        return "sa_split_read"
    start0 = max(0, pos1 - 1)
    ref_span = max(1, cigar_reference_span(cigar))
    end0 = start0 + ref_span
    if _interval_overlaps_index(chrom, start0, end0, target_index):
        return "target_locus_overlap"
    return None


def build_antigen_locus_rna_subset(
    rna_align: str | Path,
    out_align: str | Path,
    *,
    expression_tsv: str | Path,
    global_stats: GlobalAlignmentStats | str | Path | None = None,
    policy: RnaSubsetPolicy | None = None,
    somatic_vcf: str | Path | None = None,
    sv_vcf: str | Path | None = None,
    fusions_path: str | Path | None = None,
    annotation_gtf: str | Path | None = None,
    extra_regions_bed: str | Path | None = None,
    reference_fasta: str | Path | None = None,
    threads: int = 4,
    patient_id: str = "patient",
    receipt_out: str | Path | None = None,
    regions_bed_out: str | Path | None = None,
    require_sv_targets: bool = False,
    require_fusion_targets: bool = False,
    global_stats_out: str | Path | None = None,
    sample_id: str | None = None,
) -> RnaSubsetResult:
    """Emit an indexed, semantics-preserving antigen-locus RNA subset BAM or CRAM v3.1 (#106, #264).

    Enforces the ``isovar_rna_subset`` contract via :func:`magnetar.read_router.validate_consumer_subset_input`,
    streams the input RNA BAM/CRAM in one single pass (using optional binary ``pysam`` I/O when
    available and falling back to ``samtools``), verifies the output with ``samtools quickcheck -v``,
    and records a checksummed :class:`ReadPartitionReceipt` linking the subset to the 100%-RNA
    ``expression.tsv`` and ``global_stats.json``.

    When ``global_stats`` is omitted and ``global_stats_out`` is supplied, exact
    :class:`GlobalAlignmentStats` are computed inline during the same single pass and saved to
    ``global_stats_out`` before contract validation (#264).
    """
    pol = policy or RnaSubsetPolicy()
    compute_inline_stats = global_stats is None and global_stats_out is not None
    if not compute_inline_stats:
        validate_consumer_subset_input(
            "isovar_rna_subset",
            input_kind="rna_antigen_subset",
            includes_spanning_reads=True,
            global_stats=global_stats,
            global_tpm_path=expression_tsv,
        )

    in_p = Path(rna_align)
    if not in_p.is_file():
        raise FileNotFoundError(f"RNA alignment not found: {in_p}")
    expr_p = Path(expression_tsv)
    if not expr_p.is_file() or expr_p.stat().st_size == 0:
        raise SubsetContractViolation(
            f"100%-RNA whole-transcriptome expression.tsv must exist and be non-empty before subsetting: {expr_p}"
        )
    out_p = Path(out_align)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    is_cram = out_p.suffix == ".cram" or pol.out_format == "cram"
    if is_cram and not reference_fasta:
        raise ValueError("CRAM v3.1 RNA subset output requires reference_fasta")
    if in_p.suffix == ".cram" and not reference_fasta:
        raise ValueError("CRAM RNA input requires reference_fasta")

    try:
        import importlib

        pysam: Any = importlib.import_module("pysam")
    except ImportError:
        pysam = None

    gstats_obj: GlobalAlignmentStats | None = None
    gstats_path: str | None = None
    contig_lengths_for_clamp: dict[str, int] | None = None
    if compute_inline_stats:
        gstats_path = str(global_stats_out)
        if pysam is not None:
            in_mode = "rc" if in_p.suffix == ".cram" else "rb"
            open_kw: dict[str, Any] = {}
            if reference_fasta and in_p.suffix == ".cram":
                open_kw["reference_filename"] = str(reference_fasta)
            with pysam.AlignmentFile(str(in_p), in_mode, **open_kw) as hdr_src:
                contig_lengths_for_clamp = {
                    cname: int(clen) for cname, clen in zip(hdr_src.references, hdr_src.lengths) if clen > 0
                }
        else:
            hdr_cmd = ["samtools", "view", "-H"]
            if reference_fasta and in_p.suffix == ".cram":
                hdr_cmd.extend(["-T", str(reference_fasta)])
            hdr_cmd.append(str(in_p))
            hdr_txt = subprocess.check_output(hdr_cmd, text=True)
            cl_map: dict[str, int] = {}
            for line in hdr_txt.splitlines():
                if not line.startswith("@SQ\t"):
                    continue
                sn = ln_val = None
                for field in line.split("\t")[1:]:
                    if field.startswith("SN:"):
                        sn = field[3:]
                    elif field.startswith("LN:"):
                        ln_val = int(field[3:])
                if sn and ln_val and ln_val > 0:
                    cl_map[sn] = ln_val
            contig_lengths_for_clamp = cl_map or None
    else:
        assert global_stats is not None
        gstats_obj = load_global_stats(global_stats) if isinstance(global_stats, (str, Path)) else global_stats
        gstats_path = str(global_stats) if isinstance(global_stats, (str, Path)) else None
        contig_lengths_for_clamp = gstats_obj.contig_lengths or None

    missing_targets: list[str] = []
    sv_present = sv_vcf is not None and Path(sv_vcf).is_file()
    fus_present = fusions_path is not None and Path(fusions_path).is_file()
    if sv_vcf is not None and not sv_present:
        missing_targets.append(f"sv_vcf:{sv_vcf}")
    if fusions_path is not None and not fus_present:
        missing_targets.append(f"fusions_path:{fusions_path}")
    if require_sv_targets and not sv_present:
        raise FileNotFoundError(f"Required SV targets missing for antigen-locus RNA subset: {sv_vcf!r}")
    if require_fusion_targets and not fus_present:
        raise FileNotFoundError(f"Required fusion targets missing for antigen-locus RNA subset: {fusions_path!r}")

    intervals_by_cat = collect_antigen_rna_target_intervals(
        policy=pol,
        somatic_vcf=somatic_vcf,
        sv_vcf=sv_vcf if sv_present else None,
        fusions_path=fusions_path if fus_present else None,
        annotation_gtf=annotation_gtf,
        extra_regions_bed=extra_regions_bed,
        contig_lengths=contig_lengths_for_clamp,
    )
    merged_intervals = intervals_by_cat["merged"]
    target_index = _build_chrom_interval_index(merged_intervals)
    target_total_bp = sum(e - s for _, s, e in merged_intervals)

    if regions_bed_out is not None:
        bed_p = Path(regions_bed_out)
        bed_p.parent.mkdir(parents=True, exist_ok=True)
        bed_p.write_text("".join(f"{c}\t{s}\t{e}\n" for c, s, e in merged_intervals), encoding="utf-8")

    idx_p = Path(f"{out_p}.{'crai' if is_cram else 'bai'}")
    t_in_int = max(1, threads // 2)
    t_out_int = max(1, threads - t_in_int)
    t_in = str(t_in_int)
    t_out = str(t_out_int)

    retained_by_class: dict[str, int] = {
        "unmapped": 0,
        "viral_or_nonhuman_contig": 0,
        "sa_split_read": 0,
        "target_locus_overlap": 0,
    }
    total_input = 0
    total_retained = 0
    coord_sorted = is_coordinate_sorted_alignment(in_p, reference_fasta=reference_fasta)

    if pysam is not None and coord_sorted and not is_cram:
        # Single-pass binary BAM/CRAM->BAM streaming with monotonic interval cursor (#264).
        in_mode = "rc" if in_p.suffix == ".cram" else "rb"
        src_kw: dict[str, Any] = {"threads": t_in_int}
        if reference_fasta and in_p.suffix == ".cram":
            src_kw["reference_filename"] = str(reference_fasta)
        with (
            pysam.AlignmentFile(str(in_p), in_mode, **src_kw) as src,
            pysam.AlignmentFile(str(out_p), "wb", template=src, threads=t_out_int) as dst,
        ):
            refs = tuple(src.references)
            lengths = tuple(src.lengths)
            n_refs = len(refs)
            is_canonical_by_tid = [is_canonical_human_contig(cname) for cname in refs]
            starts_by_tid: list[list[int] | None] = [
                target_index[cname][0] if cname in target_index else None for cname in refs
            ]
            ends_by_tid: list[list[int] | None] = [
                target_index[cname][1] if cname in target_index else None for cname in refs
            ]
            cursors = [0] * n_refs

            primary_mapped_by_tid = [0] * n_refs
            aligned_bases_by_tid = [0] * n_refs
            primary_total = 0
            primary_mapped_total = 0
            primary_unmapped_total = 0
            supp_total = 0
            sec_total = 0
            total_aligned_bases = 0

            for aln in src.fetch(until_eof=True):
                total_input += 1
                flag = aln.flag
                tid = aln.reference_id
                if compute_inline_stats:
                    if flag & 0x100:
                        sec_total += 1
                    elif flag & 0x800:
                        supp_total += 1
                    else:
                        primary_total += 1
                        if flag & 0x4 or tid < 0:
                            primary_unmapped_total += 1
                        else:
                            if aln.cigartuples:
                                cs = aln.get_cigar_stats()[0]
                                aln_bp = int(cs[0] + cs[2] + cs[7] + cs[8])
                            else:
                                aln_bp = 0
                            primary_mapped_total += 1
                            primary_mapped_by_tid[tid] += 1
                            aligned_bases_by_tid[tid] += aln_bp
                            total_aligned_bases += aln_bp

                if flag & 0x4 or tid < 0:
                    dst.write(aln)
                    retained_by_class["unmapped"] += 1
                    total_retained += 1
                elif not is_canonical_by_tid[tid]:
                    dst.write(aln)
                    retained_by_class["viral_or_nonhuman_contig"] += 1
                    total_retained += 1
                elif aln.has_tag("SA"):
                    dst.write(aln)
                    retained_by_class["sa_split_read"] += 1
                    total_retained += 1
                else:
                    starts = starts_by_tid[tid]
                    if starts is not None:
                        ends = ends_by_tid[tid]
                        assert ends is not None
                        start0 = aln.reference_start
                        start0 = max(start0, 0)
                        ref_end = aln.reference_end
                        end0 = ref_end if (ref_end is not None and ref_end > start0) else start0 + 1
                        cur = cursors[tid]
                        n_iv = len(ends)
                        while cur < n_iv and ends[cur] <= start0:
                            cur += 1
                        cursors[tid] = cur
                        if cur < n_iv and starts[cur] < end0:
                            dst.write(aln)
                            retained_by_class["target_locus_overlap"] += 1
                            total_retained += 1

        if compute_inline_stats:
            gstats_obj = build_global_alignment_stats_from_counts(
                in_p,
                sample_id=sample_id or f"{patient_id}_rna",
                contig_lengths={
                    cname: int(clen) for cname, clen in zip(refs, lengths) if clen > 0
                },
                primary_mapped_by_contig={
                    refs[i]: cnt for i, cnt in enumerate(primary_mapped_by_tid) if cnt > 0
                },
                aligned_bases_by_contig={
                    refs[i]: bp for i, bp in enumerate(aligned_bases_by_tid) if bp > 0
                },
                primary_total=primary_total,
                primary_mapped_total=primary_mapped_total,
                primary_unmapped_total=primary_unmapped_total,
                supp_total=supp_total,
                sec_total=sec_total,
                total_aligned_bases=total_aligned_bases,
            )
    else:
        view_cmd = ["samtools", "view", "-h", "-@", t_in]
        if reference_fasta:
            view_cmd.extend(["-T", str(reference_fasta)])
        view_cmd.append(str(in_p))

        primary_mapped_by_contig: dict[str, int] = {}
        aligned_bases_by_contig: dict[str, int] = {}
        primary_total = 0
        primary_mapped_total = 0
        primary_unmapped_total = 0
        supp_total = 0
        sec_total = 0
        total_aligned_bases = 0

        with tempfile.TemporaryDirectory(prefix="magnetar-rna-subset-") as tmpdir:
            if coord_sorted:
                # Verified SO:coordinate input preserves exact sort order under linear streaming
                # filtering, skipping redundant samtools sort and temp spill I/O (#162).
                write_cmd = ["samtools", "view", "-@", t_out, "--write-index"]
                if is_cram:
                    write_cmd.extend(["-C", "-O", "cram,version=3.1", "-T", str(reference_fasta)])
                else:
                    write_cmd.extend(["-b", "-1"])
                write_cmd.extend(["-o", f"{out_p}##idx##{idx_p}", "-"])
            else:
                write_cmd = ["samtools", "sort", "-@", t_out, "--write-index", "-T", str(Path(tmpdir) / "sort")]
                if is_cram:
                    write_cmd.extend(["-O", "cram,version=3.1", "--reference", str(reference_fasta)])
                else:
                    write_cmd.extend(["-O", "bam", "-l", "1"])
                write_cmd.extend(["-o", f"{out_p}##idx##{idx_p}", "-"])

            with (
                subprocess.Popen(view_cmd, stdout=subprocess.PIPE, text=True, bufsize=1 << 20) as src_proc,
                subprocess.Popen(write_cmd, stdin=subprocess.PIPE, text=True, bufsize=1 << 20) as dst_proc,
            ):
                assert src_proc.stdout is not None
                assert dst_proc.stdin is not None
                for line in src_proc.stdout:
                    if line.startswith("@"):
                        dst_proc.stdin.write(line)
                        continue
                    total_input += 1
                    parts = line.split("\t", 6)
                    if len(parts) < 6:
                        continue
                    flag = int(parts[1])
                    chrom = parts[2]
                    cigar = parts[5]
                    if compute_inline_stats:
                        if flag & 0x100:
                            sec_total += 1
                        elif flag & 0x800:
                            supp_total += 1
                        else:
                            primary_total += 1
                            if flag & 0x4 or chrom == "*":
                                primary_unmapped_total += 1
                            else:
                                aln_bp = (
                                    sum(int(n) for n, _op in _ALIGN_CIGAR_REF_RE.findall(cigar))
                                    if cigar and cigar != "*"
                                    else 0
                                )
                                primary_mapped_total += 1
                                primary_mapped_by_contig[chrom] = primary_mapped_by_contig.get(chrom, 0) + 1
                                aligned_bases_by_contig[chrom] = aligned_bases_by_contig.get(chrom, 0) + aln_bp
                                total_aligned_bases += aln_bp
                    reason = classify_rna_read_retention(
                        flag=flag,
                        chrom=chrom,
                        pos1=int(parts[3]),
                        cigar=cigar,
                        has_sa_tag=("\tSA:Z:" in line),
                        target_index=target_index,
                    )
                    if reason is not None:
                        dst_proc.stdin.write(line)
                        retained_by_class[reason] += 1
                        total_retained += 1
                dst_proc.stdin.close()
                dst_rc = dst_proc.wait()
                src_rc = src_proc.wait()
                if src_rc != 0 or dst_rc != 0:
                    raise RuntimeError(f"RNA subset streaming failed (view rc={src_rc}, sort rc={dst_rc})")

        if compute_inline_stats:
            gstats_obj = build_global_alignment_stats_from_counts(
                in_p,
                sample_id=sample_id or f"{patient_id}_rna",
                contig_lengths=contig_lengths_for_clamp or {},
                primary_mapped_by_contig=primary_mapped_by_contig,
                aligned_bases_by_contig=aligned_bases_by_contig,
                primary_total=primary_total,
                primary_mapped_total=primary_mapped_total,
                primary_unmapped_total=primary_unmapped_total,
                supp_total=supp_total,
                sec_total=sec_total,
                total_aligned_bases=total_aligned_bases,
            )

    if compute_inline_stats:
        assert gstats_obj is not None and global_stats_out is not None
        save_global_stats(gstats_obj, global_stats_out)
        validate_consumer_subset_input(
            "isovar_rna_subset",
            input_kind="rna_antigen_subset",
            includes_spanning_reads=True,
            global_stats=gstats_obj,
            global_tpm_path=expression_tsv,
        )

    if not idx_p.is_file():
        subprocess.run(["samtools", "index", "-@", str(max(1, threads)), str(out_p)], check=True)
    subprocess.run(["samtools", "quickcheck", "-v", str(out_p)], check=True)

    expr_sha = compute_file_sha256(expr_p)
    out_sha = compute_file_sha256(out_p)
    artifact = EmittedPartitionArtifact(
        name="rna_antigen_subset",
        path=str(out_p),
        input_kind="rna_antigen_subset",
        read_count=total_retained,
        size_bytes=out_p.stat().st_size,
        sha256=out_sha,
        regions_bed=str(regions_bed_out) if regions_bed_out is not None else None,
        includes_spanning_reads=True,
        post_hiphase=False,
        pad_bp=pol.somatic_pad_bp,
        global_stats_path=gstats_path,
    )
    receipt = ReadPartitionReceipt(
        schema=RNA_SUBSET_SCHEMA,
        patient_id=patient_id,
        genome_build=pol.genome_build,
        policy=ReadPartitionPolicy(
            mode="two_tier_loci",
            snv_pad_bp=pol.somatic_pad_bp,
            sv_pad_bp=pol.sv_fusion_pad_bp,
            genome_build=pol.genome_build,
        ),
        global_stats_path=gstats_path,
        quadrant_coverage_fractions={},
        artifacts=(artifact,),
    )
    if receipt_out is not None:
        save_partition_receipt(receipt, receipt_out)

    ret_frac = round(total_retained / total_input, 6) if total_input > 0 else 0.0
    return RnaSubsetResult(
        schema=RNA_SUBSET_SCHEMA,
        policy=pol,
        artifact=artifact,
        receipt=receipt,
        expression_tsv=str(expr_p),
        expression_sha256=expr_sha,
        total_input_reads=total_input,
        total_retained_reads=total_retained,
        retention_fraction=ret_frac,
        retained_by_class=retained_by_class,
        target_interval_count=len(merged_intervals),
        target_total_bp=target_total_bp,
        sv_targets_included=sv_present,
        fusion_targets_included=fus_present,
        missing_targets=tuple(missing_targets),
        skipped_resort=coord_sorted,
    )


def verify_rna_subset_equivalence(
    full_isovar_csv: str | Path,
    subset_isovar_csv: str | Path,
    *,
    full_ranked_csv: str | Path | None = None,
    subset_ranked_csv: str | Path | None = None,
) -> dict[str, Any]:
    """Verify bit-identical ``isovar.csv`` (and optional ``ranked.csv``) between full and subset RNA.

    Used as the automated COLO829 equivalence gate (#106) before enabling ``--rna-antigen-subset``.
    """
    def _load_rows(p: Path) -> list[dict[str, str]]:
        with p.open("r", encoding="utf-8", newline="") as fh:
            return list(csv.DictReader(fh))

    full_iso = _load_rows(Path(full_isovar_csv))
    sub_iso = _load_rows(Path(subset_isovar_csv))
    isovar_exact = (full_iso == sub_iso)

    ranked_exact: bool | None = None
    ranked_rows_full = 0
    ranked_rows_subset = 0
    if full_ranked_csv is not None and subset_ranked_csv is not None:
        full_rk = _load_rows(Path(full_ranked_csv))
        sub_rk = _load_rows(Path(subset_ranked_csv))
        ranked_exact = (full_rk == sub_rk)
        ranked_rows_full = len(full_rk)
        ranked_rows_subset = len(sub_rk)

    ok = isovar_exact and (ranked_exact is not False)
    return {
        "ok": ok,
        "isovar_exact_match": isovar_exact,
        "isovar_rows_full": len(full_iso),
        "isovar_rows_subset": len(sub_iso),
        "ranked_exact_match": ranked_exact,
        "ranked_rows_full": ranked_rows_full,
        "ranked_rows_subset": ranked_rows_subset,
    }
