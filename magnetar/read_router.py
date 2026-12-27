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

"""Parameterized Two-Predicate Read & Locus Router ((G ≈ Ref) × (T ≈ G)) & Subset Safety Contracts (#105).

Provides a strictly opt-in, deterministic architecture for locus partitioning and downstream
subset safety enforcement across Magnetar:

1. **Two-Predicate Locus Classification (``(G ≈ Ref) × (T ≈ G)``):**
   Partitions genomic windows into four explicit quadrants:
   - ``Q1`` (``G ≈ Ref`` and ``T ≈ G``): clean diploid GRCh38 locus (fast chr-sharded path)
   - ``Q2`` (``G ≈ Ref`` and ``T ≠ G``): somatic SV / translocation / focal CN / viral integration
   - ``Q3`` (``G ≠ Ref`` and ``T ≈ G``): germline-divergent locus (personal SV, segdup, MHC/HLA, KIR)
   - ``Q4`` (``G ≠ Ref`` and ``T ≠ G``): somatic event atop germline divergence (e.g. somatic HLA LOH)
2. **Global Alignment Stats & Provenance Receipts:**
   Computes :class:`GlobalAlignmentStats` (``global_stats.json``) from 100% of reads and records
   every emitted shard/sidecar in an immutable :class:`ReadPartitionReceipt` with SHA-256 digests.
3. **Enforced Downstream Consumer Subset Contract Registry:**
   Explicitly blocks unsafe subsetting (e.g. ``SA``-only BAMs into ``Severus``, TPM on subset RNA,
   single-shard purity/ploidy fitting, subset ``hifiasm``) via :func:`validate_consumer_subset_input`.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import re
import statistics
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

READ_ROUTER_SCHEMA = "magnetar.read_partition_receipt.v1"
GLOBAL_STATS_SCHEMA = "magnetar.global_alignment_stats.v1"

VALID_ROUTER_MODES: tuple[str, ...] = ("full", "chr_sharded", "two_tier_loci")
VALID_QUADRANTS: tuple[str, ...] = ("Q1", "Q2", "Q3", "Q4")
VALID_INPUT_KINDS: tuple[str, ...] = (
    "full_all_reads",
    "chr_sharded_all_reads",
    "padded_bed_full_pileup",
    "hard_locus_full_pileup",
    "rna_antigen_subset",
    "sa_only_reads",
    "single_shard_partial",
)

# Static hyper-polymorphic & antigen-presentation prior loci always marked G != Ref (Q3/Q4).
GRCH38_HYPERPOLYMORPHIC_PRIOR_LOCI: tuple[tuple[str, int, int, str], ...] = (
    ("chr6", 28_500_000, 33_600_000, "MHC_HLA"),
    ("chr19", 54_000_000, 55_100_000, "KIR"),
    ("chr15", 44_700_000, 44_730_000, "B2M"),
    ("chr16", 56_980_000, 57_090_000, "NLRC5"),
    ("chr16", 10_870_000, 10_930_000, "CIITA"),
    ("chr1", 64_820_000, 65_080_000, "JAK1"),
    ("chr9", 4_975_000, 5_140_000, "JAK2"),
)

GRCH37_HYPERPOLYMORPHIC_PRIOR_LOCI: tuple[tuple[str, int, int, str], ...] = (
    ("6", 28_000_000, 34_000_000, "MHC_HLA"),
    ("19", 54_700_000, 55_600_000, "KIR"),
    ("15", 45_000_000, 45_020_000, "B2M"),
    ("16", 57_010_000, 57_125_000, "NLRC5"),
    ("16", 10_965_000, 11_025_000, "CIITA"),
    ("1", 65_290_000, 65_540_000, "JAK1"),
    ("9", 4_975_000, 5_140_000, "JAK2"),
)


class SubsetContractViolation(ValueError):
    """Raised when a downstream genomics consumer receives an incompatible read subset."""


@dataclass(frozen=True)
class ReadPartitionPolicy:
    """Parameterized policy governing ``(G ≈ Ref) × (T ≈ G)`` locus classification & routing."""

    mode: str = "full"
    min_sa_reads: int = 2
    min_clip_bp: int = 100
    min_indel_bp: int = 50
    low_mapq: int = 20
    low_mapq_fraction_trigger: float = 0.15
    depth_ratio_trigger: float = 0.35
    baf_deviation_trigger: float = 0.15
    sv_pad_bp: int = 10_000
    snv_pad_bp: int = 500
    genome_build: str = "GRCh38"
    include_static_hyperpolymorphic_prior: bool = True
    static_regions_bed: str | None = None
    candidate_sites_vcf: str | None = None

    def __post_init__(self) -> None:
        if self.mode not in VALID_ROUTER_MODES:
            raise ValueError(f"Unsupported read router mode {self.mode!r}; expected one of {VALID_ROUTER_MODES}")
        if self.min_sa_reads < 1:
            raise ValueError("min_sa_reads must be >= 1")
        if self.sv_pad_bp < 0 or self.snv_pad_bp < 0:
            raise ValueError("Padding values must be >= 0")
        if self.depth_ratio_trigger <= 0.0:
            raise ValueError("depth_ratio_trigger must be > 0")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class LocusSignals:
    """Observed matched-normal and tumor alignment signals for one genomic window."""

    chrom: str
    start: int
    end: int
    normal_sa_reads: int = 0
    normal_long_clip_reads: int = 0
    normal_large_indel_reads: int = 0
    normal_low_mapq_fraction: float = 0.0
    normal_depth_ratio: float = 1.0
    tumor_sa_reads: int = 0
    tumor_long_clip_reads: int = 0
    tumor_large_indel_reads: int = 0
    tumor_normal_depth_ratio: float = 1.0
    tumor_minor_baf: float | None = None
    in_static_prior: bool = False
    has_candidate_somatic: bool = False

    def __post_init__(self) -> None:
        if self.start < 0 or self.end <= self.start:
            raise ValueError(f"Invalid LocusSignals window {self.chrom}:{self.start}-{self.end}")


@dataclass(frozen=True)
class ClassifiedLocus:
    """Result of evaluating ``(G ≈ Ref) × (T ≈ G)`` on one genomic window."""

    chrom: str
    start: int
    end: int
    g_approx_ref: bool
    t_approx_g: bool
    quadrant: str
    reasons: tuple[str, ...] = ()

    @property
    def is_hard_locus(self) -> bool:
        return self.quadrant != "Q1"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class QuadrantPartition:
    """Whole-genome four-quadrant BED partition and padded hard-locus windows."""

    policy: ReadPartitionPolicy
    classified_loci: tuple[ClassifiedLocus, ...]
    q1_intervals: tuple[tuple[str, int, int], ...]
    q2_intervals: tuple[tuple[str, int, int], ...]
    q3_intervals: tuple[tuple[str, int, int], ...]
    q4_intervals: tuple[tuple[str, int, int], ...]
    hard_locus_padded_intervals: tuple[tuple[str, int, int], ...]
    total_evaluated_bp: int
    coverage_fraction_by_quadrant: dict[str, float]

    def write_quadrant_beds(self, output_dir: str | Path) -> dict[str, Path]:
        """Write Q1, Q2, Q3, Q4, and padded ``hard_loci.bed`` files to ``output_dir``."""
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        mapping = {
            "Q1": ("q1_clean_grch38.bed", self.q1_intervals),
            "Q2": ("q2_somatic_sv_cn.bed", self.q2_intervals),
            "Q3": ("q3_germline_divergent.bed", self.q3_intervals),
            "Q4": ("q4_somatic_on_germline_div.bed", self.q4_intervals),
            "hard_loci": ("hard_loci_padded.bed", self.hard_locus_padded_intervals),
        }
        written: dict[str, Path] = {}
        for key, (fname, spans) in mapping.items():
            p = out / fname
            p.write_text("".join(f"{c}\t{s}\t{e}\n" for c, s, e in spans), encoding="utf-8")
            written[key] = p
        return written

    def to_dict(self) -> dict[str, Any]:
        return {
            "policy": self.policy.to_dict(),
            "total_evaluated_bp": self.total_evaluated_bp,
            "coverage_fraction_by_quadrant": dict(self.coverage_fraction_by_quadrant),
            "counts": {
                "Q1": len(self.q1_intervals),
                "Q2": len(self.q2_intervals),
                "Q3": len(self.q3_intervals),
                "Q4": len(self.q4_intervals),
                "hard_loci_padded": len(self.hard_locus_padded_intervals),
            },
        }


def merge_genomic_intervals(
    intervals: Sequence[tuple[str, int, int]],
    *,
    pad_bp: int = 0,
    contig_lengths: Mapping[str, int] | None = None,
) -> tuple[tuple[str, int, int], ...]:
    """Pad, clamp, sort, and merge overlapping genomic intervals per contig."""
    by_chrom: dict[str, list[tuple[int, int]]] = {}
    for chrom, start, end in intervals:
        s = max(0, int(start) - pad_bp)
        e = int(end) + pad_bp
        if contig_lengths and chrom in contig_lengths:
            e = min(e, int(contig_lengths[chrom]))
        if e > s:
            by_chrom.setdefault(chrom, []).append((s, e))

    merged: list[tuple[str, int, int]] = []
    for chrom in sorted(by_chrom):
        spans = sorted(by_chrom[chrom])
        cur_s, cur_e = spans[0]
        for s, e in spans[1:]:
            if s <= cur_e:
                cur_e = max(cur_e, e)
            else:
                merged.append((chrom, cur_s, cur_e))
                cur_s, cur_e = s, e
        merged.append((chrom, cur_s, cur_e))
    return tuple(merged)


def load_bed_intervals(bed_path: str | Path) -> tuple[tuple[str, int, int], ...]:
    """Load 0-based half-open ``(chrom, start, end)`` intervals from a BED(.gz) file."""
    p = Path(bed_path)
    if not p.is_file():
        raise FileNotFoundError(f"BED file not found: {p}")
    opener = gzip.open if p.suffix == ".gz" else open
    out: list[tuple[str, int, int]] = []
    with opener(p, "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if not line or line.startswith(("#", "track ", "browser ")):
                continue
            cols = line.rstrip("\r\n").split("\t")
            if len(cols) >= 3:
                s, e = int(cols[1]), int(cols[2])
                if e > s >= 0:
                    out.append((cols[0], s, e))
    return tuple(out)


def load_vcf_site_intervals(vcf_path: str | Path, *, pad_bp: int = 500) -> tuple[tuple[str, int, int], ...]:
    """Load PASS/unfiltered variant site intervals padded by ``±pad_bp`` from a VCF(.gz)."""
    p = Path(vcf_path)
    if not p.is_file():
        raise FileNotFoundError(f"VCF file not found: {p}")
    opener = gzip.open if p.suffix == ".gz" else open
    raw: list[tuple[str, int, int]] = []
    with opener(p, "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if not line or line.startswith("#"):
                continue
            cols = line.rstrip("\r\n").split("\t")
            if len(cols) < 5:
                continue
            chrom = cols[0]
            pos0 = max(0, int(cols[1]) - 1)
            ref_len = max(1, len(cols[3]))
            raw.append((chrom, pos0, pos0 + ref_len))
    return merge_genomic_intervals(raw, pad_bp=pad_bp)


def default_hyperpolymorphic_prior_intervals(genome_build: str = "GRCh38") -> tuple[tuple[str, int, int], ...]:
    """Return static hyper-polymorphic prior loci (MHC, KIR, APM) for GRCh38 or GRCh37."""
    loci = GRCH37_HYPERPOLYMORPHIC_PRIOR_LOCI if "37" in genome_build or "19" in genome_build else GRCH38_HYPERPOLYMORPHIC_PRIOR_LOCI
    return tuple((c, s, e) for c, s, e, _ in loci)


def _overlaps_any(chrom: str, start: int, end: int, intervals_by_chrom: Mapping[str, Sequence[tuple[int, int]]]) -> bool:
    for s, e in intervals_by_chrom.get(chrom, ()):
        if s < end and start < e:
            return True
    return False


def classify_locus_quadrant(
    signals: LocusSignals,
    policy: ReadPartitionPolicy | None = None,
    *,
    prior_by_chrom: Mapping[str, Sequence[tuple[int, int]]] | None = None,
    candidate_by_chrom: Mapping[str, Sequence[tuple[int, int]]] | None = None,
) -> ClassifiedLocus:
    """Evaluate ``(G ≈ Ref)`` and ``(T ≈ G)`` deterministically for one genomic window."""
    pol = policy or ReadPartitionPolicy()
    reasons: list[str] = []

    # Predicate 1: G ≈ Ref (Normal colinear with reference genome)
    g_divergent = False
    if signals.in_static_prior or (prior_by_chrom and _overlaps_any(signals.chrom, signals.start, signals.end, prior_by_chrom)):
        g_divergent = True
        reasons.append("static_hyperpolymorphic_prior")
    if signals.normal_sa_reads >= pol.min_sa_reads:
        g_divergent = True
        reasons.append(f"normal_sa={signals.normal_sa_reads}")
    if signals.normal_long_clip_reads >= pol.min_sa_reads:
        g_divergent = True
        reasons.append(f"normal_clips={signals.normal_long_clip_reads}")
    if signals.normal_large_indel_reads >= pol.min_sa_reads:
        g_divergent = True
        reasons.append(f"normal_indels={signals.normal_large_indel_reads}")
    if signals.normal_low_mapq_fraction >= pol.low_mapq_fraction_trigger:
        g_divergent = True
        reasons.append(f"normal_low_mapq={signals.normal_low_mapq_fraction:.2f}")
    if abs(signals.normal_depth_ratio - 1.0) >= pol.depth_ratio_trigger:
        g_divergent = True
        reasons.append(f"normal_depth_ratio={signals.normal_depth_ratio:.2f}")

    # Predicate 2: T ≈ G (Tumor locally structurally colinear with Normal)
    t_divergent = False
    if signals.has_candidate_somatic or (
        candidate_by_chrom and _overlaps_any(signals.chrom, signals.start, signals.end, candidate_by_chrom)
    ):
        t_divergent = True
        reasons.append("candidate_somatic_site")
    tumor_only_sa = max(0, signals.tumor_sa_reads - signals.normal_sa_reads)
    if tumor_only_sa >= pol.min_sa_reads:
        t_divergent = True
        reasons.append(f"tumor_enriched_sa={tumor_only_sa}")
    tumor_only_clips = max(0, signals.tumor_long_clip_reads - signals.normal_long_clip_reads)
    if tumor_only_clips >= pol.min_sa_reads:
        t_divergent = True
        reasons.append(f"tumor_enriched_clips={tumor_only_clips}")
    tumor_only_indels = max(0, signals.tumor_large_indel_reads - signals.normal_large_indel_reads)
    if tumor_only_indels >= pol.min_sa_reads:
        t_divergent = True
        reasons.append(f"tumor_enriched_indels={tumor_only_indels}")
    if abs(signals.tumor_normal_depth_ratio - 1.0) >= pol.depth_ratio_trigger:
        t_divergent = True
        reasons.append(f"tn_depth_ratio={signals.tumor_normal_depth_ratio:.2f}")
    if signals.tumor_minor_baf is not None and (0.5 - signals.tumor_minor_baf) >= pol.baf_deviation_trigger:
        t_divergent = True
        reasons.append(f"tumor_baf={signals.tumor_minor_baf:.2f}")

    g_approx_ref = not g_divergent
    t_approx_g = not t_divergent
    if g_approx_ref and t_approx_g:
        quadrant = "Q1"
    elif g_approx_ref and not t_approx_g:
        quadrant = "Q2"
    elif not g_approx_ref and t_approx_g:
        quadrant = "Q3"
    else:
        quadrant = "Q4"

    return ClassifiedLocus(
        chrom=signals.chrom,
        start=signals.start,
        end=signals.end,
        g_approx_ref=g_approx_ref,
        t_approx_g=t_approx_g,
        quadrant=quadrant,
        reasons=tuple(reasons),
    )


def partition_genome_quadrants(
    windows: Sequence[LocusSignals],
    policy: ReadPartitionPolicy | None = None,
    *,
    contig_lengths: Mapping[str, int] | None = None,
) -> QuadrantPartition:
    """Classify all genomic windows into Q1/Q2/Q3/Q4 and merge padded hard-locus receptive fields."""
    pol = policy or ReadPartitionPolicy()
    prior_raw: list[tuple[str, int, int]] = []
    if pol.include_static_hyperpolymorphic_prior:
        prior_raw.extend(default_hyperpolymorphic_prior_intervals(pol.genome_build))
    if pol.static_regions_bed:
        prior_raw.extend(load_bed_intervals(pol.static_regions_bed))
    prior_by_chrom: dict[str, list[tuple[int, int]]] = {}
    for c, s, e in merge_genomic_intervals(prior_raw, contig_lengths=contig_lengths):
        prior_by_chrom.setdefault(c, []).append((s, e))

    cand_by_chrom: dict[str, list[tuple[int, int]]] = {}
    cand_intervals: tuple[tuple[str, int, int], ...] = ()
    if pol.candidate_sites_vcf:
        cand_intervals = load_vcf_site_intervals(pol.candidate_sites_vcf, pad_bp=pol.snv_pad_bp)
        for c, s, e in cand_intervals:
            cand_by_chrom.setdefault(c, []).append((s, e))

    classified: list[ClassifiedLocus] = []
    raw_q: dict[str, list[tuple[str, int, int]]] = {"Q1": [], "Q2": [], "Q3": [], "Q4": []}
    bp_q: dict[str, int] = {"Q1": 0, "Q2": 0, "Q3": 0, "Q4": 0}
    total_bp = 0

    for win in windows:
        cl = classify_locus_quadrant(
            win,
            pol,
            prior_by_chrom=prior_by_chrom,
            candidate_by_chrom=cand_by_chrom,
        )
        classified.append(cl)
        span = cl.end - cl.start
        total_bp += span
        bp_q[cl.quadrant] += span
        raw_q[cl.quadrant].append((cl.chrom, cl.start, cl.end))

    q1 = merge_genomic_intervals(raw_q["Q1"], contig_lengths=contig_lengths)
    q2 = merge_genomic_intervals(raw_q["Q2"], contig_lengths=contig_lengths)
    q3 = merge_genomic_intervals(raw_q["Q3"], contig_lengths=contig_lengths)
    q4 = merge_genomic_intervals(raw_q["Q4"], contig_lengths=contig_lengths)

    # Hard loci = Q2 ∪ Q3 ∪ Q4 padded by sv_pad_bp PLUS candidate somatic SNV/indel windows padded by snv_pad_bp
    hard_sv = merge_genomic_intervals([*q2, *q3, *q4], pad_bp=pol.sv_pad_bp, contig_lengths=contig_lengths)
    hard_all = merge_genomic_intervals([*hard_sv, *cand_intervals], contig_lengths=contig_lengths)

    cov_fracs = {
        q: round(bp_q[q] / total_bp, 6) if total_bp > 0 else 0.0
        for q in VALID_QUADRANTS
    }
    return QuadrantPartition(
        policy=pol,
        classified_loci=tuple(classified),
        q1_intervals=q1,
        q2_intervals=q2,
        q3_intervals=q3,
        q4_intervals=q4,
        hard_locus_padded_intervals=hard_all,
        total_evaluated_bp=total_bp,
        coverage_fraction_by_quadrant=cov_fracs,
    )


# ---------------------------------------------------------------------------
# Global alignment stats (100% of reads) & immutable ReadPartitionReceipt
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GlobalAlignmentStats:
    """Whole-file alignment baseline computed from 100% of reads before any subsetting (#156)."""

    schema: str
    sample_id: str
    source_alignment: str
    total_reads: int
    mapped_reads: int
    unmapped_count: int
    median_depth: float
    per_contig_depth: dict[str, float]
    contig_lengths: dict[str, int]
    source_sha256: str | None = None
    primary_reads: int | None = None
    mapped_primary_reads: int | None = None
    supplementary_segments: int = 0
    secondary_segments: int = 0
    mapped_aligned_bases: int | None = None
    measured_mean_read_length_bp: float | None = None
    depth_basis: str = "aligned_bases_primary"
    contigs_evaluated: tuple[str, ...] = ()
    scope: str = "whole_sample"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_file_sha256(path: str | Path) -> str:
    """Stream SHA-256 digest of a file without loading it into memory."""
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return "sha256:" + h.hexdigest()


_ALIGN_CIGAR_REF_RE = re.compile(r"(\d+)([MD=X])")


def build_global_alignment_stats_from_counts(
    align_path: str | Path,
    *,
    sample_id: str,
    contig_lengths: Mapping[str, int],
    primary_mapped_by_contig: Mapping[str, int],
    aligned_bases_by_contig: Mapping[str, int],
    primary_total: int,
    primary_mapped_total: int,
    primary_unmapped_total: int,
    supp_total: int,
    sec_total: int,
    total_aligned_bases: int,
    include_sha256: bool = False,
    scope: str = "whole_sample",
) -> GlobalAlignmentStats:
    """Assemble a ``GlobalAlignmentStats`` record from exact primary-read base counts (#156, #264)."""
    p = Path(align_path)
    per_contig_depth: dict[str, float] = {}
    contigs_evaluated: list[str] = []
    primary_depths: list[float] = []
    measured_mean = round(total_aligned_bases / primary_mapped_total, 2) if primary_mapped_total > 0 else 0.0
    for cname, clen in contig_lengths.items():
        bp_c = aligned_bases_by_contig.get(cname, 0)
        est_depth = round(bp_c / clen, 6) if clen > 0 else 0.0
        per_contig_depth[cname] = est_depth
        if primary_mapped_by_contig.get(cname, 0) > 0:
            contigs_evaluated.append(cname)
            primary_depths.append(est_depth)
    med_depth = round(statistics.median(primary_depths), 6) if primary_depths else 0.0
    return GlobalAlignmentStats(
        schema=GLOBAL_STATS_SCHEMA,
        sample_id=sample_id,
        source_alignment=str(p),
        total_reads=primary_total,
        mapped_reads=primary_mapped_total,
        unmapped_count=primary_unmapped_total,
        median_depth=med_depth,
        per_contig_depth=per_contig_depth,
        contig_lengths=dict(contig_lengths),
        source_sha256=compute_file_sha256(p) if include_sha256 else None,
        primary_reads=primary_total,
        mapped_primary_reads=primary_mapped_total,
        supplementary_segments=supp_total,
        secondary_segments=sec_total,
        mapped_aligned_bases=total_aligned_bases,
        measured_mean_read_length_bp=measured_mean,
        depth_basis="aligned_bases_primary",
        contigs_evaluated=tuple(contigs_evaluated),
        scope=scope,
    )


def compute_global_alignment_stats(
    align_path: str | Path,
    *,
    sample_id: str,
    mean_read_length_bp: float | None = None,
    reference_fasta: str | Path | None = None,
    include_sha256: bool = False,
    scope: str = "whole_sample",
    threads: int = 4,
    measure_exact_bases: bool = True,
) -> GlobalAlignmentStats:
    """Compute sample-specific ``GlobalAlignmentStats`` distinguishing primary reads from segments (#156).

    Measures primary read counts, supplementary/secondary segment counts, and actual aligned
    bases (via optional binary ``pysam`` scan or ``samtools view`` CIGAR pass) so short/spliced
    RNA reads and split long reads are never miscounted with a hardcoded 15 kb segment multiplier.
    """
    p = Path(align_path)
    if not p.is_file():
        raise FileNotFoundError(f"Alignment file not found: {p}")

    if measure_exact_bases:
        try:
            from .align_scanner import count_primary_reads_with_scanner

            native_counts = count_primary_reads_with_scanner(
                p,
                reference_fasta=reference_fasta,
                threads=threads,
            )
        except (OSError, RuntimeError, subprocess.SubprocessError):
            native_counts = None
        if native_counts is not None:
            return build_global_alignment_stats_from_counts(
                p,
                sample_id=sample_id,
                contig_lengths={str(k): int(v) for k, v in (native_counts.get("contig_lengths") or {}).items()},
                primary_mapped_by_contig={
                    str(k): int(v) for k, v in (native_counts.get("mapped_by_contig") or {}).items()
                },
                aligned_bases_by_contig={
                    str(k): int(v) for k, v in (native_counts.get("aligned_bases_by_contig") or {}).items()
                },
                primary_total=int(native_counts.get("total_primary") or 0),
                primary_mapped_total=int(native_counts.get("mapped_primary") or 0),
                primary_unmapped_total=int(native_counts.get("unmapped_primary") or 0),
                supp_total=int(native_counts.get("supplementary_reads") or 0),
                sec_total=int(native_counts.get("secondary_reads") or 0),
                total_aligned_bases=int(native_counts.get("total_aligned_bases") or 0),
                include_sha256=include_sha256,
                scope=scope,
            )

        try:
            import importlib

            pysam: Any = importlib.import_module("pysam")
        except ImportError:
            pysam = None
        if pysam is not None:
            is_cram_in = p.suffix.lower() == ".cram"
            is_sam_in = p.suffix.lower() == ".sam"
            mode = "rc" if is_cram_in else ("r" if is_sam_in else "rb")
            open_kw: dict[str, Any] = {"threads": max(1, threads)}
            if reference_fasta and is_cram_in:
                open_kw["reference_filename"] = str(reference_fasta)
            with pysam.AlignmentFile(str(p), mode, **open_kw) as src:
                refs = tuple(src.references)
                lengths = tuple(src.lengths)
                contig_lengths_py = {
                    cname: int(clen) for cname, clen in zip(refs, lengths) if clen > 0
                }
                n_refs = len(refs)
                primary_mapped_by_tid = [0] * n_refs
                aligned_bases_by_tid = [0] * n_refs
                primary_total = 0
                primary_mapped_total = 0
                primary_unmapped_total = 0
                supp_total = 0
                sec_total = 0
                total_aligned_bases = 0
                for aln in src.fetch(until_eof=True):
                    flag = aln.flag
                    if flag & 0x100:
                        sec_total += 1
                        continue
                    if flag & 0x800:
                        supp_total += 1
                        continue
                    primary_total += 1
                    tid = aln.reference_id
                    if flag & 0x4 or tid < 0:
                        primary_unmapped_total += 1
                        continue
                    cs = aln.get_cigar_stats()[0]
                    aln_bp = int(cs[0] + cs[2] + cs[7] + cs[8])
                    primary_mapped_total += 1
                    primary_mapped_by_tid[tid] += 1
                    aligned_bases_by_tid[tid] += aln_bp
                    total_aligned_bases += aln_bp
            return build_global_alignment_stats_from_counts(
                p,
                sample_id=sample_id,
                contig_lengths=contig_lengths_py,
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
                include_sha256=include_sha256,
                scope=scope,
            )

    idx_cmd = ["samtools", "idxstats"]
    if reference_fasta and p.suffix == ".cram":
        idx_cmd.extend(["--input-fmt-option", f"reference={reference_fasta}"])
    idx_cmd.append(str(p))
    raw_idx = subprocess.check_output(idx_cmd, text=True)

    contig_lengths: dict[str, int] = {}
    idx_mapped_segments: dict[str, int] = {}
    idx_mapped_total = 0
    idx_unmapped_total = 0
    for line in raw_idx.splitlines():
        parts = line.split("\t")
        if len(parts) < 4:
            continue
        cname, clen_s, mapped_s, unmapped_s = parts[0], parts[1], parts[2], parts[3]
        clen = int(clen_s)
        m_n = int(mapped_s)
        u_n = int(unmapped_s)
        idx_mapped_total += m_n
        idx_unmapped_total += u_n
        if cname != "*" and clen > 0:
            contig_lengths[cname] = clen
            idx_mapped_segments[cname] = m_n

    primary_mapped_by_contig: dict[str, int] = {}
    aligned_bases_by_contig: dict[str, int] = {}
    primary_total = 0
    primary_mapped_total = 0
    primary_unmapped_total = 0
    supp_total = 0
    sec_total = 0
    total_aligned_bases = 0
    measured_ok = False

    if measure_exact_bases:
        view_cmd = ["samtools", "view", "-@", str(max(1, threads))]
        if reference_fasta and p.suffix == ".cram":
            view_cmd.extend(["-T", str(reference_fasta)])
        view_cmd.append(str(p))
        with subprocess.Popen(view_cmd, stdout=subprocess.PIPE, text=True, bufsize=1 << 20) as proc:
            assert proc.stdout is not None
            for line in proc.stdout:
                parts = line.split("\t", 7)
                if len(parts) < 6:
                    continue
                flag = int(parts[1])
                if flag & 0x100:
                    sec_total += 1
                    continue
                if flag & 0x800:
                    supp_total += 1
                    continue
                primary_total += 1
                if flag & 0x4 or parts[2] == "*":
                    primary_unmapped_total += 1
                    continue
                cname = parts[2]
                cigar = parts[5]
                aln_bp = sum(int(n) for n, _op in _ALIGN_CIGAR_REF_RE.findall(cigar)) if cigar and cigar != "*" else 0
                primary_mapped_total += 1
                primary_mapped_by_contig[cname] = primary_mapped_by_contig.get(cname, 0) + 1
                aligned_bases_by_contig[cname] = aligned_bases_by_contig.get(cname, 0) + aln_bp
                total_aligned_bases += aln_bp
            if proc.wait() == 0:
                measured_ok = True

    if measured_ok:
        return build_global_alignment_stats_from_counts(
            p,
            sample_id=sample_id,
            contig_lengths=contig_lengths,
            primary_mapped_by_contig=primary_mapped_by_contig,
            aligned_bases_by_contig=aligned_bases_by_contig,
            primary_total=primary_total,
            primary_mapped_total=primary_mapped_total,
            primary_unmapped_total=primary_unmapped_total,
            supp_total=supp_total,
            sec_total=sec_total,
            total_aligned_bases=total_aligned_bases,
            include_sha256=include_sha256,
            scope=scope,
        )

    per_contig_depth: dict[str, float] = {}
    contigs_evaluated: list[str] = []
    primary_depths: list[float] = []
    eff_len = mean_read_length_bp if mean_read_length_bp is not None else 15_000.0
    for cname, clen in contig_lengths.items():
        m_n = idx_mapped_segments.get(cname, 0)
        est_depth = round((m_n * eff_len) / clen, 6) if clen > 0 else 0.0
        per_contig_depth[cname] = est_depth
        if m_n > 0:
            contigs_evaluated.append(cname)
            primary_depths.append(est_depth)
    med_depth = round(statistics.median(primary_depths), 6) if primary_depths else 0.0
    return GlobalAlignmentStats(
        schema=GLOBAL_STATS_SCHEMA,
        sample_id=sample_id,
        source_alignment=str(p),
        total_reads=idx_mapped_total + idx_unmapped_total,
        mapped_reads=idx_mapped_total,
        unmapped_count=idx_unmapped_total,
        median_depth=med_depth,
        per_contig_depth=per_contig_depth,
        contig_lengths=contig_lengths,
        source_sha256=compute_file_sha256(p) if include_sha256 else None,
        primary_reads=None,
        mapped_primary_reads=None,
        supplementary_segments=supp_total,
        secondary_segments=sec_total,
        mapped_aligned_bases=None,
        measured_mean_read_length_bp=None,
        depth_basis="idxstats_estimated",
        contigs_evaluated=tuple(contigs_evaluated),
        scope=scope,
    )


def save_global_stats(stats: GlobalAlignmentStats, path: str | Path) -> Path:
    """Persist :class:`GlobalAlignmentStats` to JSON."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(stats.to_dict(), indent=2) + "\n", encoding="utf-8")
    return p


def load_global_stats(path: str | Path) -> GlobalAlignmentStats:
    """Load :class:`GlobalAlignmentStats` from ``global_stats.json``."""
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    return GlobalAlignmentStats(
        schema=str(doc.get("schema") or GLOBAL_STATS_SCHEMA),
        sample_id=str(doc["sample_id"]),
        source_alignment=str(doc["source_alignment"]),
        total_reads=int(doc["total_reads"]),
        mapped_reads=int(doc["mapped_reads"]),
        unmapped_count=int(doc["unmapped_count"]),
        median_depth=float(doc["median_depth"]),
        per_contig_depth={str(k): float(v) for k, v in (doc.get("per_contig_depth") or {}).items()},
        contig_lengths={str(k): int(v) for k, v in (doc.get("contig_lengths") or {}).items()},
        source_sha256=doc.get("source_sha256"),
        primary_reads=int(doc["primary_reads"]) if doc.get("primary_reads") is not None else None,
        mapped_primary_reads=int(doc["mapped_primary_reads"]) if doc.get("mapped_primary_reads") is not None else None,
        supplementary_segments=int(doc.get("supplementary_segments", 0)),
        secondary_segments=int(doc.get("secondary_segments", 0)),
        mapped_aligned_bases=int(doc["mapped_aligned_bases"]) if doc.get("mapped_aligned_bases") is not None else None,
        measured_mean_read_length_bp=(
            float(doc["measured_mean_read_length_bp"]) if doc.get("measured_mean_read_length_bp") is not None else None
        ),
        depth_basis=str(doc.get("depth_basis") or "idxstats_estimated"),
        contigs_evaluated=tuple(str(c) for c in (doc.get("contigs_evaluated") or ())),
        scope=str(doc.get("scope") or "whole_sample"),
    )


@dataclass(frozen=True)
class EmittedPartitionArtifact:
    """One emitted shard or sidecar recorded in a :class:`ReadPartitionReceipt`."""

    name: str
    path: str
    input_kind: str
    read_count: int
    size_bytes: int
    sha256: str
    regions_bed: str | None = None
    includes_spanning_reads: bool = True
    post_hiphase: bool = False
    pad_bp: int = 0
    global_stats_path: str | None = None

    def __post_init__(self) -> None:
        if self.input_kind not in VALID_INPUT_KINDS:
            raise ValueError(f"Unknown input_kind {self.input_kind!r}; expected one of {VALID_INPUT_KINDS}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ReadPartitionReceipt:
    """Immutable provenance receipt for read partitioning / subsetting operations."""

    schema: str
    patient_id: str
    genome_build: str
    policy: ReadPartitionPolicy
    global_stats_path: str | None
    quadrant_coverage_fractions: dict[str, float] = field(default_factory=dict)
    artifacts: tuple[EmittedPartitionArtifact, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "patient_id": self.patient_id,
            "genome_build": self.genome_build,
            "policy": self.policy.to_dict(),
            "global_stats_path": self.global_stats_path,
            "quadrant_coverage_fractions": dict(self.quadrant_coverage_fractions),
            "artifacts": [a.to_dict() for a in self.artifacts],
        }


def save_partition_receipt(receipt: ReadPartitionReceipt, path: str | Path) -> Path:
    """Write :class:`ReadPartitionReceipt` to JSON."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(receipt.to_dict(), indent=2) + "\n", encoding="utf-8")
    return p


def load_partition_receipt(path: str | Path) -> ReadPartitionReceipt:
    """Load :class:`ReadPartitionReceipt` from JSON."""
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    return ReadPartitionReceipt(
        schema=str(doc.get("schema") or READ_ROUTER_SCHEMA),
        patient_id=str(doc["patient_id"]),
        genome_build=str(doc.get("genome_build") or "GRCh38"),
        policy=ReadPartitionPolicy(**doc["policy"]),
        global_stats_path=doc.get("global_stats_path"),
        quadrant_coverage_fractions={
            str(k): float(v) for k, v in (doc.get("quadrant_coverage_fractions") or {}).items()
        },
        artifacts=tuple(EmittedPartitionArtifact(**a) for a in doc.get("artifacts", ())),
    )


# ---------------------------------------------------------------------------
# Enforced Downstream Consumer Subset Safety Contract Registry (#105 §3)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ConsumerSubsetContract:
    """Declarative input-subset safety invariant for one downstream bioinformatics consumer."""

    consumer: str
    allowed_input_kinds: tuple[str, ...]
    require_all_reads: bool = False
    require_spanning_reads: bool = True
    require_post_hiphase: bool = False
    require_global_stats: bool = False
    min_pad_bp: int = 0
    require_global_tpm_sidecar: bool = False
    rationale: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


CONSUMER_SUBSET_CONTRACTS: dict[str, ConsumerSubsetContract] = {
    "hifiasm": ConsumerSubsetContract(
        consumer="hifiasm",
        allowed_input_kinds=("full_all_reads",),
        require_all_reads=True,
        require_spanning_reads=True,
        rationale="De novo diploid normal assembly requires 100% of normal HiFi reads; subsetting breaks assembly graph continuity.",
    ),
    "oarfish": ConsumerSubsetContract(
        consumer="oarfish",
        allowed_input_kinds=("full_all_reads",),
        require_all_reads=True,
        require_spanning_reads=True,
        rationale="Whole-transcriptome TPM quantification requires 100% of RNA reads; subsetting distorts TPM denominators.",
    ),
    "spearfish": ConsumerSubsetContract(
        consumer="spearfish",
        allowed_input_kinds=("full_all_reads",),
        require_all_reads=True,
        require_spanning_reads=True,
        rationale="Whole-transcriptome TPM quantification requires 100% of RNA reads.",
    ),
    "piscem": ConsumerSubsetContract(
        consumer="piscem",
        allowed_input_kinds=("full_all_reads",),
        require_all_reads=True,
        require_spanning_reads=True,
        rationale="Whole-transcriptome TPM quantification requires 100% of RNA reads.",
    ),
    "profile_copy_number_and_loh": ConsumerSubsetContract(
        consumer="profile_copy_number_and_loh",
        allowed_input_kinds=("full_all_reads",),
        require_all_reads=True,
        require_spanning_reads=True,
        rationale="Global purity/ploidy grid search requires merged whole-genome DepthBins; single-shard fitting is blocked.",
    ),
    "hiphase": ConsumerSubsetContract(
        consumer="hiphase",
        allowed_input_kinds=("full_all_reads", "chr_sharded_all_reads"),
        require_spanning_reads=True,
        rationale="Read-backed phasing requires all reads across each complete chromosome to preserve phase blocks.",
    ),
    "longphase": ConsumerSubsetContract(
        consumer="longphase",
        allowed_input_kinds=("full_all_reads", "chr_sharded_all_reads"),
        require_spanning_reads=True,
        rationale="Read-backed phasing requires all reads across each complete chromosome.",
    ),
    "severus_intra": ConsumerSubsetContract(
        consumer="severus_intra",
        allowed_input_kinds=("full_all_reads", "chr_sharded_all_reads"),
        require_spanning_reads=True,
        require_post_hiphase=True,
        rationale="Intra-chromosomal Severus requires all haplotagged reads across complete chromosomes.",
    ),
    "deepvariant": ConsumerSubsetContract(
        consumer="deepvariant",
        allowed_input_kinds=("full_all_reads", "chr_sharded_all_reads", "padded_bed_full_pileup"),
        require_spanning_reads=True,
        min_pad_bp=500,
        rationale="DeepVariant supports whole-chromosome or >=500 bp padded full-pileup BED windows.",
    ),
    "deepsomatic": ConsumerSubsetContract(
        consumer="deepsomatic",
        allowed_input_kinds=("full_all_reads", "chr_sharded_all_reads", "padded_bed_full_pileup"),
        require_spanning_reads=True,
        min_pad_bp=500,
        rationale="DeepSomatic supports whole-chromosome or >=500 bp padded full-pileup BED windows.",
    ),
    "severus_transloc_bnd": ConsumerSubsetContract(
        consumer="severus_transloc_bnd",
        allowed_input_kinds=("full_all_reads", "hard_locus_full_pileup"),
        require_spanning_reads=True,
        require_post_hiphase=True,
        require_global_stats=True,
        min_pad_bp=5_000,
        rationale="Cross-shard Severus BND recovery requires full haplotagged pileups (split + spanning reads, never SA-only) padded >=5 kb plus global_stats.json.",
    ),
    "personal_ref_confirm": ConsumerSubsetContract(
        consumer="personal_ref_confirm",
        allowed_input_kinds=("full_all_reads", "hard_locus_full_pileup"),
        require_spanning_reads=True,
        require_global_stats=True,
        min_pad_bp=500,
        rationale="Personal-normal / pangenome Q3/Q4 confirmation requires full tumor+normal pileups (easy + hard reads) plus global_stats.json.",
    ),
    "mhc_hla_profile": ConsumerSubsetContract(
        consumer="mhc_hla_profile",
        allowed_input_kinds=("full_all_reads", "hard_locus_full_pileup", "rna_antigen_subset"),
        require_spanning_reads=True,
        require_global_stats=True,
        rationale="MHC/HLA LOH & ASE profiling requires full locus pileups plus whole-sample depth baselines.",
    ),
    "isovar_rna_subset": ConsumerSubsetContract(
        consumer="isovar_rna_subset",
        allowed_input_kinds=("full_all_reads", "rna_antigen_subset"),
        require_spanning_reads=True,
        require_global_stats=True,
        require_global_tpm_sidecar=True,
        rationale="Antigen-locus RNA subsetting for Isovar/Vaxrank requires all 5 mandatory read classes, global_stats.json, and whole-transcriptome expression.tsv.",
    ),
}


def get_consumer_subset_contract(consumer: str) -> ConsumerSubsetContract:
    """Look up a registered :class:`ConsumerSubsetContract` by tool/consumer name."""
    key = consumer.strip().lower()
    if key not in CONSUMER_SUBSET_CONTRACTS:
        raise KeyError(
            f"Unknown downstream subset consumer {consumer!r}; registered consumers: {sorted(CONSUMER_SUBSET_CONTRACTS)}"
        )
    return CONSUMER_SUBSET_CONTRACTS[key]


def validate_consumer_subset_input(
    consumer: str,
    *,
    input_kind: str,
    includes_spanning_reads: bool = True,
    post_hiphase: bool = False,
    global_stats: GlobalAlignmentStats | str | Path | None = None,
    pad_bp: int = 0,
    global_tpm_path: str | Path | None = None,
) -> ConsumerSubsetContract:
    """Enforce a downstream consumer's subset safety contract before execution.

    Raises :class:`SubsetContractViolation` if ``input_kind`` or its metadata violates
    any declared invariant (such as feeding ``sa_only_reads`` into Severus, subsetting
    ``hifiasm`` or TPM quantifiers, or omitting ``global_stats.json``).
    """
    if input_kind not in VALID_INPUT_KINDS:
        raise SubsetContractViolation(f"Unrecognized input_kind {input_kind!r}; expected one of {VALID_INPUT_KINDS}")
    contract = get_consumer_subset_contract(consumer)

    if input_kind == "sa_only_reads":
        raise SubsetContractViolation(
            f"Consumer {contract.consumer!r} rejected input_kind='sa_only_reads': "
            "SA-only BAMs strip reference/spanning reads (corrupting DR=0 and VAF=1.0). "
            f"{contract.rationale}"
        )
    if input_kind not in contract.allowed_input_kinds:
        raise SubsetContractViolation(
            f"Consumer {contract.consumer!r} rejected input_kind={input_kind!r}; "
            f"allowed={contract.allowed_input_kinds}. {contract.rationale}"
        )
    if contract.require_spanning_reads and not includes_spanning_reads:
        raise SubsetContractViolation(
            f"Consumer {contract.consumer!r} requires spanning/reference reads (includes_spanning_reads=True). "
            f"{contract.rationale}"
        )
    if contract.require_post_hiphase and not post_hiphase and input_kind != "full_all_reads":
        raise SubsetContractViolation(
            f"Consumer {contract.consumer!r} requires post-HiPhase haplotagged reads (HP/PS tags intact). "
            f"{contract.rationale}"
        )
    if input_kind != "full_all_reads":
        if contract.min_pad_bp > 0 and input_kind in ("padded_bed_full_pileup", "hard_locus_full_pileup") and pad_bp < contract.min_pad_bp:
            raise SubsetContractViolation(
                f"Consumer {contract.consumer!r} requires window padding >= {contract.min_pad_bp} bp "
                f"(got pad_bp={pad_bp}). {contract.rationale}"
            )
        if contract.require_global_stats and global_stats is None:
            raise SubsetContractViolation(
                f"Consumer {contract.consumer!r} requires global_stats.json computed from 100% of reads "
                f"whenever input_kind={input_kind!r}. {contract.rationale}"
            )
        if contract.require_global_tpm_sidecar and not global_tpm_path:
            raise SubsetContractViolation(
                f"Consumer {contract.consumer!r} requires a whole-transcriptome expression.tsv computed on "
                f"100% of RNA reads alongside {input_kind!r}. {contract.rationale}"
            )
    return contract
