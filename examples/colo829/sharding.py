"""Sub-chromosome GRCh38 sharding and BAI-guided range BAM slicing for <1hr DeepSomatic.

Core genomic interval, padded sharding, boundary reconciliation, and BAI-guided
BGZF slicing primitives now live in :mod:`magnetar.sharding`; this module keeps
the COLO829-specific DeepSomatic runtime weights and ``SomaticShard`` wrapper
for full backwards compatibility.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from magnetar.sharding import (
    _BGZF_MAX_BLOCK,
    BGZF_EOF_BLOCK,
    GRCH38_CONTIG_LENGTHS,
    _bgzf_compress,
    _read_bgzf_block,
    _reg2bins,
    bai_virtual_ranges,
    bam_header_info,
    bgzf_block_size,
    build_padded_shards,
    merge_intervals,
    parse_bai,
    slice_bam_by_bai,
    subtract_intervals,
)

# Measured Dec 20 2xH100 DeepSomatic contig runtime weights (minutes).
# Repeat/centromere-heavy contigs (chr4=17.5m, chr10=8.2m, chrY=4.7m) are split into
# sub-chromosome intervals so no single shard creates a straggler floor.
DEEPSOMATIC_CONTIG_WEIGHTS: dict[str, float] = {
    "chr1": 4.9,
    "chr2": 4.5,
    "chr3": 3.4,
    "chr4": 17.5,
    "chr5": 3.2,
    "chr6": 3.1,
    "chr7": 3.1,
    "chr8": 2.7,
    "chr9": 3.4,
    "chr10": 8.2,
    "chr11": 2.6,
    "chr12": 2.6,
    "chr13": 2.1,
    "chr14": 1.9,
    "chr15": 1.9,
    "chr16": 2.1,
    "chr17": 1.8,
    "chr18": 1.5,
    "chr19": 1.4,
    "chr20": 1.3,
    "chr21": 1.3,
    "chr22": 1.2,
    "chrX": 2.6,
    "chrY": 4.7,
}

# Balanced contig weights for fused whole-chromosome call_phase_shard workers (DeepVariant +
# overlapped DeepSomatic/HiPhase + Severus + CN bins). Fused shard runtime scales linearly
# with chromosome length/read count (verified against live COLO829 r13 G4 timings where
# DEEPSOMATIC_CONTIG_WEIGHTS caused a 3.5x Mb skew: 322 Mb vs 1,142 Mb).
FUSED_CALL_PHASE_CONTIG_WEIGHTS: dict[str, float] = {
    chrom: round(length / 1e7, 2)
    for chrom, length in GRCH38_CONTIG_LENGTHS.items()
}

# Explicit sub-chromosome cut points (0-based half-open) targeting repeat/centromere pileups.
_STRAGGLER_SUBINTERVALS: dict[str, tuple[tuple[int, int, float], ...]] = {
    "chr4": (
        (0, 48_000_000, 3.0),
        (48_000_000, 56_000_000, 5.5),
        (56_000_000, 140_000_000, 4.5),
        (140_000_000, 190_214_555, 4.5),
    ),
    "chr10": (
        (0, 38_000_000, 2.2),
        (38_000_000, 48_000_000, 3.8),
        (48_000_000, 133_797_422, 2.2),
    ),
    "chr1": (
        (0, 125_000_000, 2.5),
        (125_000_000, 248_956_422, 2.4),
    ),
    "chr2": (
        (0, 120_000_000, 2.3),
        (120_000_000, 242_193_529, 2.2),
    ),
    "chrY": (
        (0, 26_000_000, 2.4),
        (26_000_000, 57_227_415, 2.3),
    ),
}


@dataclass(frozen=True)
class SomaticShard:
    """One disjoint sub-chromosome BED partition for parallel DeepSomatic calling."""

    shard_id: str
    regions: tuple[tuple[str, int, int], ...]
    estimated_weight: float
    is_coding_priority: bool = False


def somatic_shards(
    num_shards: int = 6,
    *,
    contig_lengths: dict[str, int] | None = None,
    coding_intervals: tuple[tuple[str, int, int], ...] | None = None,
    coding_first: bool = False,
) -> tuple[SomaticShard, ...]:
    """Partition primary GRCh38 contigs into runtime-balanced disjoint BED shards.

    Uses longest-processing-time-first (LPT) bin packing over sub-chromosome
    intervals (splitting repeat-heavy chr4, chr10, chr1, chr2, chrY). The union
    of all returned shards covers 100% of every base in ``contig_lengths`` with
    zero gaps and zero overlaps.
    """
    lengths = contig_lengths or GRCH38_CONTIG_LENGTHS
    specs = build_padded_shards(
        lengths,
        num_shards=num_shards,
        padding_bp=0,
        tool_kind="deepsomatic",
        contig_weights=DEEPSOMATIC_CONTIG_WEIGHTS,
        subintervals=_STRAGGLER_SUBINTERVALS if contig_lengths is None else None,
        coding_intervals=coding_intervals,
        coding_first=coding_first,
    )
    return tuple(
        SomaticShard(
            shard_id=s.shard_id,
            regions=s.core_regions,
            estimated_weight=s.estimated_weight,
            is_coding_priority=s.is_coding_priority,
        )
        for s in specs
    )


def whole_chromosome_shards(
    num_shards: int = 6,
    *,
    contig_lengths: dict[str, int] | None = None,
    contig_weights: dict[str, float] | None = None,
) -> tuple[SomaticShard, ...]:
    """Partition primary GRCh38 chromosomes into ``num_shards`` balanced whole-chromosome shards.

    Never splits a chromosome across shards, guaranteeing 100% bit-exact haplotype
    phasing (HiPhase), germline/somatic calling (DeepVariant/DeepSomatic), and
    intra-chromosomal SV calling (Severus) on each fused shard worker with zero
    cross-shard boundary reconciliation.

    When ``contig_weights`` is omitted, weights default to chromosome base-pair
    length (in units of 10 Mb), because fused shard runtime (DeepVariant +
    DeepSomatic || HiPhase + Severus + BAM I/O) scales linearly with total
    chromosome length/read count rather than the legacy unsharded ``chr4``
    DeepSomatic outlier. Returned shards are ordered heaviest-first so the
    scheduler dispatches ``shard_00`` onto the fastest GPU slot first.
    """
    if num_shards < 1:
        raise ValueError("num_shards must be >= 1")
    lengths = contig_lengths or GRCH38_CONTIG_LENGTHS
    weights = contig_weights if contig_weights is not None else {c: lengths[c] / 1e7 for c in lengths}
    n = min(num_shards, len(lengths))
    items = sorted(
        ((float(weights.get(c, lengths[c] / 1e7)), c, int(lengths[c])) for c in lengths),
        key=lambda row: (-row[0], -row[2], row[1]),
    )
    bins: list[list[tuple[str, int, int]]] = [[] for _ in range(n)]
    bin_weights = [0.0] * n
    for w, chrom, length in items:
        idx = min(range(n), key=lambda i: (bin_weights[i], len(bins[i]), i))
        bins[idx].append((chrom, 0, length))
        bin_weights[idx] += w
    chrom_order = {c: idx for idx, c in enumerate(lengths)}
    ranked_bins = sorted(
        zip(bin_weights, bins, strict=True),
        key=lambda row: (-row[0], -sum(r[2] - r[1] for r in row[1])),
    )
    shards = []
    for i, (bw, regs) in enumerate(ranked_bins):
        regs.sort(key=lambda r: chrom_order.get(r[0], 9999))
        shards.append(
            SomaticShard(
                shard_id=f"shard_{i:02d}",
                regions=tuple(regs),
                estimated_weight=round(bw, 3),
            )
        )
    return tuple(shards)


def write_shard_bed(shard: SomaticShard, path: str | Path) -> Path:
    """Write a shard's 0-based half-open intervals to a BED file for Parabricks ``-L``."""
    target = Path(path)
    lines = [f"{chrom}\t{start}\t{end}\n" for chrom, start, end in shard.regions]
    target.write_text("".join(lines), encoding="utf-8")
    return target


__all__ = [
    "BGZF_EOF_BLOCK",
    "DEEPSOMATIC_CONTIG_WEIGHTS",
    "FUSED_CALL_PHASE_CONTIG_WEIGHTS",
    "GRCH38_CONTIG_LENGTHS",
    "_BGZF_MAX_BLOCK",
    "_STRAGGLER_SUBINTERVALS",
    "SomaticShard",
    "_bgzf_compress",
    "_read_bgzf_block",
    "_reg2bins",
    "bai_virtual_ranges",
    "bam_header_info",
    "bgzf_block_size",
    "merge_intervals",
    "parse_bai",
    "slice_bam_by_bai",
    "somatic_shards",
    "subtract_intervals",
    "whole_chromosome_shards",
    "write_shard_bed",
]
