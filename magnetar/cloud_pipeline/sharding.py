"""Sub-chromosome GRCh38 sharding and BAI-guided range BAM slicing for <1hr DeepSomatic.

Core genomic interval, padded sharding, boundary reconciliation, and BAI-guided
BGZF slicing primitives live in :mod:`magnetar.sharding`; this module provides
DeepSomatic runtime weights, whole-chromosome sharding, contig subsetting, and
the :class:`SomaticShard` wrapper used by the Magnetar cloud pipeline.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from magnetar.sharding import (
    _BGZF_MAX_BLOCK,
    BGZF_EOF_BLOCK,
    GRCH38_CONTIG_LENGTHS,
    GenomicShardSpec,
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

# Default boundary padding (5 kb) for sub-chromosome DeepSomatic shards (#145).
DEFAULT_SOMATIC_PADDING_BP = 5_000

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
# overlapped DeepSomatic/phasing + Severus + CN bins). Fused shard runtime scales linearly
# with chromosome length/read count rather than legacy unsharded DeepSomatic outlier weights.
FUSED_CALL_PHASE_CONTIG_WEIGHTS: dict[str, float] = {
    chrom: round(length / 1e7, 2)
    for chrom, length in GRCH38_CONTIG_LENGTHS.items()
}

# Empirically calibrated fused-shard runtime weights blending 65% chromosome length (DV/LP/Severus/I/O)
# with 35% measured DeepSomatic contig runtime weight (rebalancing the chr4/chr10/chrY outlier observed
# on shard_04 in whole-genome PacBio HiFi benchmarks, where chr4+chr8+chr13+chr19 ran 1.7x slower than median).
_TOTAL_GRCH38_BP = float(sum(GRCH38_CONTIG_LENGTHS.values()))
_TOTAL_DS_WEIGHT = float(sum(DEEPSOMATIC_CONTIG_WEIGHTS.values()))
CALIBRATED_FUSED_SHARD_WEIGHTS: dict[str, float] = {
    chrom: round(
        308.8
        * (
            0.65 * (GRCH38_CONTIG_LENGTHS[chrom] / _TOTAL_GRCH38_BP)
            + 0.35 * (DEEPSOMATIC_CONTIG_WEIGHTS.get(chrom, 2.0) / _TOTAL_DS_WEIGHT)
        ),
        2,
    )
    for chrom in GRCH38_CONTIG_LENGTHS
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
    """One disjoint sub-chromosome BED partition with optional padded calling context."""

    shard_id: str
    regions: tuple[tuple[str, int, int], ...]
    estimated_weight: float
    is_coding_priority: bool = False
    padded_regions: tuple[tuple[str, int, int], ...] = ()
    padding_bp: int = 0
    shard_index: int = 0

    def __post_init__(self) -> None:
        if not self.padded_regions:
            object.__setattr__(self, "padded_regions", self.regions)

    def to_genomic_shard_spec(self, *, tool_kind: str = "deepsomatic") -> GenomicShardSpec:
        return GenomicShardSpec(
            shard_id=self.shard_id,
            shard_index=self.shard_index,
            core_regions=self.regions,
            padded_regions=self.padded_regions,
            padding_bp=self.padding_bp,
            estimated_weight=self.estimated_weight,
            is_coding_priority=self.is_coding_priority,
            tool_kind=tool_kind,
        )


def load_coding_intervals_from_bed(path: str | Path) -> tuple[tuple[str, int, int], ...]:
    """Load 0-based half-open coding intervals from a BED file for coding-first sharding."""
    bed_path = Path(path)
    if not bed_path.is_file():
        raise FileNotFoundError(f"Coding intervals BED file not found: {bed_path}")
    intervals: list[tuple[str, int, int]] = []
    for raw in bed_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith(("#", "track", "browser")):
            continue
        fields = line.split("\t")
        if len(fields) < 3:
            raise ValueError(f"Malformed BED interval in {bed_path}: {line!r}")
        chrom, start, end = fields[0], int(fields[1]), int(fields[2])
        if start < 0 or end <= start:
            raise ValueError(f"Invalid BED interval ({chrom}, {start}, {end}) in {bed_path}")
        intervals.append((chrom, start, end))
    if not intervals:
        raise ValueError(f"Coding intervals BED file is empty: {bed_path}")
    return tuple(intervals)


def somatic_shards(
    num_shards: int = 6,
    *,
    contig_lengths: dict[str, int] | None = None,
    coding_intervals: tuple[tuple[str, int, int], ...] | None = None,
    coding_first: bool = False,
    padding_bp: int = DEFAULT_SOMATIC_PADDING_BP,
) -> tuple[SomaticShard, ...]:
    """Partition primary GRCh38 contigs into runtime-balanced disjoint BED shards.

    Uses longest-processing-time-first (LPT) bin packing over sub-chromosome
    intervals (splitting repeat-heavy chr4, chr10, chr1, chr2, chrY). The union
    of all returned shard core ``regions`` covers 100% of every base in
    ``contig_lengths`` with zero gaps and zero overlaps, while ``padded_regions``
    retains ``padding_bp`` overlapping context across intra-chromosomal cuts for
    caller parity prior to normalized-anchor reconciliation (#145).
    """
    lengths = contig_lengths or GRCH38_CONTIG_LENGTHS
    specs = build_padded_shards(
        lengths,
        num_shards=num_shards,
        padding_bp=padding_bp,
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
            padded_regions=s.padded_regions,
            padding_bp=s.padding_bp,
            shard_index=s.shard_index,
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
                padded_regions=tuple(regs),
                padding_bp=0,
                shard_index=i,
            )
        )
    return tuple(shards)


def parse_subset_contigs(
    raw: str | Sequence[str] | None,
    *,
    contig_lengths: dict[str, int] | None = None,
) -> tuple[str, ...]:
    """Parse and validate a comma-separated or sequence subset of primary contigs.

    Fails early on unknown contig names or empty tokens so typos never provision
    cloud workers. Preserves user order while removing duplicate entries.
    """
    if raw is None:
        return ()
    lengths = contig_lengths or GRCH38_CONTIG_LENGTHS
    tokens = [raw] if isinstance(raw, str) else list(raw)
    parsed: list[str] = []
    seen: set[str] = set()
    for item in tokens:
        for piece in str(item).split(","):
            contig = piece.strip()
            if not contig:
                raise ValueError(f"Empty contig name in subset_contigs={raw!r}")
            if contig not in lengths:
                allowed = ", ".join(lengths.keys())
                raise ValueError(
                    f"Unknown subset contig {contig!r}; expected one of: {allowed}"
                )
            if contig not in seen:
                seen.add(contig)
                parsed.append(contig)
    return tuple(parsed)


def subset_contig_regions(
    contigs: Sequence[str],
    *,
    contig_lengths: dict[str, int] | None = None,
) -> tuple[tuple[str, int, int], ...]:
    """Return full-length 0-based half-open ``(chrom, 0, length)`` intervals for ``contigs``."""
    lengths = contig_lengths or GRCH38_CONTIG_LENGTHS
    validated = parse_subset_contigs(contigs, contig_lengths=lengths)
    return tuple((chrom, 0, int(lengths[chrom])) for chrom in validated)


def per_chromosome_emit_specs(
    contig_lengths: Mapping[str, int] | None = None,
) -> list[tuple[str, list[tuple[str, int, int]]]]:
    """Return one Wave 1 emit specification per chromosome for JIT Wave 2 shard packing.

    Each entry has the exact ``(shard_id, [(chrom, 0, length)])`` shape expected by
    ``worker.align(..., emit_chr_shards=...)`` and ``reconcile_chr_shard_alignments()``,
    using the chromosome name itself (e.g. ``"chr1"``..``"chrY"``) as ``shard_id`` so
    Wave 2 can dynamically re-pack any shard count ``S`` after Wave 1 finishes.
    """
    lengths = contig_lengths if contig_lengths is not None else GRCH38_CONTIG_LENGTHS
    if not lengths:
        raise ValueError("contig_lengths must be non-empty")
    specs: list[tuple[str, list[tuple[str, int, int]]]] = []
    for chrom, length in lengths.items():
        if not chrom or int(length) <= 0:
            raise ValueError(f"Invalid contig length entry: {chrom!r}: {length!r}")
        specs.append((str(chrom), [(str(chrom), 0, int(length))]))
    return specs


def write_shard_bed(shard: SomaticShard, path: str | Path, *, padded: bool = False) -> Path:
    """Write a shard's 0-based half-open intervals to a BED file for Parabricks ``--interval-file``."""
    target = Path(path)
    intervals = shard.padded_regions if padded else shard.regions
    lines = [f"{chrom}\t{start}\t{end}\n" for chrom, start, end in intervals]
    target.write_text("".join(lines), encoding="utf-8")
    return target


__all__ = [
    "BGZF_EOF_BLOCK",
    "CALIBRATED_FUSED_SHARD_WEIGHTS",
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
    "parse_subset_contigs",
    "slice_bam_by_bai",
    "somatic_shards",
    "subset_contig_regions",
    "subtract_intervals",
    "whole_chromosome_shards",
    "write_shard_bed",
]
