"""Sub-chromosome GRCh38 sharding and BAI-guided range BAM slicing for <1hr DeepSomatic."""

from __future__ import annotations

import struct
import zlib
from dataclasses import dataclass
from pathlib import Path

# GRCh38.p14 primary chromosome lengths (matching ref.fa.fai used by COLO829).
GRCH38_CONTIG_LENGTHS: dict[str, int] = {
    "chr1": 248956422,
    "chr2": 242193529,
    "chr3": 198295559,
    "chr4": 190214555,
    "chr5": 181538259,
    "chr6": 170805979,
    "chr7": 159345973,
    "chr8": 145138636,
    "chr9": 138394717,
    "chr10": 133797422,
    "chr11": 135086622,
    "chr12": 133275309,
    "chr13": 114364328,
    "chr14": 107043718,
    "chr15": 101991189,
    "chr16": 90338345,
    "chr17": 83257441,
    "chr18": 80373285,
    "chr19": 58617616,
    "chr20": 64444167,
    "chr21": 46709983,
    "chr22": 50818468,
    "chrX": 156040895,
    "chrY": 57227415,
}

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

# Standard 28-byte empty BGZF EOF block (SAM/BAM specification).
BGZF_EOF_BLOCK = bytes.fromhex(
    "1f8b08040000000000ff0600424302001b0003000000000000000000"
)
_BGZF_MAX_BLOCK = 65280


@dataclass(frozen=True)
class SomaticShard:
    """One disjoint sub-chromosome BED partition for parallel DeepSomatic calling."""

    shard_id: str
    regions: tuple[tuple[str, int, int], ...]
    estimated_weight: float
    is_coding_priority: bool = False


def merge_intervals(intervals: list[tuple[str, int, int]]) -> tuple[tuple[str, int, int], ...]:
    """Merge overlapping or adjacent 0-based half-open intervals per contig in canonical order."""
    order = {chrom: idx for idx, chrom in enumerate(GRCH38_CONTIG_LENGTHS)}
    grouped: dict[str, list[tuple[int, int]]] = {}
    for chrom, start, end in intervals:
        if start < 0 or end <= start:
            raise ValueError(f"Invalid interval {chrom}:{start}-{end}")
        grouped.setdefault(chrom, []).append((start, end))
    merged: list[tuple[str, int, int]] = []
    for chrom in sorted(grouped, key=lambda c: (order.get(c, len(order)), c)):
        spans = sorted(grouped[chrom])
        cur_s, cur_e = spans[0]
        for s, e in spans[1:]:
            if s <= cur_e:
                cur_e = max(cur_e, e)
            else:
                merged.append((chrom, cur_s, cur_e))
                cur_s, cur_e = s, e
        merged.append((chrom, cur_s, cur_e))
    return tuple(merged)


def subtract_intervals(
    base: tuple[tuple[str, int, int], ...],
    excluded: tuple[tuple[str, int, int], ...],
) -> tuple[tuple[str, int, int], ...]:
    """Return exact disjoint intervals ``base - excluded`` in canonical order."""
    excl_by_chrom: dict[str, list[tuple[int, int]]] = {}
    for chrom, s, e in merge_intervals(list(excluded)):
        excl_by_chrom.setdefault(chrom, []).append((s, e))
    remaining: list[tuple[str, int, int]] = []
    for chrom, start, end in base:
        cursor = start
        for es, ee in excl_by_chrom.get(chrom, ()):
            if ee <= cursor:
                continue
            if es >= end:
                break
            if es > cursor:
                remaining.append((chrom, cursor, es))
            cursor = max(cursor, ee)
        if cursor < end:
            remaining.append((chrom, cursor, end))
    return tuple(remaining)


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
    if type(num_shards) is not int or num_shards < 1:
        raise ValueError(f"num_shards must be >= 1; got {num_shards!r}")
    lengths = contig_lengths or GRCH38_CONTIG_LENGTHS
    items: list[tuple[float, str, int, int]] = []
    for chrom, length in lengths.items():
        if contig_lengths is None and chrom in _STRAGGLER_SUBINTERVALS:
            for s, e, weight in _STRAGGLER_SUBINTERVALS[chrom]:
                items.append((weight, chrom, s, e))
        else:
            weight = DEEPSOMATIC_CONTIG_WEIGHTS.get(chrom, max(0.5, length / 50_000_000))
            items.append((weight, chrom, 0, length))

    result: list[SomaticShard] = []
    if coding_first:
        if not coding_intervals:
            raise ValueError("coding_first=True requires non-empty coding_intervals")
        clamped: list[tuple[str, int, int]] = []
        for chrom, s, e in coding_intervals:
            if chrom not in lengths:
                continue
            lo = max(0, s)
            hi = min(lengths[chrom], e)
            if hi > lo:
                clamped.append((chrom, lo, hi))
        priority_regions = merge_intervals(clamped)
        if not priority_regions:
            raise ValueError("coding_intervals had no overlap with target contigs")
        result.append(
            SomaticShard(
                shard_id="shard_00_coding",
                regions=priority_regions,
                estimated_weight=round(sum(e - s for _, s, e in priority_regions) / 50_000_000 + 1.5, 2),
                is_coding_priority=True,
            )
        )
        adjusted: list[tuple[float, str, int, int]] = []
        for weight, chrom, s, e in items:
            span = max(1, e - s)
            for _, cs, ce in subtract_intervals(((chrom, s, e),), priority_regions):
                adjusted.append((weight * ((ce - cs) / span), chrom, cs, ce))
        items = adjusted

    n_bins = max(1, num_shards - (1 if coding_first else 0))
    bins: list[tuple[float, list[tuple[str, int, int]]]] = [(0.0, []) for _ in range(n_bins)]
    for weight, chrom, s, e in sorted(items, key=lambda row: (-row[0], row[1], row[2])):
        idx = min(range(n_bins), key=lambda i: bins[i][0])
        total_w, regions = bins[idx]
        regions.append((chrom, s, e))
        bins[idx] = (total_w + weight, regions)

    chrom_order = {chrom: idx for idx, chrom in enumerate(lengths)}
    offset = 1 if coding_first else 0
    for idx, (total_w, regions) in enumerate(bins):
        if not regions:
            continue
        ordered = tuple(sorted(regions, key=lambda r: (chrom_order.get(r[0], len(chrom_order)), r[1], r[2])))
        result.append(
            SomaticShard(
                shard_id=f"shard_{idx + offset:02d}",
                regions=ordered,
                estimated_weight=round(total_w, 2),
                is_coding_priority=False,
            )
        )
    return tuple(result)


def write_shard_bed(shard: SomaticShard, path: str | Path) -> Path:
    """Write a shard's 0-based half-open intervals to a BED file for Parabricks ``-L``."""
    target = Path(path)
    lines = [f"{chrom}\t{start}\t{end}\n" for chrom, start, end in shard.regions]
    target.write_text("".join(lines), encoding="utf-8")
    return target


def _bgzf_compress(raw: bytes, level: int = 1) -> bytes:
    """Compress uncompressed bytes into one or more valid BGZF blocks (SAM/BAM spec)."""
    if not raw:
        return b""
    out = bytearray()
    for pos in range(0, len(raw), _BGZF_MAX_BLOCK):
        chunk = raw[pos : pos + _BGZF_MAX_BLOCK]
        comp = zlib.compressobj(level, zlib.DEFLATED, -15)
        cdata = comp.compress(chunk) + comp.flush()
        crc = zlib.crc32(chunk) & 0xFFFFFFFF
        bsize = len(cdata) + 26 - 1
        header = struct.pack(
            "<BBBBIBBHBBHH",
            31, 139, 8, 4, 0, 0, 255, 6, 66, 67, 2, bsize,
        )
        trailer = struct.pack("<II", crc, len(chunk))
        out.extend(header)
        out.extend(cdata)
        out.extend(trailer)
    return bytes(out)


def _reg2bins(beg: int, end: int) -> set[int]:
    """Standard SAM/BAM v1 binning index covering 0-based half-open ``[beg, end)``."""
    bins = {0}
    last = max(beg, end - 1)
    for shift, base in ((26, 1), (23, 9), (20, 73), (17, 585), (14, 4681)):
        for k in range(base + (beg >> shift), base + (last >> shift) + 1):
            bins.add(k)
    return bins


def parse_bai(data: bytes) -> list[tuple[dict[int, list[tuple[int, int]]], list[int]]]:
    """Parse a standard BAM index (``.bai``) into per-reference ``(bins, linear_intervals)``."""
    if len(data) < 8 or data[:4] != b"BAI\x01":
        raise ValueError("Invalid BAI magic header")
    pos = 4
    (n_ref,) = struct.unpack_from("<i", data, pos)
    pos += 4
    refs: list[tuple[dict[int, list[tuple[int, int]]], list[int]]] = []
    for _ in range(n_ref):
        (n_bin,) = struct.unpack_from("<i", data, pos)
        pos += 4
        bins: dict[int, list[tuple[int, int]]] = {}
        for _ in range(n_bin):
            bin_id, n_chunk = struct.unpack_from("<Ii", data, pos)
            pos += 8
            chunks: list[tuple[int, int]] = []
            for _ in range(n_chunk):
                c_beg, c_end = struct.unpack_from("<QQ", data, pos)
                pos += 16
                chunks.append((c_beg, c_end))
            bins[bin_id] = chunks
        (n_intv,) = struct.unpack_from("<i", data, pos)
        pos += 4
        intervals = list(struct.unpack_from(f"<{n_intv}Q", data, pos)) if n_intv else []
        pos += 8 * n_intv
        refs.append((bins, intervals))
    return refs


def bgzf_block_size(block_header: bytes) -> int:
    """Return total compressed BGZF block size (``BSIZE + 1``) from an 18+ byte BGZF header."""
    if len(block_header) < 18 or block_header[:2] != b"\x1f\x8b":
        raise ValueError("Invalid BGZF block header")
    if not (block_header[3] & 0x04):
        raise ValueError("BGZF header missing FEXTRA flag")
    (xlen,) = struct.unpack_from("<H", block_header, 10)
    pos = 12
    end = 12 + xlen
    while pos + 4 <= end and pos + 4 <= len(block_header):
        si1, si2, slen = struct.unpack_from("<BBH", block_header, pos)
        pos += 4
        if si1 == 66 and si2 == 67 and slen == 2:
            (bsize,) = struct.unpack_from("<H", block_header, pos)
            return bsize + 1
        pos += slen
    raise ValueError("BGZF BC subfield missing")


def _read_bgzf_block(read_at, offset: int, file_size: int) -> tuple[int, bytes]:
    """Read and decompress one BGZF block at ``offset``, returning ``(bsize, raw_bytes)``."""
    probe = read_at(offset, min(65536, file_size - offset))
    bsize = bgzf_block_size(probe)
    block = probe[:bsize] if len(probe) >= bsize else read_at(offset, bsize)
    return bsize, zlib.decompress(block, 16 + zlib.MAX_WBITS)


def bam_header_info(read_at, file_size: int) -> tuple[bytes, tuple[str, ...]]:
    """Read only the leading BGZF blocks of a BAM to extract exact uncompressed header and contigs."""
    compressed_offset = 0
    decompressed = bytearray()
    header_bytes_needed: int | None = None

    while compressed_offset < file_size:
        bsize, raw = _read_bgzf_block(read_at, compressed_offset, file_size)
        decompressed.extend(raw)
        compressed_offset += bsize

        if header_bytes_needed is None and len(decompressed) >= 8:
            if decompressed[:4] != b"BAM\x01":
                raise ValueError("Invalid BAM magic inside BGZF header")
            (l_text,) = struct.unpack_from("<I", decompressed, 4)
            header_bytes_needed = 8 + l_text + 4
        if header_bytes_needed is not None and len(decompressed) >= header_bytes_needed:
            p = header_bytes_needed - 4
            (n_ref,) = struct.unpack_from("<i", decompressed, p)
            p += 4
            contigs: list[str] = []
            complete = True
            for _ in range(n_ref):
                if p + 4 > len(decompressed):
                    complete = False
                    break
                (l_name,) = struct.unpack_from("<I", decompressed, p)
                p += 4
                if p + l_name + 4 > len(decompressed):
                    complete = False
                    break
                name = bytes(decompressed[p : p + l_name]).rstrip(b"\x00").decode("utf-8")
                contigs.append(name)
                p += l_name + 4
            if complete:
                return bytes(decompressed[:p]), tuple(contigs)
    raise ValueError("Truncated BAM header")


def bai_virtual_ranges(
    bai_bytes: bytes,
    contigs: tuple[str, ...],
    regions: tuple[tuple[str, int, int], ...],
    *,
    coalesce_gap_bytes: int = 1 << 20,
) -> list[tuple[int, int]]:
    """Compute minimal coalesced BAI virtual-offset spans ``(v_beg, v_end)`` covering ``regions``."""
    refs = parse_bai(bai_bytes)
    ref_index = {name: i for i, name in enumerate(contigs)}
    raw_spans: list[tuple[int, int]] = []

    for chrom, beg, end in regions:
        idx = ref_index.get(chrom)
        if idx is None or idx >= len(refs):
            continue
        bins, intervals = refs[idx]
        min_voff = intervals[beg >> 14] if intervals and (beg >> 14) < len(intervals) else 0
        for bin_id in _reg2bins(beg, end):
            for c_beg, c_end in bins.get(bin_id, ()):
                if c_end <= min_voff or c_end <= c_beg:
                    continue
                raw_spans.append((c_beg, c_end))

    if not raw_spans:
        return []
    raw_spans.sort()
    merged: list[tuple[int, int]] = [raw_spans[0]]
    for v_beg, v_end in raw_spans[1:]:
        prev_beg, prev_end = merged[-1]
        if v_beg <= prev_end or ((v_beg >> 16) - (prev_end >> 16)) <= coalesce_gap_bytes:
            merged[-1] = (prev_beg, max(prev_end, v_end))
        else:
            merged.append((v_beg, v_end))
    return merged


def slice_bam_by_bai(
    read_at,
    file_size: int,
    bai_bytes: bytes,
    regions: tuple[tuple[str, int, int], ...],
    output_bam: str | Path,
    *,
    chunk_bytes: int = 8 << 20,
) -> dict[str, int]:
    """Fetch only BAI-indexed virtual-offset ranges for ``regions`` into a valid local BAM.

    Boundary BGZF blocks with non-zero uncompressed offsets are cleanly trimmed to exact
    BAM record boundaries so no straddling alignment record is ever truncated, while all
    interior BGZF blocks are streamed zero-copy as raw compressed bytes.
    """
    header_raw, contigs = bam_header_info(read_at, file_size)
    v_ranges = bai_virtual_ranges(bai_bytes, contigs, regions)

    target = Path(output_bam)
    fetched_bytes = len(header_raw)
    with target.open("wb") as out:
        out.write(_bgzf_compress(header_raw))
        for v_beg, v_end in v_ranges:
            coff_beg, uoff_beg = v_beg >> 16, v_beg & 0xFFFF
            coff_end, uoff_end = v_end >> 16, v_end & 0xFFFF
            if coff_beg == coff_end:
                bsize, raw = _read_bgzf_block(read_at, coff_beg, file_size)
                fetched_bytes += bsize
                out.write(_bgzf_compress(raw[uoff_beg:uoff_end]))
                continue
            # Leading boundary block: trim before uoff_beg if non-zero.
            if uoff_beg:
                bsize, raw = _read_bgzf_block(read_at, coff_beg, file_size)
                fetched_bytes += bsize
                out.write(_bgzf_compress(raw[uoff_beg:]))
                interior_lo = coff_beg + bsize
            else:
                interior_lo = coff_beg
            # Stream all complete interior BGZF blocks zero-copy.
            cursor = interior_lo
            while cursor < coff_end:
                length = min(chunk_bytes, coff_end - cursor)
                buf = read_at(cursor, length)
                if len(buf) != length:
                    raise ValueError(f"Short read at offset {cursor}: expected {length}, got {len(buf)}")
                out.write(buf)
                fetched_bytes += length
                cursor += length
            # Trailing boundary block: include up to uoff_end if non-zero.
            if uoff_end and coff_end < file_size:
                bsize, raw = _read_bgzf_block(read_at, coff_end, file_size)
                fetched_bytes += bsize
                out.write(_bgzf_compress(raw[:uoff_end]))
        out.write(BGZF_EOF_BLOCK)
    return {
        "source_bytes": file_size,
        "fetched_bytes": fetched_bytes,
        "ranges": len(v_ranges),
        "header_bytes": len(header_raw),
    }
