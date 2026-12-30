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

"""Core genomic sharding, boundary reconciliation, modality safety guards, and commit barriers.

Promotes and generalizes the verified sub-chromosome sharding and BAI-guided BGZF
range slicing contracts into pure-Python stdlib primitives for ``magnetar``:

1. **Modality safety guard** (:func:`assert_sharding_parity_allowed`): allows
   interval sharding with padding and canonical anchor reconciliation for
   SNV/indel callers while refusing unverified naive sharding for structural
   variants (``sv``), spliced RNA (``splicing``), or cross-partition phasing
   (``phasing``) unless an explicit :class:`ShardingParityProof` is provided.
2. **Padded genomic shards** (:class:`GenomicShardSpec`, :func:`build_padded_shards`):
   disjoint core intervals covering 100% of target contigs with zero gaps/overlaps,
   paired with explicit ``padding_bp`` fetch intervals and index requirements.
3. **Deterministic boundary reconciliation** (:func:`reconcile_shard_vcf_records`,
   :func:`reconcile_shard_vcf_files`): normalizes alleles to canonical minimal
   representation and assigns every variant solely to the shard owning its
   normalized 1-based anchor position, eliminating boundary duplicates and
   preserving boundary-spanning indels in deterministic genomic order.
4. **Random-access input validation & atomic commit barrier**
   (:func:`validate_random_access_input`, :class:`ShardCommitBarrier`): enforces
   closed, indexed inputs for random-access tools and keeps incomplete or
   unverified shard outputs strictly isolated in staging (never leaking into
   caches or downstream publication) until 100% of shards verify cleanly.
5. **BAI-guided BGZF BAM range slicing** (:func:`slice_bam_by_bai`): extracts
   exact alignment regions directly from range-readable BAMs without downloading
   whole files.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import os
import re
import shutil
import stat
import struct
import tempfile
import uuid
import zlib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .consensus import _chrom_sort_key, _open_vcf_text, _safe_float, _write_vcf_text, normalize_allele

SHARD_CONTRACT_SCHEMA = "magnetar.shard_contract.v1"
COMMIT_BARRIER_SCHEMA = "magnetar.commit_barrier.v1"

# GRCh38.p14 primary chromosome lengths.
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

# GRCh37.p13 primary chromosome lengths.
GRCH37_CONTIG_LENGTHS: dict[str, int] = {
    "1": 249250621,
    "2": 243199373,
    "3": 198022430,
    "4": 191154276,
    "5": 180915260,
    "6": 171115067,
    "7": 159138663,
    "8": 146364022,
    "9": 141213431,
    "10": 135534747,
    "11": 135006516,
    "12": 133851895,
    "13": 115169878,
    "14": 107349540,
    "15": 102531392,
    "16": 90354753,
    "17": 81195210,
    "18": 78077248,
    "19": 59128983,
    "20": 63025520,
    "21": 48129895,
    "22": 51304566,
    "X": 155270560,
    "Y": 59373566,
}

# Standard 28-byte empty BGZF EOF block (SAM/BAM specification).
BGZF_EOF_BLOCK = bytes.fromhex(
    "1f8b08040000000000ff0600424302001b0003000000000000000000"
)
_BGZF_MAX_BLOCK = 65280
_BAI_MAGIC = b"BAI\x01"
_CSI_MAGIC_GZIP = b"\x1f\x8b"
_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")


class ShardingParityError(ValueError):
    """Raised when naive genomic sharding is requested without demonstrated modality parity."""


class ShardVerificationError(ValueError):
    """Raised when an individual shard fails size, digest, version, EOF, or index verification."""


class ShardCommitError(RuntimeError):
    """Raised when a commit barrier refuses to publish incomplete or corrupt shard outputs."""


# Modality policy registry: only SNV/indel calling allows interval sharding by default
# (with genomic padding + canonical anchor reconciliation). Structural variants,
# RNA splicing/fusions, and cross-partition phasing fail closed until parity is proven.
_TOOL_KIND_TO_MODALITY: dict[str, str] = {
    # SNV/indel callers
    "snv": "snv_indel",
    "indel": "snv_indel",
    "snv_indel": "snv_indel",
    "somatic_snv": "snv_indel",
    "somatic_snv_indel": "snv_indel",
    "germline_snv": "snv_indel",
    "germline_snv_indel": "snv_indel",
    "deepsomatic": "snv_indel",
    "deepvariant": "snv_indel",
    "mutect2": "snv_indel",
    "clairs": "snv_indel",
    "strelka2": "snv_indel",
    "bcftools-germline": "snv_indel",
    # Structural variant callers (cross-boundary mates & large spans)
    "sv": "sv",
    "structural_variant": "sv",
    "structural_variants": "sv",
    "somatic_sv": "sv",
    "manta": "sv",
    "delly": "sv",
    "severus": "sv",
    "savana": "sv",
    "nanomonsv": "sv",
    "sniffles2": "sv",
    "minisv": "sv",
    # Spliced RNA / fusion callers (long introns & inter-chromosomal chimeras)
    "splicing": "splicing",
    "rna_splicing": "splicing",
    "rna_fusion": "splicing",
    "fusion": "splicing",
    "star": "splicing",
    "starsolo": "splicing",
    "arriba": "splicing",
    "pbfusion": "splicing",
    "isoseq": "splicing",
    # Cross-partition haplotyping / phasing tools (phase blocks cross boundaries)
    "phasing": "phasing",
    "phase": "phasing",
    "cross_partition_phasing": "phasing",
    "haplotype_phasing": "phasing",
    "hiphase": "phasing",
    "longphase": "phasing",
    "whatshap": "phasing",
}

SHARDING_MODALITY_POLICIES: dict[str, dict[str, Any]] = {
    "snv_indel": {
        "allowed_by_default": True,
        "requires_padding_for_indels": True,
        "requires_anchor_reconciliation": True,
        "reason": (
            "SNV/indel interval sharding is safe when core intervals are disjoint, "
            "reads are padded across shard boundaries, and calls are reconciled by "
            "canonical normalized anchor position."
        ),
    },
    "sv": {
        "allowed_by_default": False,
        "requires_padding_for_indels": False,
        "requires_anchor_reconciliation": False,
        "reason": (
            "Structural variants span arbitrary genomic distances and inter-chromosomal "
            "mates; naive interval sharding severs split/discordant reads and duplicates "
            "or drops breakpoints without an explicit cross-shard SV stitcher and parity proof."
        ),
    },
    "splicing": {
        "allowed_by_default": False,
        "requires_padding_for_indels": False,
        "requires_anchor_reconciliation": False,
        "reason": (
            "Spliced RNA alignments and fusion transcripts span long introns and "
            "inter-chromosomal junctions; naive interval sharding breaks splice graphs "
            "without an explicit splice/fusion parity proof."
        ),
    },
    "phasing": {
        "allowed_by_default": False,
        "requires_padding_for_indels": False,
        "requires_anchor_reconciliation": False,
        "reason": (
            "Haplotype phase blocks (PS tags) cross partition boundaries; naive interval "
            "sharding breaks phase switch continuity unless a cross-partition phase "
            "stitcher with demonstrated parity is declared."
        ),
    },
}


@dataclass(frozen=True)
class ShardingParityProof:
    """Explicit parity demonstration required before sharding SV, splicing, or phasing tools."""

    tool_kind: str
    stitcher_contract: str
    reference_benchmark: str
    exact_parity_verified: bool
    max_boundary_discrepancy: int = 0
    notes: str = ""

    def __post_init__(self) -> None:
        if not self.tool_kind or not self.tool_kind.strip():
            raise ValueError("ShardingParityProof requires a non-empty tool_kind")
        if not self.stitcher_contract or not self.stitcher_contract.strip():
            raise ValueError("ShardingParityProof requires a non-empty stitcher_contract")
        if not self.reference_benchmark or not self.reference_benchmark.strip():
            raise ValueError("ShardingParityProof requires a non-empty reference_benchmark")
        if type(self.max_boundary_discrepancy) is not int or self.max_boundary_discrepancy < 0:
            raise ValueError("max_boundary_discrepancy must be a non-negative integer")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ShardingParityProof:
        return cls(
            tool_kind=str(data["tool_kind"]),
            stitcher_contract=str(data["stitcher_contract"]),
            reference_benchmark=str(data["reference_benchmark"]),
            exact_parity_verified=bool(data["exact_parity_verified"]),
            max_boundary_discrepancy=int(data.get("max_boundary_discrepancy", 0)),
            notes=str(data.get("notes", "")),
        )


def normalize_sharding_modality(tool_kind: str) -> str:
    """Resolve a tool name or modality label to its canonical sharding modality."""
    key = str(tool_kind or "").strip().lower()
    if key not in _TOOL_KIND_TO_MODALITY:
        raise ShardingParityError(
            f"Unknown sharding tool_kind {tool_kind!r}; refusing unverified sharding. "
            f"Known modalities: {', '.join(sorted(SHARDING_MODALITY_POLICIES))}."
        )
    return _TOOL_KIND_TO_MODALITY[key]


def assert_sharding_parity_allowed(
    tool_kind: str,
    *,
    parity_proof: ShardingParityProof | None = None,
    padding_bp: int = 0,
    require_padding_for_indels: bool = False,
) -> dict[str, Any]:
    """Enforce the modality sharding safety guard before partitioning genomic intervals.

    Allows SNV/indel sharding (optionally requiring ``padding_bp > 0`` for
    boundary-spanning indels). Refuses naive sharding for ``sv``, ``splicing``,
    and ``phasing`` unless a verified :class:`ShardingParityProof` matching that
    modality is supplied.
    """
    modality = normalize_sharding_modality(tool_kind)
    policy = SHARDING_MODALITY_POLICIES[modality]
    if policy["allowed_by_default"]:
        if require_padding_for_indels and padding_bp <= 0:
            raise ShardingParityError(
                f"Sharding {tool_kind!r} ({modality}) requires padding_bp > 0 to preserve "
                "boundary-spanning indels; got padding_bp=0."
            )
        return {
            "allowed": True,
            "tool_kind": tool_kind,
            "modality": modality,
            "parity_proof_used": parity_proof is not None,
            "requires_anchor_reconciliation": bool(policy["requires_anchor_reconciliation"]),
            "reason": policy["reason"],
        }

    if parity_proof is None:
        raise ShardingParityError(
            f"Refusing naive interval sharding for {tool_kind!r} (modality={modality!r}): "
            f"{policy['reason']} Supply a verified ShardingParityProof with an explicit "
            "stitcher contract before enabling sharding."
        )

    proof_modality = normalize_sharding_modality(parity_proof.tool_kind)
    if proof_modality != modality:
        raise ShardingParityError(
            f"ShardingParityProof modality mismatch: proof is for {proof_modality!r} "
            f"({parity_proof.tool_kind!r}), but sharding was requested for {modality!r} ({tool_kind!r})."
        )
    if not parity_proof.exact_parity_verified or parity_proof.max_boundary_discrepancy != 0:
        raise ShardingParityError(
            f"ShardingParityProof for {tool_kind!r} ({modality}) is not verified at exact parity "
            f"(exact_parity_verified={parity_proof.exact_parity_verified}, "
            f"max_boundary_discrepancy={parity_proof.max_boundary_discrepancy})."
        )
    return {
        "allowed": True,
        "tool_kind": tool_kind,
        "modality": modality,
        "parity_proof_used": True,
        "stitcher_contract": parity_proof.stitcher_contract,
        "reference_benchmark": parity_proof.reference_benchmark,
        "requires_anchor_reconciliation": True,
        "reason": f"Authorized via verified parity proof ({parity_proof.stitcher_contract}).",
    }


def merge_intervals(
    intervals: Sequence[tuple[str, int, int]],
    *,
    contig_order: Sequence[str] | None = None,
) -> tuple[tuple[str, int, int], ...]:
    """Merge overlapping or adjacent 0-based half-open intervals per contig in canonical order."""
    if not intervals:
        return ()
    order_seq = contig_order if contig_order is not None else tuple(GRCH38_CONTIG_LENGTHS)
    order = {chrom: idx for idx, chrom in enumerate(order_seq)}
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
    base: Sequence[tuple[str, int, int]],
    excluded: Sequence[tuple[str, int, int]],
    *,
    contig_order: Sequence[str] | None = None,
) -> tuple[tuple[str, int, int], ...]:
    """Return exact disjoint intervals ``base - excluded`` in canonical order."""
    excl_by_chrom: dict[str, list[tuple[int, int]]] = {}
    for chrom, s, e in merge_intervals(list(excluded), contig_order=contig_order):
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


@dataclass(frozen=True)
class GenomicShardSpec:
    """Independently verifiable genomic shard with disjoint core intervals and padded fetch span.

    Intervals are 0-based half-open ``(chrom, start, end)`` matching BED coordinates.
    A 1-based VCF anchor coordinate ``pos`` belongs to this shard iff
    ``start <= (pos - 1) < end`` for one of ``core_regions``.
    """

    shard_id: str
    shard_index: int
    core_regions: tuple[tuple[str, int, int], ...]
    padded_regions: tuple[tuple[str, int, int], ...]
    padding_bp: int = 0
    estimated_weight: float = 0.0
    is_coding_priority: bool = False
    tool_kind: str = "snv_indel"
    expected_indexes: tuple[str, ...] = (".bai",)

    def __post_init__(self) -> None:
        if not self.shard_id or not self.shard_id.strip():
            raise ValueError("GenomicShardSpec requires a non-empty shard_id")
        if type(self.shard_index) is not int or self.shard_index < 0:
            raise ValueError(f"shard_index must be a non-negative int; got {self.shard_index!r}")
        if type(self.padding_bp) is not int or self.padding_bp < 0:
            raise ValueError(f"padding_bp must be a non-negative int; got {self.padding_bp!r}")
        if not self.core_regions:
            raise ValueError(f"Shard {self.shard_id!r} must have at least one core interval")
        for chrom, start, end in (*self.core_regions, *self.padded_regions):
            if not chrom or start < 0 or end <= start:
                raise ValueError(f"Invalid interval ({chrom!r}, {start}, {end}) in shard {self.shard_id!r}")

    @property
    def sort_key(self) -> tuple[int, str]:
        return (self.shard_index, self.shard_id)

    @property
    def core_bases(self) -> int:
        return sum(end - start for _, start, end in self.core_regions)

    @property
    def padded_bases(self) -> int:
        return sum(end - start for _, start, end in self.padded_regions)

    def owns_position(self, chrom: str, pos_1based: int) -> bool:
        """Return True iff 1-based VCF coordinate ``(chrom, pos_1based)`` lies in this shard's core."""
        if pos_1based < 1:
            return False
        zero_based = pos_1based - 1
        return any(c == chrom and start <= zero_based < end for c, start, end in self.core_regions)

    def covers_padded_position(self, chrom: str, pos_1based: int) -> bool:
        """Return True iff 1-based VCF coordinate ``(chrom, pos_1based)`` lies in padded fetch intervals."""
        if pos_1based < 1:
            return False
        zero_based = pos_1based - 1
        return any(c == chrom and start <= zero_based < end for c, start, end in self.padded_regions)

    def write_core_bed(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        lines = [f"{chrom}\t{start}\t{end}\n" for chrom, start, end in self.core_regions]
        target.write_text("".join(lines), encoding="utf-8")
        return target

    def write_padded_bed(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        lines = [f"{chrom}\t{start}\t{end}\n" for chrom, start, end in self.padded_regions]
        target.write_text("".join(lines), encoding="utf-8")
        return target

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": SHARD_CONTRACT_SCHEMA,
            "shard_id": self.shard_id,
            "shard_index": self.shard_index,
            "core_regions": [list(r) for r in self.core_regions],
            "padded_regions": [list(r) for r in self.padded_regions],
            "padding_bp": self.padding_bp,
            "estimated_weight": self.estimated_weight,
            "is_coding_priority": self.is_coding_priority,
            "tool_kind": self.tool_kind,
            "expected_indexes": list(self.expected_indexes),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> GenomicShardSpec:
        return cls(
            shard_id=str(data["shard_id"]),
            shard_index=int(data["shard_index"]),
            core_regions=tuple((str(r[0]), int(r[1]), int(r[2])) for r in data["core_regions"]),
            padded_regions=tuple((str(r[0]), int(r[1]), int(r[2])) for r in data["padded_regions"]),
            padding_bp=int(data.get("padding_bp", 0)),
            estimated_weight=float(data.get("estimated_weight", 0.0)),
            is_coding_priority=bool(data.get("is_coding_priority", False)),
            tool_kind=str(data.get("tool_kind", "snv_indel")),
            expected_indexes=tuple(str(x) for x in data.get("expected_indexes", (".bai",))),
        )


def _validate_disjoint_core_partition(
    shards: Sequence[GenomicShardSpec],
    expected_contigs: Mapping[str, int] | None = None,
) -> None:
    """Assert that shard core regions have zero overlaps (and exact coverage if contigs supplied)."""
    seen_ids: set[str] = set()
    by_chrom: dict[str, list[tuple[int, int, str]]] = {}
    for shard in shards:
        if shard.shard_id in seen_ids:
            raise ValueError(f"Duplicate shard_id {shard.shard_id!r}")
        seen_ids.add(shard.shard_id)
        for chrom, start, end in shard.core_regions:
            by_chrom.setdefault(chrom, []).append((start, end, shard.shard_id))

    for chrom, spans in by_chrom.items():
        spans.sort()
        for (s1, e1, id1), (s2, e2, id2) in itertools.pairwise(spans):
            if s2 < e1:
                raise ValueError(
                    f"Overlapping shard core regions on {chrom}: {id1} [{s1}, {e1}) overlaps {id2} [{s2}, {e2})"
                )
        if expected_contigs is not None:
            if chrom not in expected_contigs:
                raise ValueError(f"Unexpected contig {chrom!r} in shard core partition")
            length = expected_contigs[chrom]
            if spans[0][0] != 0 or spans[-1][1] != length:
                raise ValueError(
                    f"Shard core partition on {chrom} does not cover [0, {length}): "
                    f"got [{spans[0][0]}, {spans[-1][1]})"
                )
            for (_, prev_e, _), (next_s, _, _) in itertools.pairwise(spans):
                if prev_e != next_s:
                    raise ValueError(f"Gap in shard core partition on {chrom}: [{prev_e}, {next_s})")

    if expected_contigs is not None:
        missing = set(expected_contigs) - set(by_chrom)
        if missing:
            raise ValueError(f"Shard core partition missing contigs: {sorted(missing)}")


def _split_interval_pieces(chrom: str, start: int, end: int, pieces: int, weight: float) -> list[tuple[float, str, int, int]]:
    span = end - start
    k = max(1, min(pieces, span))
    out: list[tuple[float, str, int, int]] = []
    for idx in range(k):
        lo = start + (idx * span) // k
        hi = start + ((idx + 1) * span) // k
        if hi > lo:
            out.append((weight * ((hi - lo) / span), chrom, lo, hi))
    return out


def build_padded_shards(
    contig_lengths: Mapping[str, int],
    *,
    num_shards: int = 4,
    padding_bp: int = 1000,
    tool_kind: str = "snv_indel",
    parity_proof: ShardingParityProof | None = None,
    contig_weights: Mapping[str, float] | None = None,
    subintervals: Mapping[str, Sequence[tuple[int, int, float]]] | None = None,
    coding_intervals: Sequence[tuple[str, int, int]] | None = None,
    coding_first: bool = False,
    max_chunk_bp: int | None = None,
    expected_indexes: Sequence[str] = (".bai",),
) -> tuple[GenomicShardSpec, ...]:
    """Partition ``contig_lengths`` into runtime-balanced, padded, independently verifiable shards.

    Every shard owns a disjoint set of ``core_regions`` whose union covers 100%
    of every base in ``contig_lengths`` with zero gaps and zero overlaps. Each
    shard also carries merged ``padded_regions`` expanded by ``padding_bp``
    (clamped to contig bounds) so callers see full read support across shard
    boundaries before canonical reconciliation.
    """
    assert_sharding_parity_allowed(tool_kind, parity_proof=parity_proof, padding_bp=padding_bp)
    if type(num_shards) is not int or num_shards < 1:
        raise ValueError(f"num_shards must be >= 1; got {num_shards!r}")
    if type(padding_bp) is not int or padding_bp < 0:
        raise ValueError(f"padding_bp must be >= 0; got {padding_bp!r}")
    if not contig_lengths:
        raise ValueError("contig_lengths must be non-empty")
    for chrom, length in contig_lengths.items():
        if not chrom or type(length) is not int or length < 1:
            raise ValueError(f"Invalid contig length for {chrom!r}: {length!r}")
    if max_chunk_bp is not None and (type(max_chunk_bp) is not int or max_chunk_bp < 1):
        raise ValueError(f"max_chunk_bp must be a positive int; got {max_chunk_bp!r}")

    contig_order = tuple(contig_lengths.keys())
    chrom_rank = {chrom: idx for idx, chrom in enumerate(contig_order)}
    idx_contract = tuple(str(x) for x in expected_indexes)

    items: list[tuple[float, str, int, int]] = []
    for chrom, length in contig_lengths.items():
        if subintervals is not None and chrom in subintervals:
            for s, e, w in subintervals[chrom]:
                items.append((float(w), chrom, int(s), int(e)))
        elif max_chunk_bp is not None and length > max_chunk_bp:
            total_w = float(contig_weights[chrom]) if (contig_weights and chrom in contig_weights) else max(0.5, length / 50_000_000)
            pieces = (length + max_chunk_bp - 1) // max_chunk_bp
            items.extend(_split_interval_pieces(chrom, 0, length, pieces, total_w))
        else:
            weight = (
                float(contig_weights[chrom])
                if (contig_weights and chrom in contig_weights)
                else max(0.5, length / 50_000_000)
            )
            items.append((weight, chrom, 0, length))

    def _pad_regions(core: Sequence[tuple[str, int, int]]) -> tuple[tuple[str, int, int], ...]:
        if padding_bp == 0:
            return merge_intervals(core, contig_order=contig_order)
        expanded = [
            (chrom, max(0, start - padding_bp), min(contig_lengths[chrom], end + padding_bp))
            for chrom, start, end in core
        ]
        return merge_intervals(expanded, contig_order=contig_order)

    result: list[GenomicShardSpec] = []
    if coding_first:
        if not coding_intervals:
            raise ValueError("coding_first=True requires non-empty coding_intervals")
        clamped: list[tuple[str, int, int]] = []
        for chrom, s, e in coding_intervals:
            if chrom not in contig_lengths:
                continue
            lo = max(0, s)
            hi = min(contig_lengths[chrom], e)
            if hi > lo:
                clamped.append((chrom, lo, hi))
        priority_regions = merge_intervals(clamped, contig_order=contig_order)
        if not priority_regions:
            raise ValueError("coding_intervals had no overlap with target contigs")
        result.append(
            GenomicShardSpec(
                shard_id="shard_00_coding",
                shard_index=0,
                core_regions=priority_regions,
                padded_regions=_pad_regions(priority_regions),
                padding_bp=padding_bp,
                estimated_weight=round(sum(e - s for _, s, e in priority_regions) / 50_000_000 + 1.5, 2),
                is_coding_priority=True,
                tool_kind=tool_kind,
                expected_indexes=idx_contract,
            )
        )
        adjusted: list[tuple[float, str, int, int]] = []
        for weight, chrom, s, e in items:
            span = max(1, e - s)
            for _, cs, ce in subtract_intervals(((chrom, s, e),), priority_regions, contig_order=contig_order):
                adjusted.append((weight * ((ce - cs) / span), chrom, cs, ce))
        items = adjusted

    n_bins = max(1, num_shards - (1 if coding_first else 0))

    # If there are fewer interval items than requested bins (e.g. single contig split
    # into 4 shards), sub-split the longest intervals deterministically so every bin
    # receives work with zero gaps/overlaps.
    while len(items) < n_bins:
        splittable = [idx for idx, row in enumerate(items) if (row[3] - row[2]) >= 2]
        if not splittable:
            break
        best_idx = max(splittable, key=lambda idx: (items[idx][3] - items[idx][2], -chrom_rank[items[idx][1]], -items[idx][2]))
        weight, chrom, s, e = items.pop(best_idx)
        mid = s + (e - s) // 2
        span = e - s
        items.append((weight * ((mid - s) / span), chrom, s, mid))
        items.append((weight * ((e - mid) / span), chrom, mid, e))

    bins: list[tuple[float, list[tuple[str, int, int]]]] = [(0.0, []) for _ in range(n_bins)]
    for weight, chrom, s, e in sorted(items, key=lambda row: (-row[0], chrom_rank[row[1]], row[2])):
        idx = min(range(n_bins), key=lambda i: (bins[i][0], i))
        total_w, regions = bins[idx]
        regions.append((chrom, s, e))
        bins[idx] = (total_w + weight, regions)

    offset = 1 if coding_first else 0
    for idx, (total_w, regions) in enumerate(bins):
        if not regions:
            continue
        ordered_core = tuple(sorted(regions, key=lambda r: (chrom_rank[r[0]], r[1], r[2])))
        shard_idx = len(result)
        result.append(
            GenomicShardSpec(
                shard_id=f"shard_{idx + offset:02d}",
                shard_index=shard_idx,
                core_regions=ordered_core,
                padded_regions=_pad_regions(ordered_core),
                padding_bp=padding_bp,
                estimated_weight=round(total_w, 2),
                is_coding_priority=False,
                tool_kind=tool_kind,
                expected_indexes=idx_contract,
            )
        )

    shards_tuple = tuple(result)
    _validate_disjoint_core_partition(shards_tuple, expected_contigs=contig_lengths)
    return shards_tuple


@dataclass(frozen=True)
class ShardVcfRecord:
    """Normalized variant record carried through shard boundary reconciliation."""

    chrom: str
    pos: int
    ref: str
    alt: str
    raw_line: str = ""
    shard_id: str = ""
    qual: float | None = None
    filt: str = "PASS"
    record_id: str = "."
    info: str = "."

    def __post_init__(self) -> None:
        if not self.raw_line:
            qual_s = f"{self.qual:g}" if self.qual is not None else "."
            object.__setattr__(
                self,
                "raw_line",
                f"{self.chrom}\t{self.pos}\t{self.record_id}\t{self.ref}\t{self.alt}\t{qual_s}\t{self.filt}\t{self.info}",
            )


@dataclass(frozen=True)
class ShardReconciliationResult:
    """Deterministic summary and reconciled records produced across padded genomic shards."""

    records: tuple[ShardVcfRecord, ...]
    total_input_records: int
    kept_records: int
    boundary_padding_dropped: int
    duplicate_records_dropped: int
    unowned_records_dropped: int
    per_shard_kept: dict[str, int] = field(default_factory=dict)
    records_sha256: str = ""
    canonical_alleles_sha256: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_input_records": self.total_input_records,
            "kept_records": self.kept_records,
            "boundary_padding_dropped": self.boundary_padding_dropped,
            "duplicate_records_dropped": self.duplicate_records_dropped,
            "unowned_records_dropped": self.unowned_records_dropped,
            "per_shard_kept": dict(self.per_shard_kept),
            "records_sha256": self.records_sha256,
            "canonical_alleles_sha256": self.canonical_alleles_sha256,
        }


def _parse_vcf_entries(entry: ShardVcfRecord | str, shard_id: str) -> list[ShardVcfRecord]:
    if isinstance(entry, ShardVcfRecord):
        alts = [a for a in entry.alt.split(",") if a and a != "."]
        if len(alts) <= 1:
            return [entry if entry.shard_id else ShardVcfRecord(
                chrom=entry.chrom,
                pos=entry.pos,
                ref=entry.ref,
                alt=entry.alt,
                raw_line=entry.raw_line,
                shard_id=shard_id,
                qual=entry.qual,
                filt=entry.filt,
                record_id=entry.record_id,
                info=entry.info,
            )]
        cols = entry.raw_line.rstrip("\r\n").split("\t")
        out: list[ShardVcfRecord] = []
        for alt in alts:
            new_cols = list(cols)
            if len(new_cols) >= 5:
                new_cols[4] = alt
                raw = "\t".join(new_cols)
            else:
                raw = ""
            out.append(
                ShardVcfRecord(
                    chrom=entry.chrom,
                    pos=entry.pos,
                    ref=entry.ref,
                    alt=alt,
                    raw_line=raw,
                    shard_id=shard_id,
                    qual=entry.qual,
                    filt=entry.filt,
                    record_id=entry.record_id,
                    info=entry.info,
                )
            )
        return out

    line = entry.rstrip("\r\n")
    if not line or line.startswith("#"):
        return []
    cols = line.split("\t")
    if len(cols) < 5:
        raise ValueError(f"Malformed VCF record in shard {shard_id!r}: {line!r}")
    chrom = cols[0]
    pos = int(cols[1])
    rec_id = cols[2] if len(cols) > 2 else "."
    ref = cols[3]
    alts = [a for a in cols[4].split(",") if a and a != "."]
    qual = _safe_float(cols[5]) if len(cols) > 5 else None
    filt = cols[6] if len(cols) > 6 and cols[6] else "."
    info = cols[7] if len(cols) > 7 and cols[7] else "."
    out = []
    for alt in alts:
        new_cols = list(cols)
        new_cols[4] = alt
        out.append(
            ShardVcfRecord(
                chrom=chrom,
                pos=pos,
                ref=ref,
                alt=alt,
                raw_line="\t".join(new_cols),
                shard_id=shard_id,
                qual=qual,
                filt=filt,
                record_id=rec_id,
                info=info,
            )
        )
    return out


def _rebuild_normalized_line(rec: ShardVcfRecord, n_chrom: str, n_pos: int, n_ref: str, n_alt: str) -> str:
    cols = rec.raw_line.rstrip("\r\n").split("\t")
    if len(cols) < 8:
        qual_s = f"{rec.qual:g}" if rec.qual is not None else "."
        return f"{n_chrom}\t{n_pos}\t{rec.record_id}\t{n_ref}\t{n_alt}\t{qual_s}\t{rec.filt}\t{rec.info}"
    cols[0] = n_chrom
    cols[1] = str(n_pos)
    cols[3] = n_ref
    cols[4] = n_alt
    return "\t".join(cols)


def reconcile_shard_vcf_records(
    shards: Sequence[GenomicShardSpec],
    shard_records: Mapping[str, Sequence[ShardVcfRecord | str]],
    *,
    contig_order: Sequence[str] | None = None,
    pass_only: bool = False,
    strict_ownership: bool = True,
    require_all_shards: bool = True,
) -> ShardReconciliationResult:
    """Deterministically reconcile per-shard VCF records with canonical anchor ownership.

    Every variant is first normalized to minimal representation via
    :func:`magnetar.consensus.normalize_allele`. A shard keeps a record **only**
    when its canonical normalized 1-based anchor ``(n_chrom, n_pos)`` falls
    inside that shard's disjoint ``core_regions``. Records called inside a
    shard's padded overlap window belonging to a neighboring shard are cleanly
    dropped (preventing duplicates), while boundary-spanning indels remain
    preserved exactly once by their unique anchor owner.
    """
    if not shards:
        raise ValueError("reconcile_shard_vcf_records requires at least one GenomicShardSpec")
    ordered_shards = tuple(sorted(shards, key=lambda s: s.sort_key))
    _validate_disjoint_core_partition(ordered_shards)

    expected_ids = {s.shard_id for s in ordered_shards}
    provided_ids = set(shard_records.keys())
    unknown = provided_ids - expected_ids
    if unknown:
        raise ValueError(f"Unknown shard_id(s) in shard_records: {sorted(unknown)}")
    if require_all_shards:
        missing = expected_ids - provided_ids
        if missing:
            raise ValueError(f"Missing shard_records for expected shard(s): {sorted(missing)}")

    # Derive canonical contig order: explicit -> shard order -> natural chrom sort.
    derived_contigs: list[str] = []
    if contig_order is not None:
        derived_contigs.extend(contig_order)
    else:
        for shard in ordered_shards:
            for chrom, _, _ in shard.core_regions:
                if chrom not in derived_contigs:
                    derived_contigs.append(chrom)
    contig_rank = {chrom: idx for idx, chrom in enumerate(derived_contigs)}

    def _record_sort_key(key: tuple[str, int, str, str]) -> tuple[int, tuple[int, int, str], int, str, str]:
        chrom, pos, ref, alt = key
        return (contig_rank.get(chrom, len(contig_rank)), _chrom_sort_key(chrom), pos, ref, alt)

    total_input = 0
    boundary_padding_dropped = 0
    duplicate_dropped = 0
    unowned_dropped = 0
    per_shard_kept: dict[str, int] = {s.shard_id: 0 for s in ordered_shards}
    accepted: dict[tuple[str, int, str, str], ShardVcfRecord] = {}

    for shard in ordered_shards:
        raw_list = shard_records.get(shard.shard_id, ())
        for entry in raw_list:
            for parsed in _parse_vcf_entries(entry, shard.shard_id):
                total_input += 1
                if pass_only and parsed.filt not in ("PASS", "."):
                    continue
                n_chrom, n_pos, n_ref, n_alt = normalize_allele(parsed.chrom, parsed.pos, parsed.ref, parsed.alt)
                if not shard.owns_position(n_chrom, n_pos):
                    if any(other.owns_position(n_chrom, n_pos) for other in ordered_shards if other.shard_id != shard.shard_id):
                        boundary_padding_dropped += 1
                        continue
                    if strict_ownership:
                        raise ValueError(
                            f"Variant {n_chrom}:{n_pos} {n_ref}>{n_alt} from shard {shard.shard_id!r} "
                            "falls outside all shard core intervals"
                        )
                    unowned_dropped += 1
                    continue

                norm_line = _rebuild_normalized_line(parsed, n_chrom, n_pos, n_ref, n_alt)
                norm_rec = ShardVcfRecord(
                    chrom=n_chrom,
                    pos=n_pos,
                    ref=n_ref,
                    alt=n_alt,
                    raw_line=norm_line,
                    shard_id=shard.shard_id,
                    qual=parsed.qual,
                    filt=parsed.filt,
                    record_id=parsed.record_id,
                    info=parsed.info,
                )
                key = (n_chrom, n_pos, n_ref, n_alt)
                prev = accepted.get(key)
                if prev is not None:
                    duplicate_dropped += 1
                    prev_q = prev.qual if prev.qual is not None else -1.0
                    cur_q = norm_rec.qual if norm_rec.qual is not None else -1.0
                    if (cur_q > prev_q) or (cur_q == prev_q and norm_rec.raw_line < prev.raw_line):
                        accepted[key] = norm_rec
                else:
                    accepted[key] = norm_rec
                    per_shard_kept[shard.shard_id] += 1

    sorted_records = tuple(accepted[k] for k in sorted(accepted, key=_record_sort_key))
    line_hasher = hashlib.sha256()
    allele_hasher = hashlib.sha256()
    for rec in sorted_records:
        line_hasher.update((rec.raw_line + "\n").encode("utf-8"))
        allele_hasher.update(f"{rec.chrom}\t{rec.pos}\t{rec.ref}\t{rec.alt}\n".encode())

    return ShardReconciliationResult(
        records=sorted_records,
        total_input_records=total_input,
        kept_records=len(sorted_records),
        boundary_padding_dropped=boundary_padding_dropped,
        duplicate_records_dropped=duplicate_dropped,
        unowned_records_dropped=unowned_dropped,
        per_shard_kept=per_shard_kept,
        records_sha256=line_hasher.hexdigest(),
        canonical_alleles_sha256=allele_hasher.hexdigest(),
    )


def reconcile_shard_vcf_files(
    shards: Sequence[GenomicShardSpec],
    shard_vcf_paths: Mapping[str, str | Path],
    out_vcf: str | Path,
    *,
    contig_order: Sequence[str] | None = None,
    pass_only: bool = False,
    strict_ownership: bool = True,
    require_all_shards: bool = True,
) -> ShardReconciliationResult:
    """Read per-shard ``.vcf``/``.vcf.gz`` files, reconcile boundaries, and atomically write ``out_vcf``."""
    header_lines: list[str] = []
    chrom_header: str | None = None
    shard_records: dict[str, list[str]] = {}

    for shard_id in sorted(shard_vcf_paths):
        vpath = Path(shard_vcf_paths[shard_id]).expanduser().resolve()
        if not vpath.is_file():
            raise FileNotFoundError(f"Shard VCF not found for {shard_id!r}: {vpath}")
        rows: list[str] = []
        with _open_vcf_text(vpath) as fh:
            for raw in fh:
                line = raw.rstrip("\r\n")
                if not line:
                    continue
                if line.startswith("##"):
                    if not header_lines or line not in header_lines:
                        header_lines.append(line)
                elif line.startswith("#CHROM"):
                    if chrom_header is None:
                        chrom_header = line
                else:
                    rows.append(line)
        shard_records[shard_id] = rows

    result = reconcile_shard_vcf_records(
        shards,
        shard_records,
        contig_order=contig_order,
        pass_only=pass_only,
        strict_ownership=strict_ownership,
        require_all_shards=require_all_shards,
    )

    if not header_lines:
        header_lines = ["##fileformat=VCFv4.2", "##source=magnetar.sharding"]
    if chrom_header is None:
        chrom_header = "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO"

    target = Path(out_vcf).expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    suffix = ".vcf.gz" if str(target).lower().endswith(".gz") else ".vcf"
    tmp_path = target.with_name(f".{target.name}.part.{os.getpid()}.{uuid.uuid4().hex[:8]}{suffix}")
    try:
        _write_vcf_text(tmp_path, [*header_lines, chrom_header, *(r.raw_line for r in result.records)])
        os.replace(tmp_path, target)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return result


def _file_sha256(path: Path) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def _normalize_sha256(digest: str) -> str:
    raw = digest.strip().lower().removeprefix("sha256:")
    if not _SHA256_HEX_RE.fullmatch(raw):
        raise ValueError(f"Invalid SHA-256 digest {digest!r}")
    return raw


def _has_bgzf_eof(path: Path) -> bool:
    size = path.stat().st_size
    if size < len(BGZF_EOF_BLOCK):
        return False
    with path.open("rb") as fh:
        fh.seek(size - len(BGZF_EOF_BLOCK))
        return fh.read(len(BGZF_EOF_BLOCK)) == BGZF_EOF_BLOCK


def _validate_index_file(index_path: Path) -> None:
    st = index_path.lstat()
    if not stat.S_ISREG(st.st_mode):
        raise ShardVerificationError(f"Index {index_path} must be a regular file (not a FIFO or symlink)")
    if st.st_size <= 0:
        raise ShardVerificationError(f"Index {index_path} is empty")
    name_low = index_path.name.lower()
    if name_low.endswith(".bai"):
        with index_path.open("rb") as fh:
            magic = fh.read(4)
        if magic != _BAI_MAGIC:
            raise ShardVerificationError(f"Invalid BAI magic in {index_path}: expected {_BAI_MAGIC!r}, got {magic!r}")
    elif name_low.endswith((".csi", ".tbi")):
        with index_path.open("rb") as fh:
            magic = fh.read(2)
        if magic != _CSI_MAGIC_GZIP:
            raise ShardVerificationError(f"Invalid BGZF/gzip magic in index {index_path}: got {magic!r}")


def validate_random_access_input(
    path: str | Path,
    *,
    required_indexes: Sequence[str] = (".bai", ".csi"),
    require_bgzf_eof: bool = False,
) -> dict[str, Any]:
    """Verify that a random-access input is a closed regular file with a valid companion index.

    Rejects POSIX FIFOs/pipes, empty files, missing or corrupt indexes, and
    (when ``require_bgzf_eof=True``) unclosed or truncated BGZF streams.
    """
    target = Path(path)
    if not target.exists():
        raise FileNotFoundError(f"Random-access input does not exist: {target}")
    st = target.stat()
    if stat.S_ISFIFO(st.st_mode):
        raise ShardVerificationError(
            f"Random-access input {target} is a FIFO/pipe; random-access tools require a closed, indexed file or validated shard."
        )
    if not stat.S_ISREG(st.st_mode):
        raise ShardVerificationError(f"Random-access input {target} is not a regular file")
    if st.st_size <= 0:
        raise ShardVerificationError(f"Random-access input {target} is empty")

    closed_eof = _has_bgzf_eof(target)
    if require_bgzf_eof and not closed_eof:
        raise ShardVerificationError(
            f"Random-access input {target} lacks a closed BGZF EOF block (truncated or still streaming)"
        )

    found_index: Path | None = None
    if required_indexes:
        for suffix in required_indexes:
            cand = Path(str(target) + suffix)
            if cand.exists():
                _validate_index_file(cand)
                found_index = cand
                break
        if found_index is None:
            raise ShardVerificationError(
                f"Random-access input {target} is missing a required index ({', '.join(required_indexes)})"
            )

    return {
        "path": str(target),
        "size": st.st_size,
        "sha256": _file_sha256(target),
        "closed_eof": closed_eof,
        "index_path": str(found_index) if found_index is not None else None,
        "index_sha256": _file_sha256(found_index) if found_index is not None else None,
    }


@dataclass(frozen=True)
class ShardArtifactReceipt:
    """Per-shard verification record tracked by :class:`ShardCommitBarrier`."""

    shard_id: str
    relative_path: str
    staged_path: str
    size: int
    sha256: str
    version: str
    index_relative_path: str | None = None
    index_size: int | None = None
    index_sha256: str | None = None
    index_verified: bool = False
    verified: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ShardArtifactReceipt:
        return cls(
            shard_id=str(data["shard_id"]),
            relative_path=str(data["relative_path"]),
            staged_path=str(data["staged_path"]),
            size=int(data["size"]),
            sha256=str(data["sha256"]),
            version=str(data["version"]),
            index_relative_path=data.get("index_relative_path"),
            index_size=int(data["index_size"]) if data.get("index_size") is not None else None,
            index_sha256=data.get("index_sha256"),
            index_verified=bool(data.get("index_verified", False)),
            verified=bool(data.get("verified", False)),
        )


@dataclass(frozen=True)
class CommitBarrierResult:
    """Result emitted when :class:`ShardCommitBarrier` atomically publishes verified shards."""

    run_id: str
    committed: bool
    published_dir: str
    manifest_path: str
    shards: tuple[ShardArtifactReceipt, ...]
    quarantined_shards: tuple[str, ...] = ()
    cache_entry_dir: str | None = None
    failure_reason: str | None = None
    schema: str = COMMIT_BARRIER_SCHEMA

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "run_id": self.run_id,
            "committed": self.committed,
            "published_dir": self.published_dir,
            "manifest_path": self.manifest_path,
            "cache_entry_dir": self.cache_entry_dir,
            "quarantined_shards": list(self.quarantined_shards),
            "failure_reason": self.failure_reason,
            "shards": [s.to_dict() for s in self.shards],
        }


class ShardCommitBarrier:
    """Atomic staging-to-publication commit barrier for independently verifiable shards.

    Incomplete, missing, or corrupt shards remain strictly isolated in
    ``staging_dir`` (or moved to ``quarantine_dir``) and are **never** exposed
    to ``publish_dir`` or ``cache_dir``. Only when 100% of expected shards pass
    ``size``, ``sha256``, ``version``, and optional ``index``/BGZF-EOF checks
    does :meth:`commit` re-verify every file and atomically publish the full
    shard set and ``commit_manifest.json``.
    """

    def __init__(
        self,
        expected_shards: Sequence[GenomicShardSpec | str],
        *,
        staging_dir: str | Path,
        publish_dir: str | Path,
        run_id: str,
        cache_dir: str | Path | None = None,
        quarantine_dir: str | Path | None = None,
        require_index: bool = False,
        require_bgzf_eof: bool = False,
    ) -> None:
        if not expected_shards:
            raise ValueError("ShardCommitBarrier requires at least one expected shard")
        if not run_id or not re.fullmatch(r"[A-Za-z0-9._-]+", run_id):
            raise ValueError(f"Invalid run_id {run_id!r}")

        ordered_ids: list[str] = []
        for item in expected_shards:
            sid = item.shard_id if isinstance(item, GenomicShardSpec) else str(item)
            if not sid or sid in ordered_ids:
                raise ValueError(f"Invalid or duplicate expected shard_id {sid!r}")
            ordered_ids.append(sid)

        self.expected_shard_ids: tuple[str, ...] = tuple(ordered_ids)
        self.run_id = run_id
        self.staging_dir = Path(staging_dir).expanduser().resolve()
        self.publish_dir = Path(publish_dir).expanduser().resolve()
        self.cache_dir = Path(cache_dir).expanduser().resolve() if cache_dir is not None else None
        self.quarantine_dir = (
            Path(quarantine_dir).expanduser().resolve()
            if quarantine_dir is not None
            else (self.staging_dir / "_quarantine")
        )
        self.require_index = require_index
        self.require_bgzf_eof = require_bgzf_eof

        if self.staging_dir == self.publish_dir or self.publish_dir in self.staging_dir.parents:
            raise ValueError("staging_dir must be isolated outside publish_dir")
        if self.cache_dir is not None and (self.staging_dir == self.cache_dir or self.cache_dir in self.staging_dir.parents):
            raise ValueError("staging_dir must be isolated outside cache_dir")

        self._staged: dict[str, ShardArtifactReceipt] = {}
        self._quarantined: dict[str, str] = {}
        self._committed = False

    def pending_shards(self) -> tuple[str, ...]:
        return tuple(sid for sid in self.expected_shard_ids if sid not in self._staged)

    def quarantined_shards(self) -> dict[str, str]:
        return dict(self._quarantined)

    def is_ready(self) -> bool:
        return (
            not self._committed
            and len(self._staged) == len(self.expected_shard_ids)
            and all(sid in self._staged and self._staged[sid].verified for sid in self.expected_shard_ids)
        )

    def is_committed(self) -> bool:
        return self._committed

    def _quarantine_shard(self, shard_id: str, reason: str, paths: Sequence[Path] = ()) -> None:
        qdir = self.quarantine_dir / shard_id
        qdir.mkdir(parents=True, exist_ok=True)
        for p in paths:
            if p.exists() and p.is_file():
                dest = qdir / p.name
                if p.resolve() != dest.resolve():
                    shutil.copy2(p, dest)
                    if self.staging_dir in p.resolve().parents:
                        p.unlink(missing_ok=True)
        (qdir / "quarantine.json").write_text(
            json.dumps({"run_id": self.run_id, "shard_id": shard_id, "reason": reason}, indent=2),
            encoding="utf-8",
        )
        self._staged.pop(shard_id, None)
        self._quarantined[shard_id] = reason

    def stage_shard(
        self,
        shard_id: str,
        artifact_path: str | Path,
        *,
        expected_size: int | None = None,
        expected_sha256: str | None = None,
        version: str = "v1",
        index_path: str | Path | None = None,
        expected_index_sha256: str | None = None,
        relative_name: str | None = None,
    ) -> ShardArtifactReceipt:
        """Verify and stage one shard artifact inside isolated ``staging_dir``."""
        if self._committed:
            raise ShardCommitError("ShardCommitBarrier has already committed")
        if shard_id not in self.expected_shard_ids:
            raise ShardVerificationError(f"Unexpected shard_id {shard_id!r}")
        if not version or not str(version).strip():
            self._quarantine_shard(shard_id, "missing version")
            raise ShardVerificationError(f"Shard {shard_id!r} requires a non-empty version")

        src = Path(artifact_path).expanduser().resolve()
        if not src.exists():
            self._quarantine_shard(shard_id, f"missing artifact {src}")
            raise ShardVerificationError(f"Shard {shard_id!r} artifact does not exist: {src}")
        st = src.lstat()
        if not stat.S_ISREG(st.st_mode):
            self._quarantine_shard(shard_id, f"artifact {src} is not a regular file")
            raise ShardVerificationError(f"Shard {shard_id!r} artifact must be a regular file (not FIFO/symlink): {src}")

        rel_name = relative_name or src.name
        if Path(rel_name).is_absolute() or ".." in Path(rel_name).parts:
            raise ShardVerificationError(f"Unsafe relative_name {rel_name!r} for shard {shard_id!r}")

        shard_stage_dir = self.staging_dir / shard_id
        shard_stage_dir.mkdir(parents=True, exist_ok=True)
        staged_file = shard_stage_dir / rel_name
        if src != staged_file.resolve():
            shutil.copyfile(src, staged_file)

        staged_idx: Path | None = None
        idx_rel: str | None = None
        if index_path is not None:
            idx_src = Path(index_path).expanduser().resolve()
            if not idx_src.exists():
                self._quarantine_shard(shard_id, f"missing index {idx_src}", (staged_file,))
                raise ShardVerificationError(f"Shard {shard_id!r} index does not exist: {idx_src}")
            idx_rel = idx_src.name
            staged_idx = shard_stage_dir / idx_rel
            if idx_src != staged_idx.resolve():
                shutil.copyfile(idx_src, staged_idx)

        try:
            actual_size = staged_file.stat().st_size
            if actual_size <= 0:
                raise ShardVerificationError(f"Shard {shard_id!r} artifact is empty")
            if expected_size is not None and actual_size != expected_size:
                raise ShardVerificationError(
                    f"Shard {shard_id!r} size mismatch: expected {expected_size}, got {actual_size}"
                )
            actual_sha = _file_sha256(staged_file)
            if expected_sha256 is not None:
                want_sha = _normalize_sha256(expected_sha256)
                if actual_sha != want_sha:
                    raise ShardVerificationError(
                        f"Shard {shard_id!r} SHA-256 mismatch: expected {want_sha}, got {actual_sha}"
                    )
            if self.require_bgzf_eof and not _has_bgzf_eof(staged_file):
                raise ShardVerificationError(f"Shard {shard_id!r} lacks a valid closed BGZF EOF block")

            idx_size: int | None = None
            idx_sha: str | None = None
            idx_ok = False
            if self.require_index and staged_idx is None:
                raise ShardVerificationError(f"Shard {shard_id!r} requires a verified companion index")
            if staged_idx is not None:
                _validate_index_file(staged_idx)
                idx_size = staged_idx.stat().st_size
                idx_sha = _file_sha256(staged_idx)
                if expected_index_sha256 is not None:
                    want_idx_sha = _normalize_sha256(expected_index_sha256)
                    if idx_sha != want_idx_sha:
                        raise ShardVerificationError(
                            f"Shard {shard_id!r} index SHA-256 mismatch: expected {want_idx_sha}, got {idx_sha}"
                        )
                idx_ok = True
        except ShardVerificationError as exc:
            self._quarantine_shard(
                shard_id,
                str(exc),
                tuple(p for p in (staged_file, staged_idx) if p is not None),
            )
            raise

        receipt = ShardArtifactReceipt(
            shard_id=shard_id,
            relative_path=f"{shard_id}/{rel_name}",
            staged_path=str(staged_file),
            size=actual_size,
            sha256=actual_sha,
            version=str(version),
            index_relative_path=f"{shard_id}/{idx_rel}" if idx_rel is not None else None,
            index_size=idx_size,
            index_sha256=idx_sha,
            index_verified=idx_ok,
            verified=True,
        )
        self._staged[shard_id] = receipt
        self._quarantined.pop(shard_id, None)
        return receipt

    def rollback(self, reason: str = "barrier rolled back") -> tuple[str, ...]:
        """Quarantine all staged shards without touching ``publish_dir`` or ``cache_dir``."""
        moved: list[str] = []
        for sid, receipt in list(self._staged.items()):
            paths = [Path(receipt.staged_path)]
            if receipt.index_relative_path is not None:
                idx_p = self.staging_dir / receipt.index_relative_path
                if idx_p.exists():
                    paths.append(idx_p)
            self._quarantine_shard(sid, reason, paths)
            moved.append(sid)
        return tuple(moved)

    def _reverify_all_staged(self) -> list[ShardArtifactReceipt]:
        verified_receipts: list[ShardArtifactReceipt] = []
        for sid in self.expected_shard_ids:
            receipt = self._staged[sid]
            staged_file = Path(receipt.staged_path)
            if not staged_file.is_file():
                self._quarantine_shard(sid, "staged shard disappeared before commit")
                raise ShardCommitError(f"Pre-commit verification failed: shard {sid!r} missing from staging")
            if staged_file.stat().st_size != receipt.size or _file_sha256(staged_file) != receipt.sha256:
                self._quarantine_shard(sid, "staged shard corrupted before commit", (staged_file,))
                raise ShardCommitError(
                    f"Pre-commit verification failed: shard {sid!r} was modified or corrupted in staging"
                )
            if self.require_bgzf_eof and not _has_bgzf_eof(staged_file):
                self._quarantine_shard(sid, "staged shard lost BGZF EOF before commit", (staged_file,))
                raise ShardCommitError(f"Pre-commit verification failed: shard {sid!r} lacks closed BGZF EOF")
            if receipt.index_relative_path is not None:
                idx_file = self.staging_dir / receipt.index_relative_path
                if (
                    not idx_file.is_file()
                    or idx_file.stat().st_size != receipt.index_size
                    or _file_sha256(idx_file) != receipt.index_sha256
                ):
                    self._quarantine_shard(sid, "staged shard index corrupted before commit", (staged_file, idx_file))
                    raise ShardCommitError(
                        f"Pre-commit verification failed: shard {sid!r} index was modified or corrupted"
                    )
            verified_receipts.append(receipt)
        return verified_receipts

    def commit(self) -> CommitBarrierResult:
        """Atomically publish all shards to ``publish_dir`` (and optional ``cache_dir``) iff 100% verify."""
        if self._committed:
            raise ShardCommitError("ShardCommitBarrier has already committed")

        missing = self.pending_shards()
        if missing:
            raise ShardCommitError(
                f"Cannot commit barrier for run {self.run_id!r}: missing verified shard(s) {list(missing)}; "
                "publish_dir and cache_dir remain untouched."
            )

        receipts = self._reverify_all_staged()
        manifest_payload: dict[str, Any] = {
            "schema": COMMIT_BARRIER_SCHEMA,
            "run_id": self.run_id,
            "committed": True,
            "shards": [r.to_dict() for r in receipts],
        }
        manifest_bytes = (json.dumps(manifest_payload, indent=2, sort_keys=True) + "\n").encode("utf-8")

        self.publish_dir.parent.mkdir(parents=True, exist_ok=True)
        commit_tmp = Path(
            tempfile.mkdtemp(prefix=f".commit-{self.run_id}-", dir=str(self.publish_dir.parent))
        )
        try:
            for r in receipts:
                dest = commit_tmp / r.relative_path
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(r.staged_path, dest)
                if _file_sha256(dest) != r.sha256:
                    raise ShardCommitError(f"Post-copy checksum verification failed for shard {r.shard_id!r}")
                if r.index_relative_path is not None:
                    idx_src = self.staging_dir / r.index_relative_path
                    idx_dest = commit_tmp / r.index_relative_path
                    shutil.copyfile(idx_src, idx_dest)
                    if _file_sha256(idx_dest) != r.index_sha256:
                        raise ShardCommitError(f"Post-copy index checksum failed for shard {r.shard_id!r}")
            (commit_tmp / "commit_manifest.json").write_bytes(manifest_bytes)

            if not self.publish_dir.exists():
                commit_tmp.rename(self.publish_dir)
            else:
                # Publish directory already exists: atomically replace every file, manifest LAST.
                staged_replacements: list[tuple[Path, Path]] = []
                for r in receipts:
                    for rel in (r.relative_path, r.index_relative_path):
                        if rel is None:
                            continue
                        final_dest = self.publish_dir / rel
                        final_dest.parent.mkdir(parents=True, exist_ok=True)
                        tmp_dest = final_dest.with_name(f".{final_dest.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:6]}")
                        shutil.copyfile(commit_tmp / rel, tmp_dest)
                        staged_replacements.append((tmp_dest, final_dest))
                manifest_final = self.publish_dir / "commit_manifest.json"
                manifest_tmp = manifest_final.with_name(f".commit_manifest.json.tmp.{os.getpid()}.{uuid.uuid4().hex[:6]}")
                manifest_tmp.write_bytes(manifest_bytes)
                try:
                    for tmp_dest, final_dest in staged_replacements:
                        os.replace(tmp_dest, final_dest)
                    os.replace(manifest_tmp, manifest_final)
                except BaseException:
                    for tmp_dest, _ in staged_replacements:
                        tmp_dest.unlink(missing_ok=True)
                    manifest_tmp.unlink(missing_ok=True)
                    raise
                shutil.rmtree(commit_tmp, ignore_errors=True)
        except BaseException:
            if commit_tmp.exists():
                shutil.rmtree(commit_tmp, ignore_errors=True)
            raise

        cache_entry_str: str | None = None
        if self.cache_dir is not None:
            cache_key = hashlib.sha256(manifest_bytes).hexdigest()
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            entry_dir = self.cache_dir / cache_key
            if not entry_dir.exists():
                cache_tmp = Path(tempfile.mkdtemp(prefix=f".cache-{self.run_id}-", dir=str(self.cache_dir)))
                try:
                    for r in receipts:
                        for rel in (r.relative_path, r.index_relative_path):
                            if rel is None:
                                continue
                            dest = cache_tmp / rel
                            dest.parent.mkdir(parents=True, exist_ok=True)
                            shutil.copyfile(self.publish_dir / rel, dest)
                    (cache_tmp / "commit_manifest.json").write_bytes(manifest_bytes)
                    try:
                        cache_tmp.rename(entry_dir)
                    except OSError:
                        # Competing publisher won atomically; keep existing immutable entry.
                        pass
                finally:
                    if cache_tmp.exists():
                        shutil.rmtree(cache_tmp, ignore_errors=True)
            cache_entry_str = str(entry_dir)

        self._committed = True
        return CommitBarrierResult(
            run_id=self.run_id,
            committed=True,
            published_dir=str(self.publish_dir),
            manifest_path=str(self.publish_dir / "commit_manifest.json"),
            shards=tuple(receipts),
            quarantined_shards=tuple(sorted(self._quarantined)),
            cache_entry_dir=cache_entry_str,
        )


# Alias for concise callers.
CommitBarrier = ShardCommitBarrier


# ---------------------------------------------------------------------------
# BAI-guided BGZF byte-range BAM slicing
# ---------------------------------------------------------------------------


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
    if len(data) < 8 or data[:4] != _BAI_MAGIC:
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


def _read_bgzf_block(read_at: Callable[[int, int], bytes], offset: int, file_size: int) -> tuple[int, bytes]:
    """Read and decompress one BGZF block at ``offset``, returning ``(bsize, raw_bytes)``."""
    probe = read_at(offset, min(65536, file_size - offset))
    bsize = bgzf_block_size(probe)
    block = probe[:bsize] if len(probe) >= bsize else read_at(offset, bsize)
    return bsize, zlib.decompress(block, 16 + zlib.MAX_WBITS)


def bam_header_info(read_at: Callable[[int, int], bytes], file_size: int) -> tuple[bytes, tuple[str, ...]]:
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
    regions: Sequence[tuple[str, int, int]],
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
    read_at: Callable[[int, int], bytes],
    file_size: int,
    bai_bytes: bytes,
    regions: Sequence[tuple[str, int, int]],
    output_bam: str | Path,
    *,
    chunk_bytes: int = 8 << 20,
) -> dict[str, int]:
    """Fetch only BAI-indexed virtual-offset ranges for ``regions`` into a valid local BAM.

    Writes atomically via a temporary file and commits only after the closed
    BGZF EOF block is written so callers never observe a truncated BAM.
    """
    header_raw, contigs = bam_header_info(read_at, file_size)
    v_ranges = bai_virtual_ranges(bai_bytes, contigs, regions)

    target = Path(output_bam)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_target = target.with_name(f".{target.name}.part.{os.getpid()}.{uuid.uuid4().hex[:8]}")
    fetched_bytes = len(header_raw)
    try:
        with tmp_target.open("wb") as out:
            out.write(_bgzf_compress(header_raw))
            for v_beg, v_end in v_ranges:
                coff_beg, uoff_beg = v_beg >> 16, v_beg & 0xFFFF
                coff_end, uoff_end = v_end >> 16, v_end & 0xFFFF
                if coff_beg == coff_end:
                    bsize, raw = _read_bgzf_block(read_at, coff_beg, file_size)
                    fetched_bytes += bsize
                    out.write(_bgzf_compress(raw[uoff_beg:uoff_end]))
                    continue
                if uoff_beg:
                    bsize, raw = _read_bgzf_block(read_at, coff_beg, file_size)
                    fetched_bytes += bsize
                    out.write(_bgzf_compress(raw[uoff_beg:]))
                    interior_lo = coff_beg + bsize
                else:
                    interior_lo = coff_beg
                cursor = interior_lo
                while cursor < coff_end:
                    length = min(chunk_bytes, coff_end - cursor)
                    buf = read_at(cursor, length)
                    if len(buf) != length:
                        raise ValueError(f"Short read at offset {cursor}: expected {length}, got {len(buf)}")
                    out.write(buf)
                    fetched_bytes += length
                    cursor += length
                if uoff_end and coff_end < file_size:
                    bsize, raw = _read_bgzf_block(read_at, coff_end, file_size)
                    fetched_bytes += bsize
                    out.write(_bgzf_compress(raw[:uoff_end]))
            out.write(BGZF_EOF_BLOCK)
        os.replace(tmp_target, target)
    except BaseException:
        tmp_target.unlink(missing_ok=True)
        raise
    return {
        "source_bytes": file_size,
        "fetched_bytes": fetched_bytes,
        "ranges": len(v_ranges),
        "header_bytes": len(header_raw),
    }
