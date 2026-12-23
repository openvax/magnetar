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

"""Semantics-preserving cross-shard translocation recovery & lh3/minisv SV truth benchmarking (#102).

Solves the inter-chromosomal translocation gap in chromosome-sharded ``--pipeline-profile ultra``
mode without ever feeding ``SA:Z:``-only BAMs to ``Severus``:

1. **Design A — Semantics-Preserving Cross-Shard Breakpoint-Window Sidecar:**
   - :func:`discover_cross_shard_breakend_windows` scans local haplotagged ``tumor.ht.bam`` for
     ``SA:Z:`` mates outside the shard's chromosome set, clusters breakends with ``>= min_sa_reads``
     supporting reads, and pads each locus by ``±10 kb``.
   - :func:`extract_full_pileup_window_sidecar` enforces the ``severus_transloc_bnd`` subset
     safety contract (:mod:`magnetar.read_router`) and extracts **ALL haplotagged reads** (split
     ``SA`` reads AND non-split reference/spanning reads with exact ``HP``/``PS`` tags) overlapping
     those padded windows from both tumor and normal alignments.
   - :func:`merge_sharded_and_translocation_sv_vcfs` keeps ONLY cross-shard inter-chromosomal
     ``BND``/``TRA`` calls from the sidecar ``Severus`` run (preserving ``MATEID`` pairing, ``DV``,
     ``DR``, ``VAF``, and ``HP``) and merges them cleanly with intra-chromosomal/same-shard SVs.
2. **Design B — ``lh3/minisv`` Multi-Tier Command Builder & COLO829 SV Truth Benchmark:**
   - :func:`build_minisv_tier_commands` generates Tier 1 (GRCh38 PAF tee), Tier 2 (+ T2T-CHM13 +
     HPRC ``minigraph`` GAF), and Tier 3 (+ ``hifiasm`` diploid personal normal) commands.
   - :func:`benchmark_sv_vcf_against_truth` evaluates precision, recall, F1, and inter-chromosomal
     ``BND`` recall against a GRCh38 somatic SV truth VCF (e.g. Valle-Inclan / NYGC COLO829 truth).
"""

from __future__ import annotations

import gzip
import re
import shutil
import subprocess
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .read_router import (
    EmittedPartitionArtifact,
    GlobalAlignmentStats,
    compute_file_sha256,
    merge_genomic_intervals,
    validate_consumer_subset_input,
)

TRANSLOC_SIDECAR_SCHEMA = "magnetar.transloc_sidecar.v1"
SV_BENCHMARK_SCHEMA = "magnetar.sv_truth_benchmark.v1"

_BND_MATE_RE = re.compile(r"[\[\]]([^:\[\]]+):(\d+)[\[\]]")


@dataclass(frozen=True)
class CrossShardBreakendCluster:
    """Cluster of split reads supporting a cross-shard inter-chromosomal translocation locus."""

    chrom: str
    start: int
    end: int
    mate_chrom: str
    supporting_reads: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _iter_cross_shard_sa_hits(
    tumor_align: str | Path,
    shard_chroms: set[str],
    *,
    reference_fasta: str | Path | None = None,
    threads: int = 4,
) -> list[tuple[str, int, str]]:
    """Return deduplicated ``(chrom, pos0, mate_chrom)`` hits for primary & supplementary cross-shard ``SA:Z:`` reads.

    Excludes unmapped (``0x4``) and secondary (``0x100``) alignments while intentionally keeping
    supplementary (``0x800``) chimeric segments so BOTH the primary breakend shard and the
    supplementary mate breakend shard discover their respective ``±pad_bp`` windows.
    """
    cmd = ["samtools", "view", "-@", str(max(1, threads)), "-F", "0x104"]
    if reference_fasta:
        cmd.extend(["-T", str(reference_fasta)])
    cmd.append(str(tumor_align))

    hits: list[tuple[str, int, str]] = []
    seen_per_read: set[tuple[str, str, str]] = set()
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True, bufsize=1 << 20) as proc:
        assert proc.stdout is not None
        for line in proc.stdout:
            if "SA:Z:" not in line:
                continue
            fields = line.rstrip("\r\n").split("\t")
            if len(fields) < 12:
                continue
            qname = fields[0]
            chrom = fields[2]
            if chrom not in shard_chroms:
                continue
            pos0 = max(0, int(fields[3]) - 1)
            for tag in fields[11:]:
                if not tag.startswith("SA:Z:"):
                    continue
                for entry in tag[5:].split(";"):
                    if not entry:
                        continue
                    mate_chrom = entry.split(",", 1)[0]
                    if mate_chrom and mate_chrom != "*" and mate_chrom not in shard_chroms:
                        dedup_key = (qname, chrom, mate_chrom)
                        if dedup_key not in seen_per_read:
                            seen_per_read.add(dedup_key)
                            hits.append((chrom, pos0, mate_chrom))
        if proc.wait() != 0:
            raise RuntimeError(f"samtools view failed scanning cross-shard SA tags on {tumor_align}")
    return hits


def discover_cross_shard_breakend_windows(
    tumor_align: str | Path,
    shard_chroms: Sequence[str],
    *,
    min_sa_reads: int = 2,
    cluster_distance_bp: int = 5_000,
    pad_bp: int = 10_000,
    reference_fasta: str | Path | None = None,
    contig_lengths: Mapping[str, int] | None = None,
    threads: int = 4,
) -> tuple[tuple[CrossShardBreakendCluster, ...], tuple[tuple[str, int, int], ...]]:
    """Discover and pad cross-shard translocation candidate windows from a shard's haplotagged BAM/CRAM.

    Returns ``(clusters, merged_padded_intervals)``.
    """
    if min_sa_reads < 1:
        raise ValueError("min_sa_reads must be >= 1")
    shard_set = set(shard_chroms)
    raw_hits = _iter_cross_shard_sa_hits(
        tumor_align,
        shard_set,
        reference_fasta=reference_fasta,
        threads=threads,
    )
    if not raw_hits:
        return (), ()

    by_pair: dict[tuple[str, str], list[int]] = {}
    for chrom, pos0, mate_chrom in raw_hits:
        by_pair.setdefault((chrom, mate_chrom), []).append(pos0)

    clusters: list[CrossShardBreakendCluster] = []
    for (chrom, mate_chrom), positions in sorted(by_pair.items()):
        positions.sort()
        cur_s = cur_e = positions[0]
        cur_n = 1
        for p in positions[1:]:
            if p - cur_e <= cluster_distance_bp:
                cur_e = p
                cur_n += 1
            else:
                if cur_n >= min_sa_reads:
                    clusters.append(CrossShardBreakendCluster(chrom, cur_s, cur_e + 1, mate_chrom, cur_n))
                cur_s = cur_e = p
                cur_n = 1
        if cur_n >= min_sa_reads:
            clusters.append(CrossShardBreakendCluster(chrom, cur_s, cur_e + 1, mate_chrom, cur_n))

    raw_intervals = [(c.chrom, c.start, c.end) for c in clusters]
    padded = merge_genomic_intervals(raw_intervals, pad_bp=pad_bp, contig_lengths=contig_lengths)
    return tuple(clusters), padded


def extract_full_pileup_window_sidecar(
    align_path: str | Path,
    windows: Sequence[tuple[str, int, int]],
    out_align: str | Path,
    *,
    name: str = "transloc_sidecar",
    consumer: str = "severus_transloc_bnd",
    global_stats: GlobalAlignmentStats | str | Path,
    pad_bp: int = 10_000,
    post_hiphase: bool = True,
    reference_fasta: str | Path | None = None,
    threads: int = 4,
    regions_bed_out: str | Path | None = None,
) -> EmittedPartitionArtifact:
    """Extract ALL reads (split SA AND non-split spanning reads, preserving HP/PS) over padded windows.

    Strictly validates the downstream consumer contract via :func:`magnetar.read_router.validate_consumer_subset_input`
    before writing any BAM/CRAM sidecar.
    """
    validate_consumer_subset_input(
        consumer,
        input_kind="hard_locus_full_pileup",
        includes_spanning_reads=True,
        post_hiphase=post_hiphase,
        global_stats=global_stats,
        pad_bp=pad_bp,
    )
    out_p = Path(out_align)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    is_cram = out_p.suffix == ".cram"
    idx_p = Path(f"{out_p}.{'crai' if is_cram else 'bai'}")
    if is_cram and not reference_fasta:
        raise ValueError("CRAM sidecar extraction requires reference_fasta")

    with tempfile.TemporaryDirectory(prefix="magnetar-transloc-") as tmpdir:
        bed_p = Path(regions_bed_out) if regions_bed_out is not None else (Path(tmpdir) / "windows.bed")
        bed_p.parent.mkdir(parents=True, exist_ok=True)
        bed_p.write_text("".join(f"{c}\t{s}\t{e}\n" for c, s, e in windows), encoding="utf-8")

        if windows:
            cmd = ["samtools", "view", "-@", str(max(1, threads)), "--write-index", "-L", str(bed_p)]
            if is_cram:
                cmd.extend(["-O", "cram,version=3.1", "-T", str(reference_fasta)])
            else:
                cmd.extend(["-b", "-1"])
            cmd.extend(["-o", f"{out_p}##idx##{idx_p}", str(align_path)])
            subprocess.run(cmd, check=True)
        else:
            # Emit valid header-only empty sidecar BAM/CRAM when a shard has zero cross-shard breakends
            hdr_cmd = ["samtools", "view", "-H"]
            if reference_fasta:
                hdr_cmd.extend(["-T", str(reference_fasta)])
            hdr_cmd.append(str(align_path))
            hdr_text = subprocess.check_output(hdr_cmd, text=True)
            conv_cmd = ["samtools", "view", "--write-index"]
            if is_cram:
                conv_cmd.extend(["-O", "cram,version=3.1", "-T", str(reference_fasta)])
            else:
                conv_cmd.extend(["-b", "-1"])
            conv_cmd.extend(["-o", f"{out_p}##idx##{idx_p}", "-"])
            subprocess.run(conv_cmd, input=hdr_text, text=True, check=True)

        if not idx_p.is_file():
            subprocess.run(["samtools", "index", "-@", str(max(1, threads)), str(out_p)], check=True)
        subprocess.run(["samtools", "quickcheck", "-v", str(out_p)], check=True)

        cnt_cmd = ["samtools", "view", "-@", str(max(1, threads)), "-c"]
        if is_cram:
            cnt_cmd.extend(["-T", str(reference_fasta)])
        cnt_cmd.append(str(out_p))
        read_count = int(subprocess.check_output(cnt_cmd, text=True).strip())

    gstats_path = str(global_stats) if isinstance(global_stats, (str, Path)) else None
    return EmittedPartitionArtifact(
        name=name,
        path=str(out_p),
        input_kind="hard_locus_full_pileup",
        read_count=read_count,
        size_bytes=out_p.stat().st_size,
        sha256=compute_file_sha256(out_p),
        regions_bed=str(regions_bed_out) if regions_bed_out is not None else None,
        includes_spanning_reads=True,
        post_hiphase=post_hiphase,
        pad_bp=pad_bp,
        global_stats_path=gstats_path,
    )


def merge_translocation_sidecar_bams(
    sidecar_aligns: Sequence[str | Path],
    out_align: str | Path,
    *,
    reference_fasta: str | Path | None = None,
    threads: int = 4,
) -> tuple[Path, int]:
    """Merge per-shard translocation full-pileup sidecar BAMs/CRAMs into one indexed alignment.

    Returns ``(out_path, total_read_count)`` after ``samtools quickcheck -v`` verification.
    """
    valid_inputs = [str(Path(p)) for p in sidecar_aligns if Path(p).is_file()]
    if not valid_inputs:
        raise ValueError("merge_translocation_sidecar_bams requires at least one existing sidecar file")
    out_p = Path(out_align)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    is_cram = out_p.suffix == ".cram"
    idx_p = Path(f"{out_p}.{'crai' if is_cram else 'bai'}")
    if is_cram and not reference_fasta:
        raise ValueError("CRAM sidecar merge requires reference_fasta")

    if len(valid_inputs) == 1 and Path(valid_inputs[0]).suffix == out_p.suffix:
        shutil.copyfile(valid_inputs[0], out_p)
        subprocess.run(["samtools", "index", "-@", str(max(1, threads)), str(out_p)], check=True)
    else:
        cmd = ["samtools", "merge", "-f", "--write-index", "-@", str(max(1, threads))]
        if is_cram:
            cmd.extend(["-O", "cram,version=3.1", "--reference", str(reference_fasta)])
        else:
            cmd.extend(["-l", "1"])
        cmd.extend(["-o", f"{out_p}##idx##{idx_p}", *valid_inputs])
        subprocess.run(cmd, check=True)
        if not idx_p.is_file():
            subprocess.run(["samtools", "index", "-@", str(max(1, threads)), str(out_p)], check=True)

    subprocess.run(["samtools", "quickcheck", "-v", str(out_p)], check=True)
    cnt_cmd = ["samtools", "view", "-@", str(max(1, threads)), "-c"]
    if is_cram:
        cnt_cmd.extend(["-T", str(reference_fasta)])
    cnt_cmd.append(str(out_p))
    read_count = int(subprocess.check_output(cnt_cmd, text=True).strip())
    return out_p, read_count


def parse_sv_mate_chrom(chrom: str, alt: str, info: str) -> tuple[str | None, int | None]:
    """Extract mate ``(mate_chrom, mate_pos)`` from VCF ``BND`` ALT string or ``CHR2=/END=`` INFO."""
    m = _BND_MATE_RE.search(alt)
    if m:
        return m.group(1), int(m.group(2))
    chr2: str | None = None
    pos2: int | None = None
    for tok in info.split(";"):
        if tok.startswith("CHR2="):
            chr2 = tok.split("=", 1)[1].strip()
        elif tok.startswith("END="):
            val = tok.split("=", 1)[1].strip()
            if val.isdigit():
                pos2 = int(val)
            else:
                m_end = _BND_MATE_RE.search(val)
                if m_end:
                    chr2 = m_end.group(1)
                    pos2 = int(m_end.group(2))
    if chr2 and chr2 != chrom:
        return chr2, pos2
    return None, None


def is_cross_shard_interchromosomal_bnd(
    chrom: str,
    alt: str,
    info: str,
    shard_chrom_map: Mapping[str, str],
) -> bool:
    """Return ``True`` iff an SV record links two different chromosomes assigned to different shards."""
    mate_chrom, _ = parse_sv_mate_chrom(chrom, alt, info)
    if not mate_chrom or mate_chrom == chrom:
        return False
    s1 = shard_chrom_map.get(chrom)
    s2 = shard_chrom_map.get(mate_chrom)
    if s1 is None or s2 is None:
        return True
    return s1 != s2


def _open_vcf_text(path: Path):
    return gzip.open(path, "rt", encoding="utf-8", errors="replace") if path.suffix == ".gz" else path.open("r", encoding="utf-8", errors="replace")


def merge_sharded_and_translocation_sv_vcfs(
    shard_sv_vcfs: Sequence[str | Path],
    transloc_sv_vcf: str | Path | None,
    out_vcf: str | Path,
    *,
    shard_chrom_map: Mapping[str, str],
    pass_only: bool = True,
) -> dict[str, int]:
    """Merge intra-chromosomal/same-shard SVs with cross-shard inter-chromosomal BNDs from sidecar Severus.

    Preserves exact ``MATEID``, ``DV``, ``DR``, ``VAF``, and ``HP`` tags and verifies mate-pair integrity.
    """
    header_lines: list[str] = []
    chrom_header: str | None = None
    contig_order: dict[str, int] = {}
    intra_records: list[tuple[str, int, str]] = []
    cross_records: list[tuple[str, int, str]] = []
    seen_keys: set[tuple[str, int, str, str]] = set()
    cross_ids: set[str] = set()
    cross_mate_ids: list[str] = []

    def _collect_header(vcf_p: Path) -> None:
        nonlocal chrom_header
        if header_lines:
            return
        with _open_vcf_text(vcf_p) as fh:
            for line in fh:
                if line.startswith("##"):
                    header_lines.append(line)
                    if line.startswith("##contig=<ID="):
                        cid = line.split("ID=", 1)[1].split(",", 1)[0].split(">", 1)[0]
                        contig_order.setdefault(cid, len(contig_order))
                elif line.startswith("#CHROM"):
                    chrom_header = line
                    break

    for p_raw in shard_sv_vcfs:
        p = Path(p_raw)
        if not p.is_file():
            continue
        _collect_header(p)
        with _open_vcf_text(p) as fh:
            for line in fh:
                if not line or line.startswith("#"):
                    continue
                cols = line.rstrip("\r\n").split("\t")
                if len(cols) < 8:
                    continue
                if pass_only and cols[6] not in ("PASS", "."):
                    continue
                chrom, pos_s, vid, _, alt = cols[:5]
                pos = int(pos_s)
                key = (chrom, pos, vid, alt)
                if key in seen_keys:
                    continue
                seen_keys.add(key)
                intra_records.append((chrom, pos, line if line.endswith("\n") else line + "\n"))

    if transloc_sv_vcf and Path(transloc_sv_vcf).is_file():
        tp = Path(transloc_sv_vcf)
        _collect_header(tp)
        with _open_vcf_text(tp) as fh:
            for line in fh:
                if not line or line.startswith("#"):
                    continue
                cols = line.rstrip("\r\n").split("\t")
                if len(cols) < 8:
                    continue
                if pass_only and cols[6] not in ("PASS", "."):
                    continue
                chrom, pos_s, vid, _, alt, _, _, info = cols[:8]
                if not is_cross_shard_interchromosomal_bnd(chrom, alt, info, shard_chrom_map):
                    continue
                pos = int(pos_s)
                key = (chrom, pos, vid, alt)
                if key in seen_keys:
                    continue
                seen_keys.add(key)
                cross_ids.add(vid)
                for tok in info.split(";"):
                    if tok.startswith(("MATEID=", "MATE_ID=")):
                        cross_mate_ids.append(tok.split("=", 1)[1].strip())
                cross_records.append((chrom, pos, line if line.endswith("\n") else line + "\n"))

    all_recs = intra_records + cross_records
    all_recs.sort(key=lambda r: (contig_order.get(r[0], 10_000), r[0], r[1], r[2]))

    out_p = Path(out_vcf)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    header_text = "".join(header_lines) + (chrom_header or "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n")
    body_text = "".join(r[2] for r in all_recs)

    if out_p.suffix == ".gz":
        bgzip_bin = shutil.which("bgzip")
        tabix_bin = shutil.which("tabix")
        if bgzip_bin:
            plain_tmp = out_p.with_suffix("")
            plain_tmp.write_text(header_text + body_text, encoding="utf-8")
            try:
                with out_p.open("wb") as dst:
                    subprocess.run([bgzip_bin, "-c", str(plain_tmp)], stdout=dst, check=True)
            finally:
                plain_tmp.unlink(missing_ok=True)
            if tabix_bin:
                subprocess.run([tabix_bin, "-f", "-p", "vcf", str(out_p)], check=True)
        else:
            with gzip.open(out_p, "wt", encoding="utf-8") as gz:
                gz.write(header_text + body_text)
    else:
        out_p.write_text(header_text + body_text, encoding="utf-8")

    intact_mates = sum(1 for mid in cross_mate_ids if mid in cross_ids)
    return {
        "intra_and_same_shard_records": len(intra_records),
        "cross_shard_bnd_records": len(cross_records),
        "total_merged_records": len(all_recs),
        "cross_shard_mate_refs": len(cross_mate_ids),
        "mate_pairs_intact": intact_mates // 2,
    }


# ---------------------------------------------------------------------------
# Design B — lh3/minisv Tier 1/2/3 Command Plans & COLO829 SV Truth Benchmark
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MinisvTierPlan:
    """Command plan for one ``lh3/minisv`` multi-reference tier (Tier 1, 2, or 3)."""

    tier: int
    description: str
    requires_hifiasm: bool
    requires_pangenome: bool
    commands: tuple[tuple[str, ...], ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "tier": self.tier,
            "description": self.description,
            "requires_hifiasm": self.requires_hifiasm,
            "requires_pangenome": self.requires_pangenome,
            "commands": [list(c) for c in self.commands],
        }


def build_minisv_tier_commands(
    tier: int,
    *,
    tumor_grch38_paf: str | Path,
    normal_grch38_paf: str | Path,
    out_prefix: str | Path,
    tumor_chm13_paf: str | Path | None = None,
    normal_chm13_paf: str | Path | None = None,
    tumor_pangenome_gaf: str | Path | None = None,
    normal_pangenome_gaf: str | Path | None = None,
    tumor_self_paf: str | Path | None = None,
    normal_self_paf: str | Path | None = None,
    min_count: int = 3,
    minisv_js: str = "minisv.js",
) -> MinisvTierPlan:
    """Construct ``k8 minisv.js`` commands for Tier 1 (GRCh38), Tier 2 (+CHM13+HPRC GAF), or Tier 3 (+hifiasm)."""
    if tier not in (1, 2, 3):
        raise ValueError(f"Unsupported minisv tier {tier!r}; expected 1, 2, or 3")
    pref = str(out_prefix)
    t_rsv = f"{pref}.tumor.rsv"
    n_rsv = f"{pref}.normal.rsv"
    out_vcf = f"{pref}.minisv.tier{tier}.vcf"

    if tier == 1:
        t_extract = ("k8", minisv_js, "extract", str(tumor_grch38_paf))
        n_extract = ("k8", minisv_js, "extract", str(normal_grch38_paf))
        desc = "Tier 1: paired GRCh38 minimap2 --ds PAF tee (~30-60s call time)"
    elif tier == 2:
        if not (tumor_chm13_paf and normal_chm13_paf and tumor_pangenome_gaf and normal_pangenome_gaf):
            raise ValueError("Tier 2 requires tumor/normal CHM13 PAF and HPRC minigraph GAF inputs")
        t_extract = ("k8", minisv_js, "e", "-n", "tumor", str(tumor_grch38_paf), str(tumor_chm13_paf), str(tumor_pangenome_gaf))
        n_extract = ("k8", minisv_js, "e", "-n", "normal", str(normal_grch38_paf), str(normal_chm13_paf), str(normal_pangenome_gaf))
        desc = "Tier 2: GRCh38 + T2T-CHM13 + HPRC minigraph pangenome GAF (no hifiasm)"
    else:
        if not (
            tumor_chm13_paf and normal_chm13_paf and tumor_pangenome_gaf and normal_pangenome_gaf
            and tumor_self_paf and normal_self_paf
        ):
            raise ValueError("Tier 3 requires GRCh38, CHM13, HPRC GAF, and personal hifiasm self PAF inputs")
        t_extract = (
            "k8", minisv_js, "e", "-n", "tumor",
            str(tumor_grch38_paf), str(tumor_chm13_paf), str(tumor_pangenome_gaf), str(tumor_self_paf),
        )
        n_extract = (
            "k8", minisv_js, "e", "-n", "normal",
            str(normal_grch38_paf), str(normal_chm13_paf), str(normal_pangenome_gaf), str(normal_self_paf),
        )
        desc = "Tier 3: full Qin, Heinz & Li recipe (GRCh38 + CHM13 + HPRC GAF + diploid hifiasm personal normal)"

    call_cmd = (
        "k8",
        minisv_js,
        "call",
        "-c",
        str(min_count),
        "-o",
        out_vcf,
        t_rsv,
        n_rsv,
    )
    return MinisvTierPlan(
        tier=tier,
        description=desc,
        requires_hifiasm=(tier == 3),
        requires_pangenome=(tier >= 2),
        commands=(t_extract, n_extract, call_cmd),
    )


@dataclass(frozen=True)
class _ParsedSvEvent:
    chrom1: str
    pos1: int
    svtype: str
    chrom2: str
    pos2: int
    is_interchromosomal: bool
    orientation: str | None = None
    svlen: int | None = None

    @property
    def sort_key(self) -> tuple[str, int, str, int, str, str, int]:
        return (
            self.chrom1,
            self.pos1,
            self.chrom2,
            self.pos2,
            self.svtype,
            self.orientation or "",
            self.svlen or 0,
        )


def _norm_sv_chrom(chrom: str) -> str:
    """Normalize GRCh38/GRCh37 chromosome names (``1`` <-> ``chr1``, ``X`` <-> ``chrX``, ``MT`` <-> ``chrM``)."""
    c = chrom.strip()
    if c in ("MT", "chrMT"):
        return "chrM"
    if c.startswith("chr"):
        return c
    if c in ("X", "Y", "M") or c.isdigit():
        return f"chr{c}"
    return c


def _canonical_svtype(raw: str, alt: str) -> str:
    """Normalize SVTYPE tokens (e.g. ``DUP:TANDEM`` -> ``DUP``, ``INV_LIKE`` -> ``INV``, ``TRA`` -> ``BND``)."""
    tok = raw.strip().upper()
    if not tok or tok == "SV":
        au = alt.strip().upper()
        if au.startswith("<") and au.endswith(">"):
            tok = au[1:-1]
        elif "[" in au or "]" in au:
            tok = "BND"
    if tok.startswith("DEL"):
        return "DEL"
    if tok.startswith("DUP"):
        return "DUP"
    if tok.startswith("INS"):
        return "INS"
    if tok.startswith("INV"):
        return "INV"
    if tok in ("BND", "TRA") or tok.startswith("BND:"):
        return "BND"
    if tok.startswith("CNV"):
        return "CNV"
    return tok or "SV"


def _parse_bnd_orientation(alt: str) -> str | None:
    """Parse VCF 4.2 breakend orientation as ``(local_strand, mate_strand)`` (``+-``, ``++``, ``-+``, ``--``)."""
    s = alt.strip()
    if "[" in s:
        if s.startswith("["):
            return "--"
        if s.endswith("["):
            return "+-"
    if "]" in s:
        if s.startswith("]"):
            return "-+"
        if s.endswith("]"):
            return "++"
    return None


def _swap_bnd_orientation(orient: str | None) -> str | None:
    if orient is None or len(orient) != 2:
        return orient
    return orient[1] + orient[0]


def _parse_svlen(info: str, ref: str, alt: str, pos1: int, pos2: int, svtype: str) -> int | None:
    for tok in info.split(";"):
        if tok.startswith("SVLEN="):
            raw = tok.split("=", 1)[1].split(",")[0].strip()
            try:
                val = abs(int(float(raw)))
                if val > 0:
                    return val
            except ValueError:
                pass
    if svtype != "BND" and not alt.startswith("<") and "[" not in alt and "]" not in alt:
        diff = abs(len(alt) - len(ref))
        if diff > 0:
            return diff
    if svtype not in ("BND", "INS") and pos2 > pos1:
        return pos2 - pos1
    return None


def _load_sv_events(vcf_path: str | Path, *, pass_only: bool = True) -> list[_ParsedSvEvent]:
    events: list[_ParsedSvEvent] = []
    seen_pairs: set[tuple[str, int, str, int, str, str]] = set()
    p = Path(vcf_path)
    with _open_vcf_text(p) as fh:
        for line in fh:
            if not line or line.startswith("#"):
                continue
            cols = line.rstrip("\r\n").split("\t")
            if len(cols) < 8:
                continue
            if pass_only and cols[6] not in ("PASS", "."):
                continue
            chrom = _norm_sv_chrom(cols[0])
            pos = int(cols[1])
            ref = cols[3]
            alt = cols[4]
            info = cols[7]
            raw_svtype = "SV"
            end_pos: int | None = None
            for tok in info.split(";"):
                if tok.startswith("SVTYPE="):
                    raw_svtype = tok.split("=", 1)[1].upper()
                elif tok.startswith("END="):
                    val = tok.split("=", 1)[1]
                    if val.isdigit():
                        end_pos = int(val)
            svtype = _canonical_svtype(raw_svtype, alt)
            orient = _parse_bnd_orientation(alt)
            mate_c_raw, mate_p = parse_sv_mate_chrom(cols[0], alt, info)
            mate_c = _norm_sv_chrom(mate_c_raw) if mate_c_raw else None
            if mate_c and mate_c != chrom:
                c1, p1, c2, p2 = chrom, pos, mate_c, mate_p or 0
                canon_orient = orient
                if (c2, p2) < (c1, p1):
                    c1, p1, c2, p2 = c2, p2, c1, p1
                    canon_orient = _swap_bnd_orientation(orient)
                # Deduplicate reciprocal mate BND records into one canonical inter-chromosomal event
                key = (c1, p1 // 50, c2, p2 // 50, "BND", canon_orient or "")
                if key in seen_pairs:
                    continue
                seen_pairs.add(key)
                events.append(_ParsedSvEvent(c1, p1, "BND", c2, p2, True, orientation=canon_orient, svlen=None))
            else:
                if end_pos is None and mate_c == chrom and mate_p is not None:
                    if pos <= mate_p:
                        p1, p2_ord, canon_orient = pos, mate_p, orient
                    else:
                        p1, p2_ord, canon_orient = mate_p, pos, _swap_bnd_orientation(orient)
                else:
                    p2_raw = end_pos if end_pos is not None else pos
                    p1, p2_ord = (pos, p2_raw) if pos <= p2_raw else (p2_raw, pos)
                    canon_orient = orient
                svlen = _parse_svlen(info, ref, alt, p1, p2_ord, svtype)
                key = (chrom, p1 // 50, chrom, p2_ord // 50, svtype, canon_orient or "")
                if key in seen_pairs:
                    continue
                seen_pairs.add(key)
                events.append(_ParsedSvEvent(chrom, p1, svtype, chrom, p2_ord, False, orientation=canon_orient, svlen=svlen))
    return events


@dataclass(frozen=True)
class SvTruthBenchmarkResult:
    """Head-to-head SV precision, recall, F1, and inter-chromosomal BND recovery report."""

    schema: str
    method_name: str
    breakpoint_slop_bp: int
    truth_total: int
    called_total: int
    tp: int
    fp: int
    fn: int
    precision: float | None
    recall: float | None
    f1: float | None
    truth_interchr_bnd: int
    called_interchr_bnd: int
    tp_interchr_bnd: int
    interchr_bnd_recall: float | None
    interchr_bnd_precision: float | None
    evaluable: bool = True
    unevaluable_reason: str | None = None
    interchr_bnd_evaluable: bool = True
    coordinate_only_tp: int = 0
    coordinate_only_f1: float | None = None
    wall_seconds: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _sv_types_compatible(a: _ParsedSvEvent, b: _ParsedSvEvent) -> bool:
    """Require matching SV class and compatible breakend orientation (never match DEL vs DUP)."""
    if a.is_interchromosomal != b.is_interchromosomal:
        return False
    if a.is_interchromosomal:
        return not (a.orientation and b.orientation and a.orientation != b.orientation)
    if a.svtype == b.svtype:
        return not (a.svtype == "BND" and a.orientation and b.orientation and a.orientation != b.orientation)
    # Allow explicit intra-chromosomal BND <-> canonical class match ONLY when orientation agrees.
    bnd_class_orient = {"DEL": ("+-",), "DUP": ("-+",), "INV": ("++", "--")}
    if a.svtype == "BND" and b.svtype in bnd_class_orient:
        return a.orientation in bnd_class_orient[b.svtype]
    if b.svtype == "BND" and a.svtype in bnd_class_orient:
        return b.orientation in bnd_class_orient[a.svtype]
    return False


def _sv_coords_match(a: _ParsedSvEvent, b: _ParsedSvEvent, slop: int) -> bool:
    if a.is_interchromosomal != b.is_interchromosomal:
        return False
    if a.is_interchromosomal:
        return (
            a.chrom1 == b.chrom1
            and a.chrom2 == b.chrom2
            and abs(a.pos1 - b.pos1) <= slop
            and abs(a.pos2 - b.pos2) <= slop
        )
    return a.chrom1 == b.chrom1 and abs(a.pos1 - b.pos1) <= slop and abs(a.pos2 - b.pos2) <= slop


def _sv_events_match(a: _ParsedSvEvent, b: _ParsedSvEvent, slop: int, *, min_size_ratio: float = 0.5) -> bool:
    if not _sv_coords_match(a, b, slop):
        return False
    if not _sv_types_compatible(a, b):
        return False
    if not a.is_interchromosomal and a.svlen and b.svlen:
        lo, hi = (a.svlen, b.svlen) if a.svlen <= b.svlen else (b.svlen, a.svlen)
        if (hi - lo) > slop and (lo / hi) < min_size_ratio:
            return False
    return True


def _deterministic_one_to_one_match(
    called: Sequence[_ParsedSvEvent],
    truth: Sequence[_ParsedSvEvent],
    *,
    slop: int,
    require_type_and_size: bool = True,
    min_size_ratio: float = 0.5,
) -> tuple[set[int], set[int]]:
    """Order-independent minimum-distance one-to-one bipartite assignment."""
    candidates: list[tuple[int, int, tuple, tuple, int, int]] = []
    for ci, c_ev in enumerate(called):
        for ti, t_ev in enumerate(truth):
            ok = (
                _sv_events_match(c_ev, t_ev, slop, min_size_ratio=min_size_ratio)
                if require_type_and_size
                else _sv_coords_match(c_ev, t_ev, slop)
            )
            if not ok:
                continue
            dist = abs(c_ev.pos1 - t_ev.pos1) + abs(c_ev.pos2 - t_ev.pos2)
            sdiff = abs((c_ev.svlen or 0) - (t_ev.svlen or 0))
            candidates.append((dist, sdiff, c_ev.sort_key, t_ev.sort_key, ci, ti))
    candidates.sort(key=lambda item: (item[0], item[1], item[2], item[3]))
    matched_called: set[int] = set()
    matched_truth: set[int] = set()
    for _, _, _, _, ci, ti in candidates:
        if ci in matched_called or ti in matched_truth:
            continue
        matched_called.add(ci)
        matched_truth.add(ti)
    return matched_called, matched_truth


def benchmark_sv_vcf_against_truth(
    called_vcf: str | Path,
    truth_vcf: str | Path,
    *,
    method_name: str,
    breakpoint_slop_bp: int = 500,
    min_size_ratio: float = 0.5,
    wall_seconds: float | None = None,
) -> SvTruthBenchmarkResult:
    """Benchmark an SV callset against a somatic SV truth VCF with class, orientation, and size checks."""
    called = _load_sv_events(called_vcf, pass_only=True)
    truth = _load_sv_events(truth_vcf, pass_only=True)

    matched_called, matched_truth = _deterministic_one_to_one_match(
        called, truth, slop=breakpoint_slop_bp, require_type_and_size=True, min_size_ratio=min_size_ratio,
    )
    _, coord_matched_truth = _deterministic_one_to_one_match(
        called, truth, slop=breakpoint_slop_bp, require_type_and_size=False,
    )

    tp = len(matched_truth)
    fp = len(called) - len(matched_called)
    fn = len(truth) - tp

    evaluable = True
    unevaluable_reason: str | None = None
    if not called and not truth:
        evaluable = False
        unevaluable_reason = "empty_called_and_truth"
        prec: float | None = None
        rec: float | None = None
        f1: float | None = None
    elif not truth:
        evaluable = False
        unevaluable_reason = "empty_truth_set"
        prec = 0.0
        rec = None
        f1 = None
    elif not called:
        prec = None
        rec = 0.0
        f1 = 0.0
    else:
        prec = round(tp / len(called), 4)
        rec = round(tp / len(truth), 4)
        f1 = round((2 * prec * rec) / (prec + rec), 4) if (prec + rec) > 0 else 0.0

    coord_tp = len(coord_matched_truth)
    if called and truth:
        cp = coord_tp / len(called)
        cr = coord_tp / len(truth)
        coord_f1: float | None = round((2 * cp * cr) / (cp + cr), 4) if (cp + cr) > 0 else 0.0
    elif truth:
        coord_f1 = 0.0
    else:
        coord_f1 = None

    t_bnd = [i for i, e in enumerate(truth) if e.is_interchromosomal]
    c_bnd = [i for i, e in enumerate(called) if e.is_interchromosomal]
    tp_bnd = sum(1 for i in t_bnd if i in matched_truth)
    bnd_evaluable = bool(t_bnd)
    bnd_rec: float | None = round(tp_bnd / len(t_bnd), 4) if t_bnd else None
    bnd_prec: float | None = round(tp_bnd / len(c_bnd), 4) if c_bnd else (None if not t_bnd else 0.0)

    return SvTruthBenchmarkResult(
        schema=SV_BENCHMARK_SCHEMA,
        method_name=method_name,
        breakpoint_slop_bp=breakpoint_slop_bp,
        truth_total=len(truth),
        called_total=len(called),
        tp=tp,
        fp=fp,
        fn=fn,
        precision=prec,
        recall=rec,
        f1=f1,
        truth_interchr_bnd=len(t_bnd),
        called_interchr_bnd=len(c_bnd),
        tp_interchr_bnd=tp_bnd,
        interchr_bnd_recall=bnd_rec,
        interchr_bnd_precision=bnd_prec,
        evaluable=evaluable,
        unevaluable_reason=unevaluable_reason,
        interchr_bnd_evaluable=bnd_evaluable,
        coordinate_only_tp=coord_tp,
        coordinate_only_f1=coord_f1,
        wall_seconds=wall_seconds,
    )


def format_sv_benchmark_markdown_table(results: Sequence[SvTruthBenchmarkResult]) -> str:
    """Format a Markdown head-to-head SV truth benchmark table (Severus vs sharded+sidecar vs minisv)."""
    lines = [
        "| Method | TP | FP | FN | Precision | Recall | F1 | Inter-chr BND Recall | Wall Time |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        wt = f"{r.wall_seconds:.1f}s" if r.wall_seconds is not None else "n/a"
        p_s = f"{r.precision:.4f}" if r.precision is not None else "n/a"
        r_s = f"{r.recall:.4f}" if r.recall is not None else "n/a"
        f_s = f"{r.f1:.4f}" if r.f1 is not None else "n/a"
        bnd_s = (
            f"{r.interchr_bnd_recall:.4f} ({r.tp_interchr_bnd}/{r.truth_interchr_bnd})"
            if r.interchr_bnd_recall is not None
            else "n/a (0/0)"
        )
        lines.append(
            f"| {r.method_name} | {r.tp} | {r.fp} | {r.fn} | {p_s} | {r_s} | {f_s} | {bnd_s} | {wt} |"
        )
    return "\n".join(lines) + "\n"
