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

"""Compiled single-pass C99 + ``htslib`` BAM/CRAM scanner and columnar table exporter (#95, #99).

Replaces separate ``pysam.pileup``, ``samtools idxstats``, ``samtools mpileup``, and QC passes
with one streaming C99/``htslib`` scan over BAM or CRAM v3.0/v3.1 alignments, emitting:

- Fixed-size genomic depth + germline het-SNP minor-BAF bins (:class:`~magnetar.tumor_profiler.DepthBin`)
- Callable territory summary (``>=10x`` and ``>=20x`` bp)
- Multi-sample somatic SNV ref/alt counts (tumor DNA, normal DNA, tumor RNA)
- Sample identity / swap concordance across tumor, normal, and RNA
- Tumor-in-Normal (TiN) leakage estimation
- Sex karyotype (``XX`` / ``XY`` + somatic chrY loss detection) and GDC oncoviral/decoy contig hits
- Optional columnar Parquet export (when ``pyarrow`` is installed) alongside stdlib TSV/JSON
"""

from __future__ import annotations

import csv
import gzip
import importlib
import json
import shutil
import subprocess
import tempfile
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .io_architecture import build_native_htslib_binary, summarize_viral_decoy_hits
from .pyclone import (
    PyCloneVIMatrix,
    PyCloneVIMatrixRow,
    compute_matrix_sensitivity,
    normal_cn_for_contig,
)
from .tumor_profiler import CopyNumberLohResult, DepthBin

ALIGN_SCAN_SCHEMA = "magnetar.align_scan.v1"
NATIVE_SCANNER_SOURCE = Path(__file__).resolve().parent / "native" / "align_profile_scan.c"


@dataclass(frozen=True)
class SomaticSiteCounts:
    """Single-pass ref/alt allele counts at one somatic SNV across DNA and RNA."""

    chrom: str
    pos: int
    ref: str
    alt: str
    tumor_ref: int
    tumor_alt: int
    normal_ref: int = 0
    normal_alt: int = 0
    rna_ref: int = 0
    rna_alt: int = 0

    @property
    def tumor_depth(self) -> int:
        return self.tumor_ref + self.tumor_alt

    @property
    def tumor_vaf(self) -> float:
        dp = self.tumor_depth
        return round(self.tumor_alt / dp, 6) if dp > 0 else 0.0

    @property
    def normal_depth(self) -> int:
        return self.normal_ref + self.normal_alt

    @property
    def normal_vaf(self) -> float:
        dp = self.normal_depth
        return round(self.normal_alt / dp, 6) if dp > 0 else 0.0

    @property
    def rna_depth(self) -> int:
        return self.rna_ref + self.rna_alt

    @property
    def rna_vaf(self) -> float:
        dp = self.rna_depth
        return round(self.rna_alt / dp, 6) if dp > 0 else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            **asdict(self),
            "tumor_depth": self.tumor_depth,
            "tumor_vaf": self.tumor_vaf,
            "normal_depth": self.normal_depth,
            "normal_vaf": self.normal_vaf,
            "rna_depth": self.rna_depth,
            "rna_vaf": self.rna_vaf,
        }


@dataclass(frozen=True)
class SampleIdentityQC:
    """Cross-sample germline het-SNP identity concordance catching tumor/normal/RNA swaps."""

    tumor_normal_sites: int
    tumor_normal_matched: int
    tumor_normal_rate: float
    rna_normal_sites: int = 0
    rna_normal_matched: int = 0
    rna_normal_rate: float = 1.0
    rna_tumor_sites: int = 0
    rna_tumor_matched: int = 0
    rna_tumor_rate: float = 1.0
    swap_alert: bool = False
    alert_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class TumorInNormalQC:
    """Tumor-in-Normal (TiN) leakage estimate at clonal tumor somatic SNVs."""

    evaluated_clonal_snvs: int
    median_tin_fraction: float
    tin_alert: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class KaryotypeQC:
    """Sex chromosome depth ratio and somatic chrY-loss assessment."""

    tumor_chrx_depth: float
    tumor_chry_depth: float
    tumor_inferred_sex: str
    normal_chrx_depth: float | None = None
    normal_chry_depth: float | None = None
    normal_inferred_sex: str | None = None
    sex_discordant: bool = False
    somatic_chr_y_loss: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class AlignmentScanReport:
    """Complete output of one single-pass BAM/CRAM alignment profile scan."""

    schema: str
    io_mode: str
    bin_size_bp: int
    bins: tuple[DepthBin, ...]
    somatic_counts: tuple[SomaticSiteCounts, ...]
    evaluated_bp: int
    callable_bp_10x: int
    callable_bp_20x: int
    identity: SampleIdentityQC
    tumor_in_normal: TumorInNormalQC
    karyotype: KaryotypeQC
    tumor_oncoviruses: dict[str, int] = field(default_factory=dict)
    rna_oncoviruses: dict[str, int] = field(default_factory=dict)
    tumor_stats: dict[str, Any] = field(default_factory=dict)
    normal_stats: dict[str, Any] | None = None
    rna_stats: dict[str, Any] | None = None

    @property
    def callable_mb_10x(self) -> float:
        return round(self.callable_bp_10x / 1e6, 4)

    @property
    def callable_mb_20x(self) -> float:
        return round(self.callable_bp_20x / 1e6, 4)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "io_mode": self.io_mode,
            "bin_size_bp": self.bin_size_bp,
            "num_bins": len(self.bins),
            "num_somatic_sites": len(self.somatic_counts),
            "callable_territory": {
                "evaluated_bp": self.evaluated_bp,
                "callable_bp_10x": self.callable_bp_10x,
                "callable_bp_20x": self.callable_bp_20x,
                "callable_mb_10x": self.callable_mb_10x,
                "callable_mb_20x": self.callable_mb_20x,
            },
            "identity": self.identity.to_dict(),
            "tumor_in_normal": self.tumor_in_normal.to_dict(),
            "karyotype": self.karyotype.to_dict(),
            "tumor_oncoviruses": dict(self.tumor_oncoviruses),
            "rna_oncoviruses": dict(self.rna_oncoviruses),
            "tumor_stats": dict(self.tumor_stats),
            "normal_stats": dict(self.normal_stats) if self.normal_stats is not None else None,
            "rna_stats": dict(self.rna_stats) if self.rna_stats is not None else None,
            "bins": [asdict(b) for b in self.bins],
            "somatic_counts": [s.to_dict() for s in self.somatic_counts],
        }


def ensure_align_profile_scan(
    *,
    build_dir: str | Path | None = None,
    extra_prefixes: Sequence[str | Path] = (),
) -> Path | None:
    """Return path to compiled ``align_profile_scan`` binary (prebaked or built on-the-fly with ``htslib``)."""
    existing = shutil.which("align_profile_scan")
    if existing:
        return Path(existing)
    if not NATIVE_SCANNER_SOURCE.is_file():
        return None
    target_dir = Path(build_dir) if build_dir is not None else Path(tempfile.gettempdir()) / "magnetar-native"
    binary = target_dir / "align_profile_scan"
    if binary.is_file() and binary.stat().st_mtime >= NATIVE_SCANNER_SOURCE.stat().st_mtime:
        return binary
    try:
        built, _ = build_native_htslib_binary(
            NATIVE_SCANNER_SOURCE,
            binary,
            define_use_htslib=False,
            allow_pure_c_fallback=False,
            extra_prefixes=extra_prefixes,
        )
        return built
    except (OSError, RuntimeError, subprocess.SubprocessError):
        return None


def count_primary_reads_with_scanner(
    align_path: str | Path,
    *,
    reference_fasta: str | Path | None = None,
    threads: int = 4,
    scanner_bin: str | Path | None = None,
) -> dict[str, Any] | None:
    """Count primary reads and aligned bases per contig via compiled ``align_profile_scan`` C99+htslib.

    Returns parsed JSON dict (schema ``magnetar.primary_counts.v1``) or ``None`` if the
    native binary is unavailable or predates ``--count-primary-contigs``.
    """
    binary = Path(scanner_bin) if scanner_bin is not None else ensure_align_profile_scan()
    if binary is None or not binary.is_file():
        return None
    cmd = [
        str(binary),
        "--count-primary-contigs",
        str(align_path),
        "--threads",
        str(max(1, int(threads))),
        "--out",
        "-",
    ]
    if reference_fasta:
        cmd.extend(["--reference", str(reference_fasta)])
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0 or not proc.stdout.strip():
        return None
    try:
        payload = json.loads(proc.stdout)
    except json.JSONDecodeError:
        return None
    if not isinstance(payload, dict) or payload.get("schema") != "magnetar.primary_counts.v1":
        return None
    return payload


def extract_het_snps_tsv(
    germline_vcf: str | Path,
    out_tsv: str | Path,
    *,
    max_per_chrom: int = 2500,
    chroms: Sequence[str] | None = None,
) -> int:
    """Extract PASS heterozygous biallelic germline SNPs from VCF(.gz) to ``chrom pos1 ref alt`` TSV."""
    p = Path(germline_vcf)
    if not p.is_file():
        return 0
    allowed = set(chroms) if chroms is not None else None
    opener = gzip.open if p.suffix == ".gz" else open
    by_chrom: dict[str, list[tuple[int, str, str]]] = {}
    with opener(p, "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if not line or line.startswith("#"):
                continue
            cols = line.rstrip("\r\n").split("\t")
            if len(cols) < 10:
                continue
            chrom, pos_s, _, ref, alt, _, filt, _, fmt_s = cols[:9]
            if allowed is not None and chrom not in allowed:
                continue
            if filt not in ("PASS", "."):
                continue
            alt0 = alt.split(",")[0]
            if len(ref) != 1 or len(alt0) != 1:
                continue
            fmt = fmt_s.split(":")
            svals = cols[9].split(":")
            gt = svals[fmt.index("GT")] if "GT" in fmt and fmt.index("GT") < len(svals) else ""
            if gt not in ("0/1", "1/0", "0|1", "1|0"):
                continue
            by_chrom.setdefault(chrom, []).append((int(pos_s), ref.upper(), alt0.upper()))

    written = 0
    out_p = Path(out_tsv)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with out_p.open("w", encoding="utf-8") as dst:
        for chrom, pts in by_chrom.items():
            if len(pts) > max_per_chrom:
                step = max(1, len(pts) // max_per_chrom)
                pts = pts[::step]
            for pos1, ref_b, alt_b in pts:
                dst.write(f"{chrom}\t{pos1}\t{ref_b}\t{alt_b}\n")
                written += 1
    return written


def extract_somatic_snvs_tsv(
    somatic_vcf: str | Path,
    out_tsv: str | Path,
    *,
    max_snvs: int = 10_000,
    chroms: Sequence[str] | None = None,
) -> int:
    """Extract PASS somatic SNVs from VCF(.gz) to ``chrom pos1 ref alt`` TSV."""
    p = Path(somatic_vcf)
    if not p.is_file():
        return 0
    allowed = set(chroms) if chroms is not None else None
    opener = gzip.open if p.suffix == ".gz" else open
    written = 0
    out_p = Path(out_tsv)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    seen: set[tuple[str, int, str, str]] = set()
    with opener(p, "rt", encoding="utf-8", errors="replace") as fh, out_p.open("w", encoding="utf-8") as dst:
        for line in fh:
            if not line or line.startswith("#"):
                continue
            cols = line.rstrip("\r\n").split("\t")
            if len(cols) < 7:
                continue
            chrom, pos_s, _, ref, alt, _, filt = cols[:7]
            if allowed is not None and chrom not in allowed:
                continue
            if filt not in ("PASS", "."):
                continue
            alt0 = alt.split(",")[0].upper()
            ref_u = ref.upper()
            if len(ref_u) != 1 or len(alt0) != 1:
                continue
            key = (chrom, int(pos_s), ref_u, alt0)
            if key in seen:
                continue
            seen.add(key)
            dst.write(f"{chrom}\t{key[1]}\t{ref_u}\t{alt0}\n")
            written += 1
            if written >= max_snvs:
                break
    return written


def infer_sex_from_depth(chrx_depth: float, chry_depth: float, *, min_chrx_depth: float = 1.0) -> str:
    """Infer chromosomal sex (``XX``, ``XY``, or ``undetermined``) from chrX/chrY mean depth."""
    if chrx_depth < min_chrx_depth:
        return "undetermined"
    ratio = chry_depth / chrx_depth
    return "XY" if ratio >= 0.10 else "XX"


def parse_align_scan_json(
    source: str | Path | dict[str, Any],
    *,
    swap_concordance_threshold: float = 0.85,
    tin_alert_threshold: float = 0.02,
    viral_min_reads: int = 5,
) -> AlignmentScanReport:
    """Parse ``align_profile_scan`` JSON output into a typed :class:`AlignmentScanReport`."""
    doc = json.loads(Path(source).read_text(encoding="utf-8")) if isinstance(source, (str, Path)) else dict(source)
    bins = tuple(
        DepthBin(
            chrom=str(b["chrom"]),
            start=int(b["start"]),
            end=int(b["end"]),
            tumor_depth=float(b["tumor_depth"]),
            normal_depth=float(b["normal_depth"]),
            minor_baf=float(b["minor_baf"]) if b.get("minor_baf") is not None else None,
            n_het_snps=int(b.get("n_het_snps") or 0),
        )
        for b in doc.get("bins", ())
    )
    som_counts = tuple(
        SomaticSiteCounts(
            chrom=str(s["chrom"]),
            pos=int(s["pos"]),
            ref=str(s["ref"]),
            alt=str(s["alt"]),
            tumor_ref=int(s["tumor_ref"]),
            tumor_alt=int(s["tumor_alt"]),
            normal_ref=int(s.get("normal_ref") or 0),
            normal_alt=int(s.get("normal_alt") or 0),
            rna_ref=int(s.get("rna_ref") or 0),
            rna_alt=int(s.get("rna_alt") or 0),
        )
        for s in doc.get("somatic_counts", ())
    )
    ct = doc.get("callable_territory") or {}
    id_doc = doc.get("identity_concordance") or {}
    tn_sites = int(id_doc.get("tumor_normal_sites") or 0)
    raw_tn = id_doc.get("tumor_normal_rate")
    tn_rate = float(raw_tn) if raw_tn is not None else 1.0
    rn_sites = int(id_doc.get("rna_normal_sites") or 0)
    raw_rn = id_doc.get("rna_normal_rate")
    rn_rate = float(raw_rn) if raw_rn is not None else 1.0
    rt_sites = int(id_doc.get("rna_tumor_sites") or 0)
    raw_rt = id_doc.get("rna_tumor_rate")
    rt_rate = float(raw_rt) if raw_rt is not None else 1.0

    swap_reasons: list[str] = []
    if tn_sites >= 5 and tn_rate < swap_concordance_threshold:
        swap_reasons.append(f"tumor-normal concordance {tn_rate:.3f} < {swap_concordance_threshold}")
    if rn_sites >= 5 and rn_rate < swap_concordance_threshold:
        swap_reasons.append(f"rna-normal concordance {rn_rate:.3f} < {swap_concordance_threshold}")
    if rt_sites >= 5 and rt_rate < swap_concordance_threshold:
        swap_reasons.append(f"rna-tumor concordance {rt_rate:.3f} < {swap_concordance_threshold}")

    identity = SampleIdentityQC(
        tumor_normal_sites=tn_sites,
        tumor_normal_matched=int(id_doc.get("tumor_normal_matched") or 0),
        tumor_normal_rate=round(tn_rate, 6),
        rna_normal_sites=rn_sites,
        rna_normal_matched=int(id_doc.get("rna_normal_matched") or 0),
        rna_normal_rate=round(rn_rate, 6),
        rna_tumor_sites=rt_sites,
        rna_tumor_matched=int(id_doc.get("rna_tumor_matched") or 0),
        rna_tumor_rate=round(rt_rate, 6),
        swap_alert=bool(swap_reasons),
        alert_reason="; ".join(swap_reasons) if swap_reasons else None,
    )

    tin_doc = doc.get("tumor_in_normal") or {}
    tin_n = int(tin_doc.get("evaluated_clonal_snvs") or 0)
    tin_frac = float(tin_doc.get("median_tin_fraction") or 0.0)
    tin = TumorInNormalQC(
        evaluated_clonal_snvs=tin_n,
        median_tin_fraction=round(tin_frac, 6),
        tin_alert=(tin_n >= 3 and tin_frac >= tin_alert_threshold),
    )

    t_stats = dict(doc.get("tumor_stats") or {})
    n_stats = dict(doc["normal_stats"]) if doc.get("normal_stats") is not None else None
    r_stats = dict(doc["rna_stats"]) if doc.get("rna_stats") is not None else None

    t_x = float(t_stats.get("chrX_mean_depth") or 0.0)
    t_y = float(t_stats.get("chrY_mean_depth") or 0.0)
    t_sex = infer_sex_from_depth(t_x, t_y)
    n_x = float(n_stats.get("chrX_mean_depth") or 0.0) if n_stats is not None else None
    n_y = float(n_stats.get("chrY_mean_depth") or 0.0) if n_stats is not None else None
    n_sex = infer_sex_from_depth(n_x, n_y) if (n_x is not None and n_y is not None) else None
    somatic_y_loss = (n_sex == "XY" and t_sex == "XX")
    sex_discordant = (n_sex is not None and n_sex != "undetermined" and t_sex != "undetermined" and n_sex != t_sex and not somatic_y_loss)

    karyotype = KaryotypeQC(
        tumor_chrx_depth=round(t_x, 4),
        tumor_chry_depth=round(t_y, 4),
        tumor_inferred_sex=t_sex,
        normal_chrx_depth=round(n_x, 4) if n_x is not None else None,
        normal_chry_depth=round(n_y, 4) if n_y is not None else None,
        normal_inferred_sex=n_sex,
        sex_discordant=sex_discordant,
        somatic_chr_y_loss=somatic_y_loss,
    )

    t_viral = summarize_viral_decoy_hits(t_stats.get("viral_decoy_hits") or {}, min_reads=viral_min_reads)
    r_viral = summarize_viral_decoy_hits((r_stats or {}).get("viral_decoy_hits") or {}, min_reads=viral_min_reads)

    return AlignmentScanReport(
        schema=str(doc.get("schema") or ALIGN_SCAN_SCHEMA),
        io_mode=str(doc.get("io_mode") or "htslib"),
        bin_size_bp=int(doc.get("bin_size_bp") or 1_000_000),
        bins=bins,
        somatic_counts=som_counts,
        evaluated_bp=int(ct.get("evaluated_bp") or 0),
        callable_bp_10x=int(ct.get("callable_bp_10x") or 0),
        callable_bp_20x=int(ct.get("callable_bp_20x") or 0),
        identity=identity,
        tumor_in_normal=tin,
        karyotype=karyotype,
        tumor_oncoviruses=t_viral,
        rna_oncoviruses=r_viral,
        tumor_stats=t_stats,
        normal_stats=n_stats,
        rna_stats=r_stats,
    )


def scan_alignments_single_pass(
    tumor_align: str | Path,
    *,
    normal_align: str | Path | None = None,
    rna_align: str | Path | None = None,
    reference_fasta: str | Path | None = None,
    phased_germline_vcf: str | Path | None = None,
    somatic_vcf: str | Path | None = None,
    het_snps_tsv: str | Path | None = None,
    somatic_snvs_tsv: str | Path | None = None,
    bin_size_bp: int = 1_000_000,
    chroms: Sequence[str] | None = None,
    threads: int = 4,
    output_json: str | Path | None = None,
    parquet_dir: str | Path | None = None,
    scanner_binary: str | Path | None = None,
) -> AlignmentScanReport:
    """Run compiled C99+``htslib`` single-pass profiling on BAM or CRAM alignments.

    Parameters
    ----------
    tumor_align : str or Path
        Tumor BAM or CRAM alignment path.
    normal_align : str or Path, optional
        Matched normal BAM or CRAM alignment path.
    rna_align : str or Path, optional
        Matched RNA BAM or CRAM alignment path for swap QC and mutant RNA read counts.
    reference_fasta : str or Path, optional
        Reference FASTA (required for CRAM inputs; optional for BAM).
    phased_germline_vcf : str or Path, optional
        Germline VCF(.gz) used to extract het-SNPs for per-bin BAF and identity concordance.
    somatic_vcf : str or Path, optional
        Somatic VCF(.gz) used to count tumor/normal/RNA ref+alt alleles and TiN leakage.
    bin_size_bp : int
        Genomic depth/BAF window size in bp (default ``1_000_000``).
    chroms : Sequence[str], optional
        Restrict bin emission to these chromosomes (e.g. for per-shard execution).
    threads : int
        ``htslib`` BGZF/CRAM decompression threads (default ``4``).
    output_json : str or Path, optional
        Persist raw scanner JSON report to this path.
    parquet_dir : str or Path, optional
        If provided and ``pyarrow`` is installed, also emit columnar ``depth_bins.parquet``
        and ``somatic_counts.parquet`` tables into this directory.

    Returns
    -------
    AlignmentScanReport
        Parsed depth bins, somatic allele counts, callable territory, identity/TiN/karyotype QC,
        and viral contig summary.
    """
    binary = Path(scanner_binary) if scanner_binary is not None else ensure_align_profile_scan()
    if binary is None or not binary.is_file():
        raise RuntimeError("align_profile_scan binary could not be located or compiled (requires C compiler + htslib)")

    with tempfile.TemporaryDirectory(prefix="magnetar-scan-") as tmpdir:
        tmp = Path(tmpdir)
        het_path: Path | None = Path(het_snps_tsv) if het_snps_tsv else None
        if het_path is None and phased_germline_vcf and Path(phased_germline_vcf).is_file():
            candidate = tmp / "het_snps.tsv"
            if extract_het_snps_tsv(phased_germline_vcf, candidate, chroms=chroms) > 0:
                het_path = candidate

        som_path: Path | None = Path(somatic_snvs_tsv) if somatic_snvs_tsv else None
        if som_path is None and somatic_vcf and Path(somatic_vcf).is_file():
            candidate = tmp / "somatic_snvs.tsv"
            if extract_somatic_snvs_tsv(somatic_vcf, candidate, chroms=chroms) > 0:
                som_path = candidate

        out_p = Path(output_json) if output_json is not None else (tmp / "align_scan.json")
        out_p.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            str(binary),
            "--tumor",
            str(tumor_align),
            "--bin-size",
            str(bin_size_bp),
            "--threads",
            str(max(1, threads)),
            "--out",
            str(out_p),
        ]
        if normal_align:
            cmd.extend(["--normal", str(normal_align)])
        if rna_align:
            cmd.extend(["--rna", str(rna_align)])
        if reference_fasta:
            cmd.extend(["--reference", str(reference_fasta)])
        if het_path:
            cmd.extend(["--het-snps", str(het_path)])
        if som_path:
            cmd.extend(["--somatic-snvs", str(som_path)])
        if chroms:
            cmd.extend(["--chroms", ",".join(chroms)])
        subprocess.run(cmd, check=True)
        report = parse_align_scan_json(out_p)

    if parquet_dir is not None:
        write_scan_tables_parquet(report, parquet_dir)
    return report


def build_clonality_matrix_from_scan(
    scan: AlignmentScanReport,
    *,
    patient_id: str,
    sample_id: str,
    copy_number: CopyNumberLohResult,
    genome_build: str = "GRCh38",
    min_depth: int = 10,
) -> PyCloneVIMatrix | None:
    """Build a :class:`~magnetar.pyclone.PyCloneVIMatrix` directly from single-pass scan counts."""
    rows: list[PyCloneVIMatrixRow] = []
    retained: list[str] = []
    segs_by_chrom: dict[str, list[Any]] = {}
    for seg in copy_number.segments:
        segs_by_chrom.setdefault(seg.chrom, []).append(seg)

    for site in scan.somatic_counts:
        if site.tumor_depth < min_depth or site.tumor_alt < 2:
            continue
        if site.chrom.removeprefix("chr").upper() in ("M", "MT"):
            continue
        maj_cn, min_cn = 1, 1
        for seg in segs_by_chrom.get(site.chrom, ()):
            if seg.start <= site.pos - 1 < seg.end:
                maj_cn = max(1, seg.major_cn)
                min_cn = max(0, seg.minor_cn)
                break
        mid = f"{site.chrom}:{site.pos}:{site.ref}:{site.alt}"
        retained.append(mid)
        rows.append(
            PyCloneVIMatrixRow(
                mutation_id=mid,
                sample_id=sample_id,
                ref_counts=site.tumor_ref,
                alt_counts=site.tumor_alt,
                major_cn=maj_cn,
                minor_cn=min_cn,
                normal_cn=normal_cn_for_contig(site.chrom),
                tumour_content=copy_number.purity,
            )
        )
    if not rows:
        return None
    return PyCloneVIMatrix(
        patient_id=patient_id,
        genome_build=genome_build,
        sample_ids=(sample_id,),
        retained_mutation_ids=tuple(sorted(retained)),
        rows=tuple(rows),
        excluded_loci=(),
        exclusion_counts_by_reason={},
        callable_site_summary={"total_union_loci": len(rows), "callable_loci": len(rows), "excluded_loci": 0},
        sensitivity=compute_matrix_sensitivity(rows),
        validation_errors=(),
        input_provenance={"source": "align_profile_scan", "purity": copy_number.purity, "ploidy": copy_number.ploidy},
    )


def write_scan_tables_tsv(report: AlignmentScanReport, out_dir: str | Path) -> dict[str, Path]:
    """Write stdlib TSV tables (``depth_bins.tsv``, ``somatic_counts.tsv``) for an alignment scan."""
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    bins_tsv = root / "depth_bins.tsv"
    with bins_tsv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(["chrom", "start", "end", "tumor_depth", "normal_depth", "minor_baf", "n_het_snps"])
        for b in report.bins:
            w.writerow([b.chrom, b.start, b.end, b.tumor_depth, b.normal_depth, "" if b.minor_baf is None else b.minor_baf, b.n_het_snps])

    som_tsv = root / "somatic_counts.tsv"
    with som_tsv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(["chrom", "pos", "ref", "alt", "tumor_ref", "tumor_alt", "tumor_vaf", "normal_ref", "normal_alt", "normal_vaf", "rna_ref", "rna_alt", "rna_vaf"])
        for s in report.somatic_counts:
            w.writerow([s.chrom, s.pos, s.ref, s.alt, s.tumor_ref, s.tumor_alt, s.tumor_vaf, s.normal_ref, s.normal_alt, s.normal_vaf, s.rna_ref, s.rna_alt, s.rna_vaf])
    return {"depth_bins_tsv": bins_tsv, "somatic_counts_tsv": som_tsv}


def write_scan_tables_parquet(report: AlignmentScanReport, out_dir: str | Path) -> dict[str, Path]:
    """Write columnar Parquet tables (``depth_bins.parquet``, ``somatic_counts.parquet``) via optional ``pyarrow``."""
    try:
        pa = importlib.import_module("pyarrow")
        pq = importlib.import_module("pyarrow.parquet")
    except ImportError as exc:  # pragma: no cover - optional dep
        raise ImportError("Columnar Parquet export requires optional dependency 'pyarrow'") from exc

    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    bins_path = root / "depth_bins.parquet"
    bins_table = pa.table(
        {
            "chrom": [b.chrom for b in report.bins],
            "start": [b.start for b in report.bins],
            "end": [b.end for b in report.bins],
            "tumor_depth": [b.tumor_depth for b in report.bins],
            "normal_depth": [b.normal_depth for b in report.bins],
            "minor_baf": [b.minor_baf for b in report.bins],
            "n_het_snps": [b.n_het_snps for b in report.bins],
        }
    )
    pq.write_table(bins_table, bins_path, compression="zstd")

    som_path = root / "somatic_counts.parquet"
    som_table = pa.table(
        {
            "chrom": [s.chrom for s in report.somatic_counts],
            "pos": [s.pos for s in report.somatic_counts],
            "ref": [s.ref for s in report.somatic_counts],
            "alt": [s.alt for s in report.somatic_counts],
            "tumor_ref": [s.tumor_ref for s in report.somatic_counts],
            "tumor_alt": [s.tumor_alt for s in report.somatic_counts],
            "tumor_vaf": [s.tumor_vaf for s in report.somatic_counts],
            "normal_ref": [s.normal_ref for s in report.somatic_counts],
            "normal_alt": [s.normal_alt for s in report.somatic_counts],
            "normal_vaf": [s.normal_vaf for s in report.somatic_counts],
            "rna_ref": [s.rna_ref for s in report.somatic_counts],
            "rna_alt": [s.rna_alt for s in report.somatic_counts],
            "rna_vaf": [s.rna_vaf for s in report.somatic_counts],
        }
    )
    pq.write_table(som_table, som_path, compression="zstd")
    return {"depth_bins_parquet": bins_path, "somatic_counts_parquet": som_path}
