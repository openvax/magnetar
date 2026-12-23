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

"""Head-to-head comparison between two ``magnetar`` runs (e.g. modern vs legacy ``openvax-v1``)."""

from __future__ import annotations

import csv
import math
import statistics
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .assemble import discover_outputs, normalize_ensembl_id
from .consensus import (
    _extract_vaf_and_dp,
    _infer_sv_fields,
    _open_vcf_text,
    _parse_info_field,
    _pick_tumor_sample_index,
    canonical_chrom,
    normalize_allele,
)

COMPARE_REPORT_SCHEMA = "magnetar.run_comparison.v1"
TRUTH_BENCHMARK_SCHEMA = "magnetar.truth_benchmark.v1"


def _pearson(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 2 or len(xs) != len(ys):
        return None
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    dx = [x - mx for x in xs]
    dy = [y - my for y in ys]
    denom = math.sqrt(sum(a * a for a in dx) * sum(b * b for b in dy))
    if denom == 0.0:
        return None
    return round(sum(a * b for a, b in zip(dx, dy, strict=True)) / denom, 4)


def _ranks(vals: list[float]) -> list[float]:
    indexed = sorted(enumerate(vals), key=lambda kv: kv[1])
    ranks = [0.0] * len(vals)
    i = 0
    while i < len(indexed):
        j = i
        while j + 1 < len(indexed) and indexed[j + 1][1] == indexed[i][1]:
            j += 1
        avg_rank = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[indexed[k][0]] = avg_rank
        i = j + 1
    return ranks


def _spearman(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 2 or len(xs) != len(ys):
        return None
    return _pearson(_ranks(xs), _ranks(ys))


def _load_snv_vafs(
    vcf_paths: list[Path],
    *,
    allow_unfiltered_dot: bool = True,
) -> dict[tuple[str, int, str, str], float | None]:
    calls: dict[tuple[str, int, str, str], float | None] = {}
    allowed_filters = ("PASS", ".") if allow_unfiltered_dot else ("PASS",)
    for vp in vcf_paths:
        sample_names: list[str] = []
        tumor_idx: int | None = None
        with _open_vcf_text(vp) as fh:
            for line in fh:
                if not line or line.startswith("##"):
                    continue
                if line.startswith("#CHROM"):
                    cols = line.rstrip("\r\n").split("\t")
                    sample_names = cols[9:] if len(cols) > 9 else []
                    tumor_idx = _pick_tumor_sample_index(sample_names)
                    continue
                cols = line.rstrip("\r\n").split("\t")
                if len(cols) < 8:
                    continue
                filt = cols[6] or "."
                if filt not in allowed_filters:
                    continue
                try:
                    pos = int(cols[1])
                except ValueError:
                    continue
                info_map = _parse_info_field(cols[7])
                fmt_keys = cols[8].split(":") if len(cols) > 8 else []
                s_vals = (
                    cols[9 + tumor_idx].split(":")
                    if (tumor_idx is not None and len(cols) > 9 + tumor_idx)
                    else []
                )
                canon_c = canonical_chrom(cols[0])
                for idx, alt in enumerate(cols[4].split(",")):
                    if not alt or alt == ".":
                        continue
                    key = normalize_allele(canon_c, pos, cols[3], alt)
                    vaf, _ = _extract_vaf_and_dp(info_map, fmt_keys, s_vals, idx, key[3])
                    if key not in calls or (calls[key] is None and vaf is not None):
                        calls[key] = vaf
    return calls


def _load_sv_events(vcf_paths: list[Path]) -> list[tuple[str, int, str, int | None, str | None, int | None]]:
    events: list[tuple[str, int, str, int | None, str | None, int | None]] = []
    for vp in vcf_paths:
        with _open_vcf_text(vp) as fh:
            for line in fh:
                if not line or line.startswith("#"):
                    continue
                cols = line.rstrip("\r\n").split("\t")
                if len(cols) < 8 or (cols[6] not in ("PASS", ".")):
                    continue
                try:
                    pos = int(cols[1])
                except ValueError:
                    continue
                info_map = _parse_info_field(cols[7])
                svtype, end, _, mate_chr, mate_pos = _infer_sv_fields(cols[0], pos, cols[3], cols[4], info_map)
                events.append((canonical_chrom(cols[0]), pos, svtype, end, canonical_chrom(mate_chr) if mate_chr else None, mate_pos))
    return events


def _load_gene_tpm(tsv_path: Path) -> dict[str, float]:
    out: dict[str, float] = {}
    with open(tsv_path, encoding="utf-8") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        for row in reader:
            gid = normalize_ensembl_id(row.get("gene_id") or row.get("gene_symbol") or "")
            raw_v = row.get("tpm") or row.get("TPM")
            if not gid or raw_v is None:
                continue
            try:
                out[gid] = float(raw_v)
            except ValueError:
                continue
    return out


def _load_hla_alleles(run_dir: Path, discovered: dict[str, list[Path]]) -> set[str]:
    alleles: set[str] = set()
    txt = run_dir / "mhc_alleles.txt"
    if txt.is_file():
        for line in txt.read_text(encoding="utf-8").splitlines():
            tok = line.strip()
            if tok:
                alleles.add(tok if tok.startswith("HLA-") else f"HLA-{tok}")
        if alleles:
            return alleles
    for lp in discovered.get("lilac", []):
        with open(lp, encoding="utf-8") as fh:
            for row in csv.DictReader(fh, delimiter="\t"):
                a = (row.get("Allele") or "").strip()
                if a:
                    alleles.add(a if a.startswith("HLA-") else f"HLA-{a}")
    return alleles


@dataclass(frozen=True)
class RunComparisonReport:
    """Head-to-head concordance metrics comparing modern Magnetar vs baseline (e.g. ``openvax-v1``)."""

    modern_dir: str
    baseline_dir: str
    modern_label: str
    baseline_label: str
    verdict: str  # "AGREE" | "CHECK" | "DIVERGENT"
    snv_metrics: dict[str, Any] = field(default_factory=dict)
    sv_metrics: dict[str, Any] = field(default_factory=dict)
    expression_metrics: dict[str, Any] = field(default_factory=dict)
    hla_metrics: dict[str, Any] = field(default_factory=dict)
    notes: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": COMPARE_REPORT_SCHEMA,
            **asdict(self),
            "notes": list(self.notes),
        }

    def render_markdown(self) -> str:
        lines = [
            f"# Magnetar Run Comparison: `{self.modern_label}` vs `{self.baseline_label}`",
            "",
            f"- **Verdict:** `{self.verdict}`",
            f"- **{self.modern_label}:** `{self.modern_dir}`",
            f"- **{self.baseline_label}:** `{self.baseline_dir}`",
            "",
        ]
        if self.snv_metrics:
            s = self.snv_metrics
            lines.extend([
                "## Somatic SNVs & Indels",
                f"- Shared: **{s['shared']}** | {self.modern_label}-only: **{s['modern_only']}** | {self.baseline_label}-only: **{s['baseline_only']}** | Jaccard: **{s['jaccard']:.3f}**",
                f"- Shared VAF Pearson *r*: **{s['vaf_pearson_r']}** | Median |ΔVAF|: **{s['median_abs_vaf_diff']}**",
                "",
            ])
        if self.sv_metrics:
            v = self.sv_metrics
            lines.extend([
                "## Somatic Structural Variants",
                f"- Shared (±{v['slop_bp']} bp): **{v['shared']}** | {self.modern_label}: **{v['modern_total']}** | {self.baseline_label}: **{v['baseline_total']}** | Jaccard: **{v['jaccard']:.3f}**",
                "",
            ])
        if self.expression_metrics:
            e = self.expression_metrics
            lines.extend([
                "## Bulk RNA Gene Expression (TPM)",
                f"- Shared genes: **{e['shared_genes']}** | log2(TPM+1) Pearson *r*: **{e['log2_pearson_r']}** | Spearman *ρ*: **{e['spearman_rho']}**",
                "",
            ])
        if self.hla_metrics:
            h = self.hla_metrics
            lines.extend([
                "## MHC / HLA Alleles",
                f"- Shared: **{h['shared']}** | Jaccard: **{h['jaccard']:.3f}** | Only in {self.modern_label}: `{h['modern_only']}` | Only in {self.baseline_label}: `{h['baseline_only']}`",
                "",
            ])
        if self.notes:
            lines.append("## Notes")
            lines.extend(f"- {n}" for n in self.notes)
            lines.append("")
        return "\n".join(lines)


def compare_pipeline_runs(
    modern_dir: str | Path,
    baseline_dir: str | Path,
    *,
    modern_label: str = "modern",
    baseline_label: str = "openvax-v1",
    sv_slop_bp: int = 500,
) -> RunComparisonReport:
    """Compare outputs from two completed pipeline directories (e.g. modern vs ``openvax-v1``)."""
    m_root = Path(modern_dir).expanduser().resolve()
    b_root = Path(baseline_dir).expanduser().resolve()
    m_disc = discover_outputs(m_root)
    b_disc = discover_outputs(b_root)
    notes: list[str] = []
    verdict = "AGREE"

    def _escalate(level: str) -> None:
        nonlocal verdict
        rank = {"AGREE": 0, "CHECK": 1, "DIVERGENT": 2}
        if rank[level] > rank[verdict]:
            verdict = level

    # 1. Somatic SNV/indel concordance
    snv_metrics: dict[str, Any] = {}
    if m_disc["somatic_vcf"] and b_disc["somatic_vcf"]:
        m_snvs = _load_snv_vafs(m_disc["somatic_vcf"])
        b_snvs = _load_snv_vafs(b_disc["somatic_vcf"])
        m_keys, b_keys = set(m_snvs), set(b_snvs)
        shared_keys = m_keys & b_keys
        union_n = len(m_keys | b_keys)
        jacc = (len(shared_keys) / union_n) if union_n else 1.0
        vaf_pairs: list[tuple[float, float]] = []
        for k in sorted(shared_keys):
            mv = m_snvs[k]
            bv = b_snvs[k]
            if mv is not None and bv is not None:
                vaf_pairs.append((mv, bv))
        r_vaf = _pearson([p[0] for p in vaf_pairs], [p[1] for p in vaf_pairs]) if vaf_pairs else None
        med_diff = (
            round(statistics.median(abs(a - b) for a, b in vaf_pairs), 4)
            if vaf_pairs
            else None
        )
        snv_metrics = {
            "modern_total": len(m_keys),
            "baseline_total": len(b_keys),
            "shared": len(shared_keys),
            "modern_only": len(m_keys - b_keys),
            "baseline_only": len(b_keys - m_keys),
            "jaccard": round(jacc, 4),
            "vaf_pearson_r": r_vaf,
            "median_abs_vaf_diff": med_diff,
        }
        if union_n >= 10 and jacc < 0.50:
            _escalate("DIVERGENT")
            notes.append(f"Low somatic SNV/indel Jaccard ({jacc:.2f}) between {modern_label} and {baseline_label}.")
        elif union_n >= 10 and jacc < 0.75:
            _escalate("CHECK")
            notes.append(f"Moderate somatic SNV/indel Jaccard ({jacc:.2f}) — inspect caller-specific indels/low-VAF calls.")

    # 2. Somatic SV concordance
    sv_metrics: dict[str, Any] = {}
    if m_disc["sv_vcf"] and b_disc["sv_vcf"]:
        m_svs = _load_sv_events(m_disc["sv_vcf"])
        b_svs = _load_sv_events(b_disc["sv_vcf"])
        matched_b: set[int] = set()
        shared_sv = 0
        for mc, mp, mt, me, mmc, mmp in m_svs:
            for idx, (bc, bp, bt, be, bmc, bmp) in enumerate(b_svs):
                if idx in matched_b or mc != bc or mt != bt or abs(mp - bp) > sv_slop_bp:
                    continue
                if mt == "BND" and mmc and bmc and (mmc != bmc or (mmp is not None and bmp is not None and abs(mmp - bmp) > sv_slop_bp)):
                    continue
                if mt != "BND" and me is not None and be is not None and abs(me - be) > sv_slop_bp:
                    continue
                matched_b.add(idx)
                shared_sv += 1
                break
        sv_union = len(m_svs) + len(b_svs) - shared_sv
        sv_jacc = (shared_sv / sv_union) if sv_union else 1.0
        sv_metrics = {
            "modern_total": len(m_svs),
            "baseline_total": len(b_svs),
            "shared": shared_sv,
            "jaccard": round(sv_jacc, 4),
            "slop_bp": sv_slop_bp,
        }

    # 3. Gene expression TPM concordance (e.g. piscem vs Kallisto)
    expr_metrics: dict[str, Any] = {}
    if m_disc["gene_expression"] and b_disc["gene_expression"]:
        m_tpm = _load_gene_tpm(m_disc["gene_expression"][0])
        b_tpm = _load_gene_tpm(b_disc["gene_expression"][0])
        shared_genes = sorted(set(m_tpm) & set(b_tpm))
        xs = [math.log2(max(0.0, m_tpm[g]) + 1.0) for g in shared_genes]
        ys = [math.log2(max(0.0, b_tpm[g]) + 1.0) for g in shared_genes]
        p_r = _pearson(xs, ys)
        s_rho = _spearman(xs, ys)
        expr_metrics = {
            "modern_genes": len(m_tpm),
            "baseline_genes": len(b_tpm),
            "shared_genes": len(shared_genes),
            "log2_pearson_r": p_r,
            "spearman_rho": s_rho,
        }
        if p_r is not None and p_r < 0.90:
            _escalate("DIVERGENT")
            notes.append(f"Bulk RNA expression correlation is low (r={p_r:.3f}) — check transcriptome/strand settings.")
        elif p_r is not None and p_r < 0.96:
            _escalate("CHECK")

    # 4. MHC / HLA agreement
    hla_metrics: dict[str, Any] = {}
    m_hla = _load_hla_alleles(m_root, m_disc)
    b_hla = _load_hla_alleles(b_root, b_disc)
    if m_hla or b_hla:
        shared_hla = m_hla & b_hla
        hla_union = len(m_hla | b_hla)
        hla_jacc = (len(shared_hla) / hla_union) if hla_union else 1.0
        hla_metrics = {
            "shared": len(shared_hla),
            "modern_only": sorted(m_hla - b_hla),
            "baseline_only": sorted(b_hla - m_hla),
            "jaccard": round(hla_jacc, 4),
        }
        if hla_jacc < 0.80:
            _escalate("DIVERGENT")
            notes.append(f"HLA typing diverged between {modern_label} and {baseline_label} (Jaccard={hla_jacc:.2f}).")

    return RunComparisonReport(
        modern_dir=str(m_root),
        baseline_dir=str(b_root),
        modern_label=modern_label,
        baseline_label=baseline_label,
        verdict=verdict,
        snv_metrics=snv_metrics,
        sv_metrics=sv_metrics,
        expression_metrics=expr_metrics,
        hla_metrics=hla_metrics,
        notes=tuple(notes),
    )


def _load_bed_intervals(bed_path: Path) -> dict[str, list[tuple[int, int]]]:
    """Load and validate 0-based half-open BED intervals per chromosome (converted to 1-based inclusive)."""
    intervals: dict[str, list[tuple[int, int]]] = {}
    with _open_vcf_text(bed_path) as fh:
        for lineno, line in enumerate(fh, start=1):
            stripped = line.strip()
            if not stripped or stripped.startswith(("#", "track", "browser")):
                continue
            cols = stripped.split("\t")
            if len(cols) < 3:
                cols = stripped.split()
            if len(cols) < 3:
                raise ValueError(f"Malformed BED line {lineno} in {bed_path}: expected >=3 columns, got {stripped!r}")
            try:
                start0 = int(cols[1])
                end0 = int(cols[2])
            except ValueError as exc:
                raise ValueError(f"Non-integer BED coordinates on line {lineno} in {bed_path}: {stripped!r}") from exc
            if start0 < 0 or end0 <= start0:
                raise ValueError(
                    f"Invalid half-open BED interval [{start0}, {end0}) on line {lineno} in {bed_path}"
                )
            intervals.setdefault(canonical_chrom(cols[0]), []).append((start0 + 1, end0))
    return intervals


def _in_bed_intervals(chrom: str, pos: int, intervals: dict[str, list[tuple[int, int]]]) -> bool:
    return any(start <= pos <= end for start, end in intervals.get(canonical_chrom(chrom), ()))


@dataclass(frozen=True)
class TruthBenchmarkReport:
    """Precision / recall / F1 benchmark of a called VCF against a truth set (e.g. COLO829 NYGC/Valle-Inclan)."""

    label: str
    variant_class: str  # "snv_indel" | "sv"
    called_vcf: str
    truth_vcf: str
    truth_regions_bed: str | None
    tp: int
    fp: int
    fn: int
    precision: float | None
    recall: float | None
    f1: float | None
    called_total: int
    truth_total: int
    called_before_bed: int = 0
    truth_before_bed: int = 0
    evaluable: bool = True
    unevaluable_reason: str | None = None
    called_vcfs: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": TRUTH_BENCHMARK_SCHEMA,
            **asdict(self),
            "called_vcfs": list(self.called_vcfs) if self.called_vcfs else [self.called_vcf],
        }

    def render_markdown(self) -> str:
        lines = [
            f"# Magnetar Truth-Set Benchmark — `{self.label}` ({self.variant_class})",
            "",
            f"- **Called VCF:** `{self.called_vcf}`",
            f"- **Truth VCF:** `{self.truth_vcf}`",
        ]
        if self.truth_regions_bed:
            lines.append(
                f"- **High-confidence BED:** `{self.truth_regions_bed}` "
                f"(called: {self.called_before_bed} -> {self.called_total}, truth: {self.truth_before_bed} -> {self.truth_total})"
            )
        if not self.evaluable:
            lines.append(f"- **Status:** `UNEVALUABLE` (`{self.unevaluable_reason}`)")
        p_s = f"{self.precision:.4f}" if self.precision is not None else "n/a"
        r_s = f"{self.recall:.4f}" if self.recall is not None else "n/a"
        f_s = f"{self.f1:.4f}" if self.f1 is not None else "n/a"
        lines.extend([
            "",
            "| TP | FP | FN | Precision | Recall | F1 |",
            "|---:|---:|---:|---:|---:|---:|",
            f"| {self.tp} | {self.fp} | {self.fn} | {p_s} | {r_s} | {f_s} |",
            "",
        ])
        return "\n".join(lines)


def benchmark_against_truth(
    called_vcf: str | Path | Sequence[str | Path],
    truth_vcf: str | Path,
    *,
    truth_regions_bed: str | Path | None = None,
    is_sv: bool = False,
    slop_bp: int = 500,
    label: str = "called",
    allow_unfiltered_dot: bool = True,
) -> TruthBenchmarkReport:
    """Score one or more called somatic SNV/indel or SV VCFs against a reference truth set."""
    raw_called = [called_vcf] if isinstance(called_vcf, (str, Path)) else list(called_vcf)
    if not raw_called:
        raise ValueError("called_vcf must contain at least one VCF path")
    c_paths = [Path(p).expanduser().resolve() for p in raw_called]
    for cp in c_paths:
        if not cp.is_file():
            raise FileNotFoundError(f"Called VCF not found: {cp}")
    t_path = Path(truth_vcf).expanduser().resolve()
    if not t_path.is_file():
        raise FileNotFoundError(f"Truth VCF not found: {t_path}")

    bed_intervals: dict[str, list[tuple[int, int]]] | None = None
    bed_str: str | None = None
    if truth_regions_bed is not None:
        bed_p = Path(truth_regions_bed).expanduser().resolve()
        if not bed_p.is_file():
            raise FileNotFoundError(f"Truth regions BED not found: {bed_p}")
        bed_intervals = _load_bed_intervals(bed_p)
        bed_str = str(bed_p)

    if not is_sv:
        called_keys = set(_load_snv_vafs(c_paths, allow_unfiltered_dot=allow_unfiltered_dot))
        truth_keys = set(_load_snv_vafs([t_path], allow_unfiltered_dot=allow_unfiltered_dot))
        called_before_bed = len(called_keys)
        truth_before_bed = len(truth_keys)
        if bed_intervals is not None:
            called_keys = {k for k in called_keys if _in_bed_intervals(k[0], k[1], bed_intervals)}
            truth_keys = {k for k in truth_keys if _in_bed_intervals(k[0], k[1], bed_intervals)}
        tp = len(called_keys & truth_keys)
        fp = len(called_keys - truth_keys)
        fn = len(truth_keys - called_keys)
        called_total = len(called_keys)
        truth_total = len(truth_keys)
        vclass = "snv_indel"
    else:
        called_svs = _load_sv_events(c_paths)
        truth_svs = _load_sv_events([t_path])
        called_before_bed = len(called_svs)
        truth_before_bed = len(truth_svs)
        if bed_intervals is not None:
            called_svs = [e for e in called_svs if _in_bed_intervals(e[0], e[1], bed_intervals)]
            truth_svs = [e for e in truth_svs if _in_bed_intervals(e[0], e[1], bed_intervals)]
        matched_t: set[int] = set()
        tp = 0
        for cc, cp_pos, ct, ce, cmc, cmp_pos in called_svs:
            for idx, (tc, tp_pos, tt, te, tmc, tmp_pos) in enumerate(truth_svs):
                if idx in matched_t or cc != tc or ct != tt or abs(cp_pos - tp_pos) > slop_bp:
                    continue
                if ct == "BND" and cmc and tmc and (
                    cmc != tmc or (cmp_pos is not None and tmp_pos is not None and abs(cmp_pos - tmp_pos) > slop_bp)
                ):
                    continue
                if ct != "BND" and ce is not None and te is not None and abs(ce - te) > slop_bp:
                    continue
                matched_t.add(idx)
                tp += 1
                break
        fp = len(called_svs) - tp
        fn = len(truth_svs) - tp
        called_total = len(called_svs)
        truth_total = len(truth_svs)
        vclass = "sv"

    evaluable = True
    unevaluable_reason: str | None = None
    if called_total == 0 and truth_total == 0:
        evaluable = False
        if bed_intervals is not None and (called_before_bed > 0 or truth_before_bed > 0):
            unevaluable_reason = "no_variants_after_bed_filter"
        else:
            unevaluable_reason = "empty_called_and_truth"
        prec: float | None = None
        rec: float | None = None
        f1: float | None = None
    elif truth_total == 0:
        evaluable = False
        unevaluable_reason = "empty_truth_set"
        prec = 0.0
        rec = None
        f1 = None
    elif called_total == 0:
        prec = None
        rec = 0.0
        f1 = 0.0
    else:
        prec = round(tp / (tp + fp), 4)
        rec = round(tp / (tp + fn), 4)
        f1 = round((2.0 * prec * rec) / (prec + rec), 4) if (prec + rec) > 0 else 0.0

    return TruthBenchmarkReport(
        label=label,
        variant_class=vclass,
        called_vcf=str(c_paths[0]) if len(c_paths) == 1 else ",".join(str(p) for p in c_paths),
        truth_vcf=str(t_path),
        truth_regions_bed=bed_str,
        tp=tp,
        fp=fp,
        fn=fn,
        precision=prec,
        recall=rec,
        f1=f1,
        called_total=called_total,
        truth_total=truth_total,
        called_before_bed=called_before_bed,
        truth_before_bed=truth_before_bed,
        evaluable=evaluable,
        unevaluable_reason=unevaluable_reason,
        called_vcfs=tuple(str(p) for p in c_paths),
    )
