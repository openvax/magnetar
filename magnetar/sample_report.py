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

"""Unified static zero-JS HTML/SVG + YAML 'Make Sense of the Sample' Report (#95 §4, #272).

Synthesizes alignment/QC metrics, copy-number/LOH/purity/ploidy, COSMIC v3.4 mutational
signatures, HRD scar scores, HLA/APM status, canonical drivers/biallelic hits, neoantigen
vaccine candidates, and pipeline execution/I/O provenance into a self-contained static HTML
report with independent, readable single-panel inline SVG figures and a companion human-
readable YAML summary.
"""

from __future__ import annotations

import csv
import gzip
import html
import importlib
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .align_scanner import AlignmentScanReport
from .genomics_interpretation import (
    DriverAnnotation,
    HrdScarScores,
    MutationalSignatureReport,
    VariantQcAndTmb,
)
from .tumor_profiler import CopyNumberSegment, UnifiedTumorProfile
from .yaml_io import dumps_yaml

SAMPLE_REPORT_SCHEMA = "magnetar.sample_report.v1"


@dataclass(frozen=True)
class QcBadge:
    """One executive pass/warn/fail QC badge on the Sample Report header card."""

    label: str
    value: str
    status: str  # "pass" | "warn" | "fail" | "info"
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class VaccineCandidateRow:
    """One prioritized vaccine-candidate evidence row linking genomics, RNA, and HLA status."""

    rank: int
    peptide: str
    gene: str
    mutation: str
    antigen_class: str = "SNV"
    ccf: float | None = None
    driver_status: str = ""
    mutant_rna_reads: int | None = None
    presenting_hla: str = ""
    hla_status: str = "intact"
    presentation_score: float | None = None
    self_proteome_distance: int | None = None
    source_identifier: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def clean_gene_label(raw: str) -> str:
    """Strip blank semicolon-delimited tokens from a gene label (e.g. ``';NUSAP1'`` -> ``'NUSAP1'``).

    Parameters
    ----------
    raw : str
        Raw gene string from a ranked vaccine candidate table.

    Returns
    -------
    str
        Cleaned semicolon-joined gene label without leading, trailing, or duplicate blanks.
    """
    parts = [tok.strip() for tok in str(raw or "").split(";") if tok.strip()]
    return ";".join(parts)


def load_vaxrank_ranked_candidates(
    ranked_csv: str | Path,
    *,
    epitopes_tsv: str | Path | None = None,
    limit: int = 25,
) -> list[VaccineCandidateRow]:
    """Read prioritized candidates from a Vaxrank ``ranked.csv`` table (including v3.140+ schema; #139).

    Supports both the pinned Vaxrank 3.140+ columns (``amino_acids``, ``source_identifier``,
    ``chr``, ``pos``, ``ref``, ``alt``, ``gene_name``, ``score``, ``num_alt_reads``) and legacy
    columns (``mutant_amino_acids``, ``peptide``, ``variant``, ``allele``). Raises ``ValueError``
    if no peptide sequence column is present. Optionally joins presenting HLA alleles from
    ``epitopes.tsv`` / ``epitopes.tsv.gz`` or marks them ``"unavailable"``.
    """
    rk_path = Path(ranked_csv)
    if not rk_path.is_file():
        raise FileNotFoundError(f"Vaxrank ranked CSV not found: {rk_path}")

    # Optional presenting-allele lookup from epitopes.parquet or epitopes.tsv(.gz)
    alleles_by_source: dict[str, list[str]] = {}
    alleles_by_peptide: list[tuple[str, str]] = []
    if epitopes_tsv is not None and Path(epitopes_tsv).is_file():
        ep_p = Path(epitopes_tsv)
        if ep_p.suffix.lower() == ".parquet":
            try:
                pq = importlib.import_module("pyarrow.parquet")
            except ImportError:
                pq = None
            if pq is not None:
                pf = pq.ParquetFile(ep_p)
                avail = set(pf.schema_arrow.names)
                allele_cols = [c for c in ("allele", "mhc_allele", "best_allele", "presenting_hla") if c in avail]
                src_cols = [c for c in ("source_identifier", "variant") if c in avail]
                want_cols = list(dict.fromkeys([*allele_cols, *src_cols, *(["peptide"] if "peptide" in avail else [])]))
                if allele_cols and want_cols:
                    tbl = pf.read(columns=want_cols)
                    cols_py = {c: tbl.column(c).to_pylist() for c in want_cols}
                    for i in range(tbl.num_rows):
                        al = ""
                        for ac in allele_cols:
                            val = cols_py[ac][i]
                            if val is not None and str(val).strip():
                                al = str(val).strip()
                                break
                        if not al:
                            continue
                        src_id = ""
                        for sc in src_cols:
                            val = cols_py[sc][i]
                            if val is not None and str(val).strip():
                                src_id = str(val).strip()
                                break
                        if src_id:
                            bucket = alleles_by_source.setdefault(src_id, [])
                            if al not in bucket:
                                bucket.append(al)
                        if "peptide" in cols_py and len(alleles_by_peptide) < 50_000:
                            pep_v = cols_py["peptide"][i]
                            pep = str(pep_v).strip() if pep_v is not None else ""
                            if pep:
                                alleles_by_peptide.append((pep, al))
        else:
            ep_open = gzip.open if ep_p.suffix == ".gz" else open
            with ep_open(ep_p, "rt", encoding="utf-8", errors="replace", newline="") as efh:
                ep_reader = csv.DictReader((ln for ln in efh if not ln.startswith("#")), delimiter="\t")
                for erow in ep_reader:
                    al = (
                        erow.get("allele")
                        or erow.get("mhc_allele")
                        or erow.get("best_allele")
                        or erow.get("presenting_hla")
                        or ""
                    ).strip()
                    if not al:
                        continue
                    src_id = (erow.get("source_identifier") or erow.get("variant") or "").strip()
                    if src_id:
                        bucket = alleles_by_source.setdefault(src_id, [])
                        if al not in bucket:
                            bucket.append(al)
                    pep = (erow.get("peptide") or "").strip()
                    if pep and len(alleles_by_peptide) < 50_000:
                        alleles_by_peptide.append((pep, al))

    rk_open = gzip.open if rk_path.suffix == ".gz" else open
    with rk_open(rk_path, "rt", encoding="utf-8", errors="replace", newline="") as fh:
        reader = csv.DictReader(ln for ln in fh if not ln.startswith("#"))
        fieldnames = list(reader.fieldnames or ())
        seq_col = next(
            (c for c in ("amino_acids", "mutant_amino_acids", "peptide", "epitope") if c in fieldnames),
            None,
        )
        if seq_col is None:
            raise ValueError(
                f"Vaxrank ranked table {rk_path} is missing a required peptide sequence column "
                f"(expected one of amino_acids, mutant_amino_acids, peptide, epitope; got {fieldnames})."
            )

        out: list[VaccineCandidateRow] = []
        for idx, row in enumerate(reader, start=1):
            if limit > 0 and len(out) >= limit:
                break
            peptide = (row.get(seq_col) or "").strip()
            if not peptide:
                raise ValueError(
                    f"Vaxrank ranked table {rk_path} row {idx} has empty peptide sequence in column {seq_col!r}."
                )
            src_id = (row.get("source_identifier") or "").strip()
            gene = clean_gene_label(row.get("gene_name") or row.get("gene") or row.get("genes") or "")
            mutation = (row.get("variant") or row.get("mutation") or "").strip()
            if not mutation:
                c_v = (row.get("chr") or row.get("contig") or "").strip()
                p_v = (row.get("pos") or row.get("position") or "").strip()
                r_v = (row.get("ref") or "").strip()
                a_v = (row.get("alt") or "").strip()
                if c_v and p_v and r_v and a_v:
                    mutation = f"{c_v}:{p_v} {r_v}>{a_v}"
                elif src_id:
                    mutation = src_id

            raw_rank = (
                row.get("rank")
                or row.get("vaccine_peptide_rank")
                or row.get("source_rank")
                or ""
            ).strip()
            try:
                rank_num = int(raw_rank) if raw_rank else idx
            except ValueError:
                rank_num = idx

            raw_reads = (
                row.get("mutant_rna_reads")
                or row.get("num_alt_reads")
                or row.get("supporting_alt_reads")
                or ""
            ).strip()
            mut_reads: int | None = None
            if raw_reads:
                try:
                    mut_reads = int(float(raw_reads))
                except ValueError:
                    mut_reads = None

            raw_score = (row.get("score") or row.get("total_score") or row.get("combined_score") or "").strip()
            score_val: float | None = None
            if raw_score:
                try:
                    score_val = float(raw_score)
                except ValueError:
                    score_val = None

            presenting = (
                row.get("active_mhc_alleles")
                or row.get("allele")
                or row.get("best_allele")
                or row.get("mhc_allele")
                or row.get("presenting_hla")
                or ""
            ).strip()
            if not presenting and src_id and src_id in alleles_by_source:
                presenting = ",".join(alleles_by_source[src_id][:4])
            if not presenting and mutation and mutation in alleles_by_source:
                presenting = ",".join(alleles_by_source[mutation][:4])
            if not presenting and alleles_by_peptide:
                matched_als: list[str] = []
                for ep_pep, ep_al in alleles_by_peptide:
                    if ep_pep in peptide and ep_al not in matched_als:
                        matched_als.append(ep_al)
                        if len(matched_als) >= 4:
                            break
                if matched_als:
                    presenting = ",".join(matched_als)
            if not presenting:
                presenting = "unavailable"

            raw_cls = (
                row.get("antigen_class")
                or row.get("source_type")
                or row.get("source_kind")
                or row.get("variant_types")
                or ""
            ).strip()
            cls_map = {
                "mutation": "SNV",
                "fusion": "Fusion",
                "structural_variant": "SV",
                "sv": "SV",
            }
            antigen_cls = cls_map.get(raw_cls.lower(), raw_cls) or "SNV"
            out.append(
                VaccineCandidateRow(
                    rank=rank_num,
                    peptide=peptide,
                    gene=gene,
                    mutation=mutation,
                    antigen_class=antigen_cls,
                    mutant_rna_reads=mut_reads,
                    presenting_hla=presenting,
                    presentation_score=score_val,
                    source_identifier=src_id,
                )
            )
    return out


@dataclass(frozen=True)
class SampleReport:
    """Complete structured model for the unified Magnetar Sample Report."""

    schema: str
    generated_at_utc: str
    patient_id: str
    specimen_id: str
    genome_build: str
    cancer_type: str | None
    badges: tuple[QcBadge, ...]
    alignment_scan: dict[str, Any] | None = None
    tumor_profile: dict[str, Any] | None = None
    variant_qc: dict[str, Any] | None = None
    signatures: dict[str, Any] | None = None
    hrd: dict[str, Any] | None = None
    drivers: tuple[dict[str, Any], ...] = ()
    vaccine_candidates: tuple[dict[str, Any], ...] = ()
    rna_purity_estimate: float | None = None
    run_report: dict[str, Any] | None = None
    cn_segments: tuple[dict[str, Any], ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "generated_at_utc": self.generated_at_utc,
            "patient_id": self.patient_id,
            "specimen_id": self.specimen_id,
            "genome_build": self.genome_build,
            "cancer_type": self.cancer_type,
            "rna_purity_estimate": self.rna_purity_estimate,
            "badges": [b.to_dict() for b in self.badges],
            "alignment_scan": self.alignment_scan,
            "tumor_profile": self.tumor_profile,
            "variant_qc": self.variant_qc,
            "signatures": self.signatures,
            "hrd": self.hrd,
            "drivers": list(self.drivers),
            "vaccine_candidates": list(self.vaccine_candidates),
            "cn_segments": list(self.cn_segments),
            "run_report": self.run_report,
        }


def build_sample_report(
    *,
    patient_id: str,
    specimen_id: str | None = None,
    genome_build: str = "GRCh38",
    cancer_type: str | None = None,
    alignment_scan: AlignmentScanReport | Mapping[str, Any] | None = None,
    tumor_profile: UnifiedTumorProfile | Mapping[str, Any] | None = None,
    cn_segments: Sequence[CopyNumberSegment | Mapping[str, Any]] = (),
    variant_qc: VariantQcAndTmb | Mapping[str, Any] | None = None,
    signatures: MutationalSignatureReport | Mapping[str, Any] | None = None,
    hrd: HrdScarScores | Mapping[str, Any] | None = None,
    drivers: Sequence[DriverAnnotation | Mapping[str, Any]] = (),
    vaccine_candidates: Sequence[VaccineCandidateRow | Mapping[str, Any]] = (),
    rna_purity_estimate: float | None = None,
    run_report: Mapping[str, Any] | None = None,
) -> SampleReport:
    """Assemble a :class:`SampleReport` with executive pass/warn/fail badges from pipeline artifacts."""
    spec_id = specimen_id or patient_id
    scan_d = alignment_scan.to_dict() if isinstance(alignment_scan, AlignmentScanReport) else (dict(alignment_scan) if alignment_scan else None)
    prof_d = tumor_profile.to_dict() if isinstance(tumor_profile, UnifiedTumorProfile) else (dict(tumor_profile) if tumor_profile else None)
    vqc_d = variant_qc.to_dict() if isinstance(variant_qc, VariantQcAndTmb) else (dict(variant_qc) if variant_qc else None)
    sig_d = signatures.to_dict() if isinstance(signatures, MutationalSignatureReport) else (dict(signatures) if signatures else None)
    hrd_d = hrd.to_dict() if isinstance(hrd, HrdScarScores) else (dict(hrd) if hrd else None)
    drv_t = tuple(d.to_dict() if isinstance(d, DriverAnnotation) else dict(d) for d in drivers)
    cand_t = tuple(c.to_dict() if isinstance(c, VaccineCandidateRow) else dict(c) for c in vaccine_candidates)

    segs: list[dict[str, Any]] = []
    if cn_segments:
        segs = [s.to_dict() if isinstance(s, CopyNumberSegment) else dict(s) for s in cn_segments]
    elif isinstance(tumor_profile, UnifiedTumorProfile):
        segs = [s.to_dict() for s in tumor_profile.copy_number.segments]

    badges: list[QcBadge] = []

    # 1. Sample Identity / Swap QC
    if scan_d and scan_d.get("identity"):
        ident = scan_d["identity"]
        rate = float(ident.get("tumor_normal_rate", 1.0))
        sites = int(ident.get("tumor_normal_sites", 0))
        swap = bool(ident.get("swap_alert", False))
        badges.append(
            QcBadge(
                label="Sample Identity",
                value=f"{rate * 100:.1f}% ({sites} SNPs)" if sites else "No paired SNPs",
                status="fail" if swap else ("pass" if sites >= 5 else "info"),
                detail=str(ident.get("alert_reason") or "Tumor/Normal/RNA concordant"),
            )
        )

    # 2. Tumor-in-Normal (TiN)
    if scan_d and scan_d.get("tumor_in_normal"):
        tin = scan_d["tumor_in_normal"]
        frac = float(tin.get("median_tin_fraction", 0.0))
        alert = bool(tin.get("tin_alert", False))
        badges.append(
            QcBadge(
                label="Tumor-in-Normal (TiN)",
                value=f"{frac * 100:.2f}%",
                status="warn" if alert else "pass",
                detail=f"{tin.get('evaluated_clonal_snvs', 0)} clonal SNVs checked",
            )
        )

    # 3. Karyotype & Viral Hits
    if scan_d and scan_d.get("karyotype"):
        karyo = scan_d["karyotype"]
        t_sex = str(karyo.get("tumor_inferred_sex", "undetermined"))
        n_sex = karyo.get("normal_inferred_sex")
        yloss = bool(karyo.get("somatic_chr_y_loss", False))
        disc = bool(karyo.get("sex_discordant", False))
        val = f"{n_sex} -> {t_sex} (chrY loss)" if yloss else (f"N:{n_sex} / T:{t_sex}" if n_sex else t_sex)
        badges.append(
            QcBadge(
                label="Karyotype",
                value=val,
                status="fail" if disc else ("warn" if yloss else ("pass" if t_sex != "undetermined" else "info")),
            )
        )
    if scan_d:
        viruses = dict(scan_d.get("tumor_oncoviruses") or {})
        for k, v in (scan_d.get("rna_oncoviruses") or {}).items():
            viruses[k] = max(viruses.get(k, 0), int(v))
        badges.append(
            QcBadge(
                label="Oncoviral Screen",
                value=", ".join(f"{k}:{v}" for k, v in sorted(viruses.items())) if viruses else "Negative",
                status="warn" if viruses else "pass",
            )
        )

    # 4. Purity, Ploidy & DNA-vs-RNA Concordance
    if prof_d and isinstance(prof_d.get("copy_number"), dict) and prof_d["copy_number"].get("status") != "unavailable":
        cn = prof_d["copy_number"]
        dna_p = float(cn.get("purity", 0.0))
        ploidy = float(cn.get("ploidy", 2.0))
        wgd = bool(cn.get("wgd_detected", False))
        p_status = "pass" if dna_p >= 0.20 else "warn"
        detail = f"Ploidy {ploidy:.2f}{' (WGD)' if wgd else ''}"
        if rna_purity_estimate is not None:
            delta = abs(dna_p - rna_purity_estimate)
            detail += f" | RNA purity {rna_purity_estimate * 100:.0f}%"
            if delta >= 0.25:
                p_status = "warn"
        badges.append(
            QcBadge(
                label="DNA Purity & Ploidy",
                value=f"{dna_p * 100:.1f}% | {ploidy:.2f}n",
                status=p_status,
                detail=detail,
            )
        )

    # 5. Callable TMB
    if vqc_d:
        ctmb = float(vqc_d.get("coding_tmb_per_mb", 0.0))
        gtmb = float(vqc_d.get("genome_tmb_per_mb", 0.0))
        badges.append(
            QcBadge(
                label="Callable TMB",
                value=f"{ctmb:.1f} mut/Mb coding",
                status="pass" if ctmb >= 10.0 else "info",
                detail=f"Genome {gtmb:.2f}/Mb | Ti/Tv {vqc_d.get('ti_tv_ratio', 0.0):.2f}",
            )
        )

    # 6. Top COSMIC Signature
    if sig_d and sig_d.get("top_signature"):
        top = sig_d["top_signature"]
        dbs = int(sig_d.get("uv_dbs1_cc_to_tt_count", 0))
        badges.append(
            QcBadge(
                label="Dominant Signature",
                value=f"{top['signature']} ({top['fraction'] * 100:.0f}%)",
                status="info",
                detail=f"cos={sig_d.get('cosine_similarity', 0.0):.3f}" + (f" | UV CC>TT={dbs}" if dbs else ""),
            )
        )

    # 7. HRD Scar Score
    if hrd_d:
        hsum = int(hrd_d.get("hrd_sum", 0))
        hstat = str(hrd_d.get("hrd_status", "low"))
        badges.append(
            QcBadge(
                label="HRD Scar Score",
                value=f"{hsum} ({hstat.upper()})",
                status="warn" if hstat == "high" else "pass",
                detail=f"LOH={hrd_d.get('hrd_loh', 0)} LST={hrd_d.get('lst', 0)} TAI={hrd_d.get('tai', 0)}",
            )
        )

    # 8. HLA-LOH & APM
    if prof_d and prof_d.get("hla_apm"):
        hla = prof_d["hla_apm"]
        loh_a = list(hla.get("loh_alleles") or ())
        ret_a = list(hla.get("retained_alleles") or ())
        unass_a = list(hla.get("unassessed_alleles") or ())
        b2m_loh = bool(hla.get("b2m_loh", False))
        som_n = len(hla.get("somatic_variants") or ())
        if loh_a:
            val = f"{len(loh_a)} allele(s) lost"
            if unass_a:
                val += f", {len(unass_a)} unassessed"
        elif unass_a:
            total_a = len(ret_a) + len(unass_a)
            val = (
                f"{len(ret_a)}/{total_a} intact ({len(unass_a)} unassessed)"
                if ret_a
                else f"{len(unass_a)} allele(s) unassessed"
            )
        elif ret_a:
            val = f"{len(ret_a)}/{len(ret_a)} HLA alleles intact"
        elif hla.get("cn_evidence_available") is not False:
            val = "All typed HLA intact"
        else:
            val = "HLA LOH unassessed"
        is_warn = bool(loh_a or unass_a or b2m_loh or som_n > 0 or val == "HLA LOH unassessed")
        badges.append(
            QcBadge(
                label="HLA-LOH & APM",
                value=val,
                status="warn" if is_warn else "pass",
                detail=f"B2M LOH={b2m_loh} | HLA/APM somatic hits={som_n}",
            )
        )

    return SampleReport(
        schema=SAMPLE_REPORT_SCHEMA,
        generated_at_utc=datetime.now(UTC).isoformat(),
        patient_id=patient_id,
        specimen_id=spec_id,
        genome_build=genome_build,
        cancer_type=cancer_type,
        badges=tuple(badges),
        alignment_scan=scan_d,
        tumor_profile=prof_d,
        variant_qc=vqc_d,
        signatures=sig_d,
        hrd=hrd_d,
        drivers=drv_t,
        vaccine_candidates=cand_t,
        rna_purity_estimate=rna_purity_estimate,
        run_report=dict(run_report) if run_report else None,
        cn_segments=tuple(segs),
    )


# ---------------------------------------------------------------------------
# Independent, readable single-panel inline SVG renderers (zero JS)
# ---------------------------------------------------------------------------


def _svg_cn_ideogram(segments: Sequence[Mapping[str, Any]]) -> str:
    if not segments:
        return "<p class='muted'>No copy-number segments provided.</p>"
    w, h = 920, 260
    pad_l, pad_r, pad_t, pad_b = 54, 18, 24, 42
    plot_w = w - pad_l - pad_r
    plot_h = h - pad_t - pad_b

    chrom_order: list[str] = []
    chrom_max: dict[str, int] = {}
    for seg in segments:
        c = str(seg["chrom"])
        if c not in chrom_max:
            chrom_order.append(c)
        chrom_max[c] = max(chrom_max.get(c, 0), int(seg["end"]))
    total_len = max(1, sum(chrom_max.values()))
    chrom_offset: dict[str, int] = {}
    acc = 0
    for c in chrom_order:
        chrom_offset[c] = acc
        acc += chrom_max[c]

    max_cn = max(6.0, max(float(s.get("total_cn_continuous", s.get("total_cn", 2))) for s in segments) + 0.5)

    def _x(chrom: str, pos: int) -> float:
        return pad_l + ((chrom_offset[chrom] + pos) / total_len) * plot_w

    def _y(cn: float) -> float:
        clamped = max(0.0, min(max_cn, cn))
        return pad_t + plot_h - (clamped / max_cn) * plot_h

    elems: list[str] = [
        f'<svg viewBox="0 0 {w} {h}" width="100%" role="img" aria-label="Genome-wide copy number and LOH ideogram">',
        f'<rect x="0" y="0" width="{w}" height="{h}" fill="#ffffff" rx="6"/>',
    ]
    # Horizontal CN guide lines
    for cn_tick in range(int(max_cn) + 1):
        y = _y(float(cn_tick))
        dash = "" if cn_tick == 2 else ' stroke-dasharray="3,3"'
        stroke = "#cbd5e1" if cn_tick == 2 else "#e2e8f0"
        elems.append(f'<line x1="{pad_l}" y1="{y:.1f}" x2="{w - pad_r}" y2="{y:.1f}" stroke="{stroke}"{dash}/>')
        elems.append(f'<text x="{pad_l - 8}" y="{y + 4:.1f}" text-anchor="end" font-size="11" fill="#475569">{cn_tick}</text>')

    # Alternating chromosome shading & labels
    for idx, c in enumerate(chrom_order):
        x0 = _x(c, 0)
        x1 = _x(c, chrom_max[c])
        if idx % 2 == 1:
            elems.append(f'<rect x="{x0:.1f}" y="{pad_t}" width="{max(1.0, x1 - x0):.1f}" height="{plot_h}" fill="#f8fafc"/>')
        lbl = c.removeprefix("chr")
        if (x1 - x0) >= 16:
            elems.append(f'<text x="{(x0 + x1) / 2:.1f}" y="{h - 14}" text-anchor="middle" font-size="10" fill="#475569">{html.escape(lbl)}</text>')

    # LOH shading + total CN (navy) + minor CN (teal) bars
    for seg in segments:
        c = str(seg["chrom"])
        x0 = _x(c, int(seg["start"]))
        x1 = max(x0 + 1.5, _x(c, int(seg["end"])))
        if seg.get("is_loh"):
            elems.append(f'<rect x="{x0:.1f}" y="{pad_t}" width="{x1 - x0:.1f}" height="{plot_h}" fill="#fef2f2" opacity="0.75"/>')
        yt = _y(float(seg.get("total_cn_continuous", seg.get("total_cn", 2))))
        ym = _y(float(seg.get("minor_cn", 1)))
        elems.append(f'<line x1="{x0:.1f}" y1="{yt:.1f}" x2="{x1:.1f}" y2="{yt:.1f}" stroke="#1e3a8a" stroke-width="3"/>')
        elems.append(f'<line x1="{x0:.1f}" y1="{ym:.1f}" x2="{x1:.1f}" y2="{ym:.1f}" stroke="#0d9488" stroke-width="2.2"/>')

    # Legend
    elems.append(f'<text x="{pad_l}" y="15" font-size="11" fill="#1e3a8a" font-weight="600">■ Total CN</text>')
    elems.append(f'<text x="{pad_l + 85}" y="15" font-size="11" fill="#0d9488" font-weight="600">■ Minor CN</text>')
    elems.append(f'<text x="{pad_l + 175}" y="15" font-size="11" fill="#dc2626" font-weight="600">■ LOH Region</text>')
    elems.append("</svg>")
    return "\n".join(elems)


def _svg_vaf_histogram(vaf_hist: Mapping[str, int]) -> str:
    if not vaf_hist or sum(vaf_hist.values()) == 0:
        return "<p class='muted'>No somatic VAF distribution available.</p>"
    w, h = 760, 230
    pad_l, pad_r, pad_t, pad_b = 56, 20, 20, 44
    plot_w = w - pad_l - pad_r
    plot_h = h - pad_t - pad_b
    items = list(vaf_hist.items())
    max_v = max(1, max(int(v) for _, v in items))
    bar_w = plot_w / max(1, len(items))

    elems = [
        f'<svg viewBox="0 0 {w} {h}" width="100%" role="img" aria-label="Somatic VAF distribution">',
        f'<rect x="0" y="0" width="{w}" height="{h}" fill="#ffffff" rx="6"/>',
        f'<line x1="{pad_l}" y1="{pad_t + plot_h}" x2="{w - pad_r}" y2="{pad_t + plot_h}" stroke="#94a3b8"/>',
    ]
    for i, (lbl, cnt) in enumerate(items):
        bh = (int(cnt) / max_v) * plot_h
        x = pad_l + i * bar_w + 5
        y = pad_t + plot_h - bh
        bw = max(6.0, bar_w - 10)
        elems.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bw:.1f}" height="{bh:.1f}" fill="#2563eb" rx="2"/>')
        if cnt > 0:
            elems.append(f'<text x="{x + bw / 2:.1f}" y="{max(14.0, y - 4):.1f}" text-anchor="middle" font-size="10" fill="#1e293b">{cnt}</text>')
        elems.append(f'<text x="{x + bw / 2:.1f}" y="{h - 20}" text-anchor="middle" font-size="10" fill="#475569">{html.escape(lbl)}</text>')
    elems.append(f'<text x="{pad_l - 8}" y="{pad_t + 8}" text-anchor="end" font-size="10" fill="#475569">{max_v}</text>')
    elems.append(f'<text x="{pad_l - 8}" y="{pad_t + plot_h}" text-anchor="end" font-size="10" fill="#475569">0</text>')
    elems.append("</svg>")
    return "\n".join(elems)


def _svg_signatures_barplot(sig_doc: Mapping[str, Any] | None) -> str:
    if not sig_doc:
        return "<p class='muted'>No mutational signature decomposition available.</p>"
    exposures = list(sig_doc.get("exposures") or ())
    if not exposures:
        return "<p class='muted'>No mutational signature decomposition available.</p>"
    top = exposures[:8]
    w, row_h = 760, 30
    pad_l, pad_r, pad_t, pad_b = 110, 120, 26, 18
    h = pad_t + pad_b + len(top) * row_h
    plot_w = w - pad_l - pad_r
    palette = ["#2563eb", "#0d9488", "#d97706", "#7c3aed", "#dc2626", "#059669", "#4f46e5", "#64748b"]

    elems = [
        f'<svg viewBox="0 0 {w} {h}" width="100%" role="img" aria-label="COSMIC v3.4 mutational signature exposures">',
        f'<rect x="0" y="0" width="{w}" height="{h}" fill="#ffffff" rx="6"/>',
        f'<text x="{pad_l}" y="16" font-size="11" fill="#475569">Cosine similarity: {float(sig_doc.get("cosine_similarity", 0.0)):.3f} | Total SNVs: {int(sig_doc.get("total_snvs", 0))} | UV CC&gt;TT (DBS1): {int(sig_doc.get("uv_dbs1_cc_to_tt_count", 0))}</text>',
    ]
    for i, exp in enumerate(top):
        frac = max(0.0, min(1.0, float(exp.get("fraction", 0.0))))
        y = pad_t + i * row_h
        bw = frac * plot_w
        color = palette[i % len(palette)]
        elems.append(f'<text x="{pad_l - 10}" y="{y + 17}" text-anchor="end" font-size="12" font-weight="600" fill="#0f172a">{html.escape(str(exp["signature"]))}</text>')
        elems.append(f'<rect x="{pad_l}" y="{y + 4}" width="{plot_w}" height="18" fill="#f1f5f9" rx="3"/>')
        elems.append(f'<rect x="{pad_l}" y="{y + 4}" width="{max(2.0, bw):.1f}" height="18" fill="{color}" rx="3"/>')
        elems.append(f'<text x="{pad_l + plot_w + 8}" y="{y + 17}" font-size="11" fill="#334155">{frac * 100:.1f}% ({float(exp.get("estimated_mutations", 0)):.0f})</text>')
    elems.append("</svg>")
    return "\n".join(elems)


def _svg_hla_apm_matrix(hla_doc: Mapping[str, Any] | None) -> str:
    if not hla_doc:
        return "<p class='muted'>No HLA/APM profiling data available.</p>"
    alleles = list(hla_doc.get("allele_statuses") or ())
    apm = dict(hla_doc.get("apm_gene_tpm") or {})
    if not alleles and not apm:
        return "<p class='muted'>No HLA alleles or APM TPM records available.</p>"
    rows = len(alleles)
    w = 780
    row_h = 28
    pad_l, pad_r, pad_t = 175, 160, 26
    h = max(90, pad_t + rows * row_h + 24)
    bar_w = w - pad_l - pad_r
    status_color = {
        "intact": "#16a34a",
        "lost_dna": "#dc2626",
        "silenced_rna": "#d97706",
        "mutated": "#9333ea",
        "low_expression": "#f59e0b",
        "unassessed": "#64748b",
    }
    elems = [
        f'<svg viewBox="0 0 {w} {h}" width="100%" role="img" aria-label="HLA allele DNA CN and RNA ASE status">',
        f'<rect x="0" y="0" width="{w}" height="{h}" fill="#ffffff" rx="6"/>',
        f'<text x="{pad_l}" y="16" font-size="11" fill="#475569">HLA Allele Status (bar = RNA ASE fraction when available; color = integrity state)</text>',
    ]
    for i, a in enumerate(alleles):
        y = pad_t + i * row_h
        st = str(a.get("status", "intact"))
        col = status_color.get(st, "#64748b")
        rna_f = a.get("rna_allele_fraction")
        dna_cn = a.get("dna_copy_number")
        frac = float(rna_f) if rna_f is not None else (0.0 if a.get("loh_lost") else 0.5)
        elems.append(f'<text x="{pad_l - 10}" y="{y + 17}" text-anchor="end" font-size="11" font-weight="600" fill="#0f172a">{html.escape(str(a.get("allele", "")))}</text>')
        elems.append(f'<rect x="{pad_l}" y="{y + 4}" width="{bar_w}" height="16" fill="#f1f5f9" rx="3"/>')
        elems.append(f'<rect x="{pad_l}" y="{y + 4}" width="{max(4.0, min(1.0, frac) * bar_w):.1f}" height="16" fill="{col}" rx="3"/>')
        cn_txt = f"CN={float(dna_cn):.1f}" if dna_cn is not None else "CN=n/a"
        elems.append(f'<text x="{pad_l + bar_w + 8}" y="{y + 16}" font-size="11" fill="#334155">{html.escape(st)} ({cn_txt})</text>')
    elems.append("</svg>")
    return "\n".join(elems)


def render_sample_report_html(report: SampleReport) -> str:
    """Render a self-contained zero-JS HTML/SVG 'Make Sense of the Sample' Report."""
    badge_html: list[str] = []
    for b in report.badges:
        badge_html.append(
            f"<div class='badge badge-{html.escape(b.status)}'>"
            f"<div class='badge-label'>{html.escape(b.label)}</div>"
            f"<div class='badge-val'>{html.escape(b.value)}</div>"
            + (f"<div class='badge-detail'>{html.escape(b.detail)}</div>" if b.detail else "")
            + "</div>"
        )

    vaf_hist = (report.variant_qc or {}).get("vaf_histogram") or {}
    hla_doc = (report.tumor_profile or {}).get("hla_apm")

    # Driver table
    driver_rows = []
    for d in report.drivers:
        bi = "YES (biallelic)" if d.get("biallelic_inactivation") else "no"
        vaf_s = "" if d.get("vaf") is None else f"{float(d['vaf']):.2f}"
        cn_s = ("" if d.get("total_cn") is None else str(d["total_cn"])) + (" (LOH)" if d.get("is_loh") else "")
        tpm_s = "" if d.get("rna_tpm") is None else f"{float(d['rna_tpm']):.1f}"
        driver_rows.append(
            "<tr>"
            f"<td><strong>{html.escape(str(d.get('gene', '')))}</strong></td>"
            f"<td>{html.escape(str(d.get('role', '')))}</td>"
            f"<td>{html.escape(str(d.get('protein_change', '')))}</td>"
            f"<td>{html.escape(str(d.get('consequence', '')))}</td>"
            f"<td>{vaf_s}</td>"
            f"<td>{html.escape(cn_s)}</td>"
            f"<td>{tpm_s}</td>"
            f"<td>{html.escape(bi)}</td>"
            f"<td>{html.escape(str(d.get('hotspot_note') or ''))}</td>"
            "</tr>"
        )

    # Vaccine candidates table
    cand_rows = []
    for c in report.vaccine_candidates:
        ccf_s = "" if c.get("ccf") is None else f"{float(c['ccf']):.2f}"
        rna_s = "" if c.get("mutant_rna_reads") is None else str(c["mutant_rna_reads"])
        score_s = "" if c.get("presentation_score") is None else f"{float(c['presentation_score']):.3f}"
        dist_s = "" if c.get("self_proteome_distance") is None else str(c["self_proteome_distance"])
        cand_rows.append(
            "<tr>"
            f"<td>{html.escape(str(c.get('rank', '')))}</td>"
            f"<td><code>{html.escape(str(c.get('peptide', '')))}</code></td>"
            f"<td>{html.escape(str(c.get('gene', '')))}</td>"
            f"<td>{html.escape(str(c.get('mutation', '')))}</td>"
            f"<td>{html.escape(str(c.get('antigen_class', '')))}</td>"
            f"<td>{ccf_s}</td>"
            f"<td>{rna_s}</td>"
            f"<td>{html.escape(str(c.get('presenting_hla', '')))} ({html.escape(str(c.get('hla_status', 'intact')))})</td>"
            f"<td>{score_s}</td>"
            f"<td>{dist_s}</td>"
            "</tr>"
        )

    # Provenance & I/O attribution section
    prov_html = "<p class='muted'>No execution run report attached.</p>"
    if report.run_report:
        rr = report.run_report
        io_rows = rr.get("bandwidth_and_stalls") or []
        io_tr = "".join(
            f"<tr><td>{html.escape(str(r.get('stage_id', '')))}</td>"
            f"<td>{r.get('gcs_read_mib_s', '')}</td>"
            f"<td>{r.get('gcs_write_mib_s', '')}</td>"
            f"<td>{r.get('mean_cpu_pct', '')}</td>"
            f"<td>{r.get('mean_gpu_pct', '')}</td>"
            f"<td>{r.get('estimated_io_stall_pct', '')}%</td>"
            f"<td>{html.escape(str(r.get('dominant_tier', '')))}</td></tr>"
            for r in io_rows
        )
        prov_html = (
            f"<p>Run ID: <code>{html.escape(str(rr.get('run_id', 'n/a')))}</code> | "
            f"Elapsed: <strong>{rr.get('wall_clock_s', 'n/a')} s</strong> | "
            f"Estimated Cost: <strong>${rr.get('estimated_total_usd', 'n/a')}</strong></p>"
            + (
                "<table><thead><tr><th>Stage</th><th>GCS Read MiB/s</th><th>GCS Write MiB/s</th>"
                "<th>Mean CPU %</th><th>Mean GPU %</th><th>Est. I/O Stall</th><th>Dominant Tier</th></tr></thead>"
                f"<tbody>{io_tr}</tbody></table>"
                if io_tr
                else ""
            )
        )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Magnetar Sample Report — {html.escape(report.patient_id)}</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; color: #0f172a; background: #f8fafc; margin: 0; padding: 24px; line-height: 1.45; }}
  .wrap {{ max-width: 1040px; margin: 0 auto; }}
  header {{ background: #0f172a; color: #f8fafc; padding: 20px 24px; border-radius: 10px; margin-bottom: 20px; }}
  header h1 {{ margin: 0 0 6px 0; font-size: 22px; }}
  header .sub {{ font-size: 13px; color: #cbd5e1; }}
  .badges {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(210px, 1fr)); gap: 12px; margin-bottom: 22px; }}
  .badge {{ background: #fff; border-radius: 8px; padding: 12px 14px; border-left: 5px solid #64748b; box-shadow: 0 1px 2px rgba(15,23,42,0.06); }}
  .badge-pass {{ border-left-color: #16a34a; }}
  .badge-warn {{ border-left-color: #d97706; }}
  .badge-fail {{ border-left-color: #dc2626; background: #fef2f2; }}
  .badge-info {{ border-left-color: #2563eb; }}
  .badge-label {{ font-size: 11px; text-transform: uppercase; letter-spacing: 0.04em; color: #64748b; font-weight: 600; }}
  .badge-val {{ font-size: 16px; font-weight: 700; margin-top: 2px; }}
  .badge-detail {{ font-size: 11px; color: #475569; margin-top: 3px; }}
  section {{ background: #fff; border-radius: 10px; padding: 18px 20px; margin-bottom: 18px; box-shadow: 0 1px 2px rgba(15,23,42,0.06); }}
  h2 {{ margin: 0 0 12px 0; font-size: 16px; border-bottom: 1px solid #e2e8f0; padding-bottom: 6px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12.5px; }}
  th, td {{ text-align: left; padding: 7px 8px; border-bottom: 1px solid #e2e8f0; }}
  th {{ background: #f1f5f9; font-weight: 600; color: #334155; }}
  code {{ background: #f1f5f9; padding: 1px 5px; border-radius: 4px; font-size: 12px; }}
  .muted {{ color: #64748b; font-size: 13px; }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>Magnetar Sample Report: {html.escape(report.patient_id)}</h1>
    <div class="sub">Specimen: {html.escape(report.specimen_id)} | Build: {html.escape(report.genome_build)} | Cancer Type: {html.escape(report.cancer_type or "unspecified")} | Generated: {html.escape(report.generated_at_utc)}</div>
  </header>

  <div class="badges">{"".join(badge_html)}</div>

  <section>
    <h2>1. Genome-Wide Copy Number &amp; LOH Ideogram</h2>
    {_svg_cn_ideogram(report.cn_segments)}
  </section>

  <section>
    <h2>2. Somatic VAF Distribution</h2>
    {_svg_vaf_histogram(vaf_hist)}
  </section>

  <section>
    <h2>3. COSMIC v3.4 Mutational Signature Decomposition</h2>
    {_svg_signatures_barplot(report.signatures)}
  </section>

  <section>
    <h2>4. HLA Allele Copy Number, LOH &amp; RNA ASE Integrity</h2>
    {_svg_hla_apm_matrix(hla_doc)}
  </section>

  <section>
    <h2>5. Canonical Drivers, Tumor Suppressors &amp; Biallelic Inactivation</h2>
    {("<table><thead><tr><th>Gene</th><th>Role</th><th>Change</th><th>Consequence</th><th>VAF</th><th>CN / LOH</th><th>RNA TPM</th><th>Biallelic</th><th>Note</th></tr></thead><tbody>" + "".join(driver_rows) + "</tbody></table>") if driver_rows else "<p class='muted'>No canonical driver variants annotated.</p>"}
  </section>

  <section>
    <h2>6. Prioritized Vaccine-Candidate Evidence</h2>
    {("<table><thead><tr><th>Rank</th><th>Peptide</th><th>Gene</th><th>Mutation</th><th>Class</th><th>CCF</th><th>Mut RNA Reads</th><th>Presenting HLA</th><th>Score</th><th>Self Dist</th></tr></thead><tbody>" + "".join(cand_rows) + "</tbody></table>") if cand_rows else "<p class='muted'>No vaccine candidates provided.</p>"}
  </section>

  <section>
    <h2>7. Pipeline Execution, Cost &amp; I/O Provenance</h2>
    {prov_html}
  </section>
</div>
</body>
</html>
"""


def write_sample_report(report: SampleReport, output_dir: str | Path) -> dict[str, Path]:
    """Write ``sample_report.html`` (zero-JS) and ``sample_report.yaml`` to ``output_dir``."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    html_path = out / "sample_report.html"
    yaml_path = out / "sample_report.yaml"
    html_path.write_text(render_sample_report_html(report), encoding="utf-8")
    yaml_path.write_text(dumps_yaml(report.to_dict()), encoding="utf-8")
    return {"html": html_path, "yaml": yaml_path}
