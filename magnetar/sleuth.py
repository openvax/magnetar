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

"""Holistic sample-set sleuthing & biological QC engine for ``magnetar``.

Instead of dumping noisy MultiQC HTML, ``magnetar sleuth`` produces concise,
high-signal scientific sanity checks across a patient's full sample set:

1. **Sample-swap & tumor-in-normal (TiN) checks** across DNA/RNA/long/short-read VCFs.
2. **Cross-platform & replicate somatic agreement** (short-read vs long-read, WES vs WGS).
3. **Multi-site / multi-timepoint clonal sharing** (truncal vs branch/private variants,
   canonical cancer drivers, and immune-escape ``B2M``/``JAK1``/``JAK2``/``HLA-*`` alerts).
4. **Bulk RNA lineage sleuthing, organ contamination, MHC/APM health & Trufflepig
   deconvolution / cancer-type matching** (explicitly de-emphasizing therapy recommendations).
"""

from __future__ import annotations

import csv
import json
import math
import statistics
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .compare import _pearson
from .consensus import (
    _extract_vaf_and_dp,
    _open_vcf_text,
    _parse_info_field,
    _pick_tumor_sample_index,
    normalize_allele,
)

SLEUTH_REPORT_SCHEMA = "magnetar.sleuth_report.v1"

# Curated canonical cancer lineage expression marker panels (gene symbols)
LINEAGE_MARKER_PANELS: dict[str, tuple[str, ...]] = {
    "SKCM": ("MLANA", "PMEL", "TYR", "SOX10", "MITF", "DCT"),
    "LUAD": ("NKX2-1", "NAPSA", "SFTPB", "SFTPC", "SFTA2", "SCGB1A1"),
    "LUSC": ("TP63", "KRT5", "KRT6A", "SOX2", "DSG3", "PTHLH"),
    "COAD": ("CDX2", "GPA33", "KRT20", "LGALS4", "NOXO1", "MYO1A"),
    "BRCA": ("ESR1", "GATA3", "FOXA1", "PGR", "SCGB2A2", "TRPS1"),
    "PRAD": ("KLK3", "KLK2", "AR", "NKX3-1", "FOLH1", "TMPRSS2"),
    "LIHC": ("ALB", "APOB", "HP", "SERPINA1", "FGA", "FGB"),
    "KIRC": ("CA9", "PAX8", "NDUFA4L2", "SLC6A3", "ANGPTL4"),
    "PAAD": ("MUC1", "KRT19", "CEACAM5", "TFF1", "LAMC2"),
    "GBM": ("GFAP", "OLIG2", "SOX2", "BCAN", "OMG", "AQP4"),
}

IMMUNE_MARKERS: tuple[str, ...] = ("PTPRC", "CD3D", "CD3E", "CD8A", "GZMA", "PRF1", "MS4A1", "CD68")
STROMAL_MARKERS: tuple[str, ...] = ("COL1A1", "COL1A2", "FAP", "ACTA2", "PDGFRB")
APM_CLASS_I_MARKERS: tuple[str, ...] = ("HLA-A", "HLA-B", "HLA-C", "B2M", "TAP1", "TAP2", "PSMB8", "PSMB9", "NLRC5")
LIVER_BACKGROUND_MARKERS: tuple[str, ...] = ("ALB", "APOB", "HP", "FGA", "FGB")
BLOOD_BACKGROUND_MARKERS: tuple[str, ...] = ("HBB", "HBA1", "HBA2")

# Canonical oncology drivers & immune-escape genes
IMMUNE_ESCAPE_GENES: frozenset[str] = frozenset(
    {"B2M", "JAK1", "JAK2", "HLA-A", "HLA-B", "HLA-C", "TAP1", "TAP2", "NLRC5", "STAT1", "IFNGR1", "IFNGR2"}
)

CANCER_TYPE_EXPECTED_DRIVERS: dict[str, frozenset[str]] = {
    "SKCM": frozenset({"BRAF", "NRAS", "NF1", "KIT", "CDKN2A", "PTEN", "TP53", "TERT", "RAC1"}),
    "LUAD": frozenset({"KRAS", "EGFR", "TP53", "STK11", "KEAP1", "ALK", "RET", "MET", "ERBB2", "BRAF", "NF1"}),
    "LUSC": frozenset({"TP53", "CDKN2A", "PIK3CA", "NFE2L2", "KEAP1", "PTEN", "NOTCH1", "RB1"}),
    "COAD": frozenset({"APC", "TP53", "KRAS", "PIK3CA", "SMAD4", "BRAF", "FBXW7", "NRAS", "CTNNB1"}),
    "BRCA": frozenset({"TP53", "PIK3CA", "GATA3", "CDH1", "MAP3K1", "ERBB2", "BRCA1", "BRCA2", "PTEN", "ESR1"}),
    "PRAD": frozenset({"TP53", "SPOP", "FOXA1", "PTEN", "AR", "BRCA2", "ATM", "CDK12", "RB1"}),
    "LIHC": frozenset({"TERT", "TP53", "CTNNB1", "AXIN1", "ARID1A", "ARID2", "ALB"}),
    "KIRC": frozenset({"VHL", "PBRM1", "SETD2", "BAP1", "MTOR", "PIK3CA", "PTEN", "TP53"}),
    "PAAD": frozenset({"KRAS", "TP53", "CDKN2A", "SMAD4", "RNF43", "ARID1A", "BRCA2"}),
    "GBM": frozenset({"TERT", "EGFR", "PTEN", "TP53", "NF1", "IDH1", "PIK3CA", "RB1", "PDGFRA"}),
}

PAN_CANCER_DRIVER_GENES: frozenset[str] = frozenset().union(*CANCER_TYPE_EXPECTED_DRIVERS.values()) | IMMUNE_ESCAPE_GENES

# High-frequency GRCh38 hotspot coordinates (chrom, pos, ref, alt) -> (gene, label)
KNOWN_GRCH38_HOTSPOTS: dict[tuple[str, int, str, str], tuple[str, str]] = {
    ("chr7", 140753336, "A", "T"): ("BRAF", "BRAF p.V600E"),
    ("chr12", 25245350, "C", "A"): ("KRAS", "KRAS p.G12V"),
    ("chr12", 25245350, "C", "T"): ("KRAS", "KRAS p.G12D"),
    ("chr12", 25245351, "C", "A"): ("KRAS", "KRAS p.G12C"),
    ("chr12", 25245347, "C", "T"): ("KRAS", "KRAS p.G13D"),
    ("chr7", 55191822, "T", "G"): ("EGFR", "EGFR p.L858R"),
    ("chr7", 55181378, "C", "T"): ("EGFR", "EGFR p.T790M"),
    ("chr1", 114713909, "T", "C"): ("NRAS", "NRAS p.Q61R"),
    ("chr1", 114713908, "G", "T"): ("NRAS", "NRAS p.Q61K"),
    ("chr3", 179218303, "G", "A"): ("PIK3CA", "PIK3CA p.E545K"),
    ("chr3", 179234297, "A", "G"): ("PIK3CA", "PIK3CA p.H1047R"),
    ("chr2", 208248388, "C", "T"): ("IDH1", "IDH1 p.R132H"),
    ("chr17", 7675088, "C", "T"): ("TP53", "TP53 p.R175H"),
    ("chr17", 7674220, "C", "T"): ("TP53", "TP53 p.R248Q"),
    ("chr17", 7673802, "C", "T"): ("TP53", "TP53 p.R273H"),
}

# Explicit Trufflepig keys to IGNORE so therapy recommendations are de-emphasized in QC sleuthing
_THERAPY_KEYS_TO_STRIP = frozenset(
    {
        "therapies",
        "therapy_recommendations",
        "drug_recommendations",
        "drugs",
        "treatments",
        "clinical_trials",
        "actionable_therapies",
        "recommended_therapies",
    }
)


@dataclass(frozen=True)
class SleuthFinding:
    """One concise, actionable QC finding."""

    severity: str  # "PASS" | "INFO" | "WARN" | "ALERT"
    category: str
    code: str
    summary: str
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _normalize_gt(raw_gt: str) -> str | None:
    if not raw_gt or raw_gt in (".", "./.", ".|."):
        return None
    alleles = raw_gt.replace("|", "/").split("/")
    if len(alleles) != 2 or any(a == "." for a in alleles):
        return None
    if alleles[0] == "0" and alleles[1] == "0":
        return "0/0"
    if "0" in alleles:
        return "0/1"
    return "1/1"


def _load_germline_genotypes(vcf_path: Path) -> dict[tuple[str, int, str, str], str]:
    gts: dict[tuple[str, int, str, str], str] = {}
    with _open_vcf_text(vcf_path) as fh:
        for line in fh:
            if not line or line.startswith("#"):
                continue
            cols = line.rstrip("\r\n").split("\t")
            if len(cols) < 10:
                continue
            if cols[6] not in ("PASS", "."):
                continue
            ref, alt = cols[3].upper(), cols[4].split(",")[0].upper()
            if len(ref) != 1 or len(alt) != 1:
                continue
            try:
                pos = int(cols[1])
            except ValueError:
                continue
            fmt_keys = cols[8].split(":")
            if "GT" not in fmt_keys:
                continue
            gt_idx = fmt_keys.index("GT")
            sample_vals = cols[9].split(":")
            if gt_idx >= len(sample_vals):
                continue
            gt = _normalize_gt(sample_vals[gt_idx])
            if gt is not None:
                gts[(cols[0], pos, ref, alt)] = gt
    return gts


def check_sample_swaps(
    germline_vcfs: Mapping[str, str | Path],
) -> tuple[list[dict[str, Any]], list[SleuthFinding]]:
    """Pairwise germline SNP genotype concordance across samples/modalities to catch sample swaps."""
    loaded: dict[str, dict[tuple[str, int, str, str], str]] = {}
    for label, path in germline_vcfs.items():
        p = Path(path).expanduser().resolve()
        if not p.is_file():
            raise FileNotFoundError(f"Germline/fingerprint VCF not found for {label!r}: {p}")
        loaded[label] = _load_germline_genotypes(p)

    labels = sorted(loaded)
    pairs: list[dict[str, Any]] = []
    findings: list[SleuthFinding] = []
    for i, a in enumerate(labels):
        for b in labels[i + 1 :]:
            ga, gb = loaded[a], loaded[b]
            shared = set(ga) & set(gb)
            n_shared = len(shared)
            n_match = sum(1 for k in shared if ga[k] == gb[k])
            conc = (n_match / n_shared) if n_shared else None
            if n_shared < 5:
                status = "LOW_OVERLAP"
                findings.append(
                    SleuthFinding(
                        severity="WARN",
                        category="sample_swap",
                        code="LOW_FINGERPRINT_OVERLAP",
                        summary=f"Only {n_shared} shared germline SNPs between {a} and {b}.",
                        detail="Supply a broader germline SNP VCF to verify patient identity conclusively.",
                    )
                )
            elif conc is not None and conc < 0.75:
                status = "POSSIBLE_SAMPLE_SWAP"
                findings.append(
                    SleuthFinding(
                        severity="ALERT",
                        category="sample_swap",
                        code="POSSIBLE_SAMPLE_SWAP",
                        summary=f"Germline genotype concordance between {a} and {b} is only {conc:.1%} ({n_match}/{n_shared} SNPs)!",
                        detail="STOP and audit sample labeling before running Vaxrank — likely sample swap or wrong donor.",
                    )
                )
            elif conc is not None and conc < 0.90:
                status = "BORDERLINE"
                findings.append(
                    SleuthFinding(
                        severity="WARN",
                        category="sample_swap",
                        code="BORDERLINE_CONCORDANCE",
                        summary=f"Borderline germline concordance ({conc:.1%}, {n_match}/{n_shared}) between {a} and {b}.",
                        detail="Could reflect severe LOH, cross-sample contamination, or low-coverage RNA editing.",
                    )
                )
            else:
                status = "MATCH"
            pairs.append(
                {
                    "sample_a": a,
                    "sample_b": b,
                    "shared_snps": n_shared,
                    "matching_snps": n_match,
                    "concordance": round(conc, 4) if conc is not None else None,
                    "status": status,
                }
            )
    if pairs and not any(f.severity in ("ALERT", "WARN") for f in findings):
        findings.append(
            SleuthFinding(
                severity="PASS",
                category="sample_swap",
                code="PATIENT_IDENTITY_VERIFIED",
                summary=f"All {len(pairs)} sample pair(s) share matching germline SNP fingerprints (>=90% concordance).",
            )
        )
    return pairs, findings


def _load_somatic_records(
    vcf_path: Path,
) -> tuple[dict[tuple[str, int, str, str], dict[str, Any]], list[float]]:
    """Load PASS somatic SNVs/indels with tumor VAF, normal VAF (for TiN check), and gene symbol."""
    calls: dict[tuple[str, int, str, str], dict[str, Any]] = {}
    tin_normal_vafs: list[float] = []
    sample_names: list[str] = []
    tumor_idx: int | None = None
    normal_idx: int | None = None

    with _open_vcf_text(vcf_path) as fh:
        for line in fh:
            if not line or line.startswith("##"):
                continue
            if line.startswith("#CHROM"):
                cols = line.rstrip("\r\n").split("\t")
                sample_names = cols[9:] if len(cols) > 9 else []
                tumor_idx = _pick_tumor_sample_index(sample_names)
                if len(sample_names) >= 2 and tumor_idx is not None:
                    normal_idx = 1 - tumor_idx if tumor_idx in (0, 1) else 0
                continue
            cols = line.rstrip("\r\n").split("\t")
            if len(cols) < 8 or cols[6] not in ("PASS", "."):
                continue
            try:
                pos = int(cols[1])
            except ValueError:
                continue
            info_map = _parse_info_field(cols[7])
            fmt_keys = cols[8].split(":") if len(cols) > 8 else []
            tum_vals = cols[9 + tumor_idx].split(":") if (tumor_idx is not None and len(cols) > 9 + tumor_idx) else []
            norm_vals = cols[9 + normal_idx].split(":") if (normal_idx is not None and len(cols) > 9 + normal_idx) else []

            gene = (info_map.get("GENE") or info_map.get("SYMBOL") or "").strip().upper()
            if not gene and "ANN" in info_map:
                ann_parts = info_map["ANN"].split(",")[0].split("|")
                if len(ann_parts) > 3 and ann_parts[3].strip():
                    gene = ann_parts[3].strip().upper()
            elif not gene and "CSQ" in info_map:
                csq_parts = info_map["CSQ"].split(",")[0].split("|")
                if len(csq_parts) > 3 and csq_parts[3].strip():
                    gene = csq_parts[3].strip().upper()

            for alt_idx, alt in enumerate(cols[4].split(",")):
                if not alt or alt == ".":
                    continue
                key = normalize_allele(cols[0], pos, cols[3], alt)
                t_vaf, t_dp = _extract_vaf_and_dp(info_map, fmt_keys, tum_vals, alt_idx, key[3])
                n_vaf: float | None = None
                if norm_vals:
                    n_vaf, _ = _extract_vaf_and_dp({}, fmt_keys, norm_vals, alt_idx, key[3])
                    if t_vaf is not None and t_vaf >= 0.15 and n_vaf is not None:
                        tin_normal_vafs.append(n_vaf)
                hotspot = KNOWN_GRCH38_HOTSPOTS.get(key)
                if not gene and hotspot is not None:
                    gene = hotspot[0]
                calls[key] = {
                    "vaf": t_vaf,
                    "dp": t_dp,
                    "normal_vaf": n_vaf,
                    "gene": gene or None,
                    "hotspot": hotspot[1] if hotspot else None,
                }
    return calls, tin_normal_vafs


def check_replicate_agreement(
    assay_somatic_vcfs: Mapping[str, str | Path],
) -> tuple[list[dict[str, Any]], list[SleuthFinding], dict[str, dict[tuple[str, int, str, str], dict[str, Any]]]]:
    """Audit agreement across short-read, long-read, WES, and WGS somatic VCFs + tumor-in-normal TiN."""
    loaded: dict[str, dict[tuple[str, int, str, str], dict[str, Any]]] = {}
    findings: list[SleuthFinding] = []
    for label, path in assay_somatic_vcfs.items():
        p = Path(path).expanduser().resolve()
        if not p.is_file():
            raise FileNotFoundError(f"Somatic VCF not found for {label!r}: {p}")
        calls, tin_vafs = _load_somatic_records(p)
        loaded[label] = calls
        if len(tin_vafs) >= 3:
            elevated = [v for v in tin_vafs if v >= 0.03]
            frac_elev = len(elevated) / len(tin_vafs)
            med_n = statistics.median(tin_vafs)
            if frac_elev >= 0.25 or med_n >= 0.02:
                findings.append(
                    SleuthFinding(
                        severity="WARN",
                        category="contamination",
                        code="TUMOR_IN_NORMAL",
                        summary=f"Possible tumor-in-normal (TiN) contamination in {label}: {len(elevated)}/{len(tin_vafs)} somatic sites have normal VAF >= 3% (median {med_n:.1%}).",
                        detail="Consider somatic rescue / tumor-only cross-check so true clonal neoantigens aren't over-filtered by normal reads.",
                    )
                )

    labels = sorted(loaded)
    matrix: list[dict[str, Any]] = []
    for i, a in enumerate(labels):
        for b in labels[i + 1 :]:
            ca, cb = loaded[a], loaded[b]
            ka, kb = set(ca), set(cb)
            shared = ka & kb
            union_n = len(ka | kb)
            min_n = min(len(ka), len(kb))
            jacc = (len(shared) / union_n) if union_n else 1.0
            overlap_coef = (len(shared) / min_n) if min_n else 1.0
            vaf_pairs: list[tuple[float, float]] = []
            for k in sorted(shared):
                va, vb = ca[k]["vaf"], cb[k]["vaf"]
                if va is not None and vb is not None:
                    vaf_pairs.append((va, vb))
            r_vaf = _pearson([x for x, _ in vaf_pairs], [y for _, y in vaf_pairs]) if vaf_pairs else None
            med_diff = round(statistics.median(abs(x - y) for x, y in vaf_pairs), 4) if vaf_pairs else None
            matrix.append(
                {
                    "assay_a": a,
                    "assay_b": b,
                    "n_a": len(ka),
                    "n_b": len(kb),
                    "shared": len(shared),
                    "jaccard": round(jacc, 4),
                    "overlap_coefficient": round(overlap_coef, 4),
                    "vaf_pearson_r": r_vaf,
                    "median_abs_vaf_diff": med_diff,
                }
            )
            if min_n >= 5 and overlap_coef < 0.50:
                findings.append(
                    SleuthFinding(
                        severity="ALERT",
                        category="replicate_agreement",
                        code="REPLICATE_DISCORDANCE",
                        summary=f"Low somatic agreement between {a} and {b}: overlap coefficient={overlap_coef:.2f}, Jaccard={jacc:.2f} ({len(shared)}/{min_n}).",
                        detail="Check for sample swap, genome build mismatch (GRCh37 vs GRCh38), or broken caller parameters.",
                    )
                )
            elif min_n >= 5 and overlap_coef < 0.75:
                findings.append(
                    SleuthFinding(
                        severity="WARN",
                        category="replicate_agreement",
                        code="MODERATE_REPLICATE_AGREEMENT",
                        summary=f"Moderate somatic overlap between {a} and {b} (overlap={overlap_coef:.2f}, Jaccard={jacc:.2f}).",
                    )
                )
    if matrix and not any(f.category == "replicate_agreement" for f in findings):
        findings.append(
            SleuthFinding(
                severity="PASS",
                category="replicate_agreement",
                code="REPLICATES_AGREE",
                summary=f"Strong cross-platform/replicate somatic concordance across all {len(matrix)} assay pair(s).",
            )
        )
    return matrix, findings, loaded


def analyze_multisite_clonality(
    site_vcfs: Mapping[str, str | Path],
    *,
    annotated_cancer_type: str | None = None,
) -> tuple[dict[str, Any], list[SleuthFinding]]:
    """Identify truncal/shared clonal mutations, drivers, and immune-escape events across sites/timepoints."""
    by_site: dict[str, dict[tuple[str, int, str, str], dict[str, Any]]] = {}
    for label, path in site_vcfs.items():
        p = Path(path).expanduser().resolve()
        if not p.is_file():
            raise FileNotFoundError(f"Tumor site VCF not found for {label!r}: {p}")
        calls, _ = _load_somatic_records(p)
        by_site[label] = calls

    sites = sorted(by_site)
    n_sites = len(sites)
    presence: dict[tuple[str, int, str, str], list[str]] = defaultdict(list)
    meta_by_key: dict[tuple[str, int, str, str], dict[str, Any]] = {}
    for s in sites:
        for k, meta in by_site[s].items():
            presence[k].append(s)
            if k not in meta_by_key or (meta_by_key[k]["gene"] is None and meta["gene"] is not None):
                meta_by_key[k] = meta

    truncal_keys = [k for k, sl in presence.items() if len(sl) == n_sites]
    branch_keys = [k for k, sl in presence.items() if 1 < len(sl) < n_sites]
    private_keys = [k for k, sl in presence.items() if len(sl) == 1]
    total_unique = len(presence)
    truncal_frac = round(len(truncal_keys) / total_unique, 4) if total_unique else 0.0

    drivers_found: list[dict[str, Any]] = []
    immune_escape_hits: list[dict[str, Any]] = []
    for k, sl in sorted(presence.items()):
        meta = meta_by_key[k]
        gene = meta.get("gene")
        if gene and gene in PAN_CANCER_DRIVER_GENES:
            vafs = {s: by_site[s][k]["vaf"] for s in sl if by_site[s][k]["vaf"] is not None}
            entry = {
                "gene": gene,
                "hotspot": meta.get("hotspot"),
                "variant": f"{k[0]}:{k[1]}:{k[2]}>{k[3]}",
                "clonality": "truncal" if len(sl) == n_sites else ("shared_branch" if len(sl) > 1 else "private"),
                "sites": sl,
                "vafs": vafs,
            }
            drivers_found.append(entry)
            if gene in IMMUNE_ESCAPE_GENES:
                immune_escape_hits.append(entry)

    findings: list[SleuthFinding] = []
    if n_sites >= 2:
        if truncal_frac < 0.15 and total_unique >= 5:
            findings.append(
                SleuthFinding(
                    severity="ALERT",
                    category="multisite_clonality",
                    code="LOW_TRUNCAL_SHARING",
                    summary=f"Very low truncal mutation sharing across {', '.join(sites)} ({len(truncal_keys)}/{total_unique}, {truncal_frac:.1%}).",
                    detail="Samples may represent independent primaries, extreme purity/coverage dropout, or a mislabeled sample.",
                )
            )
        else:
            findings.append(
                SleuthFinding(
                    severity="PASS",
                    category="multisite_clonality",
                    code="TRUNCAL_CLONE_CONFIRMED",
                    summary=f"Identified {len(truncal_keys)} truncal clonal mutation(s) shared across all {n_sites} sites/timepoints ({truncal_frac:.1%} of {total_unique} unique calls).",
                )
            )

    if immune_escape_hits:
        genes_s = ", ".join(sorted({d["gene"] for d in immune_escape_hits}))
        findings.append(
            SleuthFinding(
                severity="WARN",
                category="immune_escape",
                code="IMMUNE_ESCAPE_DRIVER_MUTATED",
                summary=f"Somatic mutation(s) detected in antigen-presentation / IFN-γ pathway gene(s): {genes_s}.",
                detail="Verify HLA/APM expression and clonal status before prioritizing vaccine targets.",
            )
        )

    if annotated_cancer_type and drivers_found:
        ct = annotated_cancer_type.strip().upper()
        expected = CANCER_TYPE_EXPECTED_DRIVERS.get(ct)
        if expected:
            matched = sorted({d["gene"] for d in drivers_found if d["gene"] in expected})
            if matched:
                findings.append(
                    SleuthFinding(
                        severity="PASS",
                        category="driver_concordance",
                        code="EXPECTED_DRIVERS_PRESENT",
                        summary=f"Canonical {ct} driver(s) detected: {', '.join(matched)}.",
                    )
                )

    summary = {
        "sites": sites,
        "per_site_counts": {s: len(by_site[s]) for s in sites},
        "total_unique_mutations": total_unique,
        "truncal_count": len(truncal_keys),
        "branch_count": len(branch_keys),
        "private_count": len(private_keys),
        "truncal_fraction": truncal_frac,
        "drivers_detected": drivers_found,
        "immune_escape_hits": immune_escape_hits,
    }
    return summary, findings


def load_trufflepig_sleuthing_summary(trufflepig_path: str | Path) -> dict[str, Any]:
    """Extract sample-sleuthing signals from Trufflepig output (deconvolution, purity, cancer type).

    Explicitly strips therapy/drug recommendation sections so QC stays focused on
    understanding sample composition, purity, and tissue/cancer-type identity.
    """
    p = Path(trufflepig_path).expanduser().resolve()
    json_files: list[Path] = []
    if p.is_file():
        json_files = [p]
    elif p.is_dir():
        json_files = sorted(p.rglob("*.json"))
    else:
        raise FileNotFoundError(f"Trufflepig path not found: {p}")

    inferred_type: str | None = None
    top_candidates: list[dict[str, Any]] = []
    deconvolution: dict[str, float] = {}
    rna_purity: dict[str, Any] = {}
    sources_read: list[str] = []

    for jf in json_files:
        try:
            raw = json.loads(jf.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(raw, dict):
            continue
        sources_read.append(jf.name)
        cleaned = {k: v for k, v in raw.items() if k.lower() not in _THERAPY_KEYS_TO_STRIP}

        # Purity evidence v1 schema (from trufflepig --purity-evidence)
        if cleaned.get("schema") == "openvax2.purity_evidence.v1" and isinstance(cleaned.get("estimates"), list):
            for est in cleaned["estimates"]:
                if isinstance(est, dict) and est.get("assay") == "bulk_rna":
                    rna_purity = {
                        "point_estimate": est.get("point_estimate"),
                        "uncertainty": est.get("uncertainty"),
                        "qc": est.get("qc"),
                    }
                    ct_meta = (est.get("metadata") or {}).get("cancer_type")
                    if ct_meta and not inferred_type:
                        inferred_type = str(ct_meta).upper()

        # General Trufflepig JSON fields for cancer type & deconvolution
        for ct_key in ("inferred_cancer_type", "predicted_cancer_type", "top_cancer_type", "cancer_type"):
            val = cleaned.get(ct_key)
            if isinstance(val, str) and val.strip() and not inferred_type:
                inferred_type = val.strip().upper()
        for cand_key in ("cancer_type_candidates", "lineage_matches", "top_cancer_types"):
            cands = cleaned.get(cand_key)
            if isinstance(cands, list) and not top_candidates:
                top_candidates = [c for c in cands if isinstance(c, dict)][:5]
        for dec_key in ("deconvolution", "cell_type_fractions", "tme_composition", "cell_fractions"):
            dec = cleaned.get(dec_key)
            if isinstance(dec, dict):
                for cell_k, frac_v in dec.items():
                    if isinstance(frac_v, (int, float)):
                        deconvolution[str(cell_k)] = round(float(frac_v), 4)
        if not rna_purity and isinstance(cleaned.get("overall_estimate"), (int, float)):
            rna_purity = {
                "point_estimate": round(float(cleaned["overall_estimate"]), 4),
                "lower": cleaned.get("overall_lower"),
                "upper": cleaned.get("overall_upper"),
            }

    return {
        "sources_read": sources_read,
        "therapy_recommendations_excluded": True,
        "inferred_cancer_type": inferred_type,
        "top_cancer_type_candidates": top_candidates,
        "deconvolution_fractions": deconvolution,
        "rna_purity": rna_purity,
    }


def _load_symbol_tpm(tsv_path: Path) -> dict[str, float]:
    sym_tpm: dict[str, float] = {}
    with open(tsv_path, encoding="utf-8") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            sym = (row.get("gene_symbol") or row.get("symbol") or row.get("gene_id") or "").strip().upper()
            raw_v = row.get("tpm") or row.get("TPM")
            if not sym or raw_v is None:
                continue
            try:
                val = float(raw_v)
            except ValueError:
                continue
            sym_tpm[sym] = max(sym_tpm.get(sym, 0.0), val)
    return sym_tpm


def _panel_log2_score(sym_tpm: Mapping[str, float], markers: tuple[str, ...]) -> tuple[float, dict[str, float]]:
    present = {g: round(sym_tpm[g], 2) for g in markers if g in sym_tpm}
    if not present:
        return 0.0, {}
    score = sum(math.log2(max(0.0, v) + 1.0) for v in present.values()) / len(markers)
    return round(score, 3), present


def sleuth_bulk_rna(
    *,
    gene_expression_tsv: str | Path | None = None,
    trufflepig_path: str | Path | None = None,
    annotated_cancer_type: str | None = None,
) -> tuple[dict[str, Any], list[SleuthFinding]]:
    """Audit bulk RNA lineage identity, organ contamination, MHC/APM health, and Trufflepig deconvolution."""
    findings: list[SleuthFinding] = []
    result: dict[str, Any] = {}
    ann_ct = annotated_cancer_type.strip().upper() if annotated_cancer_type else None

    tp_summary: dict[str, Any] = {}
    if trufflepig_path is not None:
        tp_summary = load_trufflepig_sleuthing_summary(trufflepig_path)
        result["trufflepig"] = tp_summary

    marker_inferred_ct: str | None = None
    if gene_expression_tsv is not None:
        sym_tpm = _load_symbol_tpm(Path(gene_expression_tsv).expanduser().resolve())
        lineage_scores: dict[str, dict[str, Any]] = {}
        for ct, panel in LINEAGE_MARKER_PANELS.items():
            sc, hits = _panel_log2_score(sym_tpm, panel)
            lineage_scores[ct] = {"score_log2_tpm": sc, "markers": hits}
        ranked = sorted(lineage_scores.items(), key=lambda kv: kv[1]["score_log2_tpm"], reverse=True)
        top_ct, top_info = ranked[0]
        second_score = ranked[1][1]["score_log2_tpm"] if len(ranked) > 1 else 0.0
        if top_info["score_log2_tpm"] >= 2.5 and (top_info["score_log2_tpm"] - second_score) >= 0.75:
            marker_inferred_ct = top_ct

        imm_sc, imm_hits = _panel_log2_score(sym_tpm, IMMUNE_MARKERS)
        str_sc, str_hits = _panel_log2_score(sym_tpm, STROMAL_MARKERS)
        apm_sc, apm_hits = _panel_log2_score(sym_tpm, APM_CLASS_I_MARKERS)
        liv_sc, liv_hits = _panel_log2_score(sym_tpm, LIVER_BACKGROUND_MARKERS)
        bld_sc, bld_hits = _panel_log2_score(sym_tpm, BLOOD_BACKGROUND_MARKERS)

        result["expression_sleuthing"] = {
            "n_genes_loaded": len(sym_tpm),
            "marker_inferred_cancer_type": marker_inferred_ct,
            "top_lineage_scores": [
                {"cancer_type": ct, "score_log2_tpm": info["score_log2_tpm"], "markers": info["markers"]}
                for ct, info in ranked[:4]
            ],
            "microenvironment": {
                "immune_log2_score": imm_sc,
                "immune_markers": imm_hits,
                "stromal_log2_score": str_sc,
                "stromal_markers": str_hits,
                "apm_class_i_log2_score": apm_sc,
                "apm_markers": apm_hits,
            },
            "background_contamination": {
                "liver_hepatocyte_score": liv_sc,
                "liver_markers": liv_hits,
                "erythrocyte_blood_score": bld_sc,
                "blood_markers": bld_hits,
            },
        }

        # Organ/blood contamination sleuthing
        if liv_sc >= 5.0 and (ann_ct or marker_inferred_ct) != "LIHC":
            findings.append(
                SleuthFinding(
                    severity="INFO",
                    category="rna_contamination",
                    code="LIVER_BACKGROUND_DETECTED",
                    summary=f"Strong hepatocyte/liver background RNA detected (ALB/APOB/HP score={liv_sc:.2f}) in non-LIHC sample.",
                    detail="Expected for liver metastases — expect normal liver dilution in bulk RNA purity & TPM.",
                )
            )
        if bld_sc >= 7.0:
            findings.append(
                SleuthFinding(
                    severity="WARN",
                    category="rna_contamination",
                    code="HIGH_GLOBIN_BLOOD_CONTENT",
                    summary=f"High erythrocyte/globin RNA content detected (HBB/HBA score={bld_sc:.2f}).",
                    detail="Blood contamination can reduce effective tumor RNA transcript depth for Isovar.",
                )
            )

        # MHC Class I / APM silencing check
        core_apm_vals = [sym_tpm[g] for g in ("HLA-A", "HLA-B", "HLA-C", "B2M") if g in sym_tpm]
        if core_apm_vals and statistics.median(core_apm_vals) < 5.0:
            findings.append(
                SleuthFinding(
                    severity="WARN",
                    category="mhc_apm_expression",
                    code="APM_DOWNREGULATED",
                    summary=f"Core MHC Class I / B2M expression is very low (median {statistics.median(core_apm_vals):.1f} TPM).",
                    detail="Investigate potential transcriptional/epigenetic HLA Class I silencing (correlate with modkit/LILAC).",
                )
            )

    # Reconcile inferred cancer type (Trufflepig + marker panel) against annotated cancer type
    inferred_ct = tp_summary.get("inferred_cancer_type") or marker_inferred_ct
    result["annotated_cancer_type"] = ann_ct
    result["inferred_cancer_type"] = inferred_ct
    if ann_ct and inferred_ct:
        if ann_ct == inferred_ct:
            findings.append(
                SleuthFinding(
                    severity="PASS",
                    category="cancer_type_match",
                    code="CANCER_TYPE_CONFIRMED",
                    summary=f"Bulk RNA expression confirms annotated cancer type `{ann_ct}`.",
                )
            )
        else:
            findings.append(
                SleuthFinding(
                    severity="ALERT",
                    category="cancer_type_match",
                    code="CANCER_TYPE_MISMATCH",
                    summary=f"Annotated cancer type is `{ann_ct}`, but bulk RNA sleuthing strongly favors `{inferred_ct}`!",
                    detail="Verify clinical metadata and check for an RNA sample swap before downstream interpretation.",
                )
            )
    elif not ann_ct and inferred_ct:
        findings.append(
            SleuthFinding(
                severity="INFO",
                category="cancer_type_inference",
                code="CANCER_TYPE_INFERRED",
                summary=f"No cancer type annotated; bulk RNA sleuthing infers `{inferred_ct}`.",
            )
        )

    return result, findings


@dataclass(frozen=True)
class HolisticSleuthReport:
    """Complete sample-set sleuthing & biological QC summary for one patient."""

    sample: str
    verdict: str  # "PASS" | "WARN" | "ALERT"
    annotated_cancer_type: str | None = None
    inferred_cancer_type: str | None = None
    findings: tuple[SleuthFinding, ...] = field(default_factory=tuple)
    sample_swap_checks: list[dict[str, Any]] = field(default_factory=list)
    replicate_agreement: list[dict[str, Any]] = field(default_factory=list)
    multisite_clonality: dict[str, Any] = field(default_factory=dict)
    rna_sleuthing: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": SLEUTH_REPORT_SCHEMA,
            "sample": self.sample,
            "verdict": self.verdict,
            "annotated_cancer_type": self.annotated_cancer_type,
            "inferred_cancer_type": self.inferred_cancer_type,
            "findings": [f.to_dict() for f in self.findings],
            "sample_swap_checks": self.sample_swap_checks,
            "replicate_agreement": self.replicate_agreement,
            "multisite_clonality": self.multisite_clonality,
            "rna_sleuthing": self.rna_sleuthing,
        }

    def render_markdown(self) -> str:
        lines = [
            f"# Magnetar Holistic Sample Sleuthing Report — `{self.sample}`",
            "",
            f"- **Overall Verdict:** `{self.verdict}`",
            f"- **Annotated Cancer Type:** `{self.annotated_cancer_type or 'unknown'}`",
            f"- **Inferred Cancer Type (RNA):** `{self.inferred_cancer_type or 'undetermined'}`",
            "",
            "## Key Findings",
        ]
        if self.findings:
            for f in self.findings:
                lines.append(f"- **[{f.severity}]** `{f.code}` — {f.summary}")
                if f.detail:
                    lines.append(f"  - {f.detail}")
        else:
            lines.append("- No issues detected.")
        lines.append("")

        if self.sample_swap_checks:
            lines.extend(["## Sample Swap & Identity Fingerprinting", "| Sample A | Sample B | Shared SNPs | Concordance | Status |", "|---|---|---:|---:|---|"])
            for row in self.sample_swap_checks:
                conc_s = f"{row['concordance']:.1%}" if row["concordance"] is not None else "n/a"
                lines.append(f"| {row['sample_a']} | {row['sample_b']} | {row['shared_snps']} | {conc_s} | `{row['status']}` |")
            lines.append("")

        if self.replicate_agreement:
            lines.extend(["## Cross-Platform / Replicate Somatic Agreement", "| Assay A | Assay B | Shared | Overlap Coef | Jaccard | VAF r |", "|---|---|---:|---:|---:|---:|"])
            for row in self.replicate_agreement:
                rv = f"{row['vaf_pearson_r']:.3f}" if row["vaf_pearson_r"] is not None else "n/a"
                lines.append(
                    f"| {row['assay_a']} | {row['assay_b']} | {row['shared']} | {row['overlap_coefficient']:.3f} | {row['jaccard']:.3f} | {rv} |"
                )
            lines.append("")

        if self.multisite_clonality:
            mc = self.multisite_clonality
            lines.extend([
                "## Multi-Site / Multi-Timepoint Clonal Architecture",
                f"- Sites: `{', '.join(mc['sites'])}`",
                f"- Truncal clonal mutations: **{mc['truncal_count']}** / {mc['total_unique_mutations']} (**{mc['truncal_fraction']:.1%}**), branch: **{mc['branch_count']}**, private: **{mc['private_count']}**",
            ])
            if mc.get("drivers_detected"):
                drv_s = ", ".join(f"{d['gene']} ({d['clonality']})" for d in mc["drivers_detected"])
                lines.append(f"- Drivers detected: {drv_s}")
            lines.append("")

        if self.rna_sleuthing:
            lines.append("## Bulk RNA Lineage, Microenvironment & Deconvolution")
            tp = self.rna_sleuthing.get("trufflepig")
            if tp:
                if tp.get("rna_purity", {}).get("point_estimate") is not None:
                    lines.append(f"- Trufflepig RNA purity: **{tp['rna_purity']['point_estimate']:.3f}** *(therapy recs excluded)*")
                if tp.get("deconvolution_fractions"):
                    fracs = ", ".join(f"{k}={v:.2f}" for k, v in sorted(tp["deconvolution_fractions"].items()))
                    lines.append(f"- Trufflepig deconvolution: {fracs}")
            expr = self.rna_sleuthing.get("expression_sleuthing")
            if expr:
                me = expr["microenvironment"]
                lines.append(
                    f"- Marker scores (log2 TPM): immune={me['immune_log2_score']:.2f}, "
                    f"stromal={me['stromal_log2_score']:.2f}, MHC-I/APM={me['apm_class_i_log2_score']:.2f}"
                )
            lines.append("")
        return "\n".join(lines)


def run_holistic_sleuth(
    *,
    sample: str = "patient",
    annotated_cancer_type: str | None = None,
    germline_vcfs: Mapping[str, str | Path] | None = None,
    assay_somatic_vcfs: Mapping[str, str | Path] | None = None,
    site_vcfs: Mapping[str, str | Path] | None = None,
    gene_expression_tsv: str | Path | None = None,
    trufflepig_path: str | Path | None = None,
    output_dir: str | Path | None = None,
) -> HolisticSleuthReport:
    """Execute holistic patient sample-set QC and optionally write JSON + Markdown reports."""
    all_findings: list[SleuthFinding] = []
    swap_rows: list[dict[str, Any]] = []
    rep_rows: list[dict[str, Any]] = []
    clonality_summary: dict[str, Any] = {}
    rna_summary: dict[str, Any] = {}

    if germline_vcfs and len(germline_vcfs) >= 2:
        swap_rows, swap_findings = check_sample_swaps(germline_vcfs)
        all_findings.extend(swap_findings)

    if assay_somatic_vcfs:
        rep_rows, rep_findings, _ = check_replicate_agreement(assay_somatic_vcfs)
        all_findings.extend(rep_findings)

    if site_vcfs:
        clonality_summary, cl_findings = analyze_multisite_clonality(
            site_vcfs,
            annotated_cancer_type=annotated_cancer_type,
        )
        all_findings.extend(cl_findings)

    if gene_expression_tsv is not None or trufflepig_path is not None:
        rna_summary, rna_findings = sleuth_bulk_rna(
            gene_expression_tsv=gene_expression_tsv,
            trufflepig_path=trufflepig_path,
            annotated_cancer_type=annotated_cancer_type,
        )
        all_findings.extend(rna_findings)

    severities = {f.severity for f in all_findings}
    if "ALERT" in severities:
        verdict = "ALERT"
    elif "WARN" in severities:
        verdict = "WARN"
    else:
        verdict = "PASS"

    report = HolisticSleuthReport(
        sample=sample,
        verdict=verdict,
        annotated_cancer_type=annotated_cancer_type.strip().upper() if annotated_cancer_type else None,
        inferred_cancer_type=rna_summary.get("inferred_cancer_type"),
        findings=tuple(all_findings),
        sample_swap_checks=swap_rows,
        replicate_agreement=rep_rows,
        multisite_clonality=clonality_summary,
        rna_sleuthing=rna_summary,
    )

    if output_dir is not None:
        out_p = Path(output_dir).expanduser().resolve()
        out_p.mkdir(parents=True, exist_ok=True)
        (out_p / f"{sample}.sleuth_report.json").write_text(
            json.dumps(report.to_dict(), indent=2) + "\n", encoding="utf-8"
        )
        (out_p / f"{sample}.sleuth_report.md").write_text(report.render_markdown(), encoding="utf-8")

    return report
