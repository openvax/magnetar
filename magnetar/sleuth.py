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
3. **Multi-site / multi-timepoint call sharing** (presence in submitted VCFs,
   canonical cancer drivers, and immune-escape ``B2M``/``JAK1``/``JAK2``/``HLA-*`` alerts).
4. **Bulk RNA lineage sleuthing, organ contamination, MHC/APM health & Trufflepig
   deconvolution / cancer-type matching** (explicitly de-emphasizing therapy recommendations).
"""

from __future__ import annotations

import csv
import importlib
import json
import logging
import math
import statistics
from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .compare import _pearson
from .consensus import (
    _extract_vaf_and_dp,
    _open_vcf_text,
    _parse_info_field,
    _pick_tumor_sample_index,
    canonical_chrom,
    normalize_allele,
)
from .read_inputs import fingerprint_status

logger = logging.getLogger(__name__)
_PIRLYGENES_LOOKUP_ERRORS = (AttributeError, KeyError, LookupError, OSError, RuntimeError, TypeError, ValueError)

SLEUTH_REPORT_SCHEMA = "magnetar.sleuth_report.v2"
_PANEL_TOP_K = 6
_CELL_LINE_CUTOFF = 2.5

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

_DRIVER_ROLES = frozenset({"driver", "suppressor", "repair", "fusion", "subtype", "oncogene"})
_PAN_CANCER_GENE_SET_CATEGORIES = frozenset({"Oncogenes", "Tumor_suppressors", "DNA_repair", "Growth_receptors"})


@dataclass(frozen=True)
class SleuthGenePanels:
    """Resolved gene panels for ``magnetar sleuth``, sourced from ``pirlygenes`` when installed.

    Keeping ``magnetar`` core stdlib-only means ``pirlygenes`` is imported lazily via
    :func:`load_sleuth_gene_panels`; every panel records its provenance in ``panel_sources``.
    """

    source: str  # "pirlygenes" | "builtin_fallback"
    pirlygenes_version: str | None = None
    lineage_panels: dict[str, tuple[str, ...]] = field(default_factory=lambda: dict(LINEAGE_MARKER_PANELS))
    immune_markers: tuple[str, ...] = IMMUNE_MARKERS
    stromal_markers: tuple[str, ...] = STROMAL_MARKERS
    apm_class_i_markers: tuple[str, ...] = APM_CLASS_I_MARKERS
    liver_background_markers: tuple[str, ...] = LIVER_BACKGROUND_MARKERS
    blood_background_markers: tuple[str, ...] = BLOOD_BACKGROUND_MARKERS
    immune_escape_genes: frozenset[str] = IMMUNE_ESCAPE_GENES
    cancer_type_expected_drivers: dict[str, frozenset[str]] = field(
        default_factory=lambda: dict(CANCER_TYPE_EXPECTED_DRIVERS)
    )
    pan_cancer_driver_genes: frozenset[str] = PAN_CANCER_DRIVER_GENES
    panel_sources: dict[str, str] = field(default_factory=dict)

    def metadata(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "pirlygenes_version": self.pirlygenes_version,
            "n_lineage_cancer_types": len(self.lineage_panels),
            "n_driver_cancer_types": len(self.cancer_type_expected_drivers),
            "n_pan_cancer_drivers": len(self.pan_cancer_driver_genes),
            "n_immune_escape_genes": len(self.immune_escape_genes),
            "panel_sources": dict(self.panel_sources),
        }


def _clean_symbols(raw: Iterable[Any]) -> tuple[str, ...]:
    seen: list[str] = []
    seen_set: set[str] = set()
    for item in raw:
        sym = str(item or "").strip().upper()
        if sym and sym != "NAN" and sym not in seen_set:
            seen_set.add(sym)
            seen.append(sym)
    return tuple(seen)


def _iter_table_rows(table: Any) -> list[dict[str, Any]]:
    """Duck-typed row iterator supporting pandas DataFrames and lightweight list/dict stubs."""
    if table is None:
        return []
    if isinstance(table, list):
        return [dict(r) for r in table if isinstance(r, Mapping)]
    to_dict = getattr(table, "to_dict", None)
    if callable(to_dict):
        try:
            records = to_dict(orient="records")
            if isinstance(records, list):
                return [dict(r) for r in records if isinstance(r, Mapping)]
        except TypeError:
            pass
    iterrows = getattr(table, "iterrows", None)
    if callable(iterrows):
        rows_out: list[dict[str, Any]] = []
        for item in iterrows():
            if isinstance(item, tuple) and len(item) == 2:
                _, row = item
                if isinstance(row, Mapping):
                    rows_out.append(dict(row))
                elif hasattr(row, "to_dict"):
                    rows_out.append(dict(row.to_dict()))
        return rows_out
    return []


def resolve_cancer_type_code(
    cancer_type: str | None,
    *,
    pirlygenes_mod: Any = None,
) -> str | None:
    """Resolve a cancer type alias/name to its canonical code via ``pirlygenes`` when installed."""
    if cancer_type is None:
        return None
    raw = str(cancer_type).strip()
    if not raw:
        return None
    mod = pirlygenes_mod
    if mod is None:
        try:
            mod = importlib.import_module("pirlygenes")
        except ImportError:
            mod = None
    if mod is not None:
        resolver = getattr(mod, "resolve_cancer_type", None)
        if resolver is None:
            gsc = getattr(mod, "gene_sets_cancer", None)
            resolver = getattr(gsc, "resolve_cancer_type", None) if gsc is not None else None
        if callable(resolver):
            try:
                resolved = resolver(raw, strict=False)
                if isinstance(resolved, str) and resolved.strip():
                    return resolved.strip().upper()
            except _PIRLYGENES_LOOKUP_ERRORS as exc:
                logger.debug("pirlygenes resolve_cancer_type failed for %r: %s", raw, exc)
    return raw.upper()


def load_sleuth_gene_panels(*, pirlygenes_mod: Any = None) -> SleuthGenePanels:
    """Load curated cancer/TME/APM/driver/contamination gene lists from ``pirlygenes``.

    Falls back cleanly to minimal built-in defaults when ``pirlygenes`` is not installed
    (keeping ``magnetar`` core zero-dependency) and records exact per-panel provenance.
    """
    mod = pirlygenes_mod
    if mod is None:
        try:
            mod = importlib.import_module("pirlygenes")
        except ImportError:
            return SleuthGenePanels(
                source="builtin_fallback",
                pirlygenes_version=None,
                panel_sources={
                    "lineage_panels": "builtin_fallback",
                    "immune_markers": "builtin_fallback",
                    "stromal_markers": "builtin_fallback",
                    "apm_class_i_markers": "builtin_fallback",
                    "liver_background_markers": "builtin_fallback",
                    "blood_background_markers": "builtin_fallback",
                    "immune_escape_genes": "builtin_fallback",
                    "cancer_type_expected_drivers": "builtin_fallback",
                },
            )

    pg_version = str(getattr(mod, "__version__", "") or "") or None
    panel_sources: dict[str, str] = {}

    # 1. Per-cancer lineage panels
    lineage_panels: dict[str, tuple[str, ...]] = dict(LINEAGE_MARKER_PANELS)
    panel_sources["lineage_panels"] = "builtin_fallback"
    lineage_fn = getattr(mod, "lineage_genes_by_cancer_type", None)
    if callable(lineage_fn):
        try:
            raw_lin = lineage_fn(direction="high")
            if isinstance(raw_lin, Mapping):
                parsed_lin = {
                    str(ct).strip().upper(): _clean_symbols(genes)
                    for ct, genes in raw_lin.items()
                    if isinstance(genes, Iterable) and not isinstance(genes, (str, bytes))
                }
                parsed_lin = {ct: syms for ct, syms in parsed_lin.items() if syms}
                if parsed_lin:
                    lineage_panels = parsed_lin
                    panel_sources["lineage_panels"] = "pirlygenes:lineage_genes_by_cancer_type"
        except _PIRLYGENES_LOOKUP_ERRORS as exc:
            logger.debug("pirlygenes lineage_genes_by_cancer_type unavailable: %s", exc)

    # 2. TME immune & stromal markers
    immune_markers = IMMUNE_MARKERS
    stromal_markers = STROMAL_MARKERS
    panel_sources["immune_markers"] = "builtin_fallback"
    panel_sources["stromal_markers"] = "builtin_fallback"
    tme_fn = getattr(mod, "tme_marker_gene_names", None)
    if callable(tme_fn):
        try:
            imm_syms: list[str] = []
            for ct in ("T_cell", "B_cell", "myeloid"):
                got = tme_fn(cell_type=ct)
                if isinstance(got, Iterable) and not isinstance(got, (str, bytes)):
                    imm_syms.extend(str(g) for g in got)
            cleaned_imm = _clean_symbols(imm_syms)
            if cleaned_imm:
                immune_markers = cleaned_imm
                panel_sources["immune_markers"] = "pirlygenes:tme_marker_gene_names"

            str_syms: list[str] = []
            for ct in ("fibroblast", "endothelial"):
                got = tme_fn(cell_type=ct)
                if isinstance(got, Iterable) and not isinstance(got, (str, bytes)):
                    str_syms.extend(str(g) for g in got)
            cleaned_str = _clean_symbols(str_syms)
            if cleaned_str:
                stromal_markers = cleaned_str
                panel_sources["stromal_markers"] = "pirlygenes:tme_marker_gene_names"
        except _PIRLYGENES_LOOKUP_ERRORS as exc:
            logger.debug("pirlygenes tme_marker_gene_names unavailable: %s", exc)

    # 3. Hemoglobin / blood contamination markers
    blood_markers = BLOOD_BACKGROUND_MARKERS
    panel_sources["blood_background_markers"] = "builtin_fallback"
    hb_fn = getattr(mod, "hemoglobin_gene_symbols", None)
    if callable(hb_fn):
        try:
            raw_hb = hb_fn()
            if isinstance(raw_hb, Iterable) and not isinstance(raw_hb, (str, bytes)):
                cleaned_hb = _clean_symbols(raw_hb)
                if cleaned_hb:
                    blood_markers = cleaned_hb
                    panel_sources["blood_background_markers"] = "pirlygenes:hemoglobin_gene_symbols"
        except _PIRLYGENES_LOOKUP_ERRORS as exc:
            logger.debug("pirlygenes hemoglobin_gene_symbols unavailable: %s", exc)

    # 4. Normal adult hepatocyte / liver background markers (prefers future pirlygenes#704 panel,
    # otherwise derives from pirlygenes LIHC lineage panel excluding oncofetal AFP)
    liver_markers = LIVER_BACKGROUND_MARKERS
    panel_sources["liver_background_markers"] = "builtin_fallback"
    host_fn = getattr(mod, "host_organ_background_panels", None)
    if callable(host_fn):
        try:
            host_panels = host_fn()
            if isinstance(host_panels, Mapping):
                liv_raw = host_panels.get("liver_hepatocyte") or host_panels.get("liver")
                if isinstance(liv_raw, Iterable) and not isinstance(liv_raw, (str, bytes)):
                    cleaned_liv = _clean_symbols(liv_raw)
                    if cleaned_liv:
                        liver_markers = cleaned_liv
                        panel_sources["liver_background_markers"] = "pirlygenes:host_organ_background_panels"
        except _PIRLYGENES_LOOKUP_ERRORS as exc:
            logger.debug("pirlygenes host_organ_background_panels unavailable: %s", exc)
    if panel_sources["liver_background_markers"] == "builtin_fallback" and "LIHC" in lineage_panels:
        adult_liv = _clean_symbols((*(g for g in lineage_panels["LIHC"] if g != "AFP"), *LIVER_BACKGROUND_MARKERS))
        if adult_liv:
            liver_markers = adult_liv
            panel_sources["liver_background_markers"] = "pirlygenes:lineage_genes(LIHC-AFP)"

    # 5. MHC-I APM, IFN-γ / immune-escape, and pan-cancer oncogene/TSG/repair sets from gene-sets.csv
    apm_markers = APM_CLASS_I_MARKERS
    immune_escape = IMMUNE_ESCAPE_GENES
    panel_sources["apm_class_i_markers"] = "builtin_fallback"
    panel_sources["immune_escape_genes"] = "builtin_fallback"
    pan_from_gene_sets: set[str] = set()
    get_data_fn = getattr(mod, "get_data", None)
    gene_set_symbols_fn = getattr(mod, "gene_set_symbols", None)
    immune_escape_fn = getattr(mod, "immune_escape_gene_symbols", None)
    if callable(gene_set_symbols_fn):
        try:
            mhc1_raw = gene_set_symbols_fn("MHC1_presentation")
            if isinstance(mhc1_raw, Iterable) and not isinstance(mhc1_raw, (str, bytes)):
                cleaned_apm = _clean_symbols(mhc1_raw)
                if cleaned_apm:
                    apm_markers = cleaned_apm
                    panel_sources["apm_class_i_markers"] = "pirlygenes:gene_set_symbols(MHC1_presentation)"
            esc_syms: list[str] = []
            if callable(immune_escape_fn):
                raw_ie = immune_escape_fn()
                if isinstance(raw_ie, Iterable) and not isinstance(raw_ie, (str, bytes)):
                    esc_syms.extend(str(g) for g in raw_ie)
            if esc_syms:
                immune_escape = frozenset(_clean_symbols(esc_syms))
                panel_sources["immune_escape_genes"] = "pirlygenes:immune_escape_gene_symbols"
            else:
                esc_syms = list(apm_markers)
                for cat in ("Interferon_response", "Immune_escape"):
                    got = gene_set_symbols_fn(cat)
                    if isinstance(got, Iterable) and not isinstance(got, (str, bytes)):
                        esc_syms.extend(str(g) for g in got)
                cleaned_esc = _clean_symbols(esc_syms)
                if cleaned_esc:
                    immune_escape = frozenset(cleaned_esc)
                    panel_sources["immune_escape_genes"] = "pirlygenes:gene_set_symbols(MHC1+IFN)"
            for cat in _PAN_CANCER_GENE_SET_CATEGORIES:
                got_pan = gene_set_symbols_fn(cat)
                if isinstance(got_pan, Iterable) and not isinstance(got_pan, (str, bytes)):
                    pan_from_gene_sets.update(_clean_symbols(got_pan))
        except _PIRLYGENES_LOOKUP_ERRORS as exc:
            logger.debug("pirlygenes gene_set_symbols unavailable: %s", exc)
    elif callable(get_data_fn):
        try:
            gs_rows = _iter_table_rows(get_data_fn("gene-sets"))
            by_cat: dict[str, list[str]] = defaultdict(list)
            for row in gs_rows:
                cat = str(row.get("Category") or "").strip()
                sym = str(row.get("Symbol") or "").strip().upper()
                if cat and sym:
                    by_cat[cat].append(sym)
            if by_cat.get("MHC1_presentation"):
                apm_markers = _clean_symbols(by_cat["MHC1_presentation"])
                panel_sources["apm_class_i_markers"] = "pirlygenes:gene-sets(MHC1_presentation)"
            esc_list = by_cat.get("MHC1_presentation", []) + by_cat.get("Interferon_response", []) + by_cat.get("Immune_escape", [])
            if esc_list:
                immune_escape = frozenset(_clean_symbols(esc_list))
                panel_sources["immune_escape_genes"] = "pirlygenes:gene-sets(MHC1+Interferon_response)"
            for cat in _PAN_CANCER_GENE_SET_CATEGORIES:
                pan_from_gene_sets.update(_clean_symbols(by_cat.get(cat, [])))
        except _PIRLYGENES_LOOKUP_ERRORS as exc:
            logger.debug("pirlygenes gene-sets dataset unavailable: %s", exc)

    # 6. Per-cancer expected drivers from cancer-type-genes.csv (reads table directly to avoid
    # pirlygenes#702 missing return in cancer_type_gene_sets())
    expected_drivers: dict[str, frozenset[str]] = dict(CANCER_TYPE_EXPECTED_DRIVERS)
    panel_sources["cancer_type_expected_drivers"] = "builtin_fallback"
    if callable(get_data_fn):
        try:
            ct_rows = _iter_table_rows(get_data_fn("cancer-type-genes"))
            by_ct: dict[str, set[str]] = defaultdict(set)
            for row in ct_rows:
                ct = str(row.get("Cancer_Type") or "").strip().upper()
                sym = str(row.get("Symbol") or "").strip().upper()
                role = str(row.get("Role") or "").strip().lower()
                if ct and sym and (not role or role in _DRIVER_ROLES):
                    by_ct[ct].add(sym)
            if by_ct:
                expected_drivers = {ct: frozenset(syms) for ct, syms in by_ct.items()}
                panel_sources["cancer_type_expected_drivers"] = "pirlygenes:cancer-type-genes"
        except _PIRLYGENES_LOOKUP_ERRORS as exc:
            logger.debug("pirlygenes cancer-type-genes dataset unavailable: %s", exc)

    pan_drivers = frozenset().union(*expected_drivers.values()) | pan_from_gene_sets | immune_escape
    used_pg = any(v.startswith("pirlygenes:") for v in panel_sources.values())
    return SleuthGenePanels(
        source="pirlygenes" if used_pg else "builtin_fallback",
        pirlygenes_version=pg_version,
        lineage_panels=lineage_panels,
        immune_markers=immune_markers,
        stromal_markers=stromal_markers,
        apm_class_i_markers=apm_markers,
        liver_background_markers=liver_markers,
        blood_background_markers=blood_markers,
        immune_escape_genes=immune_escape,
        cancer_type_expected_drivers=expected_drivers,
        pan_cancer_driver_genes=pan_drivers,
        panel_sources=panel_sources,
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
                gts[(canonical_chrom(cols[0]), pos, ref, alt)] = gt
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
            status = fingerprint_status(n_shared, n_match)
            if status == "LOW_OVERLAP":
                findings.append(
                    SleuthFinding(
                        severity="WARN",
                        category="sample_swap",
                        code="LOW_FINGERPRINT_OVERLAP",
                        summary=f"Only {n_shared} shared germline SNPs between {a} and {b}.",
                        detail="Supply a broader germline SNP VCF to verify patient identity conclusively.",
                    )
                )
            elif status == "POSSIBLE_SAMPLE_SWAP" and conc is not None:
                findings.append(
                    SleuthFinding(
                        severity="ALERT",
                        category="sample_swap",
                        code="POSSIBLE_SAMPLE_SWAP",
                        summary=f"Germline genotype concordance between {a} and {b} is only {conc:.1%} ({n_match}/{n_shared} SNPs)!",
                        detail="STOP and audit sample labeling before running Vaxrank — likely sample swap or wrong donor.",
                    )
                )
            elif status == "BORDERLINE" and conc is not None:
                findings.append(
                    SleuthFinding(
                        severity="WARN",
                        category="sample_swap",
                        code="BORDERLINE_CONCORDANCE",
                        summary=f"Borderline germline concordance ({conc:.1%}, {n_match}/{n_shared}) between {a} and {b}.",
                        detail="Could reflect severe LOH, cross-sample contamination, or low-coverage RNA editing.",
                    )
                )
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
            impact: str | None = None
            if "ANN" in info_map:
                # SnpEff ANN: Allele|Annotation|Impact|Gene_Name|...
                for ann_entry in info_map["ANN"].split(","):
                    ann_parts = ann_entry.split("|")
                    if len(ann_parts) > 3:
                        imp = ann_parts[2].strip().upper()
                        g_cand = ann_parts[3].strip().upper()
                        if imp in ("HIGH", "MODERATE") and g_cand:
                            gene = g_cand
                            impact = imp
                            break
                        if not gene and g_cand:
                            gene = g_cand
                        if impact is None and imp:
                            impact = imp
            elif "CSQ" in info_map:
                # VEP CSQ: Allele|Consequence|IMPACT|SYMBOL|...
                for csq_entry in info_map["CSQ"].split(","):
                    csq_parts = csq_entry.split("|")
                    if len(csq_parts) > 3:
                        imp = csq_parts[2].strip().upper()
                        g_cand = csq_parts[3].strip().upper()
                        if imp in ("HIGH", "MODERATE") and g_cand:
                            gene = g_cand
                            impact = imp
                            break
                        if not gene and g_cand:
                            gene = g_cand
                        if impact is None and imp:
                            impact = imp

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
                is_coding_or_hotspot = hotspot is not None or impact in (None, "HIGH", "MODERATE")
                calls[key] = {
                    "vaf": t_vaf,
                    "dp": t_dp,
                    "normal_vaf": n_vaf,
                    "gene": gene or None,
                    "impact": impact,
                    "is_coding_or_hotspot": is_coding_or_hotspot,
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
    gene_panels: SleuthGenePanels | None = None,
) -> tuple[dict[str, Any], list[SleuthFinding]]:
    """Summarize observed call overlap, drivers, and immune-escape events across sites/timepoints."""
    panels = gene_panels or load_sleuth_gene_panels()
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

    assessed = n_sites >= 2 and bool(presence)
    shared_all_keys = [k for k, sl in presence.items() if len(sl) == n_sites]
    shared_subset_keys = [k for k, sl in presence.items() if 1 < len(sl) < n_sites]
    single_site_keys = [k for k, sl in presence.items() if len(sl) == 1]
    total_unique = len(presence)
    shared_all_frac = round(len(shared_all_keys) / total_unique, 4) if total_unique else 0.0

    drivers_found: list[dict[str, Any]] = []
    immune_escape_hits: list[dict[str, Any]] = []
    for k, sl in sorted(presence.items()):
        meta = meta_by_key[k]
        gene = meta.get("gene")
        if gene and gene in panels.pan_cancer_driver_genes and meta.get("is_coding_or_hotspot", True):
            vafs = {s: by_site[s][k]["vaf"] for s in sl if by_site[s][k]["vaf"] is not None}
            sharing_label = (
                "detected" if not assessed else
                "shared_all_sites" if len(sl) == n_sites else
                "shared_subset_sites" if len(sl) > 1 else "single_site_only"
            )
            entry = {
                "gene": gene,
                "hotspot": meta.get("hotspot"),
                "variant": f"{k[0]}:{k[1]}:{k[2]}>{k[3]}",
                "detection_sharing": sharing_label,
                "clonal_inference": "not_inferred_vcf_presence_only",
                "clonality": "unassessed",
                "sites": sl,
                "vafs": vafs,
            }
            drivers_found.append(entry)
            if gene in panels.immune_escape_genes:
                immune_escape_hits.append(entry)

    findings: list[SleuthFinding] = []
    if assessed:
        if shared_all_frac < 0.15 and total_unique >= 5:
            findings.append(
                SleuthFinding(
                    severity="ALERT",
                    category="multisite_call_overlap",
                    code="LOW_SITE_CALL_OVERLAP",
                    summary=f"Very low call overlap across {', '.join(sites)} ({len(shared_all_keys)}/{total_unique}, {shared_all_frac:.1%}).",
                    detail=(
                        "Samples may represent independent primaries, extreme purity/coverage dropout, or a mislabeled sample. "
                        "VCF call overlap measures shared detection only and does not establish clonal membership."
                    ),
                )
            )
        else:
            findings.append(
                SleuthFinding(
                    severity="PASS",
                    category="multisite_call_overlap",
                    code="SITE_CALL_OVERLAP",
                    summary=(
                        f"Shared detection observed for {len(shared_all_keys)} calls across all {n_sites} "
                        f"site/timepoint VCFs ({shared_all_frac:.1%} of {total_unique} unique calls)."
                    ),
                    detail=(
                        "Shared VCF detection alone cannot establish clonal (truncal) membership; "
                        "clonal inference requires specimen-scoped purity, copy number, and coverage-powered CCF modeling."
                    ),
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
        ct = resolve_cancer_type_code(annotated_cancer_type) or annotated_cancer_type.strip().upper()
        expected = panels.cancer_type_expected_drivers.get(ct)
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
        "sharing_assessed": assessed,
        "evidence_scope": "vcf_call_overlap_only",
        "clonal_inference_performed": False,
        "clonal_inference_note": (
            "Shared VCF detection across sites/timepoints cannot establish clonal (truncal) membership "
            "without specimen-scoped purity, copy number, and coverage-powered CCF modeling."
        ),
        "shared_all_sites_count": len(shared_all_keys) if assessed else None,
        "shared_subset_sites_count": len(shared_subset_keys) if assessed else None,
        "single_site_only_count": len(single_site_keys) if assessed else None,
        "shared_all_sites_fraction": shared_all_frac if assessed else None,
        "drivers_detected": drivers_found,
        "immune_escape_hits": immune_escape_hits,
    }
    return summary, findings


analyze_multisite_call_sharing = analyze_multisite_clonality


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
    type_confidence = None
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
                if isinstance(est, dict) and est.get("assay") in ("bulk_rna", "rna_bulk"):
                    rna_purity = {
                        "point_estimate": est.get("point_estimate"),
                        "uncertainty": est.get("uncertainty"),
                        "qc": est.get("qc"),
                    }
                    ct_meta = (est.get("metadata") or {}).get("cancer_type")
                    if ct_meta and not inferred_type:
                        inferred_type = str(ct_meta).upper()

        headline = cleaned.get("headline")
        if isinstance(headline, dict):
            cleaned.update(headline)
            type_confidence = headline.get("cancer_type_confidence")
            alternatives = headline.get("cancer_type_alternatives")
            if isinstance(alternatives, list):
                top_candidates = [
                    {"cancer_type": pair[0], "score": pair[1]}
                    for pair in alternatives if isinstance(pair, list) and len(pair) == 2
                ][:5]
            if isinstance(headline.get("purity"), (float, int)):
                rna_purity = {
                    "point_estimate": headline["purity"], "lower": headline.get("purity_lo"),
                    "confidence_reasons": headline.get("purity_confidence_reasons", []),
                    "upper": headline.get("purity_hi"), "confidence": headline.get("purity_confidence"),
                }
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
        "cancer_type_confidence": type_confidence,
        "top_cancer_type_candidates": top_candidates,
        "deconvolution_fractions": deconvolution,
        "rna_purity": rna_purity,
    }


def _load_ensembl_to_symbol_map(*, pirlygenes_mod: Any = None) -> dict[str, str]:
    """Load an Ensembl gene ID -> uppercase gene symbol lookup table from ``pirlygenes`` when installed."""
    mod = pirlygenes_mod
    if mod is None:
        try:
            mod = importlib.import_module("pirlygenes")
        except ImportError:
            return {}
    get_data_fn = getattr(mod, "get_data", None)
    if not callable(get_data_fn):
        return {}
    mapping: dict[str, str] = {}
    try:
        try:
            df = get_data_fn("canonical-gene-reference", copy=False)
        except TypeError:
            df = get_data_fn("canonical-gene-reference")
        for row in _iter_table_rows(df):
            eid = str(row.get("ensembl_gene_id") or row.get("Ensembl_Gene_ID") or "").strip().upper().split(".")[0]
            sym = str(row.get("symbol") or row.get("Symbol") or "").strip().upper()
            if eid and sym:
                mapping[eid] = sym
    except _PIRLYGENES_LOOKUP_ERRORS as exc:
        logger.debug("pirlygenes canonical-gene-reference lookup unavailable: %s", exc)
    return mapping


def _load_symbol_tpm(tsv_path: Path, *, ensg_to_symbol: Mapping[str, str] | None = None) -> dict[str, float]:
    raw_rows: list[tuple[str, float]] = []
    has_ensg = False
    with open(tsv_path, encoding="utf-8") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            raw_sym = (row.get("gene_symbol") or row.get("symbol") or "").strip().upper()
            raw_gid = (row.get("gene_id") or "").strip().upper()
            key = raw_sym or raw_gid
            raw_v = row.get("tpm") or row.get("TPM")
            if not key or raw_v is None:
                continue
            try:
                val = float(raw_v)
            except ValueError:
                continue
            if not raw_sym and key.startswith("ENSG"):
                has_ensg = True
            raw_rows.append((key, val))

    id_map = ensg_to_symbol if ensg_to_symbol is not None else (_load_ensembl_to_symbol_map() if has_ensg else {})
    sym_tpm: dict[str, float] = {}
    for key, val in raw_rows:
        target = key
        if key.startswith("ENSG"):
            base_id = key.split(".")[0]
            target = id_map.get(base_id, base_id)
        sym_tpm[target] = max(sym_tpm.get(target, 0.0), val)
    return sym_tpm


def _panel_log2_score(sym_tpm: Mapping[str, float], markers: tuple[str, ...]) -> tuple[float, dict[str, float]]:
    present = {g: round(sym_tpm[g], 2) for g in markers if g in sym_tpm}
    if not present:
        return 0.0, {}
    # Score top-min(6, len(markers)) expressed panel members so large pirlygenes panels (20-50 genes)
    # stay on the same log2(TPM+1) scale as focused 5-6 gene fallback panels.
    k = min(len(markers), _PANEL_TOP_K)
    top_vals = sorted(present.values(), reverse=True)[:k]
    score = sum(math.log2(max(0.0, v) + 1.0) for v in top_vals) / k
    return round(score, 3), present


def sleuth_bulk_rna(
    *,
    gene_expression_tsv: str | Path | None = None,
    trufflepig_path: str | Path | None = None,
    annotated_cancer_type: str | None = None,
    specimen_type: str = "tissue",
    gene_panels: SleuthGenePanels | None = None,
) -> tuple[dict[str, Any], list[SleuthFinding]]:
    """Audit bulk RNA lineage identity, organ contamination, MHC/APM health, and Trufflepig deconvolution."""
    panels = gene_panels or load_sleuth_gene_panels()
    spec_type = str(specimen_type or "tissue").strip().lower().replace("-", "_")
    findings: list[SleuthFinding] = []
    result: dict[str, Any] = {"gene_list_source": panels.source, "specimen_type": spec_type}
    ann_ct = resolve_cancer_type_code(annotated_cancer_type) if annotated_cancer_type else None

    tp_summary: dict[str, Any] = {}
    if trufflepig_path is not None:
        tp_summary = load_trufflepig_sleuthing_summary(trufflepig_path)
        result["trufflepig"] = tp_summary

    marker_inferred_ct: str | None = None
    if gene_expression_tsv is not None:
        sym_tpm = _load_symbol_tpm(Path(gene_expression_tsv).expanduser().resolve())
        lineage_scores: dict[str, dict[str, Any]] = {}
        for ct, panel in panels.lineage_panels.items():
            sc, hits = _panel_log2_score(sym_tpm, panel)
            lineage_scores[ct] = {"score_log2_tpm": sc, "markers": hits}
        ranked = sorted(lineage_scores.items(), key=lambda kv: kv[1]["score_log2_tpm"], reverse=True)
        top_ct, top_info = ranked[0]
        second_score = ranked[1][1]["score_log2_tpm"] if len(ranked) > 1 else 0.0
        # Infer cancer type cleanly: when an annotated cancer type is strongly expressed and
        # competitive within its lineage family (e.g. SKCM alongside UVM/SARC_MMNST), accept it;
        # otherwise require an unambiguous top hit.
        if ann_ct and ann_ct in lineage_scores:
            ann_score = lineage_scores[ann_ct]["score_log2_tpm"]
            if ann_score >= 3.5 and (top_info["score_log2_tpm"] - ann_score) <= 1.5:
                marker_inferred_ct = ann_ct
        if marker_inferred_ct is None and top_info["score_log2_tpm"] >= 2.5 and (top_info["score_log2_tpm"] - second_score) >= 0.75:
            marker_inferred_ct = top_ct

        imm_sc, imm_hits = _panel_log2_score(sym_tpm, panels.immune_markers)
        str_sc, str_hits = _panel_log2_score(sym_tpm, panels.stromal_markers)
        apm_sc, apm_hits = _panel_log2_score(sym_tpm, panels.apm_class_i_markers)
        liv_sc, liv_hits = _panel_log2_score(sym_tpm, panels.liver_background_markers)
        bld_sc, bld_hits = _panel_log2_score(sym_tpm, panels.blood_background_markers)

        result["expression_sleuthing"] = {
            "n_genes_loaded": len(sym_tpm),
            "marker_inferred_cancer_type": marker_inferred_ct,
            "top_lineage_scores": [
                {"cancer_type": ct, "score_log2_tpm": info["score_log2_tpm"], "markers": info["markers"]}
                for ct, info in ranked[:4]
            ],
            "microenvironment": {
                "score_method": "mean_top_k_log2_tpm_plus_one",
                "max_markers": _PANEL_TOP_K,
                "cell_line_warning_threshold": _CELL_LINE_CUTOFF if spec_type == "cell_line" else None,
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
        effective_ct = ann_ct or tp_summary.get("inferred_cancer_type") or marker_inferred_ct
        if liv_sc >= 5.0 and effective_ct != "LIHC":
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

        # Expression is a specimen QC screen. It cannot determine tumor purity.
        if spec_type == "cell_line":
            if imm_sc < _CELL_LINE_CUTOFF and str_sc < _CELL_LINE_CUTOFF:
                findings.append(
                    SleuthFinding(
                        severity="PASS",
                        category="specimen_context",
                        code="CELL_LINE_PURE_PROFILE",
                        summary=(
                            f"Immune ({imm_sc:.2f}) and stromal ({str_sc:.2f}) marker scores are both "
                            f"below the cell-line warning threshold of {_CELL_LINE_CUTOFF}."
                        ),
                    )
                )
            else:
                findings.append(
                    SleuthFinding(
                        severity="WARN",
                        category="specimen_context",
                        code="CELL_LINE_UNEXPECTED_TME",
                        summary=(
                            f"At least one marker score meets the cell-line warning threshold of {_CELL_LINE_CUTOFF} "
                            f"(immune {imm_sc:.2f}, stromal {str_sc:.2f})."
                        ),
                        detail="Check marker expression, panel version and sample labels. These scores alone cannot establish contamination.",
                    )
                )

        elif spec_type == "ffpe":
            findings.append(
                SleuthFinding(
                    severity="INFO",
                    category="specimen_context",
                    code="FFPE_SPECIMEN_CONTEXT",
                    summary="Sample is annotated as FFPE; evaluate low-VAF C>T deamination bias and RNA DV200/fragmentation.",
                    detail="FFPE preservation can introduce strand-biased C>T DNA artifacts and 3'-biased RNA dropout.",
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
    verdict: str  # "PASS" | "WARN" | "ALERT" | "INCONCLUSIVE"
    annotated_cancer_type: str | None = None
    inferred_cancer_type: str | None = None
    gene_list_metadata: dict[str, Any] = field(default_factory=dict)
    findings: tuple[SleuthFinding, ...] = field(default_factory=tuple)
    sample_swap_checks: list[dict[str, Any]] = field(default_factory=list)
    replicate_agreement: list[dict[str, Any]] = field(default_factory=list)
    multisite_clonality: dict[str, Any] = field(default_factory=dict)
    rna_sleuthing: dict[str, Any] = field(default_factory=dict)
    check_statuses: dict[str, dict[str, Any]] = field(default_factory=dict)
    sample_evidence: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_evidence": self.sample_evidence,
            "schema": SLEUTH_REPORT_SCHEMA,
            "sample": self.sample,
            "verdict": self.verdict,
            "annotated_cancer_type": self.annotated_cancer_type,
            "inferred_cancer_type": self.inferred_cancer_type,
            "gene_list_metadata": self.gene_list_metadata,
            "findings": [f.to_dict() for f in self.findings],
            "sample_swap_checks": self.sample_swap_checks,
            "replicate_agreement": self.replicate_agreement,
            "multisite_clonality": self.multisite_clonality,
            "rna_sleuthing": self.rna_sleuthing,
            "check_statuses": self.check_statuses,
        }

    def render_markdown(self) -> str:
        gene_src = self.gene_list_metadata.get("source", "builtin_fallback")
        pg_ver = self.gene_list_metadata.get("pirlygenes_version")
        gene_src_label = f"{gene_src} (v{pg_ver})" if pg_ver else gene_src
        lines = [
            f"# Magnetar Holistic Sample Sleuthing Report — `{self.sample}`",
            "",
            f"- **Overall Verdict:** `{self.verdict}`",
            f"- **Annotated Cancer Type:** `{self.annotated_cancer_type or 'unknown'}`",
            f"- **Inferred Cancer Type (RNA):** `{self.inferred_cancer_type or 'undetermined'}`",
            f"- **Gene Lists Source:** `{gene_src_label}`",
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

        if self.sample_evidence:
            evidence = self.sample_evidence
            qc = evidence["alignment_qc"]
            pair = qc.get("dna_pair", {})
            lines.extend(["## Collection and evidence", "",
                          "| Specimen | Site | Timepoint | DNA fingerprint |",
                          "|---|---|---|---|",
                          "| " + " | ".join(str(evidence.get(k) or "unknown") for k in ("specimen", "site", "timepoint"))
                          + f" | {pair.get('status', 'not_assessed')} |", ""])
            if pair.get("concordance") is not None:
                lines.extend([f"DNA fingerprints agree at {pair['matching_snps']} of {pair['shared_snps']} sites.", ""])
            lines.extend(["| Evidence | Suspected | Fixed or annotated | Measured or inferred |",
                          "|---|---|---|---|"])
            for label, key, fixed, measured in (
                ("Tumor purity", "purity", "fixed", "measured"),
                ("Cancer type", "cancer_type", "annotated", "inferred"),
            ):
                values = evidence[key]
                cells = [str(values[k]) if values.get(k) is not None else "unknown"
                         for k in ("suspected", fixed, measured)]
                lines.append(f"| {label} | " + " | ".join(cells) + " |")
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
                "## Somatic Call Overlap & Drivers (Shared Detection — Not Clonal Inference)",
                f"- The supplied callsets contain **{mc['total_unique_mutations']}** distinct calls.",
            ])
            if mc.get("sharing_assessed"):
                lines.extend([
                    f"- The comparison covers {', '.join(mc['sites'])}.",
                    f"- **{mc['shared_all_sites_count']}** ({mc['shared_all_sites_fraction']:.1%}) show shared detection in every site or timepoint VCF.",
                    f"- **{mc['shared_subset_sites_count']}** appear in a subset of sites, and **{mc['single_site_only_count']}** in a single site.",
                    "- Shared detection alone cannot establish clonal membership or prevalence; use specimen-scoped purity and clonality inputs in Vaxrank for CCF inference.",
                ])
            else:
                lines.append("- Cross-site sharing was not assessed. It requires multiple sites and observed calls.")
            if mc.get("drivers_detected"):
                labels = {
                    "shared_all_sites": "shared in all sites; clonality unassessed",
                    "shared_subset_sites": "shared in subset of sites; clonality unassessed",
                    "single_site_only": "one site only; clonality unassessed",
                }
                drivers = [
                    f"{d['gene']} ({labels[d['detection_sharing']]})"
                    if d.get("detection_sharing") in labels
                    else d["gene"]
                    for d in mc["drivers_detected"]
                ]
                lines.append(f"- Detected drivers include {', '.join(drivers)}.")
            lines.append("")

        if self.rna_sleuthing:
            lines.append("## Bulk RNA Lineage, Microenvironment & Deconvolution")
            tp = self.rna_sleuthing.get("trufflepig")
            if tp:
                lines.append("- Trufflepig sample composition (therapy recs excluded)")
                if tp.get("inferred_cancer_type"):
                    confidence = tp.get("cancer_type_confidence") or "unreported"
                    lines.append(f"- Trufflepig inferred {tp['inferred_cancer_type']} (confidence {confidence}).")
                purity = tp.get("rna_purity", {})
                if purity.get("point_estimate") is not None:
                    text = f"- Trufflepig RNA purity **{purity['point_estimate']:.3f}**"
                    if purity.get("lower") is not None and purity.get("upper") is not None:
                        text += f" (range {purity['lower']:.3f} to {purity['upper']:.3f})"
                    if purity.get("confidence"):
                        text += f" with {purity['confidence']} confidence"
                    lines.append(text)
                if tp.get("deconvolution_fractions"):
                    fracs = ", ".join(f"{k}={v:.2f}" for k, v in sorted(tp["deconvolution_fractions"].items()))
                    lines.append(f"- Trufflepig deconvolution: {fracs}")
            expr = self.rna_sleuthing.get("expression_sleuthing")
            if expr:
                me = expr["microenvironment"]
                lines.append(
                    f"- Mean log2(TPM + 1) over up to {_PANEL_TOP_K} top markers per panel gives immune={me['immune_log2_score']:.2f}, "
                    f"stromal={me['stromal_log2_score']:.2f}, MHC-I/APM={me['apm_class_i_log2_score']:.2f}"
                )
            lines.append("")
        return "\n".join(lines)


def run_holistic_sleuth(
    *,
    sample: str = "patient",
    annotated_cancer_type: str | None = None,
    specimen_type: str = "tissue",
    normal_specimen_type: str | None = None,
    germline_vcfs: Mapping[str, str | Path] | None = None,
    assay_somatic_vcfs: Mapping[str, str | Path] | None = None,
    site_vcfs: Mapping[str, str | Path] | None = None,
    gene_expression_tsv: str | Path | None = None,
    trufflepig_path: str | Path | None = None,
    output_dir: str | Path | None = None,
    gene_panels: SleuthGenePanels | None = None,
) -> HolisticSleuthReport:
    """Execute holistic patient sample-set QC and optionally write JSON + Markdown reports."""
    panels = gene_panels or load_sleuth_gene_panels()
    resolved_ct = resolve_cancer_type_code(annotated_cancer_type) if annotated_cancer_type else None
    all_findings: list[SleuthFinding] = []
    swap_rows: list[dict[str, Any]] = []
    rep_rows: list[dict[str, Any]] = []
    clonality_summary: dict[str, Any] = {}
    rna_summary: dict[str, Any] = {}
    check_statuses: dict[str, dict[str, Any]] = {
        "sample_swap": {"status": "skipped", "reason": "requires >=2 germline/fingerprint VCFs"},
        "replicate_agreement": {"status": "skipped", "reason": "no somatic assay VCFs supplied"},
        "somatic_drivers": {"status": "skipped", "reason": "no somatic or site VCFs supplied"},
        "rna_expression": {"status": "skipped", "reason": "no gene expression table supplied"},
        "trufflepig": {"status": "skipped", "reason": "no trufflepig output supplied"},
    }
    substantive_checks_ran = 0

    if normal_specimen_type and str(normal_specimen_type).strip().lower().replace("-", "_") == "lcl":
        all_findings.append(
            SleuthFinding(
                severity="INFO",
                category="specimen_context",
                code="NORMAL_IS_LCL_CELL_LINE",
                summary="Matched normal is an EBV-immortalized B-lymphoblastoid cell line (LCL, e.g. COLO829BL).",
                detail=(
                    "Expect clonal B-cell IgH/IgK/IgL V(D)J deletions (chr14/chr2/chr22) and possible EBV reads "
                    "in the matched normal; do not interpret normal immunoglobulin locus rearrangements as somatic SVs."
                ),
            )
        )

    if germline_vcfs and len(germline_vcfs) >= 2:
        swap_rows, swap_findings = check_sample_swaps(germline_vcfs)
        all_findings.extend(swap_findings)
        if any(r["status"] == "POSSIBLE_SAMPLE_SWAP" for r in swap_rows):
            check_statuses["sample_swap"] = {"status": "failed", "pairs": len(swap_rows)}
            substantive_checks_ran += 1
        elif any(r["status"] == "LOW_OVERLAP" for r in swap_rows):
            check_statuses["sample_swap"] = {
                "status": "inconclusive",
                "pairs": len(swap_rows),
                "reason": "insufficient shared informative germline SNPs (<5)",
            }
        elif any(r["status"] == "BORDERLINE" for r in swap_rows):
            check_statuses["sample_swap"] = {"status": "warn", "pairs": len(swap_rows)}
            substantive_checks_ran += 1
        elif swap_rows:
            check_statuses["sample_swap"] = {"status": "passed", "pairs": len(swap_rows)}
            substantive_checks_ran += 1
    elif germline_vcfs:
        check_statuses["sample_swap"] = {
            "status": "skipped",
            "reason": f"only {len(germline_vcfs)} germline VCF supplied; paired identity check requires >=2",
        }

    if assay_somatic_vcfs:
        rep_rows, rep_findings, loaded_assays = check_replicate_agreement(assay_somatic_vcfs)
        all_findings.extend(rep_findings)
        if rep_rows:
            rep_sevs = {f.severity for f in rep_findings if f.category == "replicate_agreement"}
            check_statuses["replicate_agreement"] = {
                "status": "failed" if "ALERT" in rep_sevs else ("warn" if "WARN" in rep_sevs else "passed"),
                "pairs": len(rep_rows),
            }
            substantive_checks_ran += 1
        else:
            check_statuses["replicate_agreement"] = {
                "status": "skipped",
                "reason": "single somatic assay supplied; cross-assay agreement requires >=2",
            }
    else:
        loaded_assays = {}

    if site_vcfs:
        clonality_summary, cl_findings = analyze_multisite_clonality(
            site_vcfs,
            annotated_cancer_type=resolved_ct,
            gene_panels=panels,
        )
        all_findings.extend(cl_findings)
        cl_sevs = {f.severity for f in cl_findings}
        check_statuses["somatic_drivers"] = {
            "status": "failed" if "ALERT" in cl_sevs else ("warn" if "WARN" in cl_sevs else "passed"),
            "variants": clonality_summary.get("total_unique_mutations", 0),
        }
        substantive_checks_ran += 1
    elif loaded_assays:
        # Single-site / multi-assay somatic driver, hotspot, and immune-escape audit
        merged_meta: dict[tuple[str, int, str, str], dict[str, Any]] = {}
        merged_assays: dict[tuple[str, int, str, str], list[str]] = defaultdict(list)
        for assay_label in sorted(loaded_assays):
            for k, meta in loaded_assays[assay_label].items():
                merged_assays[k].append(assay_label)
                prev_m = merged_meta.get(k)
                if (
                    prev_m is None
                    or (prev_m["gene"] is None and meta["gene"] is not None)
                    or (not prev_m.get("is_coding_or_hotspot", True) and meta.get("is_coding_or_hotspot", True))
                ):
                    merged_meta[k] = meta
        drivers_found: list[dict[str, Any]] = []
        immune_escape_hits: list[dict[str, Any]] = []
        for k, meta in sorted(merged_meta.items()):
            gene = meta.get("gene")
            if gene and gene in panels.pan_cancer_driver_genes and meta.get("is_coding_or_hotspot", True):
                entry = {
                    "gene": gene,
                    "hotspot": meta.get("hotspot"),
                    "variant": f"{k[0]}:{k[1]}:{k[2]}>{k[3]}",
                    "detection_sharing": "detected",
                    "clonal_inference": "not_inferred_vcf_presence_only",
                    "clonality": "unassessed",
                    "sites": merged_assays[k],
                    "vafs": {
                        a: loaded_assays[a][k]["vaf"]
                        for a in merged_assays[k]
                        if loaded_assays[a][k]["vaf"] is not None
                    },
                }
                drivers_found.append(entry)
                if gene in panels.immune_escape_genes:
                    immune_escape_hits.append(entry)
        if immune_escape_hits:
            genes_s = ", ".join(sorted({d["gene"] for d in immune_escape_hits}))
            all_findings.append(
                SleuthFinding(
                    severity="WARN",
                    category="immune_escape",
                    code="IMMUNE_ESCAPE_DRIVER_MUTATED",
                    summary=f"Somatic mutation(s) detected in antigen-presentation / IFN-γ pathway gene(s): {genes_s}.",
                    detail="Verify HLA/APM expression and clonal status before prioritizing vaccine targets.",
                )
            )
        if resolved_ct and drivers_found:
            expected = panels.cancer_type_expected_drivers.get(resolved_ct)
            if expected:
                matched = sorted({d["gene"] for d in drivers_found if d["gene"] in expected})
                if matched:
                    all_findings.append(
                        SleuthFinding(
                            severity="PASS",
                            category="driver_concordance",
                            code="EXPECTED_DRIVERS_PRESENT",
                            summary=f"Canonical {resolved_ct} driver(s) detected: {', '.join(matched)}.",
                        )
                    )
        clonality_summary = {
            "sites": ["primary"],
            "per_site_counts": {"primary": len(merged_meta)},
            "total_unique_mutations": len(merged_meta),
            "sharing_assessed": False,
            "evidence_scope": "vcf_call_overlap_only",
            "clonal_inference_performed": False,
            "clonal_inference_note": (
                "Shared VCF detection across sites/timepoints cannot establish clonal (truncal) membership "
                "without specimen-scoped purity, copy number, and coverage-powered CCF modeling."
            ),
            "shared_all_sites_count": None,
            "shared_subset_sites_count": None,
            "single_site_only_count": None,
            "shared_all_sites_fraction": None,
            "drivers_detected": drivers_found,
            "immune_escape_hits": immune_escape_hits,
        }
        check_statuses["somatic_drivers"] = {
            "status": "warn" if immune_escape_hits else "passed",
            "variants": len(merged_meta),
            "drivers_detected": len(drivers_found),
        }
        substantive_checks_ran += 1

    if gene_expression_tsv is not None or trufflepig_path is not None:
        rna_summary, rna_findings = sleuth_bulk_rna(
            gene_expression_tsv=gene_expression_tsv,
            trufflepig_path=trufflepig_path,
            annotated_cancer_type=resolved_ct,
            specimen_type=specimen_type,
            gene_panels=panels,
        )
        all_findings.extend(rna_findings)
        rna_sevs = {f.severity for f in rna_findings}
        if gene_expression_tsv is not None:
            check_statuses["rna_expression"] = {
                "status": "failed" if "ALERT" in rna_sevs else ("warn" if "WARN" in rna_sevs else "passed"),
                "inferred_cancer_type": rna_summary.get("inferred_cancer_type"),
            }
            substantive_checks_ran += 1
        if trufflepig_path is not None:
            check_statuses["trufflepig"] = {
                "status": "failed" if "ALERT" in rna_sevs else ("warn" if "WARN" in rna_sevs else "passed"),
            }
            substantive_checks_ran += 1

    if substantive_checks_ran == 0:
        if not all_findings:
            all_findings.append(
                SleuthFinding(
                    severity="WARN",
                    category="qc_coverage",
                    code="NO_EVIDENCE_SUPPLIED",
                    summary="No substantive Sleuth QC checks ran (missing germline, somatic, and RNA evidence).",
                    detail="Supply paired germline VCFs, somatic VCFs, and/or gene expression before claiming QC pass.",
                )
            )
        verdict = "INCONCLUSIVE"
    else:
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
        annotated_cancer_type=resolved_ct,
        inferred_cancer_type=rna_summary.get("inferred_cancer_type"),
        gene_list_metadata=panels.metadata(),
        findings=tuple(all_findings),
        sample_swap_checks=swap_rows,
        replicate_agreement=rep_rows,
        multisite_clonality=clonality_summary,
        rna_sleuthing=rna_summary,
        check_statuses=check_statuses,
    )

    if output_dir is not None:
        out_p = Path(output_dir).expanduser().resolve()
        out_p.mkdir(parents=True, exist_ok=True)
        (out_p / f"{sample}.sleuth_report.json").write_text(
            json.dumps(report.to_dict(), indent=2) + "\n", encoding="utf-8"
        )
        (out_p / f"{sample}.sleuth_report.md").write_text(report.render_markdown(), encoding="utf-8")

    return report
