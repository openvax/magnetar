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

"""Discover and assemble ``magnetar`` outputs into ready-to-run Vaxrank inputs."""

from __future__ import annotations

import argparse
import csv
import gzip
import importlib
import json
import os
import re
import shutil
import subprocess
import sys
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .consensus import AssayCallsetProvenance, reconcile_somatic_vcfs, reconcile_sv_vcfs
from .expression import (
    normalize_ensembl_id,
    rollup_gencode_quant_to_gene_tsv,
    rollup_oarfish_gencode_to_gene_tsv,
    rollup_oarfish_quant_to_gene_tsv,
)
from .fusion_reconcile import filter_sv_vcf_excluding_ids, reconcile_and_translate_fusions
from .hla import build_hla_allele_status_bundle, parse_t1k_alleles, protein_allele, reconcile_hla
from .hmf import HmfOutputManifest, purple_outputs_to_purity_estimate
from .longitudinal import CrossPatientError
from .purity import (
    PurityEstimate,
    PurityEvidenceRecord,
    SpecimenIdentity,
    detect_purity_conflicts,
    load_purity_evidence_record,
    purity_estimate_from_purple_tsv,
    save_purity_evidence_record,
    select_purity_for_dna_ccf,
)

__all__ = [
    "AssembledVaxrankInputs", "assemble_vaxrank_inputs", "build_vaxrank_command", "discover_outputs",
    "inspect_fusion_file_translatability", "is_zero_eligible_design_manifest", "normalize_ensembl_id",
    "requested_design_files", "resolve_callset_provenance", "rollup_gencode_quant_to_gene_tsv",
    "rollup_oarfish_gencode_to_gene_tsv", "rollup_oarfish_quant_to_gene_tsv", "run_vaxrank",
    "validate_vaxrank_installation", "verify_vaxrank_design_outputs",
]

if TYPE_CHECKING:
    from .planner import PipelineInputs

_FUSION_SEQUENCE_COLUMNS: tuple[str, ...] = (
    "peptide_sequence",
    "protein_sequence",
    "fusion_protein",
    "fusion_transl",
    "fusion_peptide",
    "sequence",
)
_FUSION_NULL_TOKENS: frozenset[str] = frozenset({"", ".", "na", "nan", "none", "null", "-"})
_STAR_FUSION_IDENTITY_COLUMNS: frozenset[str] = frozenset({
    "fusion_transl",
    "leftgene",
    "rightgene",
    "junctionreadcount",
    "spanningfragcount",
})
_ARRIBA_IDENTITY_COLUMNS: frozenset[str] = frozenset({
    "peptide_sequence",
    "split_reads1",
    "split_reads2",
    "discordant_mates",
    "strand1(gene/fusion)",
    "fusion_transcript",
})
_BREAKPOINT_BED_COLUMNS: frozenset[str] = frozenset({"chrom1", "start1", "end1", "chrom2", "start2", "end2"})


def _detect_quant_columns(quant_path: Path, default_id: str, default_tpm: str) -> tuple[str, str]:
    """Detect transcript ID and TPM column names from a TSV header."""
    try:
        with open(quant_path, encoding="utf-8") as fh:
            header = fh.readline().strip().split("\t")
    except OSError:
        return default_id, default_tpm
    if "target_name" in header and "tpm" in header:
        return "target_name", "tpm"
    if "Name" in header and "TPM" in header:
        return "Name", "TPM"
    if "target_id" in header and "tpm" in header:
        return "target_id", "tpm"
    return default_id, default_tpm


def _prefer_t1k_genotype_files(paths: list[Path]) -> list[Path]:
    """Prefer ``*_genotype.tsv`` over sibling ``*_expression.tsv`` in the same directory."""
    dirs_with_genotype = {p.parent for p in paths if p.name.lower().endswith("_genotype.tsv")}
    return [
        p
        for p in paths
        if p.name.lower().endswith("_genotype.tsv") or p.parent not in dirs_with_genotype
    ]


def _prefer_json_over_sibling_table(paths: list[Path]) -> list[Path]:
    """Prefer ``<stem>.json`` over sibling ``<stem>.tsv`` / ``<stem>.csv`` in the same directory."""
    json_stems = {(p.parent, p.stem.lower()) for p in paths if p.suffix.lower() == ".json"}
    return [
        p
        for p in paths
        if p.suffix.lower() == ".json" or (p.parent, p.stem.lower()) not in json_stems
    ]


def _extract_patient_ids_from_structured_file(path: Path) -> set[str]:
    """Inspect a clonality or longitudinal observations JSON/TSV file for declared patient_id values."""
    ids: set[str] = set()
    if not path.is_file():
        return ids
    suffix = path.suffix.lower()
    if suffix == ".json":
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return ids
        if isinstance(payload, dict):
            top_pid = str(payload.get("patient_id") or "").strip()
            if top_pid:
                ids.add(top_pid)
            for list_key in ("observations", "records"):
                items = payload.get(list_key)
                if isinstance(items, list):
                    for item in items:
                        if isinstance(item, dict):
                            pid = str(item.get("patient_id") or "").strip()
                            if pid:
                                ids.add(pid)
        elif isinstance(payload, list):
            for item in payload:
                if isinstance(item, dict):
                    pid = str(item.get("patient_id") or "").strip()
                    if pid:
                        ids.add(pid)
    elif suffix in (".tsv", ".csv"):
        delim = "," if suffix == ".csv" else "\t"
        try:
            with open(path, encoding="utf-8") as fh:
                reader = csv.DictReader(fh, delimiter=delim)
                if reader.fieldnames and "patient_id" in reader.fieldnames:
                    for row in reader:
                        pid = str(row.get("patient_id") or "").strip()
                        if pid:
                            ids.add(pid)
        except OSError:
            return ids
    return ids


def _open_maybe_gzip_text(path: Path):
    with open(path, "rb") as probe:
        magic = probe.read(2)
    if path.suffix.lower() == ".gz" or magic == b"\x1f\x8b":
        return gzip.open(path, "rt", encoding="utf-8", newline="")
    return open(path, encoding="utf-8", newline="")


def inspect_fusion_file_translatability(path: str | Path) -> dict[str, Any]:
    """Classify a candidate fusion artifact against Vaxrank/Topiary translation contracts (#183, #184).

    Parameters
    ----------
    path : str or pathlib.Path
        Path to a fusion table, Isovar candidate JSON, or breakpoint BED file.

    Returns
    -------
    dict[str, Any]
        Inspection summary with keys ``path``, ``translatable``, ``format``,
        ``header_translatable``, ``total_row_count``, ``translatable_row_count``,
        ``columns``, and ``reason``.
    """
    fpath = Path(path)
    name_l = fpath.name.lower()

    if name_l.endswith((".breakpoints.groups.bed", ".breakpoints.groups.bed.gz", ".bed", ".bed.gz")):
        return {
            "path": str(fpath),
            "translatable": False,
            "format": "pbfusion_breakpoints",
            "header_translatable": False,
            "total_row_count": 0,
            "translatable_row_count": 0,
            "columns": [],
            "reason": (
                f"{fpath.name} is a breakpoint BED file without translated fusion sequences; "
                "preserve as breakpoint evidence and reconstruct translated sequences before Vaxrank ranking."
            ),
        }

    if not fpath.is_file():
        if "star-fusion" in name_l and "coding_effect" not in name_l:
            return {
                "path": str(fpath),
                "translatable": False,
                "format": "star_fusion_raw",
                "header_translatable": False,
                "total_row_count": 0,
                "translatable_row_count": 0,
                "columns": [],
                "reason": (
                    f"{fpath.name} is a raw STAR-Fusion predictions filename lacking coding_effect translations."
                ),
            }
        return {
            "path": str(fpath),
            "translatable": False,
            "format": "missing",
            "header_translatable": False,
            "total_row_count": 0,
            "translatable_row_count": 0,
            "columns": [],
            "reason": f"Fusion file does not exist locally for header inspection: {fpath}",
        }

    try:
        with _open_maybe_gzip_text(fpath) as handle:
            first = handle.readline()
            if not first.strip():
                return {
                    "path": str(fpath),
                    "translatable": False,
                    "format": "empty",
                    "header_translatable": False,
                    "total_row_count": 0,
                    "translatable_row_count": 0,
                    "columns": [],
                    "reason": f"{fpath.name} is empty and contains no fusion header.",
                }
            stripped_first = first.lstrip()
            if name_l.endswith((".json", ".json.gz")) or stripped_first.startswith(("{", "[")):
                rest = handle.read()
                payload = json.loads(first + rest)
                is_isovar = False
                if isinstance(payload, dict):
                    schema = str(payload.get("schema") or "")
                    if schema.startswith("isovar.") or "candidates" in payload or "variants" in payload:
                        is_isovar = True
                elif isinstance(payload, list):
                    is_isovar = all(isinstance(item, dict) for item in payload)
                if is_isovar:
                    return {
                        "path": str(fpath),
                        "translatable": True,
                        "format": "isovar",
                        "header_translatable": True,
                        "total_row_count": len(payload) if isinstance(payload, list) else 0,
                        "translatable_row_count": len(payload) if isinstance(payload, list) else 0,
                        "columns": [],
                        "reason": "Supported Isovar JSON candidate fusion input.",
                    }
                return {
                    "path": str(fpath),
                    "translatable": False,
                    "format": "untranslatable_json",
                    "header_translatable": False,
                    "total_row_count": 0,
                    "translatable_row_count": 0,
                    "columns": [],
                    "reason": f"{fpath.name} is JSON but not a recognized Isovar fusion candidate payload.",
                }

            delimiter = "\t" if "\t" in first else ","
            raw_headers = next(csv.reader([first], delimiter=delimiter))
            norm_headers = [str(c).strip().lstrip("#").lower() for c in raw_headers]
            keys = set(norm_headers)

            if (
                _BREAKPOINT_BED_COLUMNS <= keys
                or {"chr1", "start1", "end1", "chr2", "start2", "end2"} <= keys
            ) and keys.isdisjoint(_FUSION_SEQUENCE_COLUMNS):
                return {
                    "path": str(fpath),
                    "translatable": False,
                    "format": "pbfusion_breakpoints",
                    "header_translatable": False,
                    "total_row_count": 0,
                    "translatable_row_count": 0,
                    "columns": norm_headers,
                    "reason": (
                        f"{fpath.name} contains paired breakpoint coordinates without a translated protein column."
                    ),
                }

            seq_cols: tuple[str, ...] = ()
            detected_fmt = "untranslatable"
            if "fusionname" in keys and bool(keys & _STAR_FUSION_IDENTITY_COLUMNS):
                if "fusion_transl" in keys:
                    detected_fmt = "star_fusion"
                    seq_cols = ("fusion_transl",)
                else:
                    return {
                        "path": str(fpath),
                        "translatable": False,
                        "format": "star_fusion_raw",
                        "header_translatable": False,
                        "total_row_count": 0,
                        "translatable_row_count": 0,
                        "columns": norm_headers,
                        "reason": (
                            f"{fpath.name} is a STAR-Fusion predictions table without FUSION_TRANSL; "
                            "run STAR-Fusion with --examine_coding_effect and supply *.coding_effect.tsv."
                        ),
                    }
            elif {"gene1", "gene2"} <= keys and bool(keys & _ARRIBA_IDENTITY_COLUMNS):
                if "peptide_sequence" in keys:
                    detected_fmt = "arriba"
                    seq_cols = ("peptide_sequence",)
                else:
                    return {
                        "path": str(fpath),
                        "translatable": False,
                        "format": "arriba_raw",
                        "header_translatable": False,
                        "total_row_count": 0,
                        "translatable_row_count": 0,
                        "columns": norm_headers,
                        "reason": f"{fpath.name} is an Arriba table lacking required peptide_sequence column.",
                    }
            elif keys & set(_FUSION_SEQUENCE_COLUMNS):
                detected_fmt = "generic"
                seq_cols = tuple(col for col in _FUSION_SEQUENCE_COLUMNS if col in keys)
            else:
                return {
                    "path": str(fpath),
                    "translatable": False,
                    "format": "untranslatable",
                    "header_translatable": False,
                    "total_row_count": 0,
                    "translatable_row_count": 0,
                    "columns": norm_headers,
                    "reason": (
                        f"{fpath.name} lacks a translated protein sequence column "
                        f"(expected one of {', '.join(_FUSION_SEQUENCE_COLUMNS)})."
                    ),
                }

            seq_indices = [idx for idx, col in enumerate(norm_headers) if col in seq_cols]
            total_rows = 0
            translatable_rows = 0
            for row in csv.reader(handle, delimiter=delimiter):
                if not row or not any(cell.strip() for cell in row):
                    continue
                total_rows += 1
                if any(
                    idx < len(row) and row[idx].strip().lower() not in _FUSION_NULL_TOKENS
                    for idx in seq_indices
                ):
                    translatable_rows += 1

            reason = (
                f"Detected translatable {detected_fmt} table ({translatable_rows}/{total_rows} translated row(s))."
                if (total_rows == 0 or translatable_rows > 0)
                else (
                    f"{fpath.name} ({detected_fmt}) has valid translation headers but all {total_rows} row(s) "
                    "lack translated amino-acid sequences."
                )
            )
            return {
                "path": str(fpath),
                "translatable": True,
                "format": detected_fmt,
                "header_translatable": True,
                "total_row_count": total_rows,
                "translatable_row_count": translatable_rows,
                "columns": norm_headers,
                "reason": reason,
            }
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        return {
            "path": str(fpath),
            "translatable": False,
            "format": "unreadable",
            "header_translatable": False,
            "total_row_count": 0,
            "translatable_row_count": 0,
            "columns": [],
            "reason": f"Could not inspect fusion file {fpath.name}: {exc}",
        }


def _star_fusion_sibling_priority(path: Path) -> tuple[int, str]:
    name_l = path.name.lower()
    if "abridged.coding_effect" in name_l:
        return (1, name_l)
    if "coding_effect" in name_l:
        return (0, name_l)
    if "abridged" in name_l:
        return (3, name_l)
    return (2, name_l)


def _is_star_fusion_filename(path: Path) -> bool:
    name_l = path.name.lower()
    return (
        "star-fusion" in name_l
        or "star_fusion" in name_l
        or name_l.endswith((".coding_effect.tsv", ".coding_effect.tsv.gz"))
    )


def _select_rankable_fusions(
    candidates: Sequence[Path],
) -> tuple[list[Path], list[Path], list[Path], list[str]]:
    """Separate rankable translated fusion files, breakpoint BEDs, and untranslatable tables (#183, #184).

    Deduplicates sibling STAR-Fusion outputs per directory so translated coding-effect
    files are preferred over raw predictions and full vs. abridged coding-effect files
    from the same callset are never double-counted.
    """
    rankable: list[Path] = []
    breakpoints: list[Path] = []
    untranslatable: list[Path] = []
    warnings_out: list[str] = []

    star_by_dir: dict[Path, list[tuple[Path, dict[str, Any]]]] = defaultdict(list)
    other_paths: list[Path] = []
    for cand in candidates:
        info = inspect_fusion_file_translatability(cand)
        if info["format"] == "pbfusion_breakpoints":
            breakpoints.append(cand)
            continue
        if info["format"] in ("star_fusion", "star_fusion_raw") or _is_star_fusion_filename(cand):
            star_by_dir[cand.parent].append((cand, info))
        else:
            other_paths.append(cand)

    for _parent, items in sorted(star_by_dir.items(), key=lambda kv: str(kv[0])):
        translatable_items = [
            (p, inf) for p, inf in items if inf["translatable"]
        ]
        if translatable_items:
            translatable_items.sort(key=lambda item: _star_fusion_sibling_priority(item[0]))
            chosen_path, chosen_info = translatable_items[0]
            rankable.append(chosen_path)
            if chosen_info["total_row_count"] > 0 and chosen_info["translatable_row_count"] == 0:
                warnings_out.append(chosen_info["reason"])
            # Do not double-count sibling coding-effect or raw predictions in the same callset directory.
            continue
        # Only untranslatable STAR-Fusion predictions exist in this directory.
        items.sort(key=lambda item: _star_fusion_sibling_priority(item[0]))
        for raw_path, raw_info in items:
            untranslatable.append(raw_path)
            warnings_out.append(raw_info["reason"])

    for cand in other_paths:
        info = inspect_fusion_file_translatability(cand)
        if info["translatable"]:
            rankable.append(cand)
            if info["total_row_count"] > 0 and info["translatable_row_count"] == 0:
                warnings_out.append(info["reason"])
        else:
            untranslatable.append(cand)
            warnings_out.append(info["reason"])

    return rankable, breakpoints, untranslatable, warnings_out


@dataclass(frozen=True)
class AssembledVaxrankInputs:
    """Canonical Vaxrank-ready inputs assembled from ``magnetar`` outputs."""

    output_dir: str
    sample: str
    cloud_output_uri: str | None = None
    mhc_alleles: tuple[str, ...] = field(default_factory=tuple)
    vcf_paths: tuple[str, ...] = field(default_factory=tuple)
    sv_vcf_path: str | None = None
    germline_vcf_path: str | None = None
    rna_bam_path: str | None = None
    fusions_path: str | None = None
    fusions_paths: tuple[str, ...] = field(default_factory=tuple)
    fusion_breakpoint_paths: tuple[str, ...] = field(default_factory=tuple)
    untranslatable_fusion_paths: tuple[str, ...] = field(default_factory=tuple)
    fusion_reconciliation_path: str | None = None
    deduplicated_sv_vcf_path: str | None = None
    vaxrank_input_manifest_path: str | None = None
    clonality_input_path: str | None = None
    clonality_input_paths: tuple[str, ...] = field(default_factory=tuple)
    longitudinal_observations_path: str | None = None
    longitudinal_observations_paths: tuple[str, ...] = field(default_factory=tuple)
    cn_segments_path: str | None = None
    purity_evidence_path: str | None = None
    purity_evidence_paths: tuple[str, ...] = field(default_factory=tuple)
    tumor_purity: float | None = None
    measured_purity: float | None = None
    fixed_vs_measured_purity_conflict: dict[str, Any] | None = None
    cancer_type: str | None = None
    mhc_alleles_path: str | None = None
    mhc_allele_status_path: str | None = None
    mhc_baf_audit_path: str | None = None
    unresolved_hla_loci: tuple[str, ...] = ()
    gene_expression_table_path: str | None = None
    tcrsift_candidates_path: str | None = None
    scrna_outputs: dict[str, list[str]] = field(default_factory=dict)
    manifest_path: str | None = None
    discovered_outputs: dict[str, list[str]] = field(default_factory=dict)
    recommended_vaxrank_flags: tuple[str, ...] = field(default_factory=tuple)
    warnings: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "magnetar.assembled_inputs.v1",
            **asdict(self),
            "mhc_alleles": list(self.mhc_alleles),
            "vcf_paths": list(self.vcf_paths),
            "fusions_paths": list(self.fusions_paths),
            "fusion_breakpoint_paths": list(self.fusion_breakpoint_paths),
            "untranslatable_fusion_paths": list(self.untranslatable_fusion_paths),
            "clonality_input_paths": list(self.clonality_input_paths),
            "longitudinal_observations_paths": list(self.longitudinal_observations_paths),
            "purity_evidence_paths": list(self.purity_evidence_paths),
            "recommended_vaxrank_flags": list(self.recommended_vaxrank_flags),
            "warnings": list(self.warnings),
        }


def discover_outputs(output_dir: str | Path) -> dict[str, list[Path]]:
    """Scan ``output_dir`` for outputs from ``magnetar`` pipeline tools."""
    root = Path(output_dir).expanduser().resolve()
    if not root.exists():
        raise FileNotFoundError(f"Output directory not found: {root}")

    found: dict[str, list[Path]] = {
        "somatic_vcf": [],
        "sv_vcf": [],
        "germline_vcf": [],
        "rna_bam": [],
        "fusions": [],
        "fusion_breakpoints": [],
        "clonality": [],
        "longitudinal_observations": [],
        "cn_segments": [],
        "purity_evidence": [],
        "lilac": [],
        "trufflepig": [],
        "t1k_dna": [],
        "pbstarphase": [],
        "t1k_rna": [],
        "lohhla": [],
        "arcashla": [],
        "mhc_baf": [],
        "gene_expression": [],
        "piscem": [],
        "oarfish": [],
        "kallisto": [],
        "salmon": [],
        "scrna_counts": [],
        "cellsnp_lite": [],
        "longcallr": [],
        "vdj_contigs": [],
        "tcrsift": [],
        "qc": [],
    }
    # Scope discovery to committed outputs when a pipeline manifest records successful stages (#127, #141, #246).
    committed_files: set[Path] | None = None
    stage_by_path: dict[Path, tuple[str, dict[str, Any]]] = {}
    manifest_file = root / "magnetar_manifest.json"
    if manifest_file.is_file():
        data = json.loads(manifest_file.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or not isinstance(data.get("stages"), dict):
            raise ValueError(f"Invalid pipeline manifest {manifest_file}")
        committed_files = set()
        if data.get("status") != "ok":
            return found
        for stage_name, receipt in data["stages"].items():
            if isinstance(receipt, dict) and receipt.get("status") == "ok":
                for rel in receipt.get("outputs") or ():
                    cand = (root / rel).resolve()
                    if not cand.is_relative_to(root.resolve()):
                        raise ValueError("Stage output escapes patient directory")
                    if cand.is_file():
                        committed_files.add(cand)
                        stage_by_path[cand] = (str(stage_name).lower(), receipt)

    _EXCLUDED_DIRS = frozenset({"_work", "_staging", "_tmp", ".tmp"})
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        rel_parts = path.relative_to(root).parts
        if any(p in _EXCLUDED_DIRS or p.startswith(("_staging", "failed_")) for p in rel_parts):
            continue
        if committed_files is not None and path.resolve() not in committed_files:
            continue
        name_l = path.name.lower()
        rel_l = str(path.relative_to(root)).lower()

        if name_l == "normal.pbstarphase.json":
            found["pbstarphase"].append(path)
        elif "trufflepig" in rel_l and name_l.endswith("-report.json"):
            found["trufflepig"].append(path)
        elif name_l.endswith(".lilac.tsv"):
            found["lilac"].append(path)
        elif "hlalossprediction" in name_l and name_l.endswith((".tsv", ".txt", ".csv")):
            found["lohhla"].append(path)
        elif name_l.endswith(".quant.tsv") and "arcas" in rel_l:
            found["arcashla"].append(path)
        elif name_l in ("gene_expression.tsv", "gene_expression.csv", "expression.tsv", "gene-expression.tsv") or name_l.endswith(
            (".gene_expression.tsv", ".gene_expression.csv", "_gene_expression.tsv", "_gene_expression.csv")
        ):
            found["gene_expression"].append(path)
        elif name_l.endswith(("_genotype.tsv", "_expression.tsv")):
            found["t1k_dna" if "dna" in rel_l else "t1k_rna"].append(path)
        elif name_l == "mhc_baf_audit.json":
            found["mhc_baf"].append(path)
        elif (name_l.endswith(".quant") or name_l == "quant.sf") and "piscem" in rel_l:
            found["piscem"].append(path)
        elif name_l.endswith((".count.mtx", ".features.txt", ".barcodes.txt")) and "oarfish" in rel_l:
            found["scrna_counts"].append(path)
        elif name_l.endswith(".quant") and "oarfish" in rel_l:
            found["oarfish"].append(path)
        elif name_l == "abundance.tsv" and "hla_allele" not in rel_l:
            found["kallisto"].append(path)
        elif name_l == "quant.sf":
            found["salmon"].append(path)
        elif name_l.endswith((".vcf", ".vcf.gz")) and not name_l.endswith(".tbi"):
            if "t1k" in rel_l:
                continue
            if "cellsnp" in rel_l or name_l.startswith("cellsnp"):
                found["cellsnp_lite"].append(path)
            elif "longcallr" in rel_l:
                found["longcallr"].append(path)
            elif name_l in ("sv.vcf", "sv.vcf.gz") or any(tok in rel_l for tok in ("somaticsv", "manta", "delly", "severus", "minisv", "savana", "nanomonsv", "sniffles", "somatic_sv")):
                if "candidate" not in name_l and "diploid" not in name_l and ".raw." not in name_l:
                    found["sv_vcf"].append(path)
            elif name_l in ("phased.vcf", "phased.vcf.gz", "germline.vcf", "germline.vcf.gz") or "germline" in rel_l or "hiphase" in rel_l or "longphase" in rel_l:
                found["germline_vcf"].append(path)
            elif "purple" in rel_l and "somatic" in name_l:
                found["clonality"].append(path)
            elif name_l in ("somatic.vcf", "somatic.vcf.gz", "coding.vcf", "coding.vcf.gz") or any(tok in rel_l for tok in ("mutect2", "strelka2", "deepsomatic", "clairs", "somatic_snv", "somatic.snvs", "somatic.indels", "consensus")):
                found["somatic_vcf"].append(path)
        elif name_l.endswith((".bam", ".cram")):
            parent_parts_l = tuple(p.lower() for p in rel_parts[:-1])
            is_single_cell_bam = (
                any(
                    part in ("starsolo", "isoseq", "skera", "solo.out", "scrna", "kinnex_scrna")
                    or part.startswith(("starsolo_", "isoseq_", "skera_"))
                    for part in parent_parts_l
                )
                or name_l.endswith((".isoseq.aligned.bam", ".isoseq.dedup.bam"))
                or name_l in ("isoseq.aligned.bam", "isoseq.dedup.bam", "skera.segmented.bam")
            )
            if is_single_cell_bam:
                continue
            stage_info = stage_by_path.get(path.resolve())
            if stage_info is not None:
                st_name, st_rec = stage_info
                st_role = str(st_rec.get("role") or st_rec.get("modality") or "").lower()
                if st_name in ("starsolo", "isoseq", "skera", "simpleaf", "cellsnp-lite") or "scrna" in st_role:
                    continue
                if st_name in ("parabricks", "minibwa", "bwa-mem2", "hiphase", "longphase", "pbstarphase"):
                    continue
                if st_name == "star" or st_name.startswith("star_") or "bulk_rna" in st_role:
                    found["rna_bam"].append(path)
                    continue
                if st_name == "minimap2" and (
                    "rna_bam" in parent_parts_l
                    or name_l.endswith(".rna.splice.bam")
                    or name_l in ("rna.bam", "rna.cram", "rna.splice.bam", "rna.from_cram.bam")
                ):
                    found["rna_bam"].append(path)
                    continue
                continue
            if any(part in ("dna_bam", "pbstarphase", "hiphase", "longphase") for part in parent_parts_l):
                continue
            has_star_component = any(part == "star" or part.startswith("star_") for part in parent_parts_l)
            if (
                has_star_component
                or name_l.endswith((".rna.splice.bam", ".aligned.sortedbycoord.out.bam"))
                or "tumor_rna" in name_l
                or name_l in ("rna.bam", "rna.cram", "rna.splice.bam", "rna.from_cram.bam")
            ):
                found["rna_bam"].append(path)
        elif name_l.endswith((".breakpoints.groups.bed", ".breakpoints.groups.bed.gz")):
            found["fusion_breakpoints"].append(path)
        elif (
            name_l in (
                "arriba.fusions.tsv",
                "fusions.tsv",
                "fusions.tsv.gz",
                "star-fusion.fusion_predictions.tsv",
                "star-fusion.fusion_predictions.tsv.gz",
                "star-fusion.fusion_predictions.abridged.tsv",
                "star-fusion.fusion_predictions.abridged.tsv.gz",
                "star-fusion.fusion_predictions.coding_effect.tsv",
                "star-fusion.fusion_predictions.coding_effect.tsv.gz",
                "star-fusion.fusion_predictions.abridged.coding_effect.tsv",
                "star-fusion.fusion_predictions.abridged.coding_effect.tsv.gz",
            )
            or (
                name_l.endswith((".coding_effect.tsv", ".coding_effect.tsv.gz"))
                and "fusion" in rel_l
            )
        ):
            found["fusions"].append(path)
        elif name_l in ("candidate_clones.csv", "candidate_constructs.csv", "full_sequences.csv", "clonotypes.csv") and "tcrsift" in rel_l:
            found["tcrsift"].append(path)
        elif name_l in ("filtered_contig_annotations.csv", "all_contig_annotations.csv", "trust_airr.tsv"):
            found["vdj_contigs"].append(path)
        elif name_l in ("matrix.mtx", "matrix.mtx.gz", "quants_mat.mtx", "quants_mat.mtx.gz") and any(
            tok in rel_l for tok in ("simpleaf", "starsolo", "solo.out", "alevin", "gex")
        ):
            found["scrna_counts"].append(path)
        elif "longcallr" in rel_l and name_l.endswith((".tsv", ".bed")):
            found["longcallr"].append(path)
        elif (
            name_l.endswith(".purple.purity.tsv")
            or (("purity_evidence" in name_l or "purity-evidence" in name_l) and name_l.endswith(".json"))
        ):
            found["purity_evidence"].append(path)
        elif (
            ("longitudinal_observations" in name_l or "longitudinal-observations" in name_l)
            and name_l.endswith((".json", ".tsv", ".csv"))
        ):
            found["longitudinal_observations"].append(path)
        elif name_l.endswith("_segments.txt") or ("cn_segments" in name_l and name_l.endswith((".tsv", ".txt"))):
            found["cn_segments"].append(path)
        elif (
            (any(tok in name_l for tok in ("facets", "purple.cnv.somatic", "purecn")) and name_l.endswith((".tsv", ".csv")))
            or ("pyclone" in name_l and "input" not in name_l and name_l.endswith((".tsv", ".csv")))
            or name_l.endswith((".clonality.json", ".clonality.tsv"))
            or (("clonality_input" in name_l or "clonality-input" in name_l) and name_l.endswith((".json", ".tsv", ".csv")))
        ):
            found["clonality"].append(path)
        elif name_l.endswith((".cramino.txt", ".cramino.tsv")):
            found["qc"].append(path)
    return found


def discover_existing_inputs(existing_dir: str | Path) -> dict[str, Any]:
    """Discover pre-computed downstream artifacts in ``existing_dir`` for ``PipelineInputs``.

    Reuses :func:`discover_outputs` (honoring ``magnetar_manifest.json`` when
    present) and scans top-level/sub-directory HLA summaries so callers can
    supply a single ``--existing-dir`` instead of repeating individual
    ``--existing-*`` flags.

    Parameters
    ----------
    existing_dir : str or Path
        Local directory containing pre-computed VCFs, RNA alignments, fusions,
        expression tables, HLA calls, copy-number segments, clonality, or purity
        evidence.

    Returns
    -------
    dict[str, Any]
        Mapping of populated :class:`~magnetar.planner.PipelineInputs` field
        names (such as ``existing_vcf``, ``rna_bam``, ``existing_mhc_alleles``)
        to discovered file paths or allele tuples.
    """
    root = Path(existing_dir).expanduser().resolve()
    found = discover_outputs(root)
    manifest_file = root / "magnetar_manifest.json"
    if manifest_file.is_file():
        manifest_doc = json.loads(manifest_file.read_text(encoding="utf-8"))
        if isinstance(manifest_doc, dict) and manifest_doc.get("status") != "ok":
            return {}
    slots: dict[str, Any] = {}

    single_slot_map = (
        ("existing_vcf", "somatic_vcf"),
        ("existing_sv_vcf", "sv_vcf"),
        ("existing_germline_vcf", "germline_vcf"),
        ("rna_bam", "rna_bam"),
        ("existing_fusions", "fusions"),
        ("existing_gene_expression", "gene_expression"),
        ("existing_cn_segments", "cn_segments"),
        ("existing_clonality_input", "clonality"),
    )
    for field_name, bucket in single_slot_map:
        if found[bucket]:
            slots[field_name] = str(found[bucket][0])

    purity_json = next((p for p in found["purity_evidence"] if p.name.lower().endswith(".json")), None)
    if purity_json is not None:
        slots["existing_purity_evidence"] = str(purity_json)

    excluded_dirs = frozenset({"_work", "_staging", "_tmp", ".tmp"})
    status_candidates: list[Path] = []
    allele_candidates: list[Path] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        rel_parts = path.relative_to(root).parts
        if any(p in excluded_dirs or p.startswith(("_staging", "failed_")) for p in rel_parts):
            continue
        name_l = path.name.lower()
        if name_l == "mhc_allele_status.json" or name_l.endswith(".mhc_allele_status.json"):
            status_candidates.append(path)
        elif name_l == "mhc_alleles.txt" or name_l.endswith(".mhc_alleles.txt"):
            allele_candidates.append(path)

    if status_candidates:
        slots["existing_mhc_status"] = str(status_candidates[0])
    if allele_candidates:
        raw_text = allele_candidates[0].read_text(encoding="utf-8")
        alleles = tuple(
            tok.strip()
            for line in raw_text.splitlines()
            for tok in line.split(",")
            if tok.strip() and not tok.strip().startswith("#")
        )
        if alleles:
            slots["existing_mhc_alleles"] = alleles

    return slots


def _extract_alleles_from_lilac_fallback(lilac_path: Path) -> list[str]:
    alleles: list[str] = []
    with open(lilac_path, encoding="utf-8") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            raw = (row.get("Allele") or "").strip()
            if not raw:
                continue
            canon = raw if raw.startswith("HLA-") else f"HLA-{raw}"
            if canon not in alleles:
                alleles.append(canon)
    return sorted(alleles)


def resolve_callset_provenance(
    root: Path,
    vcf_paths: Sequence[Path],
    *,
    assay_platforms: Mapping[str, str] | None = None,
    callset_provenance: Mapping[str, AssayCallsetProvenance] | None = None,
) -> tuple[dict[str, Path], dict[str, AssayCallsetProvenance]]:
    """Bind each discovered VCF to structured assay/library/platform provenance (#229).

    Checks explicit ``callset_provenance`` (keyed by path, relative path, parent
    directory, or stem), then stage receipt metadata in ``magnetar_manifest.json``,
    then explicit ``assay_platforms``, leaving unknown origin explicitly ``unknown``
    rather than inferring Illumina from arbitrary directory names.
    """
    receipt_meta_by_path: dict[Path, dict[str, Any]] = {}
    manifest_file = root / "magnetar_manifest.json"
    if manifest_file.is_file():
        try:
            doc = json.loads(manifest_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            doc = {}
        collection = doc.get("collection") if isinstance(doc, dict) else None
        default_spec = str(collection.get("specimen_id") or "") if isinstance(collection, dict) else ""
        stages = doc.get("stages") if isinstance(doc, dict) else None
        if isinstance(stages, dict):
            for stage_name, rec in stages.items():
                if not isinstance(rec, dict):
                    continue
                for rel in rec.get("outputs") or ():
                    resolved_out = (root / rel).resolve()
                    receipt_meta_by_path[resolved_out] = {
                        "assay_id": str(rec.get("assay_id") or stage_name),
                        "platform": str(rec.get("platform") or ""),
                        "library_id": str(rec.get("library_id") or ""),
                        "specimen_id": str(rec.get("specimen_id") or default_spec),
                        "caller": str(rec.get("caller") or stage_name),
                        "aliquot_id": str(rec.get("aliquot_id") or ""),
                    }

    assay_map: dict[str, Path] = {}
    prov_map: dict[str, AssayCallsetProvenance] = {}
    for idx, vp in enumerate(vcf_paths, start=1):
        resolved_vp = vp.resolve()
        rel_str = str(resolved_vp.relative_to(root)) if resolved_vp.is_relative_to(root) else str(resolved_vp)
        fallback_label = vp.parent.name if vp.parent != root else vp.stem.split(".")[0]
        lookup_keys = (str(resolved_vp), str(vp), rel_str, fallback_label, vp.name, vp.stem.split(".")[0])

        explicit_prov: AssayCallsetProvenance | None = None
        if callset_provenance is not None:
            for k in lookup_keys:
                if k in callset_provenance:
                    explicit_prov = callset_provenance[k]
                    break
        if explicit_prov is None:
            rmeta = receipt_meta_by_path.get(resolved_vp)
            if rmeta is not None:
                plat = rmeta["platform"]
                if not plat and assay_platforms:
                    plat = assay_platforms.get(rmeta["assay_id"], "")
                explicit_prov = AssayCallsetProvenance(
                    assay_id=rmeta["assay_id"],
                    platform=plat,
                    library_id=rmeta["library_id"],
                    specimen_id=rmeta["specimen_id"],
                    caller=rmeta["caller"],
                    aliquot_id=rmeta["aliquot_id"],
                )
            else:
                plat = ""
                matched_id = fallback_label
                if assay_platforms is not None:
                    for k in lookup_keys:
                        if k in assay_platforms:
                            plat = assay_platforms[k]
                            matched_id = k if k in (fallback_label, vp.stem.split(".")[0]) else fallback_label
                            break
                explicit_prov = AssayCallsetProvenance(assay_id=matched_id, platform=plat)

        key = explicit_prov.assay_id
        if key in assay_map:
            key = f"{explicit_prov.assay_id}:{explicit_prov.caller}" if explicit_prov.caller else f"{explicit_prov.assay_id}_{idx}"
        if key in assay_map:
            key = f"{key}_{idx}"
        assay_map[key] = vp
        prov_map[key] = explicit_prov
    return assay_map, prov_map


def assemble_vaxrank_inputs(
    output_dir: str | Path,
    *,
    sample: str = "patient",
    patient_id: str | None = None,
    genome_build: str | None = None,
    cloud_output_uri: str | None = None,
    tumor_purity: float | None = None,
    purity_aliquot_id: str | None = None,
    allow_rna_purity_proxy: bool = False,
    reference_fallback: str | None = None,
    cancer_type: str | None = None,
    reconcile_multi_assay: bool = False,
    assay_platforms: Mapping[str, str] | None = None,
    callset_provenance: Mapping[str, AssayCallsetProvenance] | None = None,
    reference_fasta: str | Path | None = None,
    annotation_gtf: str | Path | None = None,
    specimen_id: str | None = None,
    dna_specimen_id: str | None = None,
    rna_specimen_id: str | None = None,
    existing_inputs: PipelineInputs | None = None,
    genome=None,
) -> AssembledVaxrankInputs:
    """Assemble ``magnetar`` tool outputs into canonical Vaxrank-ready inputs & flags.

    Emits Vaxrank v3.131+ harmonized CLI flags (repeatable ``--vcf`` for both
    small variants and structural variants, ``--fusions`` for fusion-only runs or
    ``--input-manifest`` when combining direct VCF/BAM and translated fusions,
    ``--gene-expression``, ``--reference-fallback``, ``--cn-segments``, and
    ``--purity-evidence`` with optional ``--purity-aliquot-id`` /
    ``--allow-rna-purity-proxy``). Carries forward pre-existing inputs supplied
    in ``existing_inputs`` when upstream stages were skipped.
    """
    if reference_fallback is not None and reference_fallback not in ("never", "rna_alt", "always"):
        raise ValueError(
            f"reference_fallback must be one of 'never', 'rna_alt', 'always'; got {reference_fallback!r}"
        )

    root = Path(output_dir).expanduser().resolve()
    receipt = root / "magnetar_manifest.json"
    if receipt.is_file():
        run = json.loads(receipt.read_text())
        if run.get("status") != "ok" or run.get("sample", sample) != sample:
            raise ValueError("Cannot assemble an incomplete, failed or mismatched patient run")
        if existing_inputs and "collection" in run:
            for key in ("specimen_id", "site", "timepoint"):
                selected = getattr(existing_inputs, key)
                if selected is not None and run["collection"].get(key) != selected:
                    raise ValueError(f"Worker output belongs to a different collection ({key})")
    discovered = discover_outputs(root)
    for key in ("rna_bam", "gene_expression"):
        if len(discovered[key]) > 1:
            raise ValueError(f"Multiple {key} inputs. Assemble each specimen and visit separately.")
    warnings_list: list[str] = []

    effective_genome_build = (
        str(genome_build).strip()
        if genome_build is not None and str(genome_build).strip()
        else (
            existing_inputs.genome_build
            if existing_inputs is not None and existing_inputs.genome_build
            else (getattr(genome, "reference_name", None) if genome is not None else None) or "GRCh38"
        )
    )

    effective_purity_arg = (
        tumor_purity
        if tumor_purity is not None
        else (existing_inputs.tumor_purity if existing_inputs is not None else None)
    )
    effective_aliquot_id = (
        purity_aliquot_id
        if purity_aliquot_id is not None
        else (existing_inputs.purity_aliquot_id if existing_inputs is not None else None)
    )
    effective_allow_rna_proxy = bool(
        allow_rna_purity_proxy or (existing_inputs.allow_rna_purity_proxy if existing_inputs is not None else False)
    )
    effective_cancer_type = (
        cancer_type
        if cancer_type is not None
        else (existing_inputs.cancer_type if existing_inputs is not None else None)
    )

    mhc_status_path: Path | None = None
    mhc_alleles_path: Path | None = None
    alleles_out: list[str] = []
    dna_candidates = _prefer_t1k_genotype_files(discovered["t1k_dna"])

    # Verify matched normal identity from manifest receipts first, then canonical filename suffix (#235).
    receipt_normals: list[Path] = []
    receipt_tumors: list[Path] = []
    if receipt.is_file():
        try:
            _run_doc = json.loads(receipt.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            _run_doc = {}
        _stages = _run_doc.get("stages") if isinstance(_run_doc, dict) else None
        if isinstance(_stages, dict):
            _role_by_path: dict[Path, str] = {}
            for _st_name, _st_rec in _stages.items():
                if not isinstance(_st_rec, dict):
                    continue
                _role = str(_st_rec.get("role") or _st_rec.get("sample_role") or "").strip().lower()
                if not _role:
                    if "normal" in _st_name.lower():
                        _role = "normal"
                    elif "tumor" in _st_name.lower():
                        _role = "tumor"
                for _rel in _st_rec.get("outputs") or ():
                    _role_by_path[(root / _rel).resolve()] = _role
            for _cand in dna_candidates:
                _r = _role_by_path.get(_cand.resolve(), "")
                if _r == "normal":
                    receipt_normals.append(_cand)
                elif _r == "tumor":
                    receipt_tumors.append(_cand)

    normals = receipt_normals or [p for p in dna_candidates if p.name.endswith("_normal_dna_genotype.tsv")]
    if len(normals) > 1 or (not normals and len(dna_candidates) > 1):
        raise ValueError("Ambiguous T1K sample identity. Select one matched normal before assembly.")
    normal = normals[0] if normals else None
    tumor_dna_t1k = [p for p in dna_candidates if normal is None or p.resolve() != normal.resolve()] if normal else receipt_tumors
    genotype = normal or next(iter(dna_candidates), None)
    inherited = set(parse_t1k_alleles(genotype)) if genotype else set()
    independent = discovered["pbstarphase"] or discovered["lilac"]
    unresolved: set[str] = set()
    decisions: dict[str, dict] | None = None
    if normal and independent:
        if len(independent) != 1:
            raise ValueError("Multiple independent HLA results for this specimen")
        decisions = reconcile_hla(normal, independent[0])
        (root / "hla_concordance.json").write_text(json.dumps(decisions, indent=2) + "\n")
        inherited = {a for d in decisions.values() if d["status"] == "confirmed" for a in d["t1k"]}
        unresolved = {k for k in ("HLA-A", "HLA-B", "HLA-C") if decisions[k]["status"] != "confirmed"}
        if existing_inputs and any(protein_allele(a) not in inherited for a in existing_inputs.existing_mhc_alleles):
            unresolved.add("supplied typing")
    elif genotype:
        unresolved.add("independent normal typing")
    if unresolved:
        warnings_list.append(f"Unresolved HLA evidence for {', '.join(sorted(unresolved))}")
    if genotype:
        alleles_out = sorted(inherited)

    mhc_baf_cand = discovered["mhc_baf"][0] if discovered["mhc_baf"] else None
    if alleles_out:
        normal_src_label = (
            "T1K_DNA+pb-StarPhase"
            if (normal and discovered["pbstarphase"])
            else ("T1K_DNA+LILAC" if (normal and discovered["lilac"]) else "T1K_DNA")
        )
        status_doc = build_hla_allele_status_bundle(
            alleles_out,
            normal_source=normal_src_label,
            tumor_dna_t1k_paths=tumor_dna_t1k,
            lilac_paths=discovered["lilac"],
            lohhla_paths=discovered["lohhla"],
            t1k_rna_paths=_prefer_t1k_genotype_files(discovered["t1k_rna"]),
            mhc_baf_path=mhc_baf_cand,
            tumor_purity=effective_purity_arg,
            concordance=decisions,
        )
        mhc_status_path = root / "mhc_allele_status.json"
        mhc_status_path.write_text(json.dumps(status_doc, indent=2) + "\n", encoding="utf-8")
        mhc_alleles_path = root / "mhc_alleles.txt"
        mhc_alleles_path.write_text("\n".join(alleles_out) + "\n", encoding="utf-8")
    elif not genotype and (discovered["lilac"] or discovered["lohhla"] or discovered["t1k_rna"] or discovered["arcashla"]):
        try:
            mhc_status_mod = importlib.import_module("vaxrank.mhc_allele_status")
            mhc_expr_mod = importlib.import_module("vaxrank.mhc_expression")
            merge_mhc_allele_status_bundles = mhc_status_mod.merge_mhc_allele_status_bundles
            load_mhc_status_from_tool = mhc_expr_mod.load_mhc_status_from_tool

            merged_bundle = None
            for p in discovered["lilac"]:
                merged_bundle = merge_mhc_allele_status_bundles(merged_bundle, load_mhc_status_from_tool(p, "lilac", tumor_purity=effective_purity_arg))
            for p in discovered["lohhla"]:
                merged_bundle = merge_mhc_allele_status_bundles(merged_bundle, load_mhc_status_from_tool(p, "lohhla", tumor_purity=effective_purity_arg))
            for p in _prefer_t1k_genotype_files(discovered["t1k_rna"]):
                merged_bundle = merge_mhc_allele_status_bundles(merged_bundle, load_mhc_status_from_tool(p, "t1k", tumor_purity=effective_purity_arg))
            for p in discovered["arcashla"]:
                merged_bundle = merge_mhc_allele_status_bundles(merged_bundle, load_mhc_status_from_tool(p, "arcashla", tumor_purity=effective_purity_arg))

            if merged_bundle is not None and not merged_bundle.is_empty():
                mhc_status_path = root / "mhc_allele_status.json"
                mhc_status_path.write_text(json.dumps(merged_bundle.to_dict(), indent=2), encoding="utf-8")
                alleles_out = sorted({rec.allele for rec in merged_bundle.alleles})
                if alleles_out:
                    mhc_alleles_path = root / "mhc_alleles.txt"
                    mhc_alleles_path.write_text("\n".join(alleles_out) + "\n", encoding="utf-8")
        except ImportError:
            if discovered["lilac"]:
                alleles_out = _extract_alleles_from_lilac_fallback(discovered["lilac"][0])
                if alleles_out:
                    mhc_alleles_path = root / "mhc_alleles.txt"
                    mhc_alleles_path.write_text("\n".join(alleles_out) + "\n", encoding="utf-8")
                warnings_list.append("Install `vaxrank` to merge multi-assay LILAC/T1K/LOHHLA outputs into mhc_allele_status.json.")

    if alleles_out and mhc_alleles_path is None:
        mhc_alleles_path = root / "mhc_alleles.txt"
        mhc_alleles_path.write_text("\n".join(alleles_out) + "\n", encoding="utf-8")
    if mhc_status_path is None and existing_inputs is not None and existing_inputs.existing_mhc_status:
        mhc_status_path = Path(existing_inputs.existing_mhc_status)
    if not genotype and not alleles_out and existing_inputs is not None and existing_inputs.existing_mhc_alleles:
        alleles_out = list(existing_inputs.existing_mhc_alleles)
        mhc_alleles_path = root / "mhc_alleles.txt"
        mhc_alleles_path.write_text("\n".join(alleles_out) + "\n", encoding="utf-8")

    gene_expr_path: Path | None = None
    if discovered["gene_expression"]:
        gene_expr_path = discovered["gene_expression"][0]
    else:
        target_tsv = root / "gene_expression.tsv"
        if discovered["piscem"]:
            piscem_sorted = sorted(
                discovered["piscem"],
                key=lambda p: (0 if p.name.lower().endswith(".quant") else 1, p.name),
            )
            qpath = piscem_sorted[0]
            id_col, tpm_col = _detect_quant_columns(qpath, "target_name", "tpm")
            raw_quant_info: tuple[Path, str, str] | None = (qpath, id_col, tpm_col)
            is_oarfish_counts = False
        elif discovered["oarfish"]:
            raw_quant_info = (discovered["oarfish"][0], "tname", "num_reads")
            is_oarfish_counts = True
        elif discovered["kallisto"]:
            raw_quant_info = (discovered["kallisto"][0], "target_id", "tpm")
            is_oarfish_counts = False
        elif discovered["salmon"]:
            raw_quant_info = (discovered["salmon"][0], "Name", "TPM")
            is_oarfish_counts = False
        else:
            raw_quant_info = None
            is_oarfish_counts = False

        if raw_quant_info is not None:
            qpath, id_col, tpm_col = raw_quant_info
            if is_oarfish_counts:
                try:
                    gene_expr_path = rollup_oarfish_gencode_to_gene_tsv(
                        qpath,
                        target_tsv,
                        id_col=id_col,
                        reads_col=tpm_col,
                    )
                except (OSError, ValueError) as exc:
                    warnings_list.append(f"Could not roll up {qpath.name} to gene TPM: {exc}")
            else:
                try:
                    proxy_mod = importlib.import_module("vaxrank.proxy_expression")
                    rollup_fn = getattr(proxy_mod, "rollup_transcript_tpm_to_gene", None)
                    if callable(rollup_fn):
                        gene_expr_path = Path(
                            str(
                                rollup_fn(
                                    qpath,
                                    target_tsv,
                                    genome=genome,
                                    id_column=id_col,
                                    value_column=tpm_col,
                                )
                            )
                        )
                    else:
                        gene_expr_path = rollup_gencode_quant_to_gene_tsv(
                            qpath, target_tsv, id_col=id_col, tpm_col=tpm_col
                        )
                except ImportError:
                    try:
                        gene_expr_path = rollup_gencode_quant_to_gene_tsv(
                            qpath, target_tsv, id_col=id_col, tpm_col=tpm_col
                        )
                    except (OSError, ValueError) as exc:
                        warnings_list.append(f"Could not roll up {qpath.name} to gene TPM: {exc}")
                except (OSError, ValueError) as exc:
                    warnings_list.append(f"Could not roll up {qpath.name} to gene TPM: {exc}")

    if gene_expr_path is None and existing_inputs is not None and existing_inputs.existing_gene_expression:
        gene_expr_path = Path(existing_inputs.existing_gene_expression)

    raw_somatic_vcfs = [p for p in discovered["somatic_vcf"] if "consensus" not in p.relative_to(root).parts]
    if reconcile_multi_assay and len(raw_somatic_vcfs) >= 2:
        assay_map, somatic_prov = resolve_callset_provenance(
            root,
            raw_somatic_vcfs,
            assay_platforms=assay_platforms,
            callset_provenance=callset_provenance,
        )
        distinct_specs = {p.specimen_id for p in somatic_prov.values() if p.specimen_id}
        if len(distinct_specs) > 1:
            raise ValueError(
                f"Refusing to reconcile somatic VCFs across distinct specimens {sorted(distinct_specs)} "
                "inside assemble_vaxrank_inputs(); finalize each specimen separately and use reconcile_patient_specimens()."
            )
        cons_vcf = root / "consensus" / f"{sample}.consensus.somatic_snv_indel.vcf"
        try:
            reconcile_somatic_vcfs(
                assay_map,
                cons_vcf,
                sample=sample,
                assay_platforms=assay_platforms,
                callset_provenance=somatic_prov,
            )
            vcf_list = [str(cons_vcf)]
        except (OSError, ValueError) as exc:
            warnings_list.append(f"Could not reconcile multi-assay somatic VCFs: {exc}")
            vcf_list = [str(p) for p in raw_somatic_vcfs]
    else:
        vcf_list = [str(p) for p in discovered["somatic_vcf"]]
    if not vcf_list and existing_inputs is not None and existing_inputs.existing_vcf:
        vcf_list.append(existing_inputs.existing_vcf)
    vcf_paths = tuple(vcf_list)

    raw_sv_vcfs = [p for p in discovered["sv_vcf"] if "consensus" not in p.relative_to(root).parts]
    if reconcile_multi_assay and len(raw_sv_vcfs) >= 2:
        sv_map, sv_prov = resolve_callset_provenance(
            root,
            raw_sv_vcfs,
            assay_platforms=assay_platforms,
            callset_provenance=callset_provenance,
        )
        distinct_sv_specs = {p.specimen_id for p in sv_prov.values() if p.specimen_id}
        if len(distinct_sv_specs) > 1:
            raise ValueError(
                f"Refusing to reconcile somatic SV VCFs across distinct specimens {sorted(distinct_sv_specs)} "
                "inside assemble_vaxrank_inputs(); finalize each specimen separately and use reconcile_patient_specimens()."
            )
        cons_sv_vcf = root / "consensus" / f"{sample}.consensus.somatic_sv.vcf"
        try:
            reconcile_sv_vcfs(
                sv_map,
                cons_sv_vcf,
                assay_platforms=assay_platforms,
                callset_provenance=sv_prov,
            )
            sv_vcf_list = [str(cons_sv_vcf)]
        except (OSError, ValueError) as exc:
            warnings_list.append(f"Could not reconcile multi-assay SV VCFs: {exc}")
            sv_vcf_list = [str(p) for p in raw_sv_vcfs]
    else:
        sv_vcf_list = [str(p) for p in discovered["sv_vcf"]]
    if not sv_vcf_list and existing_inputs is not None and existing_inputs.existing_sv_vcf:
        sv_vcf_list.append(existing_inputs.existing_sv_vcf)
    sv_vcf_paths = tuple(sv_vcf_list)
    sv_vcf_path = sv_vcf_paths[0] if sv_vcf_paths else None

    # Prefer phased germline VCF over unphased germline VCF when both exist (#141).
    germline_cands = sorted(
        discovered["germline_vcf"],
        key=lambda p: (0 if ("phased" in p.name.lower() or "hiphase" in str(p).lower() or "longphase" in str(p).lower()) else 1, str(p)),
    )
    germline_vcf_path = str(germline_cands[0]) if germline_cands else (
        existing_inputs.existing_germline_vcf if existing_inputs is not None else None
    )
    rna_bam_path = str(discovered["rna_bam"][0]) if discovered["rna_bam"] else (
        (existing_inputs.existing_rna_bam or existing_inputs.rna_bam) if existing_inputs is not None else None
    )

    rankable_fusions, extra_bp_beds, untranslatable_fusions, fusion_warnings = _select_rankable_fusions(
        discovered["fusions"]
    )
    warnings_list.extend(fusion_warnings)
    breakpoint_paths_list = [str(p) for p in discovered["fusion_breakpoints"]]
    for bp in extra_bp_beds:
        bp_s = str(bp)
        if bp_s not in breakpoint_paths_list:
            breakpoint_paths_list.append(bp_s)
    untranslatable_fusions_list = [str(p) for p in untranslatable_fusions]
    fusions_list = [str(p) for p in rankable_fusions]

    if not fusions_list and existing_inputs is not None and existing_inputs.existing_fusions:
        ext_fus = str(existing_inputs.existing_fusions)
        ext_info = inspect_fusion_file_translatability(ext_fus)
        if ext_info["format"] == "pbfusion_breakpoints":
            if ext_fus not in breakpoint_paths_list:
                breakpoint_paths_list.append(ext_fus)
            warnings_list.append(ext_info["reason"])
        elif ext_info["translatable"]:
            fusions_list.append(ext_fus)
            if ext_info["total_row_count"] > 0 and ext_info["translatable_row_count"] == 0:
                warnings_list.append(ext_info["reason"])
        elif ext_info["format"] == "missing":
            # Dry-run or remote URI reference not materialized locally: keep unless filename indicates raw/BED.
            fusions_list.append(ext_fus)
        else:
            untranslatable_fusions_list.append(ext_fus)
            warnings_list.append(ext_info["reason"])

    eff_ref_fasta: Path | None = None
    raw_ref = reference_fasta or (existing_inputs.reference_fasta if existing_inputs is not None else None)
    if raw_ref:
        cand_ref = Path(str(raw_ref)).expanduser()
        if cand_ref.is_file():
            eff_ref_fasta = cand_ref.resolve()
    eff_gtf: Path | None = None
    raw_gtf = annotation_gtf or (existing_inputs.annotation_gtf if existing_inputs is not None else None)
    if raw_gtf:
        cand_gtf = Path(str(raw_gtf)).expanduser()
        if cand_gtf.is_file():
            eff_gtf = cand_gtf.resolve()
    eff_specimen_id = (
        str(specimen_id).strip()
        if specimen_id is not None and str(specimen_id).strip()
        else (existing_inputs.specimen_id if existing_inputs is not None and existing_inputs.specimen_id else sample)
    )

    fusion_reconciliation_path: str | None = None
    deduplicated_sv_vcf_path: str | None = None
    vaxrank_sv_vcf_paths: tuple[str, ...] = sv_vcf_paths
    existing_local_fusions = [fp for fp in fusions_list if Path(fp).is_file()]
    local_bp_beds = [bp for bp in breakpoint_paths_list if Path(bp).is_file()]
    local_sv_vcf = sv_vcf_path if (sv_vcf_path and Path(sv_vcf_path).is_file()) else None
    should_reconcile_fusions = bool(
        (local_bp_beds and eff_ref_fasta is not None and eff_gtf is not None)
        or (local_sv_vcf is not None and (existing_local_fusions or local_bp_beds))
    )
    if should_reconcile_fusions:
        reconcile_inputs = [*local_bp_beds, *existing_local_fusions]
        try:
            fus_rec = reconcile_and_translate_fusions(
                reconcile_inputs,
                dna_sv_vcf=local_sv_vcf,
                reference_fasta=eff_ref_fasta,
                annotation_gtf=eff_gtf,
                out_dir=root / "fusions",
                sample_id=sample,
                specimen_id=eff_specimen_id,
                dna_specimen_id=dna_specimen_id,
                rna_specimen_id=rna_specimen_id,
            )
            fusion_reconciliation_path = fus_rec.report_json_path
            warnings_list.extend(fus_rec.warnings)
            if fus_rec.translated_tsv_path and not existing_local_fusions:
                fusions_list.append(fus_rec.translated_tsv_path)
            if local_sv_vcf is not None and fus_rec.deduplicated_dna_sv_ids:
                dedup_dst = root / "fusions" / f"{sample}.sv.deduplicated.vcf"
                _, _, retained_sv = filter_sv_vcf_excluding_ids(
                    local_sv_vcf, fus_rec.deduplicated_dna_sv_ids, dedup_dst
                )
                deduplicated_sv_vcf_path = str(dedup_dst)
                remaining_svs = [vp for vp in sv_vcf_paths if vp != local_sv_vcf]
                if retained_sv > 0:
                    remaining_svs.insert(0, deduplicated_sv_vcf_path)
                vaxrank_sv_vcf_paths = tuple(remaining_svs)
        except (OSError, ValueError) as exc:
            warnings_list.append(f"Fusion reconciliation/translation skipped: {exc}")

    if breakpoint_paths_list and not fusions_list:
        warnings_list.append(
            f"Preserved {len(breakpoint_paths_list)} fusion breakpoint BED file(s) in fusion_breakpoint_paths "
            "(omitted from Vaxrank --fusions because breakpoint BEDs lack translated protein sequences)."
        )

    fusions_paths = tuple(fusions_list)
    fusions_path = fusions_paths[0] if fusions_paths else None
    fusion_breakpoint_paths = tuple(breakpoint_paths_list)
    untranslatable_fusion_paths = tuple(untranslatable_fusions_list)

    clonality_candidates = _prefer_json_over_sibling_table(list(discovered["clonality"]))
    clonality_list: list[str] = []
    seen_clonality: set[str] = set()
    for cp in clonality_candidates:
        cp_s = str(cp)
        if cp_s not in seen_clonality:
            seen_clonality.add(cp_s)
            clonality_list.append(cp_s)
    if existing_inputs is not None and existing_inputs.existing_clonality_input:
        ext_clon = str(existing_inputs.existing_clonality_input)
        if ext_clon not in seen_clonality:
            seen_clonality.add(ext_clon)
            clonality_list.append(ext_clon)
    clonality_paths = tuple(clonality_list)
    clonality_path = clonality_paths[0] if clonality_paths else None

    longitudinal_candidates = _prefer_json_over_sibling_table(list(discovered["longitudinal_observations"]))
    longitudinal_paths = tuple(str(p) for p in longitudinal_candidates)
    longitudinal_path = longitudinal_paths[0] if longitudinal_paths else None

    # Enforce strict patient identity consistency across all clonality & longitudinal inputs.
    expected_patient_id = str(patient_id).strip() if patient_id is not None and str(patient_id).strip() else None
    observed_patient_ids: set[str] = set()
    if expected_patient_id is not None:
        observed_patient_ids.add(expected_patient_id)
    for structured_path_str in (*clonality_paths, *longitudinal_paths):
        sp = Path(structured_path_str)
        pids = _extract_patient_ids_from_structured_file(sp)
        for pid in pids:
            if expected_patient_id is not None and pid != expected_patient_id:
                raise CrossPatientError(
                    f"Input {sp.name} declares patient_id={pid!r}, expected {expected_patient_id!r}"
                )
            observed_patient_ids.add(pid)
    if len(observed_patient_ids) > 1:
        raise CrossPatientError(
            f"Refusing cross-patient inputs in {root}: found conflicting patient_id values {sorted(observed_patient_ids)}"
        )

    cn_segments_path = str(discovered["cn_segments"][0]) if discovered["cn_segments"] else (
        existing_inputs.existing_cn_segments if existing_inputs is not None else None
    )
    mhc_baf_path = str(discovered["mhc_baf"][0]) if discovered["mhc_baf"] else None

    purity_evidence_path: str | None = None
    purity_evidence_paths_list: list[str] = []
    purity_selection = None
    resolved_purity = effective_purity_arg

    purity_sources = list(discovered["purity_evidence"])
    if existing_inputs is not None and existing_inputs.existing_purity_evidence:
        ext_pe = Path(existing_inputs.existing_purity_evidence)
        if ext_pe not in purity_sources:
            purity_sources.append(ext_pe)

    if purity_sources:
        json_records = [p for p in purity_sources if p.name.lower().endswith(".json")]
        purple_tsvs = [p for p in purity_sources if p.name.lower().endswith(".purple.purity.tsv")]
        loaded_json_recs: list[tuple[Path, PurityEvidenceRecord]] = []
        merged_estimates: list[PurityEstimate] = []
        seen_eids: set[tuple[str, str]] = set()
        record_specimen_id = sample

        # Avoid double-reading a previously merged top-level purity_evidence.json alongside raw inputs
        top_merged = root / "purity_evidence.json"
        non_merged_jsons = [p for p in json_records if p.resolve() != top_merged.resolve()]
        use_jsons = non_merged_jsons if (non_merged_jsons or purple_tsvs) else json_records

        for jpath in use_jsons:
            try:
                loaded_rec = load_purity_evidence_record(jpath)
                loaded_json_recs.append((jpath, loaded_rec))
                record_specimen_id = loaded_rec.specimen_id or record_specimen_id
                for est in loaded_rec.estimates:
                    if est.specimen.patient_id:
                        if expected_patient_id is not None and est.specimen.patient_id != expected_patient_id:
                            raise CrossPatientError(
                                f"Purity estimate {est.estimate_id!r} in {jpath.name} declares "
                                f"patient_id={est.specimen.patient_id!r}, expected {expected_patient_id!r}"
                            )
                        observed_patient_ids.add(est.specimen.patient_id)
                    ekey = (est.specimen.specimen_id, est.estimate_id)
                    if ekey not in seen_eids:
                        seen_eids.add(ekey)
                        merged_estimates.append(est)
            except CrossPatientError:
                raise
            except (OSError, ValueError, TypeError) as exc:
                warnings_list.append(f"Could not parse purity evidence record {jpath.name}: {exc}")

        if len(observed_patient_ids) > 1:
            raise CrossPatientError(
                f"Refusing cross-patient purity/clonality inputs in {root}: {sorted(observed_patient_ids)}"
            )

        for ptsv in purple_tsvs:
            try:
                sibling_manifest = ptsv.parent / "hmf_output_manifest.json"
                if sibling_manifest.is_file():
                    hmf_m = HmfOutputManifest.from_dict(json.loads(sibling_manifest.read_text(encoding="utf-8")))
                    est = purple_outputs_to_purity_estimate(hmf_m)
                else:
                    derived_aliquot = effective_aliquot_id
                    if derived_aliquot is None and len(purple_tsvs) > 1:
                        derived_aliquot = ptsv.name[: -len(".purple.purity.tsv")] or ptsv.parent.name
                    est = purity_estimate_from_purple_tsv(
                        ptsv,
                        specimen=SpecimenIdentity(specimen_id=record_specimen_id, aliquot_id=derived_aliquot),
                    )
                if est.specimen.patient_id:
                    if expected_patient_id is not None and est.specimen.patient_id != expected_patient_id:
                        raise CrossPatientError(
                            f"PURPLE purity estimate {est.estimate_id!r} in {ptsv.name} declares "
                            f"patient_id={est.specimen.patient_id!r}, expected {expected_patient_id!r}"
                        )
                    observed_patient_ids.add(est.specimen.patient_id)
                ekey = (est.specimen.specimen_id, est.estimate_id)
                if ekey not in seen_eids:
                    seen_eids.add(ekey)
                    merged_estimates.append(est)
            except CrossPatientError:
                raise
            except (OSError, ValueError, TypeError) as exc:
                warnings_list.append(f"Could not parse PURPLE purity table {ptsv.name}: {exc}")

        distinct_specimens = {e.specimen.specimen_id for e in merged_estimates}
        distinct_timepoints = {
            e.specimen.collection_timepoint
            for e in merged_estimates
            if e.specimen.collection_timepoint is not None
        }
        multi_specimen_or_visit = len(distinct_specimens) > 1 or len(distinct_timepoints) > 1

        if multi_specimen_or_visit:
            # Never pool or average purity across distinct specimens or visits!
            purity_evidence_paths_list = [str(p) for p, _ in loaded_json_recs]
            purity_evidence_path = purity_evidence_paths_list[0] if purity_evidence_paths_list else None
            warnings_list.append(
                f"Preserved {len(distinct_specimens)} specimen-scoped purity record(s) across "
                f"{max(1, len(distinct_timepoints))} visit(s) without cross-visit averaging."
            )
        else:
            purity_record: PurityEvidenceRecord | None = None
            if merged_estimates:
                # Harmonize specimen_id across multi-source merged estimates for a single specimen
                normalized_ests = tuple(
                    replace(e, specimen=replace(e.specimen, specimen_id=record_specimen_id))
                    if e.specimen.specimen_id != record_specimen_id
                    else e
                    for e in merged_estimates
                )
                detected_conflicts = detect_purity_conflicts(normalized_ests)
                purity_record = PurityEvidenceRecord(
                    specimen_id=record_specimen_id,
                    estimates=normalized_ests,
                    conflicts=detected_conflicts,
                )
                if len(use_jsons) == 1 and not purple_tsvs:
                    purity_evidence_path = str(use_jsons[0])
                else:
                    saved = save_purity_evidence_record(purity_record, top_merged)
                    purity_evidence_path = str(saved)
                purity_evidence_paths_list = [purity_evidence_path]

            if purity_record is not None:
                purity_selection = select_purity_for_dna_ccf(
                    purity_record,
                    target_aliquot_id=effective_aliquot_id,
                    allow_rna_proxy=effective_allow_rna_proxy,
                )
                if resolved_purity is None and purity_selection.selected_purity is not None:
                    resolved_purity = purity_selection.selected_purity
                warnings_list.extend(purity_selection.warnings)

    measured_purity_val = purity_selection.selected_purity if purity_selection is not None else None
    fixed_vs_measured_conflict: dict[str, Any] | None = None
    if effective_purity_arg is not None and measured_purity_val is not None:
        purity_delta = round(float(measured_purity_val) - float(effective_purity_arg), 4)
        conflict_status = "conflict" if abs(purity_delta) >= 0.15 else "concordant"
        fixed_vs_measured_conflict = {
            "fixed": float(effective_purity_arg),
            "measured": float(measured_purity_val),
            "delta": purity_delta,
            "status": conflict_status,
        }
        if conflict_status == "conflict":
            warnings_list.append(
                f"Fixed tumor_purity={effective_purity_arg:.3f} conflicts with measured purity="
                f"{measured_purity_val:.3f} (delta={purity_delta:+.3f}); passing --tumor-purity override "
                "while preserving measured purity evidence for review."
            )

    flags: list[str] = []
    emitted_vcfs: list[str] = []
    for vp in (*vcf_paths, *vaxrank_sv_vcf_paths):
        if vp not in emitted_vcfs:
            emitted_vcfs.append(vp)
            flags.extend(["--vcf", vp])
    has_direct_inputs = bool(emitted_vcfs or rna_bam_path)
    if germline_vcf_path and has_direct_inputs:
        flags.extend(["--germline-vcf", germline_vcf_path])
    if rna_bam_path:
        flags.extend(["--bam", rna_bam_path])

    vaxrank_input_manifest_path: Path | None = None
    if fusions_paths and has_direct_inputs:
        # Vaxrank requires --input-manifest when combining direct VCF/BAM inputs with translated fusions (#180).
        vaxrank_input_manifest_path = root / "vaxrank_input_manifest.json"
        input_manifest_doc: dict[str, Any] = {
            "schema": "vaxrank.input_manifest.v1",
            "patient_id": expected_patient_id or sample,
            "reference_assembly": effective_genome_build,
            "inputs": [{"format": "fusions", "path": fp} for fp in fusions_paths],
            "direct": {},
        }
        if alleles_out:
            input_manifest_doc["mhc_alleles"] = list(alleles_out)
        else:
            warnings_list.append(
                "Combined direct VCF/BAM and fusion inputs written to vaxrank_input_manifest.json "
                "without declared mhc_alleles; provide patient HLA alleles before pooling sources in Vaxrank."
            )
        vaxrank_input_manifest_path.write_text(json.dumps(input_manifest_doc, indent=2) + "\n", encoding="utf-8")
        flags.extend(["--input-manifest", str(vaxrank_input_manifest_path)])
    else:
        for fp in fusions_paths:
            flags.extend(["--fusions", fp])

    if mhc_alleles_path is not None:
        flags.extend(["--mhc-alleles-file", str(mhc_alleles_path)])
    if mhc_status_path is not None:
        flags.extend(["--mhc-allele-status", str(mhc_status_path)])
    if gene_expr_path is not None:
        flags.extend(["--gene-expression", str(gene_expr_path)])

    effective_fallback = reference_fallback
    if has_direct_inputs:
        if effective_fallback is None and emitted_vcfs and (
            (gene_expr_path is not None and rna_bam_path is not None)
            or (rna_bam_path is None and gene_expr_path is None and not effective_cancer_type)
        ):
            effective_fallback = "always"
        if effective_fallback is not None:
            flags.extend(["--reference-fallback", effective_fallback])

    # Vaxrank forbids --cancer-type alongside --gene-expression, alongside --bam without
    # --gene-expression, or without direct somatic variant inputs (#180). Preserve
    # assembled.cancer_type for descriptive metadata and holistic Sleuth QC in all cases.
    if effective_cancer_type and gene_expr_path is None:
        if rna_bam_path is None and emitted_vcfs:
            flags.extend(["--cancer-type", effective_cancer_type])
        elif rna_bam_path is not None:
            warnings_list.append(
                f"Omitted --cancer-type {effective_cancer_type!r} from Vaxrank flags because Vaxrank forbids "
                "cohort proxy expression alongside --bam (retained in vaxrank_inputs.json metadata)."
            )
        elif not emitted_vcfs:
            warnings_list.append(
                f"Omitted --cancer-type {effective_cancer_type!r} from Vaxrank flags because cohort proxy "
                "expression requires direct somatic variant inputs (retained in vaxrank_inputs.json metadata)."
            )
    for lp in longitudinal_paths:
        flags.extend(["--longitudinal-observations", lp])
    for cp in clonality_paths:
        flags.extend(["--clonality-input", cp])
    if cn_segments_path:
        flags.extend(["--cn-segments", cn_segments_path])
    # Vaxrank v3.131+ accepts --purity-evidence directly (mutually exclusive with --tumor-purity).
    if effective_purity_arg is not None:
        flags.extend(["--tumor-purity", str(effective_purity_arg)])
    elif purity_evidence_path is not None and purity_selection is not None and purity_selection.selected_purity is not None:
        flags.extend(["--purity-evidence", purity_evidence_path])
        if effective_aliquot_id:
            flags.extend(["--purity-aliquot-id", effective_aliquot_id])
        if purity_selection.vaxrank_allow_rna_purity_proxy:
            flags.append("--allow-rna-purity-proxy")

    manifest_path = root / "vaxrank_inputs.json"
    tcrsift_cand = next(
        (str(p) for p in discovered["tcrsift"] if p.name.lower() == "candidate_clones.csv"),
        None,
    )
    scrna_out_summary = {
        key: [str(p.relative_to(root)) for p in discovered[key]]
        for key in ("scrna_counts", "cellsnp_lite", "longcallr", "vdj_contigs", "tcrsift")
        if discovered[key]
    }
    result = AssembledVaxrankInputs(
        output_dir=str(root),
        sample=sample,
        cloud_output_uri=cloud_output_uri,
        mhc_alleles=tuple(alleles_out),
        unresolved_hla_loci=tuple(sorted(unresolved)),
        vcf_paths=vcf_paths,
        sv_vcf_path=sv_vcf_path,
        germline_vcf_path=germline_vcf_path,
        rna_bam_path=rna_bam_path,
        fusions_path=fusions_path,
        fusions_paths=fusions_paths,
        fusion_breakpoint_paths=fusion_breakpoint_paths,
        untranslatable_fusion_paths=untranslatable_fusion_paths,
        fusion_reconciliation_path=fusion_reconciliation_path,
        deduplicated_sv_vcf_path=deduplicated_sv_vcf_path,
        vaxrank_input_manifest_path=str(vaxrank_input_manifest_path) if vaxrank_input_manifest_path else None,
        clonality_input_path=clonality_path,
        clonality_input_paths=clonality_paths,
        longitudinal_observations_path=longitudinal_path,
        longitudinal_observations_paths=longitudinal_paths,
        cn_segments_path=cn_segments_path,
        purity_evidence_path=purity_evidence_path,
        purity_evidence_paths=tuple(purity_evidence_paths_list),
        tumor_purity=resolved_purity,
        measured_purity=measured_purity_val,
        fixed_vs_measured_purity_conflict=fixed_vs_measured_conflict,
        cancer_type=effective_cancer_type,
        mhc_alleles_path=str(mhc_alleles_path) if mhc_alleles_path else None,
        mhc_allele_status_path=str(mhc_status_path) if mhc_status_path else None,
        mhc_baf_audit_path=mhc_baf_path,
        gene_expression_table_path=str(gene_expr_path) if gene_expr_path else None,
        tcrsift_candidates_path=tcrsift_cand,
        scrna_outputs=scrna_out_summary,
        manifest_path=str(manifest_path),
        discovered_outputs={
            key: [str(p.relative_to(root)) for p in paths]
            for key, paths in discovered.items()
            if paths
        },
        recommended_vaxrank_flags=tuple(flags),
        warnings=tuple(warnings_list),
    )
    manifest_path.write_text(json.dumps(result.to_dict(), indent=2), encoding="utf-8")
    return result


def build_vaxrank_command(
    assembled: AssembledVaxrankInputs,
    *,
    vaxrank_bin: str | None = None,
    output_dir: str | Path | None = None,
    extra_args: Sequence[str] = (),
    design_vaccine: bool = True,
) -> tuple[str, ...]:
    """Build the executable argv tuple to invoke Vaxrank from assembled inputs."""
    exe = vaxrank_bin or os.environ.get("MAGNETAR_VAXRANK_BIN") or shutil.which("vaxrank")
    cmd: list[str] = [exe] if exe else [sys.executable, "-m", "vaxrank.cli.entry_point"]
    cmd.extend(assembled.recommended_vaxrank_flags)
    raw_extra = [str(tok) for tok in extra_args if str(tok)]
    effective_design = design_vaccine and "--no-vaccine-design" not in raw_extra
    extra_list = [tok for tok in raw_extra if tok != "--no-vaccine-design"]
    options = {arg.split("=", 1)[0] for arg in cmd + extra_list}
    if not options.intersection({"--predictor", "--mhc-predictor"}):
        cmd.extend(["--mhc-predictor", "mhcflurry"])
    if effective_design and output_dir is not None and "--output-dir" not in options:
        cmd.extend(["--output-dir", str(Path(output_dir).expanduser().resolve())])
    cmd.extend(extra_list)
    return tuple(cmd)


def requested_design_files(
    arguments: Sequence[str],
    *,
    design_vaccine: bool = True,
) -> tuple[Path, ...]:
    """Resolve expected Vaxrank files for single and mixed vaccine output directories.

    Supports ranking-only runs (``design_vaccine=False`` or ``--no-vaccine-design``),
    ``--no-peptide-design``, and repeated ``--vaccine-type`` options (#215).
    """
    arg_list = [str(tok) for tok in arguments]
    if not design_vaccine or "--no-vaccine-design" in arg_list:
        return ()
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False, exit_on_error=False)
    parser.add_argument("--vaccine-type", action="append", nargs="+", choices=("peptide", "mrna"), default=None)
    parser.add_argument("--no-peptide-design", action="store_true", default=False)
    parser.add_argument("--no-mrna-design", action="store_true", default=False)
    parser.add_argument("--output-dir", type=Path)
    opts, _ = parser.parse_known_args(arg_list)
    if opts.output_dir is None:
        return ()
    if opts.vaccine_type is None:
        raw_modalities = ["peptide", "mrna"]
    else:
        raw_modalities = [item for group in opts.vaccine_type for item in group]
    modalities = list(dict.fromkeys(raw_modalities))
    if opts.no_peptide_design:
        modalities = [m for m in modalities if m != "peptide"]
    if opts.no_mrna_design:
        modalities = [m for m in modalities if m != "mrna"]
    if not modalities:
        return ()
    expected = []
    for kind in modalities:
        folder = opts.output_dir / kind if len(modalities) > 1 else opts.output_dir
        names = ("vaccine.fasta", "order_form.csv") if kind == "peptide" else (
            "full.fasta", "cds.fasta", "no_polyA.fasta", "mrna-sequence-parts.csv"
        )
        expected.extend(folder / filename for filename in ("manifest.json", *names))
    return tuple(expected)


def is_zero_eligible_design_manifest(manifest: Mapping[str, Any]) -> bool:
    """Return True when a Vaxrank design manifest explicitly records zero eligible constructs (#215)."""
    if manifest.get("zero_eligible") is True:
        return True
    status = str(manifest.get("status") or "").strip().lower()
    if status in {
        "empty",
        "no_eligible_variants",
        "no_eligible_candidates",
        "no_candidates",
        "zero_eligible",
        "no_constructs",
    }:
        return True
    for count_key in (
        "construct_count",
        "num_constructs",
        "n_constructs",
        "designed_constructs",
        "eligible_variant_count",
        "num_eligible_variants",
        "n_candidates",
    ):
        val = manifest.get(count_key)
        if isinstance(val, int) and not isinstance(val, bool) and val == 0:
            return True
    for list_key in ("constructs", "designs", "peptides", "mrna_constructs"):
        val = manifest.get(list_key)
        if isinstance(val, list) and len(val) == 0:
            return True
    return False


def verify_vaxrank_design_outputs(
    expected: Sequence[Path],
    *,
    previous_mtimes: Mapping[Path, int] | None = None,
) -> tuple[Path, ...]:
    """Verify requested Vaxrank design manifests and construct deliverables.

    Accepts explicit zero-eligible-design receipts when ``manifest.json`` is freshly written
    and declares zero eligible candidates/constructs, while rejecting missing, empty, or stale
    construct FASTAs and CSVs otherwise (#215).
    """
    if not expected:
        return ()
    prev = previous_mtimes or {}
    by_folder: dict[Path, list[Path]] = {}
    for path in expected:
        by_folder.setdefault(path.parent, []).append(path)

    verified: list[Path] = []
    for paths in by_folder.values():
        manifest_path = next((p for p in paths if p.name == "manifest.json"), None)
        zero_eligible = False
        if manifest_path is not None:
            if (
                not manifest_path.is_file()
                or not manifest_path.stat().st_size
                or prev.get(manifest_path) == manifest_path.stat().st_mtime_ns
            ):
                raise RuntimeError(f"Missing, empty or stale Vaxrank design output {manifest_path}")
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if not isinstance(manifest, dict) or not manifest:
                raise ValueError(f"Invalid design manifest {manifest_path}")
            verified.append(manifest_path)
            zero_eligible = is_zero_eligible_design_manifest(manifest)

        if zero_eligible:
            continue

        for path in paths:
            if path == manifest_path:
                continue
            if not path.is_file() or not path.stat().st_size or prev.get(path) == path.stat().st_mtime_ns:
                raise RuntimeError(f"Missing, empty or stale Vaxrank design output {path}")
            if path.suffix == ".fasta":
                with path.open(encoding="utf-8") as handle:
                    if not handle.readline().startswith(">") or not any(
                        line.strip() and not line.startswith(">") for line in handle
                    ):
                        raise ValueError(f"Missing design sequence in {path}")
            verified.append(path)
    return tuple(verified)


def _extract_predictor_args(extra_args: Sequence[str], default_predictor: str | None = None) -> tuple[str, ...]:
    """Extract requested MHC predictor name(s) from Vaxrank CLI arguments."""
    predictors: list[str] = []
    tokens = [str(t) for t in extra_args]
    idx = 0
    while idx < len(tokens):
        tok = tokens[idx]
        if tok in ("--mhc-predictor", "--predictor"):
            idx += 1
            while idx < len(tokens) and not tokens[idx].startswith("-"):
                predictors.append(tokens[idx].strip().lower())
                idx += 1
            continue
        if tok.startswith(("--mhc-predictor=", "--predictor=")):
            val = tok.split("=", 1)[1].strip().lower()
            if val:
                predictors.append(val)
        idx += 1
    if not predictors:
        predictors.append((default_predictor or "mhcflurry").strip().lower())
    return tuple(dict.fromkeys(predictors))


def _check_predictor_availability(
    predictors: Sequence[str],
    extra_args: Sequence[str],
    *,
    check_python_imports: bool = True,
    executable_predictors: set[str] | None = None,
) -> None:
    """Validate predictor names against mhctools/Vaxrank and check runtime availability."""
    import importlib.util

    valid_names = executable_predictors
    if check_python_imports and valid_names is None:
        try:
            mhc_args = importlib.import_module("mhctools.cli.args")
            fn = getattr(mhc_args, "_predictor_names", None)
            if callable(fn):
                valid_names = {str(n).strip().lower() for n in fn()}
        except ImportError:
            pass

    has_explicit_path = any(
        tok.split("=", 1)[0] in ("--mhc-predictor-path", "--predictor-path")
        for tok in extra_args
    )
    external_bin_map = {
        "netmhcpan": ("netMHCpan",),
        "netmhcpan4": ("netMHCpan",),
        "netmhcpan41": ("netMHCpan",),
        "netmhcpan42": ("netMHCpan",),
        "netmhciipan": ("netMHCIIpan",),
        "netmhciipan4": ("netMHCIIpan",),
        "netmhciipan43": ("netMHCIIpan",),
        "netmhcstabpan": ("netMHCstabpan",),
        "mixmhcpred": ("MixMHCpred",),
        "mixmhc2pred": ("MixMHC2pred",),
    }

    for pred in predictors:
        if not pred:
            continue
        if valid_names is not None and pred not in valid_names:
            raise ValueError(
                f"Unknown Vaxrank MHC predictor {pred!r}; check available mhctools predictors."
            )
        if pred == "random":
            continue
        if pred.startswith("mhcflurry"):
            if check_python_imports and importlib.util.find_spec("mhcflurry") is None:
                raise RuntimeError(
                    f"Vaxrank predictor {pred!r} requested, but `mhcflurry` is not installed in this environment."
                )
        elif pred in external_bin_map and not has_explicit_path:
            candidates = external_bin_map[pred]
            if not any(shutil.which(bin_name) for bin_name in candidates):
                raise RuntimeError(
                    f"Vaxrank predictor {pred!r} requested, but required executable {candidates[0]!r} was not found on PATH."
                )


def vaxrank_cli_metadata(executable: str) -> tuple[set[str], set[str] | None]:
    """Read the selected Vaxrank executable's options and offline predictor catalog."""
    def probe(*args: str) -> str:
        proc = subprocess.run([executable, *args], check=False, capture_output=True, text=True, timeout=15)
        if proc.returncode != 0:
            raise RuntimeError(f"Vaxrank {' '.join(args)} probe failed (rc={proc.returncode}): {proc.stderr.strip()}")
        return proc.stdout or proc.stderr

    overview = probe("--help")
    help_text = probe("help", "all") if "help all" in overview else overview
    options = set(re.findall(r"(?<![\w-])-{1,2}[a-zA-Z][\w-]*", help_text))
    names = None
    if "list-predictors" in overview:
        names = {
            name.strip().lower()
            for line in probe("list-predictors").splitlines()
            if line.startswith((" ", "\t"))
            for name in line.split(",") if name.strip()
        }
        if not names:
            raise RuntimeError("Empty Vaxrank predictor catalog")
    return options, names


def validate_vaxrank_installation(
    vaxrank_bin: str | None = None,
    *,
    extra_args: Sequence[str] = (),
    mhc_predictor: str | None = None,
    required_flags: Sequence[str] = (),
) -> dict[str, Any]:
    """Validate Vaxrank installation, CLI flags, ``extra_args``, and predictor availability before compute (#215)."""
    exe = vaxrank_bin or os.environ.get("MAGNETAR_VAXRANK_BIN") or "vaxrank"
    resolved_exe = shutil.which(exe)
    in_process_entry = False
    if resolved_exe is None:
        if not vaxrank_bin and not os.environ.get("MAGNETAR_VAXRANK_BIN"):
            try:
                importlib.import_module("vaxrank.cli.entry_point")
                in_process_entry = True
            except ImportError as exc:
                raise FileNotFoundError("Install Vaxrank or supply --vaxrank-bin before running the pipeline.") from exc
        else:
            raise FileNotFoundError(f"Vaxrank executable not found or not executable: {exe!r}")

    req_flags = tuple(required_flags) or ("--vcf", "--output-dir", "--mhc-predictor", "--vaccine-type")
    extra_tokens = [str(tok) for tok in extra_args if str(tok)]
    predictors = _extract_predictor_args(extra_tokens, default_predictor=mhc_predictor)

    executable_predictors = None
    if resolved_exe is not None:
        known_opts, executable_predictors = vaxrank_cli_metadata(resolved_exe)
    else:
        parser = importlib.import_module("vaxrank.cli.arg_parser").make_vaxrank_arg_parser()
        known_opts = {opt for action in parser._actions for opt in action.option_strings}

    missing_req = [flag for flag in req_flags if flag not in known_opts]
    if missing_req:
        raise RuntimeError(
            f"Selected Vaxrank is missing required CLI flag(s): {', '.join(missing_req)}"
        )
    magnetar_intercepted = {"--no-vaccine-design", "--no-peptide-design", "--no-mrna-design"}
    unknown_extra = [
        tok.split("=", 1)[0]
        for tok in extra_tokens
        if tok.startswith("-")
        and tok.split("=", 1)[0] not in known_opts
        and tok.split("=", 1)[0] not in magnetar_intercepted
    ]
    if unknown_extra:
        raise ValueError(
            f"Unsupported Vaxrank CLI flag(s) in vaxrank_extra_args: {', '.join(dict.fromkeys(unknown_extra))}"
        )
    # Validate --vaccine-type values up front before spending NGS compute.
    vt_idx = 0
    while vt_idx < len(extra_tokens):
        tok = extra_tokens[vt_idx]
        if tok == "--vaccine-type":
            vt_idx += 1
            while vt_idx < len(extra_tokens) and not extra_tokens[vt_idx].startswith("-"):
                if extra_tokens[vt_idx] not in ("peptide", "mrna"):
                    raise ValueError(f"Invalid --vaccine-type {extra_tokens[vt_idx]!r}; choose 'peptide' or 'mrna'.")
                vt_idx += 1
            continue
        if tok.startswith("--vaccine-type="):
            vt_val = tok.split("=", 1)[1]
            if vt_val not in ("peptide", "mrna"):
                raise ValueError(f"Invalid --vaccine-type {vt_val!r}; choose 'peptide' or 'mrna'.")
        vt_idx += 1

    _check_predictor_availability(
        predictors,
        extra_tokens,
        check_python_imports=in_process_entry or (
            resolved_exe is not None and Path(resolved_exe).parent == Path(sys.executable).parent
        ),
        executable_predictors=executable_predictors,
    )
    return {
        "executable": resolved_exe or f"{sys.executable} -m vaxrank.cli.entry_point",
        "in_process": in_process_entry,
        "predictors": list(predictors),
        "validated_flags": list(req_flags),
    }


def run_vaxrank(
    assembled: AssembledVaxrankInputs,
    *,
    vaxrank_bin: str | None = None,
    output_dir: str | Path | None = None,
    extra_args: Sequence[str] = (),
    design_vaccine: bool = True,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    """Execute Vaxrank directly on ``assembled`` pipeline outputs."""
    if assembled.unresolved_hla_loci:
        raise ValueError(f"Resolve HLA evidence before ranking: {', '.join(assembled.unresolved_hla_loci)}")
    if not assembled.recommended_vaxrank_flags:
        raise ValueError("Cannot run Vaxrank: no assembled input flags were produced.")
    effective_design = design_vaccine and "--no-vaccine-design" not in extra_args
    cmd = build_vaxrank_command(
        assembled,
        vaxrank_bin=vaxrank_bin,
        output_dir=output_dir,
        extra_args=extra_args,
        design_vaccine=effective_design,
    )
    validate_vaxrank_installation(vaxrank_bin, extra_args=extra_args)
    expected = requested_design_files(cmd[1:], design_vaccine=effective_design)
    previous = {p: p.stat().st_mtime_ns for p in expected if p.is_file()}
    proc = subprocess.run(list(cmd), text=True, check=False)
    if check and proc.returncode != 0:
        raise RuntimeError(f"Vaxrank exited with code {proc.returncode}: {' '.join(cmd)}")
    if check and expected:
        verify_vaxrank_design_outputs(expected, previous_mtimes=previous)
    return proc
