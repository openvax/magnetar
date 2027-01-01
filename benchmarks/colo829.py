#!/usr/bin/env python3
"""Standalone benchmark and MS-validation script for COLO829 (PacBio HiFi WGS + Kinnex RNA).

Lives outside the ``magnetar`` library package and delegates all pipeline execution to the
general-purpose ``magnetar.cloud_pipeline`` engine. Saved with the repo alongside:
  - ``benchmarks/colo829-gdc-v49.yaml`` (GRCh38.d1.vd1 + GENCODE v49 PacBio manifest)
  - ``benchmarks/colo829_ms_truth.yaml`` (5 confirmed Biognosys HLA-I DIA-MS neoantigens,
    sentinel driver/dual-frame checks, excluded WT artifacts, and GCS truth VCF URIs)
  - ``benchmarks/colo829_searched_candidates.tsv`` (274 searched candidate mutant proteins /
    210 unique genomic variants + SV fusion and 1,644 MHC-passing searched peptides)

Usage:
  python benchmarks/colo829.py run <fixture|plan|probe|full> [runner flags...]
  python benchmarks/colo829.py launch [remote launcher flags...]
  python benchmarks/colo829.py evaluate <rank_output_dir> \\
      [--vaxrank-dir vaxrank] [--with-subline-loh-check] \\
      [--check-loh-alleles HLA-B*08:01,HLA-C*07:01] [--json]
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import statistics
import subprocess
import sys
import tempfile
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from magnetar.cloud_pipeline import worker as cloud_worker
from magnetar.yaml_io import loads_yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
BENCHMARK_DIR = Path(__file__).resolve().parent
DEFAULT_MANIFEST = BENCHMARK_DIR / "colo829-gdc-v49.yaml"
DEFAULT_MANIFEST_REL = "benchmarks/colo829-gdc-v49.yaml"
DEFAULT_TRUTH_YAML = BENCHMARK_DIR / "colo829_ms_truth.yaml"
DEFAULT_SEARCHED_CANDIDATES_TSV = BENCHMARK_DIR / "colo829_searched_candidates.tsv"
COLO829_PATIENT_ID = "COLO829"
COLO829_EXPECTED_CANCER_TYPE = "SKCM"


def normalize_genomic_variant(
    chrom: str,
    pos: int | str,
    ref: str,
    alt: str,
) -> tuple[str, int, str, str] | None:
    """Normalize a 1-based genomic variant into trimmed ``(chrom, pos, ref, alt)`` form.

    Strips leading ``chr`` and trims shared prefix/suffix bases so VCF-anchored indels
    (e.g. ``9:21971154 CCG>C``) match Varcode/Isovar trimmed indels (``9:21971155 CG>""``).
    """
    c = str(chrom or "").strip()
    if c.lower().startswith("chr"):
        c = c[3:]
    if not c:
        return None
    try:
        p = int(str(pos).strip())
    except ValueError:
        return None
    r = str(ref or "").strip().upper()
    a = str(alt or "").strip().upper()
    if r == "." or a == ".":
        r = "" if r == "." else r
        a = "" if a == "." else a
    if a.startswith("<") and a.endswith(">"):
        return (c, p, r, a)
    while r and a and r[-1] == a[-1]:
        r = r[:-1]
        a = a[:-1]
    while r and a and r[0] == a[0]:
        r = r[1:]
        a = a[1:]
        p += 1
    return (c, p, r, a)


def load_benchmark_truth(path: str | Path = DEFAULT_TRUTH_YAML) -> dict[str, Any]:
    """Load the repo-saved COLO829 DIA-MS truth and sentinel specification YAML."""
    src = Path(path).expanduser().resolve()
    if not src.is_file():
        raise FileNotFoundError(f"Benchmark truth file not found: {src}")
    parsed = loads_yaml(src.read_text(encoding="utf-8"))
    if not isinstance(parsed, dict):
        raise TypeError(f"Expected YAML mapping in {src}")
    return dict(parsed)


def load_searched_candidates(path: str | Path = DEFAULT_SEARCHED_CANDIDATES_TSV) -> list[dict[str, Any]]:
    """Load the table of searched COLO829 candidate variants and MHC-passing peptides."""
    src = Path(path).expanduser().resolve()
    if not src.is_file():
        raise FileNotFoundError(f"Searched candidates TSV not found: {src}")
    rows: list[dict[str, Any]] = []
    with src.open(newline="", encoding="utf-8") as handle:
        for raw in csv.DictReader(handle, delimiter="\t"):
            peps = tuple(p.strip() for p in (raw.get("searched_peptides") or "").split(";") if p.strip())
            ms_peps = tuple(p.strip() for p in (raw.get("ms_peptides") or "").split(";") if p.strip())
            norm_var = (
                normalize_genomic_variant(
                    raw.get("chrom", ""),
                    raw.get("pos", ""),
                    raw.get("ref", ""),
                    raw.get("alt", ""),
                )
                if str(raw.get("pos") or "").strip()
                else None
            )
            rows.append(
                {
                    "candidate_id": str(raw.get("candidate_id") or "").strip(),
                    "gene": str(raw.get("gene") or "").strip(),
                    "antigen_class": str(raw.get("antigen_class") or "").strip(),
                    "chrom": str(raw.get("chrom") or "").strip(),
                    "pos": str(raw.get("pos") or "").strip(),
                    "ref": str(raw.get("ref") or "").strip(),
                    "alt": str(raw.get("alt") or "").strip(),
                    "event_id": str(raw.get("event_id") or "").strip(),
                    "normalized_variant": norm_var,
                    "protein_change": str(raw.get("protein_change") or "").strip(),
                    "ms_detected": str(raw.get("ms_detected") or "").strip().lower() == "true",
                    "ms_peptides": ms_peps,
                    "searched_peptides": peps,
                }
            )
    return rows


def load_validation_peptides(path: str | Path) -> tuple[str, ...]:
    """Load expected validation peptides from a file (.txt, .csv, .tsv, .json, .yaml).

    Supports plain one-peptide-per-line text files (ignoring ``#`` comments), CSV/TSV tables
    with a ``peptide``/``sequence``/``amino_acids`` column, or JSON/YAML lists (or mappings
    with a ``peptides`` or ``confirmed_ms_epitopes`` key).
    """
    src = Path(path).expanduser().resolve()
    if not src.is_file():
        raise FileNotFoundError(f"Validation peptides file not found: {src}")
    suffix = src.suffix.lower()
    raw_text = src.read_text(encoding="utf-8")
    peptides: list[str] = []
    if suffix in (".json", ".yaml", ".yml"):
        parsed = json.loads(raw_text) if suffix == ".json" else loads_yaml(raw_text)
        if isinstance(parsed, dict):
            if isinstance(parsed.get("confirmed_ms_epitopes"), list):
                parsed = [
                    entry["peptide"]
                    for entry in parsed["confirmed_ms_epitopes"]
                    if isinstance(entry, dict) and entry.get("peptide")
                ]
            else:
                parsed = parsed.get("peptides") or []
        if not isinstance(parsed, list):
            raise ValueError(f"Expected list of peptides in {src}")
        peptides = [str(p).strip() for p in parsed if str(p).strip()]
    elif suffix in (".csv", ".tsv"):
        delim = "\t" if suffix == ".tsv" else ","
        rows = list(
            csv.DictReader(
                (ln for ln in raw_text.splitlines() if ln.strip() and not ln.startswith("#")),
                delimiter=delim,
            )
        )
        if rows:
            col = next((c for c in ("peptide", "sequence", "amino_acids", "epitope") if c in rows[0]), None)
            if col is None:
                raise ValueError(f"No peptide/sequence column found in {src}: {list(rows[0])}")
            peptides = [str(r[col]).strip() for r in rows if str(r.get(col) or "").strip()]
    else:
        for line in raw_text.splitlines():
            tok = line.split("#", 1)[0].strip()
            if tok:
                peptides.append(tok)
    deduped = tuple(dict.fromkeys(peptides))
    if not deduped:
        raise ValueError(f"Validation peptides file is empty: {src}")
    return deduped


def _inject_default_manifest(argv: Sequence[str], *, manifest_value: str) -> list[str]:
    tokens = list(argv)
    has_manifest = any(tok == "--manifest" or tok.startswith("--manifest=") for tok in tokens)
    if has_manifest:
        return tokens
    if tokens and tokens[0] == "fixture":
        return tokens
    return [*tokens, "--manifest", manifest_value]


def evaluate_colo829_benchmark_audit(
    audit: dict[str, Any],
    *,
    vaxrank_dir: str = "vaxrank",
    loh_dir: str | None = None,
    expected_min_peptides: int | None = None,
    expected_min_predicted_peptides: int | None = None,
    loh_excluded_alleles: tuple[str, ...] = (),
    subset_contigs: tuple[str, ...] | list[str] | None = None,
) -> dict[str, Any]:
    """Evaluate COLO829 lineage, DIA-MS peptide recovery, and optional HLA-LOH checks."""
    return cloud_worker.evaluate_ranking_audit(
        audit,
        vaxrank_dir=vaxrank_dir,
        loh_dir=loh_dir,
        expected_cancer_type=COLO829_EXPECTED_CANCER_TYPE,
        expected_min_peptides=expected_min_peptides,
        expected_min_predicted_peptides=expected_min_predicted_peptides,
        loh_excluded_alleles=loh_excluded_alleles,
        subset_contigs=subset_contigs,
    )


def run_loh_counterfactual_rescore(
    epitopes_path: Path,
    out_dir: Path,
    *,
    loh_alleles: Sequence[str],
    genome_build: str = "GRCh38",
) -> Path:
    """Run an optional post-hoc local HLA-LOH counterfactual rescore on ``epitopes.parquet`` or ``epitopes.tsv.gz``."""
    alleles = tuple(str(a).strip() for a in loh_alleles if str(a).strip())
    if not alleles:
        raise ValueError("loh_alleles must be non-empty for counterfactual rescore")
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        "-c",
        "import sys; from vaxrank.cli.entry_point import main; main(sys.argv[1:])",
        "--external-input",
        str(epitopes_path),
        "--external-policy",
        "keep",
        "--mhc-loh-alleles",
        ",".join(alleles),
        "--genome",
        genome_build,
        "--output-patient-id",
        f"{COLO829_PATIENT_ID}_HLA_LOH",
        "--output-csv",
        str(out_dir / "ranked.csv"),
        "--output-tumor-board-report",
        str(out_dir / "tumor_board_report.yaml"),
        "--duplicate-candidates",
        "best",
        "--mrna-no-optimize-linkers",
        "--no-output-epitopes",
        "--force-overwrite",
    ]
    subprocess.run(cmd, check=True)
    return out_dir


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _scan_epitopes_for_peptides(path: Path, query_peptides: set[str]) -> dict[str, dict[str, Any]]:
    """Return best-seen allele/score summary from ``epitopes.parquet`` or ``epitopes.tsv(.gz)``."""
    found: dict[str, dict[str, Any]] = {}
    if not path.is_file() or not query_peptides:
        return found

    def number(raw: Any) -> float | None:
        try:
            value = float(raw)
        except (TypeError, ValueError):
            return None
        return value if math.isfinite(value) else None

    def record_hit(pep: str, allele: str, gene: str, source: str, ic50_raw: Any, score_raw: Any) -> None:
        hit = found.setdefault(pep, {
            "best_allele": None, "best_epitope_score": None, "affinities": {},
        })
        if not allele:
            return  # An allele-independent processing prediction still establishes sequence presence.
        score = number(score_raw)
        if hit["best_allele"] is None or (
            score is not None and (hit["best_epitope_score"] is None or score > hit["best_epitope_score"])
        ):
            hit.update(best_allele=allele, best_epitope_score=score)
        ic50 = number(ic50_raw)
        if ic50 is not None and ic50 > 0:
            key = (allele, gene, source)
            values = hit["affinities"]
            values[key] = min(ic50, values.get(key, ic50))

    if path.suffix.lower() == ".parquet":
        import importlib

        pq = importlib.import_module("pyarrow.parquet")

        pf = pq.ParquetFile(path)
        names = set(pf.schema_arrow.names)
        pep_col = next((c for c in ("peptide", "peptide_sequence") if c in names), None)
        if pep_col is None:
            return found
        # Generic values can be presentation scores or processing probabilities.
        # Only explicit affinity fields carry nM units.
        cols = [
            next((name for name in choices if name in names), None)
            for choices in (
                ("allele", "best_allele", "mhc_allele"), ("gene_name", "gene"),
                ("source_identifier",), ("ic50", "affinity"), ("epitope_score", "score"),
            )
        ]
        for batch in pf.iter_batches(columns=[pep_col, *(c for c in cols if c)]):
            peptides = batch.column(pep_col).to_pylist()
            for i, raw in enumerate(peptides):
                pep = str(raw or "").strip()
                if pep in query_peptides:
                    allele, gene, source, ic50, score = (
                        batch.column(c)[i].as_py() if c else None for c in cols
                    )
                    record_hit(pep, str(allele or "").strip(), str(gene or "").strip(),
                               str(source or "").strip(), ic50, score)
        return found

    opener = gzip.open if path.suffix == ".gz" else Path.open
    with opener(path, "rt", newline="", encoding="utf-8") as handle:  # type: ignore[call-overload]
        reader = csv.DictReader(handle, delimiter="\t")
        for row in reader:
            pep = str(row.get("peptide") or "").strip()
            if pep not in query_peptides:
                continue
            allele = str(row.get("allele") or row.get("best_allele") or row.get("mhc_allele") or "").strip()
            ic50_raw = row.get("ic50") or row.get("affinity") or ""
            score_raw = row.get("epitope_score") or row.get("score") or ""
            record_hit(pep, allele, (row.get("gene_name") or row.get("gene") or "").strip(),
                       (row.get("source_identifier") or "").strip(), ic50_raw, score_raw)
    return found


def evaluate_ms_and_searched_candidates(
    *,
    ranked_rows: Sequence[dict[str, str]],
    passing_rows: Sequence[dict[str, str]],
    isovar_rows: Sequence[dict[str, str]],
    epitopes_path: Path | None,
    truth: dict[str, Any],
    searched_candidates: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Validate confirmed DIA-MS epitopes, sentinel variants, and searched candidate coverage."""
    confirmed_entries = [e for e in (truth.get("confirmed_ms_epitopes") or []) if isinstance(e, dict) and e.get("peptide")]
    confirmed_peptides = {str(e["peptide"]).strip() for e in confirmed_entries}
    searched_peptides: set[str] = set()
    for row in searched_candidates:
        searched_peptides.update(row.get("searched_peptides") or ())
    all_query_peptides = confirmed_peptides | searched_peptides
    epitope_hits = _scan_epitopes_for_peptides(epitopes_path, all_query_peptides) if epitopes_path else {}

    # Index ranked rows by normalized genomic variant and by amino-acid window
    ranked_by_var: dict[tuple[str, int, str, str], list[dict[str, str]]] = {}
    ranked_genes: set[str] = set()
    ranked_windows: list[tuple[int, dict[str, str]]] = []
    for idx, row in enumerate(ranked_rows, start=1):
        rank_raw = row.get("source_rank") or row.get("rank") or str(idx)
        try:
            rank_num = int(rank_raw)
        except ValueError:
            rank_num = idx
        ranked_windows.append((rank_num, row))
        gene_tok = str(row.get("gene_name") or row.get("gene") or "").strip()
        for part in gene_tok.replace(";", "--").split("--"):
            if part.strip():
                ranked_genes.add(part.strip())
        nv = normalize_genomic_variant(
            row.get("chr") or row.get("contig") or "",
            row.get("pos") or row.get("start") or "",
            row.get("ref") or "",
            row.get("alt") or "",
        )
        if nv is not None:
            ranked_by_var.setdefault(nv, []).append(row)

    # Index passing.csv and isovar.csv by normalized genomic variant
    passing_vars: set[tuple[str, int, str, str]] = set()
    rna_supported_vars: set[tuple[str, int, str, str]] = set()
    for row in passing_rows:
        nv = normalize_genomic_variant(
            row.get("contig") or row.get("chr") or "",
            row.get("start") or row.get("pos") or "",
            row.get("ref") or "",
            row.get("alt") or "",
        )
        if nv is None:
            continue
        passing_vars.add(nv)
        if str(row.get("rna_support") or "").strip().lower() == "true":
            rna_supported_vars.add(nv)

    isovar_vars: set[tuple[str, int, str, str]] = set()
    isovar_assembled_seqs: list[str] = []
    isovar_predicted_seqs: list[str] = []
    for row in isovar_rows:
        nv = normalize_genomic_variant(
            row.get("chr") or row.get("contig") or "",
            row.get("pos") or row.get("start") or "",
            row.get("ref") or "",
            row.get("alt") or "",
        )
        if nv is not None:
            isovar_vars.add(nv)
        seq = str(row.get("protein_sequence") or "")
        pred = str(row.get("predicted_effect_mutant_protein_sequence") or "")
        if seq:
            isovar_assembled_seqs.append(seq)
        if pred:
            isovar_predicted_seqs.append(pred)

    # 1. Per-peptide DIA-MS validation report
    ms_details: list[dict[str, Any]] = []
    recovered_ranks: list[int] = []
    for entry in confirmed_entries:
        pep = str(entry["peptide"]).strip()
        matched_windows = [(rn, r) for rn, r in ranked_windows if pep in str(r.get("amino_acids") or "")]
        best_rank = min((rn for rn, _ in matched_windows), default=None)
        best_row = next((r for rn, r in matched_windows if rn == best_rank), None) if best_rank is not None else None
        if best_rank is not None:
            recovered_ranks.append(best_rank)
        ep_hit = epitope_hits.get(pep)
        affinities = ep_hit["affinities"] if ep_hit else {}
        best_allele = ep_hit["best_allele"] if ep_hit else None
        best_ic50 = min((v for (a, _, _), v in affinities.items() if a == best_allele), default=None)
        expected = normalize_genomic_variant(
            entry.get("chrom", ""), entry.get("pos", ""), entry.get("ref", ""), entry.get("alt", ""),
        )
        # A ranked source may append a transcript to the epitope's genomic identifier.
        # Keep the historical peptide-only rank distinct from the corroborated one.
        corroborated = []
        for rn, row in matched_windows:
            gene = row.get("gene_name") or row.get("gene")
            source = row.get("source_identifier") or ""
            if not gene or gene != entry.get("gene") or not expected or row not in ranked_by_var.get(expected, ()):
                continue
            for (allele, symbol, identifier), affinity in affinities.items():
                if (allele == entry.get("restricted_allele") and symbol == gene and identifier
                        and (source == identifier or source.startswith(identifier + ":"))):
                    corroborated.append((rn, affinity))
        verified_rank, restricted_ic50 = min(corroborated, default=(None, None))
        ms_details.append(
            {
                "peptide": pep,
                "gene": entry.get("gene"),
                "protein_change": entry.get("protein_change"),
                "restricted_allele": entry.get("restricted_allele"),
                "ms_mean_intensity": entry.get("ms_mean_intensity"),
                "in_ranked": best_rank is not None,
                "ranked_source_rank": best_rank,
                "ranked_combined_score": (
                    round(float(best_row["combined_score"]), 3)
                    if best_row is not None and str(best_row.get("combined_score") or "").strip()
                    else None
                ),
                "ranked_source_identifier": best_row.get("source_identifier") if best_row else None,
                "ranked_active_alleles": best_row.get("active_mhc_alleles") if best_row else None,
                "in_isovar_assembled": any(pep in s for s in isovar_assembled_seqs),
                "in_isovar_predicted": any(pep in s for s in isovar_predicted_seqs),
                "in_epitopes_tsv": ep_hit is not None,
                "epitopes_best_allele": best_allele,
                "epitopes_best_ic50_nm": best_ic50,
                "matched_source_allele_rank": verified_rank,
                "restricted_allele_ic50_nm": restricted_ic50,
            }
        )

    ms_summary = {
        "total_confirmed_ms_epitopes": len(confirmed_entries),
        "matched_source_and_allele": sum(d["matched_source_allele_rank"] is not None for d in ms_details),
        "recovered_in_ranked": sum(1 for d in ms_details if d["in_ranked"]),
        "recovered_in_epitopes_tsv": sum(1 for d in ms_details if d["in_epitopes_tsv"]),
        "recovered_in_isovar_assembled": sum(1 for d in ms_details if d["in_isovar_assembled"]),
        "recovered_in_isovar_predicted": sum(1 for d in ms_details if d["in_isovar_predicted"]),
        "in_top_5": sum(1 for r in recovered_ranks if r <= 5),
        "in_top_10": sum(1 for r in recovered_ranks if r <= 10),
        "in_top_20": sum(1 for r in recovered_ranks if r <= 20),
        "in_top_30": sum(1 for r in recovered_ranks if r <= 30),
        "median_rank": statistics.median(recovered_ranks) if recovered_ranks else None,
        "epitopes": ms_details,
    }

    # 2. Searched candidate variant & peptide coverage
    unique_loci: dict[str, dict[str, Any]] = {}
    for row in searched_candidates:
        nv = row.get("normalized_variant")
        key = f"{nv[0]}:{nv[1]}:{nv[2]}>{nv[3]}" if nv is not None else f"event:{row.get('event_id') or row.get('gene')}"
        if key not in unique_loci:
            unique_loci[key] = {
                "normalized_variant": nv,
                "gene": row.get("gene") or "",
                "antigen_class": row.get("antigen_class") or "Unknown",
                "event_id": row.get("event_id") or "",
                "ms_detected": bool(row.get("ms_detected")),
            }
        elif row.get("ms_detected"):
            unique_loci[key]["ms_detected"] = True

    class_totals: Counter[str] = Counter()
    class_called: Counter[str] = Counter()
    class_rna: Counter[str] = Counter()
    class_ranked: Counter[str] = Counter()
    called_vars = passing_vars | isovar_vars
    for locus in unique_loci.values():
        cls = locus["antigen_class"]
        class_totals[cls] += 1
        nv = locus["normalized_variant"]
        if nv is not None:
            if nv in called_vars:
                class_called[cls] += 1
            if nv in rna_supported_vars:
                class_rna[cls] += 1
            if nv in ranked_by_var:
                class_ranked[cls] += 1
        else:
            # Structural variant / chimeric fusion locus matched by constituent gene symbol
            parts = [p.strip() for p in locus["gene"].split("--") if p.strip()]
            if any(p in ranked_genes for p in parts):
                class_called[cls] += 1
                class_rna[cls] += 1
                class_ranked[cls] += 1

    ranked_window_seqs = [str(r.get("amino_acids") or "") for _, r in ranked_windows]
    searched_peps_in_ranked = sum(1 for p in searched_peptides if any(p in seq for seq in ranked_window_seqs))
    searched_peps_in_epitopes = sum(1 for p in searched_peptides if p in epitope_hits)
    searched_coverage = {
        "total_searched_candidate_rows": len(searched_candidates),
        "unique_searched_loci": len(unique_loci),
        "loci_called": sum(class_called.values()),
        "loci_rna_supported": sum(class_rna.values()),
        "loci_ranked": sum(class_ranked.values()),
        "by_antigen_class": {
            cls: {
                "searched": class_totals[cls],
                "called": class_called[cls],
                "rna_supported": class_rna[cls],
                "ranked": class_ranked[cls],
            }
            for cls in sorted(class_totals)
        },
        "total_searched_peptides": len(searched_peptides),
        "searched_peptides_in_ranked": searched_peps_in_ranked,
        "searched_peptides_in_epitopes_tsv": searched_peps_in_epitopes if epitopes_path and epitopes_path.is_file() else None,
    }

    # 3. Sentinel checks (BRAF V600E, dual-reading-frame CDKN2A)
    sentinel_results: list[dict[str, Any]] = []
    for sent in truth.get("sentinel_variants") or []:
        if not isinstance(sent, dict):
            continue
        nv = normalize_genomic_variant(
            str(sent.get("chrom") or ""),
            sent.get("pos") or "",
            str(sent.get("ref") or ""),
            str(sent.get("alt") or ""),
        )
        is_called = nv in called_vars if nv is not None else False
        is_rna = nv in rna_supported_vars if nv is not None else False
        ranked_matches = ranked_by_var.get(nv, []) if nv is not None else []
        distinct_ranked_windows = len({str(r.get("amino_acids") or "") for r in ranked_matches if r.get("amino_acids")})
        checks_passed = True
        if sent.get("expect_called") and (passing_rows or isovar_rows):
            checks_passed = checks_passed and is_called
        if sent.get("expect_rna_support") and passing_rows:
            checks_passed = checks_passed and is_rna
        if sent.get("expect_ranked"):
            checks_passed = checks_passed and len(ranked_matches) > 0
        min_windows = sent.get("expect_min_distinct_ranked_windows")
        if min_windows is not None:
            checks_passed = checks_passed and distinct_ranked_windows >= int(min_windows)
        sentinel_results.append(
            {
                "name": sent.get("name"),
                "gene": sent.get("gene"),
                "protein_change": sent.get("protein_change"),
                "called": is_called,
                "rna_support": is_rna,
                "ranked_window_count": len(ranked_matches),
                "distinct_ranked_windows": distinct_ranked_windows,
                "passed": checks_passed,
            }
        )

    return {
        "ms_epitope_validation": ms_summary,
        "searched_candidate_coverage": searched_coverage,
        "sentinel_checks": sentinel_results,
    }


def evaluate_rank_output_dir(
    rank_dir: Path,
    *,
    vaxrank_dir: str = "vaxrank",
    truth_yaml: Path | None = DEFAULT_TRUTH_YAML,
    searched_candidates_tsv: Path | None = DEFAULT_SEARCHED_CANDIDATES_TSV,
    validation_peptides: Sequence[str] = (),
    check_loh_alleles: Sequence[str] = (),
    expected_min_peptides: int | None = None,
    expected_min_predicted_peptides: int | None = None,
    subset_contigs: tuple[str, ...] | list[str] | None = None,
) -> dict[str, Any]:
    """Audit a completed Magnetar rank output directory against COLO829 DIA-MS and candidate truth."""
    base = Path(rank_dir).resolve()
    audit_path = base / "audit.yaml"
    audit: dict[str, Any] = {}
    if audit_path.is_file():
        loaded = loads_yaml(audit_path.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            audit = dict(loaded)

    truth = load_benchmark_truth(truth_yaml) if truth_yaml is not None and Path(truth_yaml).is_file() else {}
    searched_candidates = (
        load_searched_candidates(searched_candidates_tsv)
        if searched_candidates_tsv is not None and Path(searched_candidates_tsv).is_file()
        else []
    )
    if validation_peptides:
        controls = tuple(str(p).strip() for p in validation_peptides if str(p).strip())
    else:
        controls = tuple(
            str(e["peptide"]).strip()
            for e in (truth.get("confirmed_ms_epitopes") or [])
            if isinstance(e, dict) and str(e.get("peptide") or "").strip()
        )
    loh_alleles = tuple(str(a).strip() for a in check_loh_alleles if str(a).strip())

    prefix = vaxrank_dir.strip("/")
    for rel_name in (f"{prefix}/ranked.csv", f"{prefix}/isovar.csv"):
        table = base / rel_name
        if not table.is_file():
            continue
        with table.open(newline="", encoding="utf-8") as handle:
            audit[rel_name] = cloud_worker.audit_table(handle, table.name, expected_peptides=controls)
    epitopes_path = cloud_worker.resolve_epitopes_artifact(base / prefix)
    epitopes_audit_key: str | None = None
    if epitopes_path is not None:
        epitopes_audit_key = (
            f"{prefix}/epitopes.parquet" if epitopes_path.suffix.lower() == ".parquet" else f"{prefix}/epitopes.tsv"
        )
        audit[epitopes_audit_key] = cloud_worker.audit_epitopes_file(epitopes_path, expected_peptides=controls)

    report_path = base / f"{prefix}/tumor_board_report.yaml"
    if report_path.is_file():
        audit[f"{prefix}/tumor_board_report.yaml"] = cloud_worker.audit_vaxrank_report(report_path)

    loh_dir_name: str | None = None
    if loh_alleles:
        if epitopes_path is None:
            raise FileNotFoundError(
                f"Cannot run HLA-LOH counterfactual rescore without epitopes.parquet or epitopes.tsv.gz in {base / prefix}"
            )
        with tempfile.TemporaryDirectory(prefix="colo829_loh_eval_") as tmp:
            loh_out = run_loh_counterfactual_rescore(epitopes_path, Path(tmp) / "loh", loh_alleles=loh_alleles)
            loh_dir_name = "loh_counterfactual"
            with (loh_out / "ranked.csv").open(newline="", encoding="utf-8") as handle:
                audit[f"{loh_dir_name}/ranked.csv"] = cloud_worker.audit_table(
                    handle, "ranked.csv", expected_peptides=controls
                )
            loh_report = loh_out / "tumor_board_report.yaml"
            if loh_report.is_file():
                audit[f"{loh_dir_name}/tumor_board_report.yaml"] = cloud_worker.audit_vaxrank_report(loh_report)

    thresholds = truth.get("validation_thresholds") if isinstance(truth.get("validation_thresholds"), dict) else {}
    eff_subset = subset_contigs or audit.get("subset_contigs")
    default_primary_min = (
        int(thresholds["min_isovar_primary_ms_epitopes"])
        if not validation_peptides and "min_isovar_primary_ms_epitopes" in thresholds
        else (len(controls) if controls else None)
    )
    default_ranked_min = (
        int(thresholds["min_ranked_ms_epitopes"])
        if not validation_peptides and "min_ranked_ms_epitopes" in thresholds
        else (len(controls) if controls else None)
    )
    default_pred_min = (
        int(thresholds["min_isovar_predicted_ms_epitopes"])
        if not validation_peptides and "min_isovar_predicted_ms_epitopes" in thresholds
        else (len(controls) if controls else None)
    )
    min_peps = expected_min_peptides if expected_min_peptides is not None else default_primary_min
    min_ranked = expected_min_peptides if expected_min_peptides is not None else default_ranked_min
    min_pred = expected_min_predicted_peptides if expected_min_predicted_peptides is not None else default_pred_min
    gates = evaluate_colo829_benchmark_audit(
        audit,
        vaxrank_dir=prefix,
        loh_dir=loh_dir_name,
        expected_min_peptides=min_peps,
        expected_min_predicted_peptides=min_pred,
        loh_excluded_alleles=loh_alleles,
        subset_contigs=eff_subset,
    )

    ranked_rows = _read_csv_rows(base / f"{prefix}/ranked.csv")
    passing_rows = _read_csv_rows(base / f"{prefix}/passing.csv")
    isovar_rows = _read_csv_rows(base / f"{prefix}/isovar.csv")
    ms_and_candidates = evaluate_ms_and_searched_candidates(
        ranked_rows=ranked_rows,
        passing_rows=passing_rows,
        isovar_rows=isovar_rows,
        epitopes_path=epitopes_path,
        truth=truth,
        searched_candidates=searched_candidates,
    )
    extra_failures: list[str] = []
    if not eff_subset and min_ranked is not None and controls:
        ranked_found = len((audit.get(f"{prefix}/ranked.csv") or {}).get("peptides") or [])
        if ranked_found < min_ranked:
            extra_failures.append(f"ms_ranked_recovery:{prefix}/ranked.csv({ranked_found}/{min_ranked})")
        if loh_dir_name:
            loh_found = len((audit.get(f"{loh_dir_name}/ranked.csv") or {}).get("peptides") or [])
            if loh_found < min_ranked:
                extra_failures.append(f"ms_ranked_recovery:{loh_dir_name}/ranked.csv({loh_found}/{min_ranked})")
        if epitopes_audit_key and epitopes_audit_key in audit:
            ep_min = (
                int(thresholds.get("min_epitopes_tsv_ms_epitopes", min_ranked))
                if not validation_peptides and expected_min_peptides is None
                else min_ranked
            )
            ep_found = len((audit.get(epitopes_audit_key) or {}).get("peptides") or [])
            if ep_found < ep_min:
                extra_failures.append(f"ms_epitopes_recovery:{epitopes_audit_key}({ep_found}/{ep_min})")
    sentinel_failures = (
        [
            f"sentinel_{s['name']}"
            for s in ms_and_candidates["sentinel_checks"]
            if not s["passed"] and not eff_subset
        ]
        if not validation_peptides
        else []
    )
    all_extra_failures = [*extra_failures, *sentinel_failures]
    if all_extra_failures:
        gates = dict(gates)
        gates["failed_gates"] = [*gates.get("failed_gates", []), *all_extra_failures]
        gates["passed"] = False

    result: dict[str, Any] = {
        "benchmark": "colo829",
        "rank_dir": str(base),
        "vaxrank_dir": prefix,
        "correctness_gates": gates,
        **ms_and_candidates,
    }
    if controls:
        result["controls_expected"] = list(controls)
        result["controls_recovered"] = {
            key: (audit.get(key) or {}).get("peptides", [])
            for key in (
                f"{prefix}/ranked.csv",
                f"{prefix}/isovar.csv",
                *([epitopes_audit_key] if epitopes_audit_key else ()),
                *([f"{loh_dir_name}/ranked.csv"] if loh_dir_name else ()),
            )
            if key in audit
        }
    return result


def _build_eval_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="benchmarks/colo829.py evaluate",
        description="Validate completed Magnetar outputs against COLO829 DIA-MS neoantigens and searched candidates.",
    )
    parser.add_argument("rank_dir", type=Path, help="Directory containing vaxrank/ outputs and audit.yaml.")
    parser.add_argument("--vaxrank-dir", default="vaxrank", help="Subdirectory with Vaxrank outputs (default: vaxrank).")
    parser.add_argument(
        "--truth-yaml",
        type=Path,
        default=DEFAULT_TRUTH_YAML,
        help=f"COLO829 MS truth YAML (default: {DEFAULT_TRUTH_YAML}).",
    )
    parser.add_argument(
        "--searched-candidates",
        type=Path,
        default=DEFAULT_SEARCHED_CANDIDATES_TSV,
        help=f"Searched candidate variants/peptides TSV (default: {DEFAULT_SEARCHED_CANDIDATES_TSV}).",
    )
    parser.add_argument(
        "--validation-peptides",
        type=Path,
        default=None,
        help="Optional override file (.txt/.csv/.tsv/.yaml/.json) of expected MS validation peptides.",
    )
    parser.add_argument(
        "--with-subline-loh-check",
        action="store_true",
        help="Run post-hoc local counterfactual LOH rescore using subline_loh_alleles from colo829_ms_truth.yaml.",
    )
    parser.add_argument(
        "--check-loh-alleles",
        default=None,
        help="Optional comma-separated HLA alleles for local post-hoc counterfactual LOH rescoring on epitopes.tsv.gz.",
    )
    parser.add_argument(
        "--min-peptides",
        type=int,
        default=None,
        help="Minimum validation peptides required (defaults to all confirmed MS peptides).",
    )
    parser.add_argument(
        "--min-predicted-peptides",
        type=int,
        default=None,
        help="Minimum predicted-effect validation peptides in isovar.csv (defaults to all confirmed MS peptides).",
    )
    parser.add_argument("--subset-contigs", default=None, help="Optional comma-separated subset contigs scope.")
    parser.add_argument("--json", dest="output_json", action="store_true", help="Emit JSON evaluation report.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    tokens = list(sys.argv[1:] if argv is None else argv)
    if not tokens or tokens[0] in ("-h", "--help"):
        print(__doc__.strip())
        return 0
    cmd, rest = tokens[0], tokens[1:]
    if cmd == "run":
        from magnetar.cloud_pipeline import runner as cloud_runner

        forwarded = _inject_default_manifest(rest, manifest_value=str(DEFAULT_MANIFEST))
        cloud_runner.main(forwarded)
        return 0
    if cmd == "launch":
        from magnetar.cloud_pipeline import remote as cloud_remote

        forwarded = _inject_default_manifest(rest, manifest_value=DEFAULT_MANIFEST_REL)
        return int(cloud_remote.main(forwarded))
    if cmd == "evaluate":
        args = _build_eval_parser().parse_args(rest)
        subset = [c.strip() for c in str(args.subset_contigs).split(",") if c.strip()] if args.subset_contigs else None
        peptides = load_validation_peptides(args.validation_peptides) if args.validation_peptides else ()
        loh_alleles: list[str] = []
        if args.check_loh_alleles:
            loh_alleles = [a.strip() for a in str(args.check_loh_alleles).split(",") if a.strip()]
        elif args.with_subline_loh_check and args.truth_yaml and Path(args.truth_yaml).is_file():
            truth_doc = load_benchmark_truth(args.truth_yaml)
            loh_alleles = [str(a).strip() for a in (truth_doc.get("subline_loh_alleles") or []) if str(a).strip()]
        result = evaluate_rank_output_dir(
            args.rank_dir,
            vaxrank_dir=args.vaxrank_dir,
            truth_yaml=args.truth_yaml,
            searched_candidates_tsv=args.searched_candidates,
            validation_peptides=peptides,
            check_loh_alleles=loh_alleles,
            expected_min_peptides=args.min_peptides,
            expected_min_predicted_peptides=args.min_predicted_peptides,
            subset_contigs=subset,
        )
        if args.output_json:
            print(json.dumps(result, indent=2))
        else:
            gates = result["correctness_gates"]
            ms = result["ms_epitope_validation"]
            cov = result["searched_candidate_coverage"]
            status = "PASS" if gates["passed"] else "FAIL"
            print(f"COLO829 benchmark evaluation [{status}] ({result['rank_dir']}):")
            print(
                f"  DIA-MS neoantigens in ranked.csv: "
                f"{ms['recovered_in_ranked']}/{ms['total_confirmed_ms_epitopes']} "
                f"(top5={ms['in_top_5']}, top10={ms['in_top_10']}, top30={ms['in_top_30']}, "
                f"median_rank={ms['median_rank']})"
            )
            print(
                f"  Matched peptide, gene, variant and restricted allele "
                f"{ms['matched_source_and_allele']}/{ms['total_confirmed_ms_epitopes']}"
            )
            for ep in ms["epitopes"]:
                rank_str = f"#{ep['ranked_source_rank']}" if ep["ranked_source_rank"] is not None else "MISSED"
                score_str = f"{ep['ranked_combined_score']}" if ep["ranked_combined_score"] is not None else "-"
                print(
                    f"    {ep['peptide']:<14} {ep['gene']:<7} {ep['protein_change']:<8} "
                    f"{ep['restricted_allele']:<11} MS={ep['ms_mean_intensity']:<7} "
                    f"rank={rank_str:<7} score={score_str} "
                    f"matched_rank={ep['matched_source_allele_rank'] or '-'}"
                )
            print(
                f"  Searched candidate loci: called={cov['loci_called']}/{cov['unique_searched_loci']}, "
                f"rna_supported={cov['loci_rna_supported']}, ranked={cov['loci_ranked']}; "
                f"searched peptides in ranked={cov['searched_peptides_in_ranked']}/{cov['total_searched_peptides']}"
            )
            for sent in result["sentinel_checks"]:
                flag = "PASS" if sent["passed"] else "FAIL"
                print(
                    f"  Sentinel {sent['name']} [{flag}]: called={sent['called']} "
                    f"rna={sent['rna_support']} ranked_windows={sent['distinct_ranked_windows']}"
                )
            if gates["failed_gates"]:
                print(f"  Failed gates: {gates['failed_gates']}", file=sys.stderr)
        return 0 if result["correctness_gates"]["passed"] else 1
    raise SystemExit(f"Unknown COLO829 benchmark command {cmd!r}; choose from: run, launch, evaluate")


if __name__ == "__main__":
    raise SystemExit(main())
