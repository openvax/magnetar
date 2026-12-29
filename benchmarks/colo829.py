#!/usr/bin/env python3
"""Standalone one-off benchmark script for the COLO829 PacBio HiFi WGS + Kinnex RNA dataset.

Lives outside the ``magnetar`` library package and delegates all pipeline execution directly
to the general-purpose ``magnetar.cloud_pipeline`` engine. Experimental MS validation peptide
lists are supplied at evaluation time from a local/experiment file (``--validation-peptides``)
rather than hardcoded into the repository.

Usage:
  python benchmarks/colo829.py run <fixture|plan|probe|full> [runner flags...]
  python benchmarks/colo829.py launch [remote launcher flags...]
  python benchmarks/colo829.py evaluate <rank_output_dir> \\
      [--validation-peptides path/to/ms_peptides.txt] \\
      [--check-loh-alleles HLA-B*08:01,HLA-C*07:06] [--json]
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from magnetar.cloud_pipeline import worker as cloud_worker
from magnetar.yaml_io import loads_yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = Path(__file__).resolve().parent / "colo829-gdc-v49.yaml"
DEFAULT_MANIFEST_REL = "benchmarks/colo829-gdc-v49.yaml"
COLO829_PATIENT_ID = "COLO829"
COLO829_EXPECTED_CANCER_TYPE = "SKCM"


def load_validation_peptides(path: str | Path) -> tuple[str, ...]:
    """Load expected validation peptides from a local experiment file (.txt, .csv, .tsv, .json, .yaml).

    Supports plain one-peptide-per-line text files (ignoring ``#`` comments), CSV/TSV tables
    with a ``peptide``/``sequence``/``amino_acids`` column, or JSON/YAML lists (or mappings
    with a ``peptides`` key).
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
            parsed = parsed.get("peptides") or []
        if not isinstance(parsed, list):
            raise ValueError(f"Expected list of peptides in {src}")
        peptides = [str(p).strip() for p in parsed if str(p).strip()]
    elif suffix in (".csv", ".tsv"):
        delim = "\t" if suffix == ".tsv" else ","
        rows = list(csv.DictReader((ln for ln in raw_text.splitlines() if ln.strip() and not ln.startswith("#")), delimiter=delim))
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
    """Evaluate COLO829 lineage, optional local validation peptides, and optional HLA-LOH checks."""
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
    epitopes_tsv_gz: Path,
    out_dir: Path,
    *,
    loh_alleles: Sequence[str],
    genome_build: str = "GRCh38",
) -> Path:
    """Run an optional post-hoc local HLA-LOH counterfactual rescore on ``epitopes.tsv.gz``."""
    alleles = tuple(str(a).strip() for a in loh_alleles if str(a).strip())
    if not alleles:
        raise ValueError("loh_alleles must be non-empty for counterfactual rescore")
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        "-c",
        "import sys; from vaxrank.cli.entry_point import main; main(sys.argv[1:])",
        "--external-input",
        str(epitopes_tsv_gz),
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


def evaluate_rank_output_dir(
    rank_dir: Path,
    *,
    vaxrank_dir: str = "vaxrank",
    validation_peptides: Sequence[str] = (),
    check_loh_alleles: Sequence[str] = (),
    expected_min_peptides: int | None = None,
    expected_min_predicted_peptides: int | None = None,
    subset_contigs: tuple[str, ...] | list[str] | None = None,
) -> dict[str, Any]:
    """Audit a completed general-purpose Magnetar rank output directory against experiment validation inputs."""
    base = Path(rank_dir).resolve()
    audit_path = base / "audit.yaml"
    audit: dict[str, Any] = {}
    if audit_path.is_file():
        loaded = loads_yaml(audit_path.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            audit = dict(loaded)

    controls = tuple(str(p).strip() for p in validation_peptides if str(p).strip())
    loh_alleles = tuple(str(a).strip() for a in check_loh_alleles if str(a).strip())

    prefix = vaxrank_dir.strip("/")
    for rel_name, audit_key in (
        (f"{prefix}/ranked.csv", f"{prefix}/ranked.csv"),
        (f"{prefix}/isovar.csv", f"{prefix}/isovar.csv"),
        (f"{prefix}/epitopes.tsv.gz", f"{prefix}/epitopes.tsv"),
    ):
        table = base / rel_name
        if not table.is_file():
            continue
        if rel_name.endswith(".tsv.gz"):
            with gzip.open(table, "rt", newline="") as handle:
                audit[audit_key] = cloud_worker.audit_table(handle, "epitopes.tsv", expected_peptides=controls)
        else:
            with table.open(newline="") as handle:
                audit[audit_key] = cloud_worker.audit_table(handle, table.name, expected_peptides=controls)

    report_path = base / f"{prefix}/tumor_board_report.yaml"
    if report_path.is_file():
        audit[f"{prefix}/tumor_board_report.yaml"] = cloud_worker.audit_vaxrank_report(report_path)

    loh_dir_name: str | None = None
    if loh_alleles:
        epitopes_path = base / f"{prefix}/epitopes.tsv.gz"
        if not epitopes_path.is_file():
            raise FileNotFoundError(f"Cannot run HLA-LOH counterfactual rescore without {epitopes_path}")
        with tempfile.TemporaryDirectory(prefix="colo829_loh_eval_") as tmp:
            loh_out = run_loh_counterfactual_rescore(epitopes_path, Path(tmp) / "loh", loh_alleles=loh_alleles)
            loh_dir_name = "loh_counterfactual"
            with (loh_out / "ranked.csv").open(newline="") as handle:
                audit[f"{loh_dir_name}/ranked.csv"] = cloud_worker.audit_table(
                    handle, "ranked.csv", expected_peptides=controls
                )
            loh_report = loh_out / "tumor_board_report.yaml"
            if loh_report.is_file():
                audit[f"{loh_dir_name}/tumor_board_report.yaml"] = cloud_worker.audit_vaxrank_report(loh_report)

    eff_subset = subset_contigs or audit.get("subset_contigs")
    min_peps = expected_min_peptides if expected_min_peptides is not None else (len(controls) if controls else None)
    min_pred = (
        expected_min_predicted_peptides
        if expected_min_predicted_peptides is not None
        else (len(controls) if controls else None)
    )
    gates = evaluate_colo829_benchmark_audit(
        audit,
        vaxrank_dir=prefix,
        loh_dir=loh_dir_name,
        expected_min_peptides=min_peps,
        expected_min_predicted_peptides=min_pred,
        loh_excluded_alleles=loh_alleles,
        subset_contigs=eff_subset,
    )
    result: dict[str, Any] = {
        "benchmark": "colo829",
        "rank_dir": str(base),
        "vaxrank_dir": prefix,
        "correctness_gates": gates,
    }
    if controls:
        result["controls_expected"] = list(controls)
        result["controls_recovered"] = {
            key: (audit.get(key) or {}).get("peptides", [])
            for key in (
                f"{prefix}/ranked.csv",
                f"{prefix}/isovar.csv",
                f"{prefix}/epitopes.tsv",
                *([f"{loh_dir_name}/ranked.csv"] if loh_dir_name else ()),
            )
            if key in audit
        }
    return result


def _build_eval_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="benchmarks/colo829.py evaluate",
        description="Evaluate completed Magnetar outputs against COLO829 lineage and optional local MS validation inputs.",
    )
    parser.add_argument("rank_dir", type=Path, help="Directory containing vaxrank/ outputs and audit.yaml.")
    parser.add_argument("--vaxrank-dir", default="vaxrank", help="Subdirectory with Vaxrank outputs (default: vaxrank).")
    parser.add_argument(
        "--validation-peptides",
        type=Path,
        default=None,
        help="Optional local experiment file (.txt/.csv/.tsv/.yaml/.json) of expected MS validation peptides.",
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
        help="Minimum validation peptides required (defaults to all loaded when --validation-peptides is provided).",
    )
    parser.add_argument(
        "--min-predicted-peptides",
        type=int,
        default=None,
        help="Minimum predicted-effect validation peptides in isovar.csv (defaults to all loaded when --validation-peptides is provided).",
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
        loh_alleles = (
            [a.strip() for a in str(args.check_loh_alleles).split(",") if a.strip()]
            if args.check_loh_alleles
            else ()
        )
        result = evaluate_rank_output_dir(
            args.rank_dir,
            vaxrank_dir=args.vaxrank_dir,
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
            status = "PASS" if gates["passed"] else "FAIL"
            print(f"COLO829 benchmark evaluation [{status}] ({result['rank_dir']}):")
            for k, peps in (result.get("controls_recovered") or {}).items():
                print(f"  {k}: {len(peps)}/{len(peptides)} validation peptides {peps}")
            if gates["failed_gates"]:
                print(f"  Failed gates: {gates['failed_gates']}", file=sys.stderr)
        return 0 if result["correctness_gates"]["passed"] else 1
    raise SystemExit(f"Unknown COLO829 benchmark command {cmd!r}; choose from: run, launch, evaluate")


if __name__ == "__main__":
    raise SystemExit(main())
