"""Tests for native Parquet (Vaxrank 4.0+) and legacy TSV epitope dataset handling."""

from __future__ import annotations

import gzip
from pathlib import Path

import pytest

from benchmarks import colo829 as colo829_bench
from magnetar.cloud_pipeline import pins, worker
from magnetar.sample_report import load_vaxrank_ranked_candidates
from magnetar.yaml_io import write_yaml


def test_vaxrank_parquet_version_detection_and_relpath():
    assert pins.vaxrank_supports_parquet("3.167.1") is False
    assert pins.vaxrank_supports_parquet("4.0.0") is True
    assert pins.vaxrank_supports_parquet("4.2.1") is True
    assert pins.rank_unified_epitopes_relpath("3.167.1") == "vaxrank/epitopes.tsv.gz"
    assert pins.rank_unified_epitopes_relpath("4.0.0") == "vaxrank/epitopes.parquet"


def test_resolve_epitopes_artifact_prefers_parquet_over_tsv(tmp_path: Path):
    vdir = tmp_path / "vaxrank"
    vdir.mkdir()
    assert worker.resolve_epitopes_artifact(vdir) is None
    (vdir / "epitopes.tsv").write_text("peptide\nSIINFEKL\n", encoding="utf-8")
    assert worker.resolve_epitopes_artifact(vdir) == vdir / "epitopes.tsv"
    with gzip.open(vdir / "epitopes.tsv.gz", "wt", encoding="utf-8") as gz:
        gz.write("peptide\nSIINFEKL\n")
    assert worker.resolve_epitopes_artifact(vdir) == vdir / "epitopes.tsv.gz"
    (vdir / "epitopes.parquet").write_bytes(b"PAR1")
    assert worker.resolve_epitopes_artifact(vdir) == vdir / "epitopes.parquet"


def test_evaluate_ranking_audit_accepts_parquet_epitopes_key():
    audit = {
        "vaxrank/ranked.csv": {"rows": 12},
        "vaxrank/isovar.csv": {"rows": 12},
        "vaxrank/epitopes.parquet": {"rows": 500},
        "early": "PASS",
        "final": "PASS",
        "sleuth_checks": {
            "rna_expression": {"status": "passed", "inferred_cancer_type": "SKCM"},
            "sample_swap": {"status": "passed"},
            "somatic_drivers": {"status": "passed"},
        },
        "vaccine_design": {"verified": True, "files": {"vaxrank/peptide/vaccine.fasta": 100}, "missing_or_empty": []},
    }
    gates = worker.evaluate_ranking_audit(audit, expected_cancer_type="SKCM")
    assert gates["passed"] is True
    assert "nonempty:vaxrank/epitopes.parquet" in gates["checks"]


def test_parquet_epitope_audit_sample_report_and_benchmark_evaluator(tmp_path: Path):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")

    rank_dir = tmp_path / "rank_parquet"
    vdir = rank_dir / "vaxrank"
    vdir.mkdir(parents=True)

    table = pa.table(
        {
            "source_identifier": ["chr2:197402055 G>A", "chr16:18520978 G>A"],
            "peptide": ["AEAATLYGI", "FIDSEPALV"],
            "allele": ["HLA-B*40:02", "HLA-A*01:01"],
            "ic50": [18.0, 22.0],
            "epitope_score": [0.91, 0.89],
        }
    )
    pq_path = vdir / "epitopes.parquet"
    pq.write_table(table, pq_path, compression="zstd")

    ep_audit = worker.audit_epitopes_file(pq_path, expected_peptides=("AEAATLYGI", "MISSINGPEP"))
    assert ep_audit["rows"] == 2
    assert ep_audit["column"] == "peptide"
    assert ep_audit["peptides"] == ["AEAATLYGI"]
    assert ep_audit["observed_alleles"] == ["HLA-A*01:01", "HLA-B*40:02"]

    ranked_csv = vdir / "ranked.csv"
    ranked_csv.write_text(
        "source_identifier,gene_name,amino_acids,combined_score\n"
        "chr2:197402055 G>A,SF3B1,XXAEAATLYGIXX,284.7\n"
        "chr16:18520978 G>A,NOMO2,XXFIDSEPALVXX,275.9\n",
        encoding="utf-8",
    )
    cands = load_vaxrank_ranked_candidates(ranked_csv, epitopes_tsv=pq_path)
    assert len(cands) == 2
    assert cands[0].presenting_hla == "HLA-B*40:02"
    assert cands[1].presenting_hla == "HLA-A*01:01"

    (vdir / "isovar.csv").write_text(
        "protein_sequence,predicted_effect_mutant_protein_sequence\n"
        "XXAEAATLYGIXX,XXAEAATLYGIXX\n"
        "XXFIDSEPALVXX,XXFIDSEPALVXX\n",
        encoding="utf-8",
    )
    write_yaml(
        {
            "final": "PASS",
            "sleuth_checks": {
                "rna_expression": {"status": "passed", "inferred_cancer_type": "SKCM"},
                "sample_swap": {"status": "passed"},
                "somatic_drivers": {"status": "passed"},
            },
            "sleuth_findings": [],
        },
        rank_dir / "audit.yaml",
    )
    res = colo829_bench.evaluate_rank_output_dir(rank_dir, validation_peptides=("AEAATLYGI", "FIDSEPALV"))
    assert res["correctness_gates"]["passed"] is True
    assert res["controls_recovered"]["vaxrank/epitopes.parquet"] == ["AEAATLYGI", "FIDSEPALV"]
