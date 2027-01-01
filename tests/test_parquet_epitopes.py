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


@pytest.mark.parametrize("suffix", [".tsv", ".tsv.gz", ".parquet"])
def test_control_recovery_distinguishes_sequence_from_variant_and_allele(tmp_path, suffix):
    import csv

    truth = colo829_bench.load_benchmark_truth()
    control = next(e for e in truth["confirmed_ms_epitopes"] if e["peptide"] == "AELLLLHGGAQL")
    source = "chr9 g.21971155_21971156delCG"
    ranked = {
        "amino_acids": "VLAELLLLHGGAQLK", "gene_name": "CDKN2A", "source_rank": "5",
        "chr": "chr9", "pos": "21971155", "ref": "CG", "alt": "",
        "source_identifier": source + ":CDKN2A-201",
    }
    row = {
        "peptide": control["peptide"], "allele": "HLA-B*40:02", "source_identifier": source,
        "gene_name": "CDKN2A", "affinity": 37.17, "score": 0.7,
    }
    records = [
        dict(row, allele="", score=0.99, affinity=None),
        dict(row, affinity=float("nan"), score=float("nan")),
        row, dict(row, allele="HLA-B*08:01", score=0.8, affinity=201.4),
        dict(row, allele="HLA-B*08:01", score=0.95, affinity=None),
    ]
    path = tmp_path / ("epitopes" + suffix)
    if suffix == ".parquet":
        pa = pytest.importorskip("pyarrow")
        pq = pytest.importorskip("pyarrow.parquet")
        pq.write_table(pa.Table.from_pylist(records), path, row_group_size=2)
    else:
        with (gzip.open if suffix == ".tsv.gz" else open)(path, "wt") as f:
            writer = csv.DictWriter(f, fieldnames=list(row), delimiter="\t")
            writer.writeheader()
            writer.writerows(records)
    # A better-ranked window at a different variant must not take credit for this hit.
    result = colo829_bench.evaluate_ms_and_searched_candidates(
        ranked_rows=[dict(ranked, pos="42", source_rank="1"), ranked],
        passing_rows=[], isovar_rows=[], epitopes_path=path,
        truth={"confirmed_ms_epitopes": [control]}, searched_candidates=[],
    )["ms_epitope_validation"]
    ep = result["epitopes"][0]
    assert result["matched_source_and_allele"] == 1
    assert ep["ranked_source_rank"] == 1
    assert ep["matched_source_allele_rank"] == 5
    assert ep["restricted_allele_ic50_nm"] == pytest.approx(37.17)
    assert ep["epitopes_best_allele"] == "HLA-B*08:01"
    assert ep["epitopes_best_ic50_nm"] == pytest.approx(201.4)


@pytest.mark.parametrize("mismatch", [
    {"source_identifier": "chr2 g.197402055G"}, {"gene_name": "OTHER"},
    {"allele": "HLA-B*08:01"}, {"affinity": "NaN"}, {"affinity": "inf"}, {"affinity": "0"},
    {"affinity": "-1"}, {"affinity": ""}, {"allele": ""}, {"source_identifier": ""},
])
def test_ms_control_rejects_incomplete_or_conflicting_affinity_evidence(tmp_path, mismatch):
    import csv

    truth = colo829_bench.load_benchmark_truth()
    control = next(e for e in truth["confirmed_ms_epitopes"] if e["gene"] == "SF3B1")
    source = "chr2 g.197402055G>A"
    row = {
        "source_identifier": source, "gene_name": "SF3B1", "peptide": "AEAATLYGI",
        "allele": "HLA-B*40:02", "affinity": 24.7, **mismatch,
    }
    path = tmp_path / "epitopes.tsv"
    with path.open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(row), delimiter="\t")
        writer.writeheader()
        writer.writerow(row)
    result = colo829_bench.evaluate_ms_and_searched_candidates(
        ranked_rows=[{"amino_acids": "XAEAATLYGI", "gene_name": "SF3B1",
                      "chr": "2", "pos": "197402055", "ref": "G", "alt": "A", "source_identifier": source}],
        passing_rows=[], isovar_rows=[], epitopes_path=path,
        truth={"confirmed_ms_epitopes": [control]}, searched_candidates=[],
    )["ms_epitope_validation"]
    assert result["recovered_in_ranked"] == result["recovered_in_epitopes_tsv"] == 1
    assert result["matched_source_and_allele"] == 0
    assert result["epitopes"][0]["restricted_allele_ic50_nm"] is None
