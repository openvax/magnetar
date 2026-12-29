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

"""Tests for Wave 3 deferred RNA handoff, companion index mtime sync, and report label cleanup."""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path

from magnetar.handoff import sync_companion_index_mtimes
from magnetar.sample_report import clean_gene_label, load_vaxrank_ranked_candidates

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_worker_module():
    path = REPO_ROOT / "examples" / "colo829" / "worker.py"
    spec = importlib.util.spec_from_file_location("colo829_worker_wave3_test", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_sync_companion_index_mtimes_bumps_stale_indexes_and_preserves_fresh(tmp_path: Path):
    bam = tmp_path / "rna.bam"
    bai = tmp_path / "rna.bam.bai"
    vcf = tmp_path / "somatic.vcf.gz"
    tbi = tmp_path / "somatic.vcf.gz.tbi"
    cram = tmp_path / "tumor.cram"
    crai = tmp_path / "tumor.crai"

    for p in (bam, bai, vcf, tbi, cram, crai):
        p.write_bytes(b"data")

    # Simulate concurrent download finishing small indexes before large alignments.
    os.utime(bam, ns=(2_000_000_000, 2_000_000_000))
    os.utime(bai, ns=(1_000_000_000, 1_000_000_000))
    os.utime(cram, ns=(2_500_000_000, 2_500_000_000))
    os.utime(crai, ns=(1_500_000_000, 1_500_000_000))
    # Already-fresh .tbi should not be touched.
    os.utime(vcf, ns=(1_000_000_000, 1_000_000_000))
    os.utime(tbi, ns=(3_000_000_000, 3_000_000_000))

    updated = sync_companion_index_mtimes([bam, bai, vcf, tbi, cram, crai])
    assert set(updated) == {str(bai), str(crai)}
    assert bai.stat().st_mtime_ns == bam.stat().st_mtime_ns
    assert crai.stat().st_mtime_ns == cram.stat().st_mtime_ns
    assert tbi.stat().st_mtime_ns == 3_000_000_000


def test_clean_gene_label_and_ranked_candidate_loader_strip_blank_semicolon_tokens(tmp_path: Path):
    assert clean_gene_label(";NUSAP1") == "NUSAP1"
    assert clean_gene_label("OC90;") == "OC90"
    assert clean_gene_label(" ; CDKN2A ; ; TP53 ; ") == "CDKN2A;TP53"
    assert clean_gene_label(";;;") == ""

    ranked_csv = tmp_path / "ranked.csv"
    ranked_csv.write_text(
        "source_rank,source_kind,source_identifier,gene_name,amino_acids,combined_score\n"
        "1,SV,DUP(15:41329093-41336312),;NUSAP1,QNLAKSLGLRANLRTESRSVVQAGV,60.7\n"
        "2,mutation,chr8 g.132033129T>C,OC90;,LLESGGREDLTYA,47.7\n",
        encoding="utf-8",
    )
    rows = load_vaxrank_ranked_candidates(ranked_csv, limit=10)
    assert [r.gene for r in rows] == ["NUSAP1", "OC90"]


def test_partition_rank_unified_bindings_defers_rna_alignment_and_preserves_immediate():
    worker = _load_worker_module()
    bindings = {
        "rna.bam": {"uri": "gs://b/rna.bam", "size": 10_600_000_000},
        "rna.bam.bai": {"uri": "gs://b/rna.bam.bai", "size": 3_000_000},
        "expression.tsv": {"uri": "gs://b/expression.tsv", "size": 500_000},
        "somatic_shard_00.vcf.gz": {"uri": "gs://b/s0.vcf.gz", "size": 200_000},
        "transloc_tumor_shard_00.bam": {"uri": "gs://b/t0.bam", "size": 1_200_000_000},
    }
    immediate, deferred = worker.partition_rank_unified_bindings(bindings)
    assert set(deferred) == {"rna.bam", "rna.bam.bai"}
    assert set(immediate) == {"expression.tsv", "somatic_shard_00.vcf.gz", "transloc_tumor_shard_00.bam"}

    # If only RNA bindings or no RNA bindings exist, nothing is split into a deferred batch.
    imm_only, def_empty = worker.partition_rank_unified_bindings({"expression.tsv": {"size": 100}})
    assert imm_only == {"expression.tsv": {"size": 100}} and def_empty == {}
    rna_only, def_rna_only = worker.partition_rank_unified_bindings({"rna.bam": {"size": 100}})
    assert rna_only == {"rna.bam": {"size": 100}} and def_rna_only == {}


def test_worker_uses_plain_vaxrank_hla_loh_step_name():
    source = (REPO_ROOT / "examples" / "colo829" / "worker.py").read_text(encoding="utf-8")
    assert 'tlog.step("vaxrank_hla_loh")' in source
    assert "unc-loh" not in source and "unc_loh" not in source and "UNC_LOH" not in source


def test_core_library_has_no_hardcoded_benchmark_fixtures_or_unc_naming():
    import magnetar

    assert not hasattr(magnetar, "colo829_reference_scenario")
    assert not hasattr(magnetar, "PUBLIC_MATCHED_VALIDATION_DATASETS")
    for py_path in sorted((REPO_ROOT / "magnetar").glob("*.py")):
        text = py_path.read_text(encoding="utf-8")
        for forbidden in ("colo829r", "colo829t", "unc-loh", "unc_loh", "UNC_LOH", "unc-slurm"):
            assert forbidden not in text, f"{py_path.name} still contains {forbidden!r}"
