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
    path = REPO_ROOT / "magnetar" / "cloud_pipeline" / "worker.py"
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


def test_cloud_pipeline_is_patient_agnostic_with_single_vaxrank_pass():
    """#299: magnetar/cloud_pipeline runs a single general-purpose Vaxrank pass with zero COLO829/MS hardcoding."""
    worker_src = (REPO_ROOT / "magnetar" / "cloud_pipeline" / "worker.py").read_text(encoding="utf-8")
    assert 'tlog.step("vaxrank"' in worker_src
    assert 'tlog.step("vaxrank_hla_loh")' not in worker_src
    assert 'tlog.step("vaxrank_all_five"' not in worker_src
    for py_path in sorted((REPO_ROOT / "magnetar" / "cloud_pipeline").glob("*.py")):
        text = py_path.read_text(encoding="utf-8")
        for forbidden in (
            "COLO829",
            "colo829",
            "all-five",
            "hla-loh",
            "AELLLLHGGAQL",
            "AEAATLYGI",
            "FIDSEPALV",
            "LLESGGREDLTY",
            "unc-loh",
            "unc_loh",
            "UNC_LOH",
        ):
            assert forbidden not in text, f"{py_path.name} still contains hardcoded {forbidden!r}"


def test_core_library_has_no_hardcoded_benchmark_fixtures_or_unc_naming():
    import magnetar

    assert not hasattr(magnetar, "colo829_reference_scenario")
    assert not hasattr(magnetar, "PUBLIC_MATCHED_VALIDATION_DATASETS")
    for py_path in sorted((REPO_ROOT / "magnetar").rglob("*.py")):
        text = py_path.read_text(encoding="utf-8")
        for forbidden in ("colo829r", "colo829t", "unc-loh", "unc_loh", "UNC_LOH", "unc-slurm"):
            assert forbidden not in text, f"{py_path} still contains {forbidden!r}"


def test_general_patient_manifest_flows_through_cloud_pipeline_and_standalone_benchmark_script(tmp_path: Path):
    """#299: Arbitrary patient manifests work through magnetar.cloud_pipeline; benchmarks/colo829.py loads external MS files."""
    import gzip
    import importlib.util
    from types import SimpleNamespace

    from magnetar.cloud_pipeline import runner
    from magnetar.manifest import load_patient_manifest
    from magnetar.yaml_io import write_yaml

    manifest_path = tmp_path / "patient_luad.yaml"
    manifest_path.write_text(
        """
patient:
  id: PT_LUAD_42
  cancer_type: LUAD
  hla: [HLA-A*02:01, HLA-B*07:02, HLA-C*07:02]

reference:
  build: GRCh38
  genome: gs://bucket/ref.fa
  gtf: gs://bucket/genes.gtf

samples:
  - id: pt42_tumor_dna
    role: tumor
    specimen_id: SPEC_T1
    specimen_type: fresh_frozen
    platform: pacbio_hifi
    assay: wgs
    bam: gs://bucket/t.bam
    realign: true
  - id: pt42_normal_dna
    role: normal
    specimen_id: SPEC_N1
    specimen_type: whole_blood
    platform: pacbio_hifi
    assay: wgs
    bam: gs://bucket/n.bam
    realign: true
  - id: pt42_tumor_rna
    role: tumor
    specimen_id: SPEC_T1
    specimen_type: fresh_frozen
    platform: pacbio_hifi
    assay: bulk_rna
    bam: gs://bucket/r.bam
    realign: true
""",
        encoding="utf-8",
    )
    manifest = load_patient_manifest(manifest_path)
    pctx = runner.extract_patient_config(manifest)
    assert pctx["patient_id"] == "PT_LUAD_42"
    assert pctx["specimen_id"] == "SPEC_T1"
    assert pctx["normal_sample_id"] == "SPEC_N1"
    assert pctx["cancer_type"] == "LUAD"
    assert pctx["specimen_type"] == "fresh_frozen"
    assert pctx["normal_specimen_type"] == "whole_blood"
    assert pctx["hla_alleles"] == ["HLA-A*02:01", "HLA-B*07:02", "HLA-C*07:02"]
    assert pctx["tumor_purity"] is None

    args = SimpleNamespace(
        mode="plan",
        pipeline_profile="ultra",
        accelerator="auto",
        preferred_gpu="G4",
        project="p",
        zone="us-east1-b",
        subnet="sub",
        storage="gs://bucket/out",
        scratch_storage=None,
        remote_subnet=None,
        g4_provisioning="flex_start",
        h100_provisioning="flex_start",
        wgs_format="bam",
        image="ubuntu:24.04",
        coding_first_shard=False,
        coding_bed=None,
        subset_contigs=None,
        stream_reads=False,
        gpu_align=False,
        use_gds=False,
    )
    spec = runner.build(tmp_path / "run", runner.ultra_roles(2), args, {"run_id": "r1"}, patient=pctx)
    assert spec.patient_id == "PT_LUAD_42"
    assert spec.name == "magnetar-pt_luad_42"
    assert spec.metadata["patient"]["cancer_type"] == "LUAD"

    # Load standalone benchmarks/colo829.py and verify external validation-peptides evaluation (zero hardcoded MS list).
    bench_path = REPO_ROOT / "benchmarks" / "colo829.py"
    spec_mod = importlib.util.spec_from_file_location("colo829_oneoff_bench", bench_path)
    assert spec_mod is not None and spec_mod.loader is not None
    bench_mod = importlib.util.module_from_spec(spec_mod)
    spec_mod.loader.exec_module(bench_mod)

    peps_file = tmp_path / "local_ms_peptides.txt"
    peps_file.write_text("# local MS experiment peptides\nSYNTHPEPONE\nSYNTHPEPTWO\n", encoding="utf-8")
    loaded_peps = bench_mod.load_validation_peptides(peps_file)
    assert loaded_peps == ("SYNTHPEPONE", "SYNTHPEPTWO")

    rank_dir = tmp_path / "rank_out"
    vdir = rank_dir / "vaxrank"
    vdir.mkdir(parents=True)
    (vdir / "ranked.csv").write_text("gene,amino_acids\nG1,XSYNTHPEPONEX\nG2,XSYNTHPEPTWOX\n", encoding="utf-8")
    (vdir / "isovar.csv").write_text(
        "protein_sequence,predicted_effect_mutant_protein_sequence\n"
        "XSYNTHPEPONEX,XSYNTHPEPONEX\n"
        "XSYNTHPEPTWOX,XSYNTHPEPTWOX\n",
        encoding="utf-8",
    )
    with gzip.open(vdir / "epitopes.tsv.gz", "wt", encoding="utf-8") as gz:
        gz.write("peptide\tcontext\nSYNTHPEPONE\tc1\nSYNTHPEPTWO\tc2\n")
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
    res = bench_mod.evaluate_rank_output_dir(rank_dir, validation_peptides=loaded_peps)
    assert res["correctness_gates"]["passed"] is True
    assert res["controls_recovered"]["vaxrank/ranked.csv"] == ["SYNTHPEPONE", "SYNTHPEPTWO"]

    # Also validate the repo-saved COLO829 DIA-MS truth YAML + 274-row searched candidates TSV.
    truth = bench_mod.load_benchmark_truth()
    assert len(truth["confirmed_ms_epitopes"]) == 5
    searched = bench_mod.load_searched_candidates()
    assert len(searched) == 274
    assert bench_mod.normalize_genomic_variant("chr9", 21971154, "CCG", "C") == ("9", 21971155, "CG", "")
    assert bench_mod.normalize_genomic_variant("9", 21971155, "CG", "") == ("9", 21971155, "CG", "")

    colo_rank = tmp_path / "colo_rank"
    cvdir = colo_rank / "vaxrank"
    cvdir.mkdir(parents=True)
    (cvdir / "ranked.csv").write_text(
        "source_rank,source_kind,source_identifier,gene_name,amino_acids,chr,pos,ref,alt,combined_score,active_mhc_alleles\n"
        "1,mutation,chr9 g.21971155_21971156delCG:CDKN2A-214,CDKN2A,P14ARFFRAMESHIFTWINDOW,9,21971154,CCG,C,348.6,HLA-B*40:02\n"
        "2,mutation,chr2 g.197402055G>A,SF3B1,XXAEAATLYGIXX,2,197402055,G,A,284.7,HLA-B*40:02\n"
        "3,mutation,chr16 g.18520978G>A,NOMO2,XXFIDSEPALVXX,16,18520978,G,A,275.9,HLA-A*01:01\n"
        "5,mutation,chr9 g.21971155_21971156delCG:CDKN2A-201,CDKN2A,XXAELLLLHGGAQLRRPR,9,21971154,CCG,C,197.8,HLA-B*40:02\n"
        "28,mutation,chr7 g.100819817G>A,EPHB4,XXLLESGGREDLTYXX,7,100819817,G,A,47.7,HLA-A*01:01\n",
        encoding="utf-8",
    )
    (cvdir / "passing.csv").write_text(
        "gene_name,contig,start,ref,alt,rna_support\n"
        "BRAF,7,140753336,A,T,True\n"
        "CDKN2A,9,21971155,CG,,True\n"
        "SF3B1,2,197402055,G,A,True\n"
        "NOMO2,16,18520978,G,A,True\n"
        "EPHB4,7,100819817,G,A,True\n",
        encoding="utf-8",
    )
    (cvdir / "isovar.csv").write_text(
        "chr,pos,ref,alt,protein_sequence,predicted_effect_mutant_protein_sequence\n"
        "2,197402055,G,A,XXAEAATLYGIXX,XXAEAATLYGIXX\n"
        "16,18520978,G,A,XXFIDSEPALVXX,XXFIDSEPALVXX\n"
        "7,100819817,G,A,XXLLESGGREDLTYXX,XXLLESGGREDLTYXX\n"
        "9,21971155,CG,,P14ARFFRAMESHIFTWINDOW,XXAELLLLHGGAQLRRPR\n",
        encoding="utf-8",
    )
    with gzip.open(cvdir / "epitopes.tsv.gz", "wt", encoding="utf-8") as gz:
        gz.write(
            "peptide\tallele\tic50\tepitope_score\n"
            "AELLLLHGGAQL\tHLA-B*40:02\t12.0\t0.95\n"
            "AEAATLYGI\tHLA-B*40:02\t18.0\t0.91\n"
            "FIDSEPALV\tHLA-A*01:01\t22.0\t0.89\n"
            "AELLLLHGGA\tHLA-B*40:02\t45.0\t0.82\n"
            "LLESGGREDLTY\tHLA-A*01:01\t30.0\t0.86\n"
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
        colo_rank / "audit.yaml",
    )
    colo_res = bench_mod.evaluate_rank_output_dir(colo_rank)
    assert colo_res["correctness_gates"]["passed"] is True
    assert colo_res["ms_epitope_validation"]["recovered_in_ranked"] == 5
    assert colo_res["ms_epitope_validation"]["in_top_5"] == 4
    assert colo_res["searched_candidate_coverage"]["unique_searched_loci"] == 211
    assert colo_res["searched_candidate_coverage"]["loci_called"] == 5
    assert all(s["passed"] for s in colo_res["sentinel_checks"])

    # Dropping p16INK4a from ranked.csv must fail both the 5/5 MS gate and dual-frame sentinel.
    (cvdir / "ranked.csv").write_text(
        "source_rank,source_kind,source_identifier,gene_name,amino_acids,chr,pos,ref,alt,combined_score,active_mhc_alleles\n"
        "1,mutation,chr9 g.21971155_21971156delCG:CDKN2A-214,CDKN2A,P14ARFFRAMESHIFTWINDOW,9,21971154,CCG,C,348.6,HLA-B*40:02\n"
        "2,mutation,chr2 g.197402055G>A,SF3B1,XXAEAATLYGIXX,2,197402055,G,A,284.7,HLA-B*40:02\n"
        "3,mutation,chr16 g.18520978G>A,NOMO2,XXFIDSEPALVXX,16,18520978,G,A,275.9,HLA-A*01:01\n"
        "28,mutation,chr7 g.100819817G>A,EPHB4,XXLLESGGREDLTYXX,7,100819817,G,A,47.7,HLA-A*01:01\n",
        encoding="utf-8",
    )
    dropped_res = bench_mod.evaluate_rank_output_dir(colo_rank)
    assert dropped_res["correctness_gates"]["passed"] is False
    assert any("ms_ranked_recovery" in g for g in dropped_res["correctness_gates"]["failed_gates"])
    assert "sentinel_CDKN2A_dual_reading_frame" in dropped_res["correctness_gates"]["failed_gates"]


def test_yaml_and_pointer_worker_image_receipts_and_patient_agnostic_names(tmp_path: Path):
    """v0.3.1: load_baked_environment loads YAML receipts and pointer YAMLs; image names stay patient-agnostic."""
    from types import SimpleNamespace

    from magnetar.cloud import default_worker_image_name, load_baked_environment
    from magnetar.cloud_pipeline import remote
    from magnetar.yaml_io import write_yaml

    img_name = default_worker_image_name("GRCh38_GENCODE49", stack_tags=("pb48", "lp212"), date_utc="20261229")
    assert img_name == "magnetar-worker-grch38-gencode49-pb48-lp212-20261229"
    assert len(img_name) <= 63
    assert "colo829" not in img_name

    receipt_yaml = tmp_path / f"{img_name}.yaml"
    write_yaml(
        {
            "schema": "magnetar.worker_image_receipt.v1",
            "image_project": "demo-project",
            "native_environment": {
                "image": img_name,
                "image_id": "1234567890",
                "python": "/opt/magnetar-venv/bin/python",
                "imports": ["runplz", "vaxrank"],
            },
            "readiness_receipt": None,
        },
        receipt_yaml,
    )
    pointer_yaml = tmp_path / "latest-grch38-gencode49.yaml"
    write_yaml(
        {
            "schema": "magnetar.worker_image_pointer.v1",
            "active_receipt_yaml": receipt_yaml.name,
        },
        pointer_yaml,
    )

    direct = load_baked_environment(receipt_yaml)
    assert direct.image_project == "demo-project"
    assert direct.native_environment.image == img_name
    assert direct.native_environment.image_id == "1234567890"

    deref = load_baked_environment(pointer_yaml)
    assert deref.image_project == "demo-project"
    assert deref.native_environment.image == img_name
    assert deref.native_environment.image_id == "1234567890"

    # Remote controller staging preserves .yaml suffix on --baked-env receipts.
    args = SimpleNamespace(
        manifest=None,
        baked_env="gs://magnetar-images-us-east1/latest-grch38-gencode49.yaml",
        fixture_receipt=None,
        coding_bed=None,
    )
    gcs_files, _uploads, remote_paths = remote._plan_staged_inputs(
        args, gcs_console_uri="gs://magnetar-experiments-us-east1/run/console"
    )
    assert gcs_files["baked-env.yaml"] == "gs://magnetar-images-us-east1/latest-grch38-gencode49.yaml"
    assert remote_paths["baked_env"].endswith("/inputs/baked-env.yaml")


def test_prewarm_controller_prestage_queues_flushes_deduplicates_and_degrades_safely():
    """pirl-unc/runplz#473: PrewarmController pre-stages verified handoffs onto idle warmed workers."""
    from concurrent.futures import Future

    from magnetar.placement import PrewarmController

    class _FakePool:
        def __init__(self, *, support_prestage: bool = True, fail_prestage: bool = False):
            self.warm_future: Future[str] = Future()
            self.prestage_calls: list[tuple[str, dict]] = []
            self._fail_prestage = fail_prestage
            if support_prestage:
                self.prestage = self._prestage  # type: ignore[method-assign]

        def warm(self, _fn):
            return self.warm_future

        def _prestage(self, worker_id, bindings):
            if self._fail_prestage:
                raise RuntimeError("WorkerLost")
            self.prestage_calls.append((worker_id, dict(bindings)))
            fut: Future[None] = Future()
            fut.set_result(None)
            return fut

    pool = _FakePool()
    target_fn = object()
    ctrl = PrewarmController(pool, {"rna": [("rank_unified", target_fn)]})

    # Queue verified RNA handoffs BEFORE warm finishes; unverified entries are skipped.
    rna_bindings = {
        "rna.bam": {"uri": "gs://b/rna.bam", "sha256": "sha256:" + "a" * 64, "size": 10_000},
        "unverified.tmp": {"uri": "gs://b/tmp"},
    }
    ctrl.prestage_inputs("rank_unified", rna_bindings, source_stage="rna")
    assert pool.prestage_calls == []

    # Trigger warm and resolve worker_id -> queued RNA batch flushes immediately.
    ctrl.on_publication("rna")
    pool.warm_future.set_result("worker-h100-01")
    assert len(pool.prestage_calls) == 1
    assert pool.prestage_calls[0][0] == "worker-h100-01"
    assert set(pool.prestage_calls[0][1]) == {"rna.bam"}

    # Re-submitting rna.bam is deduplicated; submitting a fresh shard batch fires immediately.
    ctrl.prestage_inputs(
        "rank_unified",
        {
            "rna.bam": {"uri": "gs://b/rna.bam", "sha256": "sha256:" + "a" * 64, "size": 10_000},
            "somatic_shard_00.vcf.gz": {"uri": "gs://b/s0.vcf.gz", "sha256": "sha256:" + "b" * 64, "size": 500},
        },
        source_stage="call_phase_shard_00",
    )
    assert len(pool.prestage_calls) == 2
    assert set(pool.prestage_calls[1][1]) == {"somatic_shard_00.vcf.gz"}
    summary = ctrl.summary()
    assert summary["prestaged_count"] == 2
    assert summary["prestaged"][0]["bytes"] == 10_000

    # Once spawned, further pre-staging is ignored cleanly.
    ctrl.on_spawn("rank_unified")
    ctrl.prestage_inputs(
        "rank_unified",
        {"late.vcf.gz": {"uri": "gs://b/late.vcf.gz", "sha256": "sha256:" + "c" * 64, "size": 100}},
    )
    assert len(pool.prestage_calls) == 2

    # Pools without WorkerPool.prestage (runplz <= 5.27) or raising WorkerLost never crash.
    old_pool = _FakePool(support_prestage=False)
    old_ctrl = PrewarmController(old_pool, {"rna": [("rank_unified", object())]})
    old_ctrl.on_publication("rna")
    old_pool.warm_future.set_result("worker-old")
    assert old_ctrl.prestage_inputs("rank_unified", rna_bindings) is None
    assert old_ctrl.summary()["prestaged_count"] == 0

    err_pool = _FakePool(fail_prestage=True)
    err_ctrl = PrewarmController(err_pool, {"rna": [("rank_unified", object())]})
    err_ctrl.on_publication("rna")
    err_pool.warm_future.set_result("worker-gone")
    assert err_ctrl.prestage_inputs("rank_unified", rna_bindings) is None
    assert err_ctrl.summary()["prestaged_count"] == 0
