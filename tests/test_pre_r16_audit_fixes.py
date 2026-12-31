"""Regression tests for pre-r16 audit hardening (#267, #268, #269)."""

from __future__ import annotations

import gzip
import json
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from magnetar.cloud import (
    RemoteControllerSpec,
    build_remote_controller_startup_script,
    resolve_gcp_candidates,
)
from magnetar.cloud_pipeline import runner as benchmark
from magnetar.cloud_pipeline import worker
from magnetar.dispatch import dispatch_ready
from magnetar.fusion_reconcile import (
    RnaFusionJunction,
    _normalize_caller_peptide,
    parse_pbfusion_breakpoints,
)
from magnetar.placement import (
    PlacementPool,
    PrewarmController,
    PrewarmScopeRegistry,
    QuotaBackpressureError,
    StockoutLedger,
    is_quota_insert_rejection_error,
    open_prewarm_scopes,
)
from magnetar.postprocess import sanitize_sv_vcf_for_varcode
from magnetar.sample_report import build_sample_report, load_vaxrank_ranked_candidates
from magnetar.translocation_recovery import merge_sharded_and_translocation_sv_vcfs
from magnetar.yaml_io import write_yaml


def _make_pool_plan(
    machine: str,
    region: str,
    zone: str,
    *,
    provisioning: str = "flex_start",
    gpu: str = "G4",
    gpu_count: int = 1,
) -> dict:
    return {
        "ok": True,
        "worker": {
            "detached": False,
            "reuse": False,
            "on_finish": "delete",
            "lifetime": {
                "survives_launcher_loss": True,
                "termination_action": "DELETE",
                "worker_lifetime_seconds": 2700,
            },
        },
        "candidates": [
            {
                "provider": "gcp",
                "project": "demo-proj",
                "region": region,
                "zone": zone,
                "machine": machine,
                "gpu": gpu,
                "gpu_count": gpu_count,
                "boot_type": "hyperdisk-balanced",
                "boot_gb": 1000,
                "provisioning": provisioning,
                "worker_lifetime_seconds": 2700,
            }
        ],
    }


def test_quota_insert_rejection_triggers_spillover_and_stockout(tmp_path: Path, monkeypatch):
    """#267: Cloud Quotas v2 QUOTA_EXCEEDED insert failures spill over and mark stockout ledger."""
    from runplz import quota as rp_quota

    quota_err = RuntimeError(
        "HttpError 403: QUOTA_EXCEEDED: Quota 'NVIDIA_RTX_PRO_6000_GPUS' exceeded. Limit: 0.0 in region us-west4."
    )
    hdb_err = RuntimeError("GCE insert failed: Quota 'HDB_TOTAL_GB' exceeded in region us-central1")
    user_err = RuntimeError("ValueError: malformed FASTQ input")

    assert is_quota_insert_rejection_error(quota_err) is True
    assert is_quota_insert_rejection_error(hdb_err) is True
    assert is_quota_insert_rejection_error(user_err) is False

    monkeypatch.setattr(rp_quota, "snapshot", lambda cand, **kw: {"project": cand["project"], "region": cand["region"]})
    monkeypatch.setattr(rp_quota, "assess", lambda cand, snap, pending=(), max_age=60: {"status": "fits", "checks": []})

    ledger = StockoutLedger()
    fn1 = SimpleNamespace(name="g4-us-east1-a", spawn=lambda *a, **kw: "h1")
    fn2 = SimpleNamespace(name="g2-us-east1-b", spawn=lambda *a, **kw: "h2")
    p1 = _make_pool_plan("g4-standard-48", "us-east1", "us-east1-b", provisioning="flex_start", gpu="G4", gpu_count=1)
    p2 = _make_pool_plan("g2-standard-48", "us-east1", "us-east1-b", provisioning="spot", gpu="L4", gpu_count=4)
    pool = PlacementPool(
        [(fn1, p1), (fn2, p2)],
        tmp_path / "placement.jsonl",
        allow_spot=True,
        stockout_ledger=ledger,
    )
    assert pool.spawn("arg") == "h1"
    assert pool.retry_placement(quota_err) is True
    assert ledger.is_stocked_out(p1["candidates"][0]) is True
    assert len(pool.remaining) == 1
    assert pool.remaining[0][0] is fn2
    assert pool.retry_placement(user_err) is False


def test_placement_pool_skips_double_quota_for_live_warm_and_avoids_demoted_fallback(tmp_path: Path, monkeypatch):
    """#267: Live warm workers skip double quota accounting, failed warms skip candidate, demoted never bypass quota."""
    from runplz import quota as rp_quota

    quota_calls: list[dict] = []
    monkeypatch.setattr(rp_quota, "snapshot", lambda cand, **kw: {"project": cand["project"], "region": cand["region"]})

    allow_flag = {"allow": False}

    def _fake_assess(candidate, snapshot, pending=(), max_age=60):
        quota_calls.append(dict(candidate))
        if allow_flag["allow"] == "transient":
            return {"status": "exhausted" if pending else "fits", "checks": []}
        return {"status": "fits" if allow_flag["allow"] else "exhausted", "checks": []}

    monkeypatch.setattr(rp_quota, "assess", _fake_assess)

    spawned: list[str] = []

    class _FakeWarmFn:
        def __init__(self, label: str, workers: list[object]):
            self.label = label
            self.app = SimpleNamespace(worker_pool=SimpleNamespace(_workers=workers))

        def spawn(self, *args, **kwargs):
            spawned.append(self.label)
            return f"handle-{self.label}"

    # 1. Live warm worker skips check_quota so quota isn't double-counted.
    live_fn = _FakeWarmFn("live", workers=[object()])
    plan_live = _make_pool_plan("g4-standard-48", "us-east1", "us-east1-b", provisioning="flex_start")
    pool_live = PlacementPool([(live_fn, plan_live)], tmp_path / "p_live.jsonl")
    pool_live.register_warm_future(live_fn, SimpleNamespace(done=lambda: True, result=lambda: None))
    assert pool_live.spawn("arg") == "handle-live"
    assert spawned == ["live"]
    assert quota_calls == []

    # 2. In-flight warm future that failed with stockout marks ledger and spills cleanly to second candidate.
    allow_flag["allow"] = True
    ledger = StockoutLedger()
    bad_fn = _FakeWarmFn("bad", workers=[object()])
    ok_fn = _FakeWarmFn("ok", workers=[])
    p_bad = _make_pool_plan("g4-standard-48", "us-east1", "us-east1-b", provisioning="flex_start", gpu="G4", gpu_count=1)
    p_ok = _make_pool_plan("g2-standard-48", "us-east1", "us-east1-b", provisioning="spot", gpu="L4", gpu_count=4)
    pool_fail_warm = PlacementPool(
        [(bad_fn, p_bad), (ok_fn, p_ok)],
        tmp_path / "p_fail_warm.jsonl",
        allow_spot=True,
        stockout_ledger=ledger,
    )

    def _boom():
        raise RuntimeError("QUOTA_EXCEEDED: Quota 'G4_GPUS' exceeded in us-east1")

    pool_fail_warm.register_warm_future(bad_fn, SimpleNamespace(done=lambda: True, result=_boom))
    assert pool_fail_warm.spawn("arg") == "handle-ok"
    assert spawned == ["live", "ok"]
    assert ledger.is_stocked_out(p_bad["candidates"][0]) is True

    # 3. When candidate A is transiently quota-blocked and candidate B is stockout-blacklisted, raise QuotaBackpressureError.
    allow_flag["allow"] = "transient"
    ledger2 = StockoutLedger()
    p_q = _make_pool_plan("g4-standard-48", "us-east1", "us-east1-b", provisioning="flex_start", gpu="G4", gpu_count=1)
    p_s = _make_pool_plan("g2-standard-48", "us-east1", "us-east1-b", provisioning="spot", gpu="L4", gpu_count=4)
    ledger2.mark_stockout(p_s["candidates"][0])

    class _PendingRes:
        def pending(self):
            return {"sib": {"metric": "L4"}}

        def reserve(self, candidate, snapshot, max_age=60):
            return {"status": "exhausted", "checks": []}

    pool_bp = PlacementPool(
        [(_FakeWarmFn("q", []), p_q), (_FakeWarmFn("s", []), p_s)],
        tmp_path / "p_bp.jsonl",
        allow_spot=True,
        stockout_ledger=ledger2,
        reservations=_PendingRes(),
    )
    with pytest.raises(QuotaBackpressureError):
        pool_bp.spawn("arg")


def test_prewarm_scope_registry_closes_completed_stage_immediately_and_waits_for_four_of_six_shards():
    """#267: Completed one-shot stage pools tear down immediately; 6-shard rank_unified waits for 4 of 6 shards."""
    warmed: list[str] = []

    class _FakePool:
        def __init__(self, label: str):
            self.label = label
            self.expired = False

        def warm(self, fn):
            warmed.append(f"{self.label}:{fn.name}")
            return SimpleNamespace(done=lambda: True, result=lambda: None)

    class _FakeApp:
        def __init__(self, label: str):
            self.label = label
            self.worker_pool = None
            self.closed = 0

        def reuse_workers(self, **limits):
            app = self

            class _Ctx:
                def __enter__(self):
                    app.worker_pool = _FakePool(app.label)
                    return app.worker_pool

                def __exit__(self, *exc):
                    app.worker_pool = None
                    app.closed += 1

            return _Ctx()

    shard_apps = [_FakeApp(f"s{i}") for i in range(6)]
    rank_app = _FakeApp("rank")
    stages = {
        "normal": {"depends_on": []},
        "tumor": {"depends_on": []},
        "rna": {"depends_on": []},
    }
    functions: dict[str, object] = {}
    for i, app in enumerate(shard_apps):
        sid = f"call_phase_shard_{i:02d}"
        stages[sid] = {"depends_on": ["normal", "tumor"]}
        functions[sid] = SimpleNamespace(name=sid, app=app)
    stages["rank_unified"] = {"depends_on": [*[f"call_phase_shard_{i:02d}" for i in range(6)], "rna"]}
    functions["rank_unified"] = SimpleNamespace(name="rank_unified", app=rank_app)

    stack, statuses = open_prewarm_scopes(functions, idle_seconds=300)
    assert isinstance(stack, PrewarmScopeRegistry)
    with stack:
        assert all(v == "active" for v in statuses.values())
        ctrl = benchmark.build_cloud_prewarm_controller(
            None, stages, functions, scope_registry=stack,
        )
        assert isinstance(ctrl, PrewarmController)

        # RNA + first 5 of 6 shards must NOT warm rank_unified yet while the 6th shard lags.
        assert ctrl.on_publication("rna") == []
        for i in range(5):
            assert ctrl.on_publication(f"call_phase_shard_{i:02d}") == []
        assert "rank:rank_unified" not in warmed

        # When the 6th shard enters its final severus_and_cn tail step, rank_unified prewarms!
        started = ctrl.on_task_event("call_phase_shard_05", kind="admit", task="severus_and_cn")
        assert [s for s, _ in started] == ["rank_unified"]
        assert "rank:rank_unified" in warmed

        # Closing shard_00 via registry tears down ONLY shard_00 immediately.
        assert stack.close_stage("call_phase_shard_00") is True
        assert shard_apps[0].closed == 1 and shard_apps[0].worker_pool is None
        assert shard_apps[1].closed == 0 and shard_apps[1].worker_pool is not None

        # on_failure retires unused warm stages immediately.
        ctrl.on_failure("call_phase_shard_04")
        assert rank_app.closed == 1 and rank_app.worker_pool is None

    # Exiting the registry closes all remaining stage scopes cleanly.
    assert all(app.closed == 1 and app.worker_pool is None for app in shard_apps)


def test_dispatch_ready_invokes_on_stage_done_for_completed_stage():
    """#267: dispatch_ready invokes on_stage_done immediately on non-scatter completion."""
    done_events: list[tuple[str, object, bool]] = []

    class _Handle:
        def done(self):
            return True

        def result(self):
            return {"ok": True}

    class _Fn:
        def spawn(self, *args):
            return _Handle()

    stages = {"a": {"depends_on": []}, "b": {"depends_on": ["a"]}}
    functions = {"a": _Fn(), "b": _Fn()}
    dispatch_ready(
        stages,
        functions,
        cleanup=lambda k: None,
        on_stage_done=lambda key, shard, ok=True: done_events.append((key, shard, ok)),
    )
    assert done_events == [("a", None, True), ("b", None, True)]


def test_ultra_rank_unified_prefers_single_g4_and_controller_trap_and_prebake_contract():
    """#267: Ultra rank_unified selects 1x G4 (g4-standard-48), startup script traps EXIT, prebake persists mmap caches."""
    args = SimpleNamespace(
        region="us-east1",
        zone="us-east1-b",
        project="proj",
        network="net",
        subnet="sub",
        remote_subnet="",
        service_account="sa@proj.iam.gserviceaccount.com",
        spot=True,
        allow_remote=True,
        remote_regions="",
        preferred_gpu="G4",
        pipeline_profile="ultra",
        gpu_align=False,
        g4_provisioning="flex_start",
        h100_provisioning="flex_start",
        internal_ssh=True,
        colocate_dna_region=False,
    )
    prof = benchmark.fast_stage_profile("rank_unified", preferred_gpu="G4", pipeline_profile="ultra")
    assert prof.desired_memory_gb == 128
    cands, _ = resolve_gcp_candidates(
        prof,
        benchmark.gcp_sites_for_stage("rank_unified", args),
        max_per_family=benchmark.stage_max_per_family("rank_unified", "ultra"),
    )
    g4_names = [c.offering.name for c in cands if c.offering.name.startswith("g4-")]
    assert g4_names and g4_names[0] == "g4-standard-48"
    l4_names = [c.offering.name for c in cands if c.offering.name.startswith("g2-")]
    assert l4_names and l4_names[0] == "g2-standard-32"

    startup = build_remote_controller_startup_script(
        RemoteControllerSpec(
            project="demo-proj",
            zone="us-east1-b",
            workflow_command="python -m magnetar.cloud_pipeline.runner",
            gcs_console_uri="gs://b/run1/console",
            gcs_log_uri="gs://b/run1/controller.log",
            delete_on_finish=True,
        ),
        instance_name="magnetar-ctrl-test",
    )
    assert "trap _controller_cleanup EXIT" in startup
    assert "budget.json" in startup
    assert "compute instances delete" in startup

    prebake_txt = (Path(__file__).resolve().parents[1] / "magnetar" / "cloud_pipeline" / "prebake.sh").read_text(encoding="utf-8")
    assert "prebake_reference_proteome" in prebake_txt
    assert "ReferenceProteome.from_genome" not in prebake_txt


def test_pbfusion_parser_uses_score_column_and_rejects_noncanonical_peptides(tmp_path: Path):
    """#268: pbfusion score column drives confidence, artifact classes demote, and 'X' peptides are rejected."""
    bed = tmp_path / "pbfusion.breakpoints.groups.bed"
    bed.write_text(
        "#chr1\tstart1\tend1\tchr2\tstart2\tend2\tid\tscore\tstrand1\tstrand2\tinfo\textra\n"
        "chr1\t1000\t1010\tchr2\t2000\t2010\tBP1\tHIGH\t+\t+\tRC=12;GN=GENEA,GENEB;CL=Readthrough\tGI=ENSG000001,ENSG000002;MI=0.95\n"
        "chr3\t3000\t3010\tchr4\t4000\t4010\tBP2\tMEDIUM\t+\t-\tRC=8;GN=GENEC,GENED;CL=GeneFusion\tGI=ENSG000003,ENSG000004;MI=0.80\n",
        encoding="utf-8",
    )
    calls = parse_pbfusion_breakpoints(bed)
    assert len(calls) == 2
    by_id = {c.fusion_id: c for c in calls}
    # Artifact class Readthrough is demoted from HIGH -> low instead of leaking CL into confidence.
    assert by_id["BP1"].confidence == "low"
    assert by_id["BP1"].gene_id1 == "ENSG000001" and by_id["BP1"].gene_id2 == "ENSG000002"
    # Genuine GeneFusion keeps medium score from column 8 and parses GI from column 12 EXTRA.
    assert by_id["BP2"].confidence == "medium"
    assert by_id["BP2"].gene_id1 == "ENSG000003" and by_id["BP2"].gene_id2 == "ENSG000004"

    j_ok = RnaFusionJunction("F1", "arriba", "G1", "G2", "chr1", 100, "+", "chr2", 200, "+", peptide_sequence="MKTLLVFG|KLPQRSTVW")
    j_x = RnaFusionJunction("F2", "arriba", "G1", "G2", "chr1", 100, "+", "chr2", 200, "+", peptide_sequence="MKTLLVXG|KLPQRSTVW")
    pep_ok, reason_ok = _normalize_caller_peptide(j_ok)
    pep_x, reason_x = _normalize_caller_peptide(j_x)
    assert pep_ok is not None and pep_ok.peptide_sequence == "MKTLLVFG|KLPQRSTVW" and reason_ok == ""
    assert pep_x is None and reason_x == "non_canonical_amino_acids"


def test_sanitize_sv_vcf_preserves_insseq_for_varcode(tmp_path: Path):
    """#268: Severus REF=N insertions retain full alt sequence via INFO/INSSEQ alongside MAGNETAR_ORIG_ALT."""
    src = tmp_path / "in.vcf.gz"
    dst = tmp_path / "out.vcf.gz"
    vcf_text = (
        "##fileformat=VCFv4.2\n"
        '##INFO=<ID=SVTYPE,Number=1,Type=String,Description="SV type">\n'
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n"
        "chr7\t1000\tsv_ins1\tN\tACGTACGTACGT\t50\tPASS\tSVTYPE=INS;SVLEN=12\n"
        "chr7\t2000\tsv_del1\tACGT\tA\t50\tPASS\tSVTYPE=DEL;SVLEN=-3\n"
    )
    with gzip.open(src, "wt", encoding="utf-8") as fh:
        fh.write(vcf_text)

    out_path, rewritten, total = sanitize_sv_vcf_for_varcode(src, dst)
    assert out_path == dst
    assert total == 2
    assert rewritten == 1
    with gzip.open(dst, "rt", encoding="utf-8") as fh:
        lines = fh.read().splitlines()
    assert any(line.startswith("##INFO=<ID=INSSEQ,") for line in lines)
    data_lines = [line for line in lines if not line.startswith("#")]
    ins_cols = data_lines[0].split("\t")
    assert ins_cols[4] == "<INS>"
    assert "INSSEQ=ACGTACGTACGT" in ins_cols[7]
    assert "MAGNETAR_ORIG_ALT=ACGTACGTACGT" in ins_cols[7]
    del_cols = data_lines[1].split("\t")
    assert del_cols[4] == "A"


def test_evaluate_colo829_audit_validates_hla_loh_report_and_strict_sleuth_gates(tmp_path: Path):
    """#268, #272: Explicit LOH masking fields + strict Sleuth allowlist (sample_swap passed + SKCM confirmed)."""
    report_path = tmp_path / "tumor_board_report.yaml"
    report_doc = {
        "vaxrank_version": "3.161.0",
        "candidate_count": 2,
        "mhc_allele_status": {
            "masked_alleles": ["HLA-B*08:01", "HLA-C*07:01"],
            "loss_of_mhc": {"lost_alleles": ["HLA-B*08:01", "HLA-C*07:01"]},
        },
        "candidates": [
            {
                "tumor_evolution_and_mhc": {
                    "active_mhc_alleles": ["HLA-A*01:01", "HLA-B*40:02"],
                    "masked_mhc_alleles": ["HLA-B*08:01", "HLA-C*07:01"],
                },
                "immunogenicity_and_geometry": {
                    "best_allele": "HLA-A*01:01",
                    "top_epitopes": [
                        {
                            "sequence": "AALAEAATL",
                            "best_allele": "HLA-A*01:01",
                            "score": 1.6,
                            "masked": False,
                            "mask_reason": None,
                            "active_alleles": ["HLA-A*01:01"],
                            "masked_alleles": [],
                        },
                        {
                            "sequence": "BBBBBBBBB",
                            "best_allele": "HLA-B*40:02",
                            "score": 1.1,
                            "masked": False,
                            "mask_reason": None,
                            "active_alleles": ["HLA-B*40:02"],
                            "masked_alleles": [],
                        },
                    ],
                },
            }
        ],
    }
    write_yaml(report_doc, report_path)
    parsed = worker.audit_vaxrank_report(report_path)
    assert parsed["masked_alleles"] == ["HLA-B*08:01", "HLA-C*07:01"]
    assert parsed["active_alleles"] == ["HLA-A*01:01", "HLA-B*40:02"]
    assert parsed["explicit_mask_fields_present"] is True

    valid_sleuth_checks = {
        "rna_expression": {"status": "passed", "inferred_cancer_type": "SKCM"},
        "sample_swap": {"status": "passed", "pairs": 1},
        "somatic_drivers": {"status": "passed", "variants": 500},
    }
    base_audit = {
        "vaxrank/ranked.csv": {"rows": 100},
        "vaxrank/isovar.csv": {"rows": 200},
        "vaxrank/epitopes.tsv": {"rows": 500},
        "final": "PASS",
        "sleuth_checks": valid_sleuth_checks,
        "sleuth_findings": [],
    }
    loh_excl = ("HLA-B*08:01", "HLA-C*07:01")

    # Missing allele provenance when LOH alleles are required MUST fail!
    no_prov = worker.evaluate_ranking_audit(dict(base_audit), expected_cancer_type="SKCM", loh_excluded_alleles=loh_excl)
    assert no_prov["passed"] is False
    assert "loh_excluded_alleles_absent:vaxrank/ranked.csv" in no_prov["failed_gates"]

    # Valid vaxrank/tumor_board_report.yaml + verified Sleuth passes!
    good_gate = worker.evaluate_ranking_audit(
        {**base_audit, "vaxrank/tumor_board_report.yaml": parsed},
        expected_cancer_type="SKCM",
        loh_excluded_alleles=loh_excl,
    )
    assert good_gate["passed"] is True

    # Skipped sample_swap MUST fail strict sleuth_qc gate!
    skipped_swap = {
        **base_audit,
        "vaxrank/tumor_board_report.yaml": parsed,
        "sleuth_checks": {**valid_sleuth_checks, "sample_swap": {"status": "skipped"}},
    }
    skipped_gate = worker.evaluate_ranking_audit(skipped_swap, expected_cancer_type="SKCM", loh_excluded_alleles=loh_excl)
    assert skipped_gate["passed"] is False
    assert "sleuth_qc" in skipped_gate["failed_gates"]

    # Missing/wrong inferred cancer type MUST fail strict sleuth_qc gate!
    wrong_ct = {
        **base_audit,
        "vaxrank/tumor_board_report.yaml": parsed,
        "sleuth_checks": {
            **valid_sleuth_checks,
            "rna_expression": {"status": "passed", "inferred_cancer_type": "LUAD"},
        },
    }
    assert worker.evaluate_ranking_audit(wrong_ct, expected_cancer_type="SKCM", loh_excluded_alleles=loh_excl)["passed"] is False

    # Missing verdict (None) MUST fail strict sleuth_qc gate!
    assert (
        worker.evaluate_ranking_audit(
            {**base_audit, "vaxrank/tumor_board_report.yaml": parsed, "final": None},
            expected_cancer_type="SKCM",
            loh_excluded_alleles=loh_excl,
        )["passed"]
        is False
    )

    # Leaked excluded allele in tumor_board_report.yaml fails!
    leaked_report = {**parsed, "active_alleles": ["HLA-A*01:01", "HLA-B*08:01"], "observed_alleles": ["HLA-A*01:01", "HLA-B*08:01"]}
    leaked_gate = worker.evaluate_ranking_audit(
        {**base_audit, "vaxrank/tumor_board_report.yaml": leaked_report},
        expected_cancer_type="SKCM",
        loh_excluded_alleles=loh_excl,
    )
    assert leaked_gate["passed"] is False
    assert "loh_excluded_alleles_absent:vaxrank/ranked.csv" in leaked_gate["failed_gates"]

    # Incomplete masking in tumor_board_report.yaml fails!
    partial_mask = {**parsed, "masked_alleles": ["HLA-B*08:01"]}
    partial_gate = worker.evaluate_ranking_audit(
        {**base_audit, "vaxrank/tumor_board_report.yaml": partial_mask},
        expected_cancer_type="SKCM",
        loh_excluded_alleles=loh_excl,
    )
    assert partial_gate["passed"] is False


def test_sample_report_skips_unavailable_cn_badge_and_maps_vaxrank_3160_source_kind(tmp_path: Path):
    """#268: Unavailable CN omits fake 0.0% | 2.00n badge; Vaxrank 3.160 source_kind maps cleanly."""
    sample_rep = build_sample_report(
        patient_id="COLO829",
        specimen_id="COLO829",
        genome_build="GRCh38",
        cancer_type="SKCM",
        tumor_profile={"copy_number": {"status": "unavailable"}, "hla_apm": {"loh_alleles": ["HLA-B*08:01"]}},
    )
    labels = [b.label for b in sample_rep.badges]
    assert "DNA Purity & Ploidy" not in labels
    assert "HLA-LOH & APM" in labels

    ranked_csv = tmp_path / "ranked.csv"
    ranked_csv.write_text(
        "source_rank,source_kind,source_id,gene,amino_acids,combined_score\n"
        "1,mutation,chr7:140753336 A>T,BRAF,LATEKSRWSG,0.95\n"
        "2,fusion,BRAF::AGK,BRAF::AGK,MKTVFLPQRS,0.88\n"
        "3,structural_variant,chr1:1000-2000_DEL,GENE1,ACDEFGHIKL,0.72\n",
        encoding="utf-8",
    )
    cands = load_vaxrank_ranked_candidates(ranked_csv)
    assert [(c.rank, c.antigen_class) for c in cands] == [(1, "SNV"), (2, "Fusion"), (3, "SV")]


@pytest.mark.skipif(not shutil.which("samtools"), reason="requires samtools")
def test_probe_canary_handles_boolean_prebaked_flag_and_sidecar_bed_preserves_header_order(tmp_path: Path, monkeypatch):
    """#269: Boolean prebaked_dir never crashes Path(True); sidecar BED keeps BAM header order and merges <=1kb gaps."""
    monkeypatch.delenv("MAGNETAR_PREBAKED_DIR", raising=False)
    out = tmp_path / "probe_out"
    out.mkdir()
    report = worker.run_worker_probe_canary(
        out,
        inputs={},
        config={},
        required_tools=("samtools",),
        prebaked_dir=True,
    )
    assert report["ok"] is True
    assert report["prebaked_checks"] == {}

    sam = tmp_path / "sidecar.sam"
    bam = tmp_path / "sidecar.bam"
    # Header puts chr10 BEFORE chr2 to verify header order is preserved (not lexicographic).
    # Two reads on chr2 separated by 500 bp after padding must merge into one interval (gap <= 1000 bp).
    sam.write_text(
        "@HD\tVN:1.6\tSO:coordinate\n"
        "@SQ\tSN:chr10\tLN:1000000\n"
        "@SQ\tSN:chr2\tLN:1000000\n"
        "r1\t0\tchr10\t50000\t60\t100M\t*\t0\t0\t" + ("A" * 100) + "\t" + ("I" * 100) + "\n"
        "r2\t0\tchr2\t50000\t60\t100M\t*\t0\t0\t" + ("A" * 100) + "\t" + ("I" * 100) + "\n"
        "r3\t0\tchr2\t50700\t60\t100M\t*\t0\t0\t" + ("A" * 100) + "\t" + ("I" * 100) + "\n",
        encoding="utf-8",
    )
    subprocess.run(["samtools", "view", "-bS", str(sam), "-o", str(bam)], check=True)
    bed = tmp_path / "windows.bed"
    n_win = worker.build_sidecar_phasing_windows_bed(bam, bed, pad_bp=100, merge_gap_bp=1000, threads=1)
    assert n_win == 2
    rows = [line.split("\t") for line in bed.read_text(encoding="utf-8").splitlines()]
    assert [r[0] for r in rows] == ["chr10", "chr2"]
    assert int(rows[1][1]) == 49899 and int(rows[1][2]) == 50899


def test_asymmetric_bnd_filter_dropped_cleanly_while_corrupt_orphan_raises(tmp_path: Path):
    """#269: Asymmetric-FILTER BND orphans are dropped cleanly; genuinely missing mates still raise."""
    hdr = (
        "##fileformat=VCFv4.2\n"
        '##INFO=<ID=SVTYPE,Number=1,Type=String,Description="SV type">\n'
        '##INFO=<ID=MATEID,Number=1,Type=String,Description="Mate ID">\n'
        '##FILTER=<ID=LowQual,Description="Low quality">\n'
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n"
    )
    shard_vcf = tmp_path / "shard0.vcf"
    shard_vcf.write_text(
        hdr + "chr1\t1000\tsv_del_1\tA\t<DEL>\t60\tPASS\tSVTYPE=DEL\n",
        encoding="utf-8",
    )

    # Case 1: BND_A is PASS, reciprocal BND_B exists in transloc_vcf with FILTER=LowQual -> clean drop!
    asym_vcf = tmp_path / "transloc_asym.vcf"
    asym_vcf.write_text(
        hdr
        + "chr1\t5000\tBND_A\tA\tA[chr2:8000[\t60\tPASS\tSVTYPE=BND;MATEID=BND_B\n"
        + "chr2\t8000\tBND_B\tC\t]chr1:5000]C\t10\tLowQual\tSVTYPE=BND;MATEID=BND_A\n"
        + "chr1\t9000\tBND_OK1\tG\tG[chr3:4000[\t60\tPASS\tSVTYPE=BND;MATEID=BND_OK2\n"
        + "chr3\t4000\tBND_OK2\tT\t]chr1:9000]T\t60\tPASS\tSVTYPE=BND;MATEID=BND_OK1\n",
        encoding="utf-8",
    )
    out_ok = tmp_path / "merged_ok.vcf"
    stats = merge_sharded_and_translocation_sv_vcfs(
        [shard_vcf],
        asym_vcf,
        out_ok,
        shard_chrom_map={"s0": ("chr1",), "s1": ("chr2",), "s2": ("chr3",)},
    )
    assert stats["dropped_asymmetric_bnd_filter"] == 1
    assert stats["cross_shard_bnd_records"] == 2
    merged_ids = [
        line.split("\t")[2]
        for line in out_ok.read_text(encoding="utf-8").splitlines()
        if line and not line.startswith("#")
    ]
    assert not any(vid.endswith("BND_A") for vid in merged_ids)
    assert any(vid.endswith("sv_del_1") for vid in merged_ids)
    assert any(vid.endswith("BND_OK1") for vid in merged_ids)
    assert any(vid.endswith("BND_OK2") for vid in merged_ids)

    # Case 2: BND_ORPHAN has NO mate anywhere in transloc_vcf -> must still fail loudly!
    corrupt_vcf = tmp_path / "transloc_corrupt.vcf"
    corrupt_vcf.write_text(
        hdr + "chr1\t5000\tBND_ORPHAN\tA\tA[chr2:8000[\t60\tPASS\tSVTYPE=BND;MATEID=BND_MISSING\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="orphan/non-reciprocal BND mate"):
        merge_sharded_and_translocation_sv_vcfs(
            [shard_vcf],
            corrupt_vcf,
            tmp_path / "merged_fail.vcf",
            shard_chrom_map={"s0": ("chr1",), "s1": ("chr2",)},
        )


def test_audit_vaxrank_report_uses_explicit_masked_fields_not_zero_score_heuristics(tmp_path: Path):
    """#272: Audit-retained masked LOH epitopes pass ONLY via explicit masked=True + mask_reason,
    never by score == 0.0 inference; positive-score leaks or missing mask_reason fail loudly."""
    report_path = tmp_path / "hla_loh_report.yaml"
    write_yaml(
        {
            "vaxrank_version": "3.161.0",
            "candidate_count": 1,
            "mhc_allele_status": {
                "masked_alleles": ["HLA-B*08:01", "HLA-C*07:01"],
                "loss_of_mhc": {"lost_alleles": ["HLA-B*08:01", "HLA-C*07:01"]},
            },
            "candidates": [
                {
                    "target_epitope_score": 1.8,
                    "tumor_evolution_and_mhc": {
                        "active_mhc_alleles": ["HLA-C*03:04"],
                        "masked_mhc_alleles": ["HLA-B*08:01", "HLA-C*07:01"],
                    },
                    "immunogenicity_and_geometry": {
                        "best_allele": "HLA-C*03:04",
                        "top_epitopes": [
                            {
                                "sequence": "AALAEAATL",
                                "best_allele": "HLA-C*03:04",
                                "score": 1.6,
                                "masked": False,
                                "mask_reason": None,
                                "active_alleles": ["HLA-C*03:04"],
                                "masked_alleles": [],
                            },
                            {
                                "sequence": "RRSPTAPTPPL",
                                "best_allele": "HLA-C*07:01",
                                "score": 0.0,
                                "masked": True,
                                "mask_reason": "dna_loh",
                                "active_alleles": [],
                                "masked_alleles": ["HLA-C*07:01"],
                            },
                            {
                                "sequence": "LLESGGREDLTY",
                                "best_allele": "HLA-B*08:01",
                                "score": 0.0,
                                "masked": True,
                                "mask_reason": "dna_loh",
                                "active_alleles": [],
                                "masked_alleles": ["HLA-B*08:01"],
                            },
                        ],
                    },
                }
            ],
        },
        report_path,
    )
    parsed = worker.audit_vaxrank_report(report_path)
    assert parsed["active_alleles"] == ["HLA-C*03:04"]
    assert parsed["masked_epitope_count"] == 2
    assert parsed["missing_mask_reason_count"] == 0
    assert parsed["masked_positive_score_leaks"] == []
    assert parsed["unmasked_excluded_allele_leaks"] == []

    base_audit = {
        "vaxrank/ranked.csv": {"rows": 100},
        "vaxrank/isovar.csv": {"rows": 200},
        "vaxrank/epitopes.tsv": {"rows": 500},
        "vaxrank/tumor_board_report.yaml": parsed,
        "final": "PASS",
        "sleuth_checks": {
            "rna_expression": {"status": "passed", "inferred_cancer_type": "SKCM"},
            "sample_swap": {"status": "passed", "pairs": 1},
            "somatic_drivers": {"status": "passed", "variants": 100},
        },
        "sleuth_findings": [],
    }
    loh_excl = ("HLA-B*08:01", "HLA-C*07:01")
    assert worker.evaluate_ranking_audit(base_audit, expected_cancer_type="SKCM", loh_excluded_alleles=loh_excl)["passed"] is True

    # Score == 0.0 WITHOUT explicit masked=True MUST fail (no brittle score == 0.0 inference!).
    unmarked_path = tmp_path / "hla_loh_unmarked_zero.yaml"
    write_yaml(
        {
            "candidate_count": 1,
            "mhc_allele_status": {"masked_alleles": ["HLA-B*08:01", "HLA-C*07:01"]},
            "candidates": [
                {
                    "immunogenicity_and_geometry": {
                        "best_allele": "HLA-A*01:01",
                        "top_epitopes": [{"sequence": "BADPEP", "best_allele": "HLA-B*08:01", "score": 0.0}],
                    }
                }
            ],
        },
        unmarked_path,
    )
    unmarked = worker.audit_vaxrank_report(unmarked_path)
    assert (
        worker.evaluate_ranking_audit(
            {**base_audit, "vaxrank/tumor_board_report.yaml": unmarked},
            expected_cancer_type="SKCM",
            loh_excluded_alleles=loh_excl,
        )["passed"]
        is False
    )

    # A masked allele with positive score MUST still be caught as a leak.
    leaked_path = tmp_path / "hla_loh_leaked.yaml"
    write_yaml(
        {
            "candidate_count": 1,
            "mhc_allele_status": {"masked_alleles": ["HLA-B*08:01", "HLA-C*07:01"]},
            "candidates": [
                {
                    "target_epitope_score": 1.0,
                    "immunogenicity_and_geometry": {
                        "best_allele": "HLA-A*01:01",
                        "top_epitopes": [
                            {
                                "sequence": "BADPEP",
                                "best_allele": "HLA-B*08:01",
                                "score": 0.4,
                                "masked": True,
                                "mask_reason": "dna_loh",
                                "masked_alleles": ["HLA-B*08:01"],
                            }
                        ],
                    },
                }
            ],
        },
        leaked_path,
    )
    leaked = worker.audit_vaxrank_report(leaked_path)
    assert leaked["masked_positive_score_leaks"] == ["HLA-B*08:01"]
    assert (
        worker.evaluate_ranking_audit(
            {**base_audit, "vaxrank/tumor_board_report.yaml": leaked},
            expected_cancer_type="SKCM",
            loh_excluded_alleles=loh_excl,
        )["passed"]
        is False
    )


def test_scheduler_auto_profile_and_ranked_csv_explicit_mhc_columns():
    """#272: Scheduler selects balanced 6-shard ultra DAG automatically; audit_table reads explicit MHC columns."""
    import io

    assert benchmark.resolve_execution_profile("auto") == ("ultra", 6)
    assert benchmark.resolve_execution_profile("auto", somatic_shards=4) == ("ultra", 4)
    assert benchmark.resolve_execution_profile("auto", mode="fixture") == ("legacy", 1)
    assert benchmark.resolve_execution_profile("legacy") == ("legacy", 1)
    with pytest.raises(ValueError, match="somatic-shards"):
        benchmark.resolve_execution_profile("legacy", somatic_shards=6)

    ranked_csv = io.StringIO(
        "amino_acids,active_mhc_alleles,masked_mhc_alleles\n"
        "XSYNTHPEPTIDEX,HLA-A*01:01;HLA-B*40:02,HLA-B*08:01;HLA-C*07:01\n"
    )
    tbl = worker.audit_table(ranked_csv, "ranked.csv")
    assert tbl["observed_alleles"] == ["HLA-A*01:01", "HLA-B*40:02"]
    assert tbl["masked_alleles"] == ["HLA-B*08:01", "HLA-C*07:01"]


def test_build_rna_fingerprint_vcf_prioritizes_hom_alt_and_preserves_fai_order(tmp_path: Path, monkeypatch):
    """#272: RNA donor fingerprinting prioritizes 1/1 germline SNPs and sorts targets by .fai contig order."""
    normal_vcf = tmp_path / "coding-normal.vcf"
    normal_vcf.write_text(
        "##fileformat=VCFv4.2\n"
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tNORMAL\n"
        "chr10\t500\t.\tA\tG\t60\tPASS\t.\tGT\t1/1\n"
        "chr2\t300\t.\tC\tT\t60\tPASS\t.\tGT\t1/1\n"
        "chr2\t400\t.\tG\tA\t60\tPASS\t.\tGT\t0/1\n"
        "chr2\t450\t.\tAT\tA\t60\tPASS\t.\tGT\t1/1\n",
        encoding="utf-8",
    )
    ref_fa = tmp_path / "ref.fa"
    ref_fa.write_text(">chr2\nACGT\n>chr10\nACGT\n", encoding="utf-8")
    (tmp_path / "ref.fa.fai").write_text("chr2\t4\t6\t4\t5\nchr10\t4\t18\t4\t5\n", encoding="utf-8")
    rna_bam = tmp_path / "rna.bam"
    rna_bam.write_bytes(b"BAM")

    captured_cmds: list[list[str]] = []

    class _FakeProc:
        def __init__(self, cmd, **kw):
            captured_cmds.append([str(c) for c in cmd])
            self.stdout = SimpleNamespace(close=lambda: None)

        def wait(self):
            return 0

    monkeypatch.setattr(worker, "run", lambda *a, **k: captured_cmds.append([str(x) for x in a]))
    monkeypatch.setattr(worker.subprocess, "Popen", _FakeProc)
    monkeypatch.setattr(worker.subprocess, "check_output", lambda *a, **k: "2\n")

    out_vcf = tmp_path / "fp" / "rna-fingerprint.vcf.gz"
    scratch_dir = tmp_path / "fp_scratch"
    info = worker.build_rna_fingerprint_vcf(
        normal_vcf, rna_bam, ref_fa, out_vcf, max_sites=2, scratch_dir=scratch_dir,
    )
    assert info["selected_sites"] == 2
    assert info["hom_alt_sites"] == 2
    assert info["called_rna_sites"] == 2
    # Scratch targets stay out of out_vcf.parent (no GCS publication pollution!) and match .fai order.
    assert not (out_vcf.parent / "rna_fp_targets.tsv").exists()
    tsv_lines = (scratch_dir / "rna_fp_targets.tsv").read_text(encoding="utf-8").splitlines()
    assert tsv_lines == ["chr2\t300\tC,T", "chr10\t500\tA,G"]
    assert any("-C" in c and "alleles" in c for c in captured_cmds)
    mpileup_calls = [c for c in captured_cmds if "mpileup" in c]
    assert mpileup_calls and "-B" in mpileup_calls[0] and "-I" in mpileup_calls[0]
    assert "--max-BQ" in mpileup_calls[0] and "30" in mpileup_calls[0]


def test_translate_fusion_junction_trims_wt_flanks_but_keeps_frameshift_tail(tmp_path: Path):
    """Long 5' (and in-frame 3') wild-type fusion flanks are trimmed to flank_aa while
    out-of-frame fusions keep the full novel frameshift tail."""
    from magnetar.fusion_reconcile import (
        IndexedFastaReader,
        RnaFusionJunction,
        TranscriptModel,
        translate_fusion_junction,
    )

    # 80 codons of 5' partner (ATG + 79x GCT -> M + 79x A) and 90 codons of 3' partner (89x GAA -> E + TAA stop).
    seq1 = "ATG" + ("GCT" * 79)  # 240 bp = 80 aa
    seq2_inframe = ("GAA" * 89) + "TAA"  # 270 bp = 89 aa + *
    # Out-of-frame: shift by 1 bp -> 'C' + ("CTT" * 75) -> C + 75x L + TGA stop = 76 novel aa!
    seq2_oof = "A" + ("CTT" * 75) + "TGA"

    fa = tmp_path / "ref.fa"
    fa.write_text(f">chr1\n{seq1}\n>chr2\n{seq2_inframe}\n>chr3\n{seq2_oof}\n", encoding="utf-8")
    # Build minimal .fai index
    off1 = len(">chr1\n")
    off2 = off1 + len(seq1) + 1 + len(">chr2\n")
    off3 = off2 + len(seq2_inframe) + 1 + len(">chr3\n")
    (tmp_path / "ref.fa.fai").write_text(
        f"chr1\t{len(seq1)}\t{off1}\t{len(seq1)}\t{len(seq1) + 1}\n"
        f"chr2\t{len(seq2_inframe)}\t{off2}\t{len(seq2_inframe)}\t{len(seq2_inframe) + 1}\n"
        f"chr3\t{len(seq2_oof)}\t{off3}\t{len(seq2_oof)}\t{len(seq2_oof) + 1}\n",
        encoding="utf-8",
    )

    txs = [
        TranscriptModel(
            transcript_id="ENST1",
            gene_id="ENSG1",
            gene_name="GENE1",
            chrom="chr1",
            strand="+",
            cds_exons=((1, len(seq1), 0),),
            exons=((1, len(seq1)),),
        ),
        TranscriptModel(
            transcript_id="ENST2",
            gene_id="ENSG2",
            gene_name="GENE2",
            chrom="chr2",
            strand="+",
            cds_exons=((1, len(seq2_inframe), 0),),
            exons=((1, len(seq2_inframe)),),
        ),
        TranscriptModel(
            transcript_id="ENST3",
            gene_id="ENSG3",
            gene_name="GENE3",
            chrom="chr3",
            strand="+",
            cds_exons=((1, len(seq2_oof), 0),),
            exons=((1, len(seq2_oof)),),
        ),
    ]
    reader = IndexedFastaReader(fa)

    # In-frame fusion: both 5' (80 aa) and 3' (89 aa) WT flanks trimmed to 50 aa each!
    inframe_j = RnaFusionJunction(
        fusion_id="f_in",
        caller="pbfusion",
        gene1="GENE1",
        gene2="GENE2",
        chrom1="chr1",
        pos1=len(seq1),
        strand1="+",
        chrom2="chr2",
        pos2=1,
        strand2="+",
    )
    res_in, err_in = translate_fusion_junction(inframe_j, txs, reader, flank_aa=50)
    assert err_in == "" and res_in is not None
    assert res_in.reading_frame == "in-frame"
    assert res_in.junction_position == 50
    left_in, right_in = res_in.peptide_sequence.split("|")
    assert len(left_in) == 50 and len(right_in) == 50
    assert not right_in.endswith("*")
    assert res_in.source_protein_completeness == "partial"

    # Out-of-frame fusion (pos2=2 skips 1 bp -> phase mismatch): 5' trimmed to 50 aa,
    # full 75-aa novel frameshift tail preserved through stop codon!
    oof_j = RnaFusionJunction(
        fusion_id="f_oof",
        caller="pbfusion",
        gene1="GENE1",
        gene2="GENE3",
        chrom1="chr1",
        pos1=len(seq1),
        strand1="+",
        chrom2="chr3",
        pos2=2,
        strand2="+",
    )
    res_oof, err_oof = translate_fusion_junction(oof_j, txs, reader, flank_aa=50)
    assert err_oof == "" and res_oof is not None
    assert res_oof.reading_frame == "out-of-frame"
    assert res_oof.junction_position == 50
    left_oof, right_oof = res_oof.peptide_sequence.split("|")
    assert len(left_oof) == 50
    assert right_oof == ("L" * 75) + "*"
    assert res_oof.source_protein_completeness == "partial"

    # flank_aa=None preserves full untruncated protein.
    res_full, _ = translate_fusion_junction(inframe_j, txs, reader, flank_aa=None)
    assert res_full is not None and res_full.junction_position == 80
    assert res_full.source_protein_completeness == "complete"


def test_filter_for_evidence_reuses_verified_prebaked_gene_spans_bed(tmp_path: Path, monkeypatch):
    """#163/#220: filter_for_evidence reuses verified prebaked genes_spans.bed and falls back on digest mismatch."""
    pb_dir = tmp_path / "prebaked"
    work_dir = tmp_path / "work"
    pb_dir.mkdir()
    work_dir.mkdir()
    monkeypatch.chdir(work_dir)
    monkeypatch.setenv("MAGNETAR_PREBAKED_DIR", str(pb_dir))

    ref_fa = work_dir / "ref.fa"
    ref_fa.write_text(">chr1\nACGTACGT\n", encoding="utf-8")
    genes_gtf = work_dir / "genes.gtf"
    genes_gtf.write_text('chr1\t.\tgene\t100\t50000\t.\t+\t.\tgene_id "ENSG0001";\n', encoding="utf-8")
    pb_gspans = pb_dir / "genes_spans.bed"
    pb_gspans.write_text("chr1\t99\t50000\tENSG0001\n", encoding="utf-8")

    ref_sha = worker._file_sha256(ref_fa)
    gtf_sha = worker._file_sha256(genes_gtf)
    gspans_sha = worker._file_sha256(pb_gspans)
    (pb_dir / "annotation-cache-identity.json").write_text(
        json.dumps(
            {
                "schema": "magnetar.annotation_cache.v1",
                "ref_sha256": ref_sha,
                "gtf_sha256": gtf_sha,
                "genes_spans_sha256": gspans_sha,
            }
        ),
        encoding="utf-8",
    )

    assert worker.resolve_prebaked_gene_spans_bed("genes.gtf") == pb_gspans

    captured: list[dict] = []
    monkeypatch.setattr(
        worker,
        "build_coding_bed_only",
        lambda *_a, **_kw: {"reused": True, "source": str(pb_dir / "coding.bed"), "intervals": 1, "elapsed_s": 0.0},
    )
    monkeypatch.setattr(worker, "run", lambda *_a, **_kw: None)
    monkeypatch.setattr(worker.subprocess, "check_output", lambda *_a, **_kw: b"1\n")
    import magnetar.postprocess as mp

    def _fake_prefilter(germ, som, out_vcf, **kwargs):
        captured.append({"germ": germ, "som": som, "out_vcf": out_vcf, **kwargs})

    monkeypatch.setattr(mp, "prefilter_germline_near_somatic", _fake_prefilter)

    out_dir = work_dir / "out"
    out_dir.mkdir()
    info = worker.filter_for_evidence(out_dir)
    assert info["gene_spans_bed_reused"] is True
    assert info["gene_spans_bed_source"] == str(pb_gspans)
    assert captured[-1]["gene_spans_bed"] == pb_gspans
    assert captured[-1]["annotation_gtf"] is None

    # Tampered prebaked genes_spans.bed must NOT be trusted and must fall back cleanly to genes.gtf.
    pb_gspans.write_text("chr1\t99\t60000\tENSG0001\n", encoding="utf-8")
    assert worker.resolve_prebaked_gene_spans_bed("genes.gtf") is None
    info_fallback = worker.filter_for_evidence(out_dir)
    assert info_fallback["gene_spans_bed_reused"] is False
    assert info_fallback["gene_spans_bed_source"] is None
    assert captured[-1]["gene_spans_bed"] is None
    assert captured[-1]["annotation_gtf"] == Path("genes.gtf")
