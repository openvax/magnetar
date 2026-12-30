"""Regression tests for Wave 3 (#212, #213, #214, #216, #217, #221, #223):
dispatch GPU/retry resource reservations, quota release & handle tracking on failure,
compiled stage partial/stale output rejection, UnifiedTumorProfile Vaxrank interop,
fast-profile SV binding & ranking contract accuracy, and lossless SVTYPE=INS sanitization.
"""

from __future__ import annotations

import importlib.util
import json
import runpy
import sys
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace

import pytest

from magnetar import (
    Pipeline,
    ResourceProfile,
    TumorProfilerConfig,
    run_unified_tumor_profile,
    sanitize_sv_vcf_for_varcode,
    stage_resource_request,
)
from magnetar.cloud_pipeline import runner as benchmark
from magnetar.cloud_pipeline import worker
from magnetar.dispatch import dispatch_ready
from magnetar.tumor_profiler import DepthBin


def test_dispatch_enforces_capability_only_gpu_and_retry_memory_limits():
    """#212: capability-only GPU requests and retry memory escalation are reserved through active execution."""
    # 1. Capability-only GPU request (accelerator_runtimes=("cuda",), no gpu="...") with max_gpus=1.
    gpu_prof = ResourceProfile(accelerator_runtimes=("cuda",), min_gpus=1)
    assert stage_resource_request({"resources": gpu_prof.to_dict()}) == (8, 1, 16)
    stages_gpu = {
        "a": {"resources": gpu_prof.to_dict()},
        "b": {"resources": gpu_prof.to_dict()},
        "cpu_bg": {"resources": ResourceProfile(min_cpu=1, min_memory_gb=1).to_dict()},
    }
    in_flight: dict[str, Future] = {}
    peak_gpu_active = 0
    active_gpu_keys: set[str] = set()
    trace: list[tuple[str, str]] = []

    class _Job:
        def __init__(self, key: str):
            self.key = key

        def spawn(self):
            nonlocal peak_gpu_active
            fut: Future = Future()
            in_flight[self.key] = fut
            if self.key in ("a", "b"):
                active_gpu_keys.add(self.key)
                peak_gpu_active = max(peak_gpu_active, len(active_gpu_keys))
            if self.key == "cpu_bg":
                # Mixed CPU backfill runs concurrently while 'a' holds the single GPU; complete both now!
                assert "a" in in_flight and "b" not in in_flight
                fut.set_result({})
                active_gpu_keys.discard("a")
                in_flight["a"].set_result({})
            elif self.key == "b":
                assert in_flight["a"].done()
                fut.set_result({})
                active_gpu_keys.discard("b")
            return fut

    def _emit(key, _shard, state, _receipt):
        trace.append((key, state))

    dispatch_ready(
        stages_gpu,
        {k: _Job(k) for k in stages_gpu},
        cleanup=lambda _k: None,
        max_workers=3,
        emit=_emit,
        limits=(None, 1, None),
    )
    assert peak_gpu_active == 1
    assert trace.index(("a", "completed")) < trace.index(("b", "submitted"))
    assert trace.index(("cpu_bg", "submitted")) < trace.index(("a", "completed"))

    # 2. Retry memory escalation: 8 GiB with retries=1 reserves 16 GiB while running -> 2 stages cannot fit in 24 GiB!
    ram_prof = ResourceProfile(min_cpu=1, min_memory_gb=8)
    stages_ram = {
        "a": {"resources": ram_prof.to_dict(), "retries": 1},
        "b": {"resources": ram_prof.to_dict(), "retries": 1},
    }
    assert stage_resource_request(stages_ram["a"], memory_limit=24) == (1, 0, 16)
    ram_trace: list[tuple[str, str]] = []

    class _DoneJob:
        def spawn(self):
            fut: Future = Future()
            fut.set_result({})
            return fut

    dispatch_ready(
        stages_ram,
        {"a": _DoneJob(), "b": _DoneJob()},
        cleanup=lambda _k: None,
        max_workers=2,
        emit=lambda k, _s, st, _r: ram_trace.append((k, st)),
        limits=(None, None, 24),
    )
    assert ram_trace.index(("a", "completed")) < ram_trace.index(("b", "submitted"))


def test_dispatch_releases_quota_on_failed_result_and_drains_handle_on_on_spawn_error():
    """#213: confirmed teardown releases quota once; uncertain provider failure keeps explicit hold; on_spawn error drains handle."""
    # 1a. Failed handle with confirmed teardown releases quota token exactly once.
    released: list[str] = []

    class _Quota:
        wait_seconds = 0

        def claim(self, key: str):
            return f"tok-{key}"

        def release(self, tok: str):
            released.append(tok)

    class _ConfirmedFailHandle:
        def done(self):
            return True

        def result(self):
            raise ValueError("task failed after teardown")

        def events(self, redact=True):
            return [{"timestamp": 1700000000.0, "allocation": "allocated", "teardown": "released"}]

    with pytest.raises(ValueError, match="task failed after teardown"):
        dispatch_ready(
            {"a": {}},
            {"a": SimpleNamespace(spawn=lambda: _ConfirmedFailHandle())},
            cleanup=lambda _k: None,
            max_workers=1,
            quota=_Quota(),
        )
    assert released == ["tok-a"]

    # 1b. Failed handle with UNCERTAIN provider state retains explicit hold (never double-books running VM).
    released_uncertain: list[str] = []

    class _UncertainQuota:
        wait_seconds = 0

        def claim(self, key: str):
            return f"tok-unc-{key}"

        def release(self, tok: str):
            released_uncertain.append(tok)

    class _UncertainFailHandle:
        def done(self):
            return True

        def result(self):
            raise RuntimeError("transport dropped")

        def events(self, redact=True):
            return [{"timestamp": 1700000000.0, "allocation": "allocated", "teardown": "unknown"}]

    decisions: list[tuple[str, str]] = []

    def _emit_rec(*_a):
        pass

    _emit_rec.decision = lambda key, action, reason, **_kw: decisions.append((action, reason))  # type: ignore[attr-defined]

    with pytest.raises(RuntimeError, match="transport dropped"):
        dispatch_ready(
            {"a": {}},
            {"a": SimpleNamespace(spawn=lambda: _UncertainFailHandle())},
            cleanup=lambda _k: None,
            max_workers=1,
            emit=_emit_rec,
            quota=_UncertainQuota(),
        )
    assert released_uncertain == []
    assert any(action == "quota_held" for action, _ in decisions)

    # 2. Throwing on_spawn callback AFTER spawn succeeds MUST still drain the spawned handle and release quota!
    released2: list[str] = []
    drained_handles: list[str] = []

    class _Quota2:
        wait_seconds = 0

        def claim(self, key: str):
            return f"tok2-{key}"

        def release(self, tok: str):
            released2.append(tok)

    class _LiveHandle:
        def done(self):
            return True

        def result(self):
            drained_handles.append("a")
            return {"ok": True}

    with pytest.raises(RuntimeError, match="callback boom"):
        dispatch_ready(
            {"a": {}},
            {"a": SimpleNamespace(spawn=lambda: _LiveHandle())},
            cleanup=lambda _k: None,
            max_workers=1,
            quota=_Quota2(),
            on_spawn=lambda _k, _s=None: (_ for _ in ()).throw(RuntimeError("callback boom")),
        )
    assert drained_handles == ["a"]
    assert released2 == ["tok2-a"]


def test_compiled_stage_rejects_partial_or_zero_staged_outputs_over_stale_files(tmp_path: Path, monkeypatch):
    """#214: compiled stage refuses to certify stale companion files when current attempt omits declared outputs."""
    pytest.importorskip("runplz", minversion="5.7.0")
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    (out_dir / "call.txt").write_text("old-call\n", encoding="utf-8")
    (out_dir / "other.txt").write_text("old-other\n", encoding="utf-8")

    # 1. Partial write (writes only {dest}, omits {other}) MUST fail and preserve complete old set!
    plan_partial = (
        Pipeline("demo-partial", output_uri=str(tmp_path))
        .stage(
            "call",
            tool="minimap2",
            command=(sys.executable, "-c", "import pathlib, sys; pathlib.Path(sys.argv[1]).write_text('new\\n')", "{dest}", "{other}"),
            outputs={"dest": "call.txt", "other": "other.txt"},
        )
        .build()
    )
    script_partial = tmp_path / "driver_partial.py"
    script_partial.write_text(plan_partial.render_runplz(), encoding="utf-8")
    driver_partial = runpy.run_path(str(script_partial))
    monkeypatch.setenv("RUNPLZ_OUT", str(out_dir))
    with pytest.raises(RuntimeError, match="did not stage declared output other.txt"):
        driver_partial["stage_call"].local()
    # Both pre-existing files remain completely untouched (no mixed generation!).
    assert (out_dir / "call.txt").read_text(encoding="utf-8") == "old-call\n"
    assert (out_dir / "other.txt").read_text(encoding="utf-8") == "old-other\n"

    # 2. Zero-write command MUST ALSO fail even when stale files exist at destination!
    plan_zero = (
        Pipeline("demo-zero", output_uri=str(tmp_path))
        .stage(
            "call",
            tool="minimap2",
            command=(sys.executable, "-c", "pass", "{dest}", "{other}"),
            outputs={"dest": "call.txt", "other": "other.txt"},
        )
        .build()
    )
    script_zero = tmp_path / "driver_zero.py"
    script_zero.write_text(plan_zero.render_runplz(), encoding="utf-8")
    driver_zero = runpy.run_path(str(script_zero))
    with pytest.raises(RuntimeError, match="did not stage declared output"):
        driver_zero["stage_call"].local()
    assert (out_dir / "call.txt").read_text(encoding="utf-8") == "old-call\n"
    assert (out_dir / "other.txt").read_text(encoding="utf-8") == "old-other\n"


def test_unified_tumor_profile_vaxrank_flags_and_mhc_status_roundtrip(tmp_path: Path):
    """#216: UnifiedTumorProfile emits valid non-conflicting Vaxrank purity flags and Vaxrank-parseable MHC status."""
    bins = [
        DepthBin("chr1", i * 1_000_000, (i + 1) * 1_000_000, tumor_depth=60.0, normal_depth=60.0, minor_baf=0.47, n_het_snps=40)
        for i in range(12)
    ] + [
        DepthBin("chr6", 25_000_000 + i * 1_000_000, 26_000_000 + i * 1_000_000, tumor_depth=46.0, normal_depth=60.0, minor_baf=0.14, n_het_snps=35)
        for i in range(10)
    ]
    profile = run_unified_tumor_profile(
        bins,
        patient_id="PT_VX",
        specimen_id="PT_VX_T1",
        genome_build="GRCh38",
        typed_alleles=("HLA-A*01:01", "HLA-B*08:01", "HLA-B*40:02"),
        hla_dna_allele_counts={"HLA-B*08:01": 12, "HLA-B*40:02": 108},
        hla_rna_allele_counts={"HLA-B*08:01": 3, "HLA-B*40:02": 210},
        config=TumorProfilerConfig(backend="python", run_clonality=False),
        output_dir=tmp_path / "prof",
    )

    flags = list(profile.recommended_vaxrank_flags())
    assert "--purity-evidence" in flags
    assert "--tumor-purity" not in flags  # mutually exclusive in Vaxrank!
    scalar_flags = list(profile.recommended_vaxrank_flags(prefer_scalar_purity=True))
    assert "--tumor-purity" in scalar_flags
    assert "--purity-evidence" not in scalar_flags

    assert profile.hla_apm.mhc_status_json is not None
    raw_status = json.loads(profile.hla_apm.mhc_status_json.read_text(encoding="utf-8"))
    by_allele = {row["allele"]: row for row in raw_status["alleles"]}
    assert by_allele["HLA-B*08:01"]["status"] == "lost"
    assert by_allele["HLA-B*08:01"]["magnetar_status"] == "lost_dna"
    assert by_allele["HLA-B*08:01"]["dna_loh"] is True
    assert by_allele["HLA-B*40:02"]["status"] == "retained"
    assert by_allele["HLA-A*01:01"]["status"] in ("retained", "unknown")

    if importlib.util.find_spec("vaxrank") is not None:
        from vaxrank.mhc_allele_status import load_mhc_allele_status

        bundle = load_mhc_allele_status(profile.hla_apm.mhc_status_json)
        vx_by_allele = {a.allele: a for a in bundle.alleles}
        assert vx_by_allele["HLA-B*08:01"].status == "lost"
        assert vx_by_allele["HLA-B*08:01"].dna_loh is True
        assert vx_by_allele["HLA-B*40:02"].status == "retained"


def test_fast_profile_sv_binding_and_ranking_contract_zero_record_truth(tmp_path: Path):
    """#221: fast/ultra profiles bind sv.vcf.gz(.tbi) by default and disable incomplete early phase handoff."""
    base_args = SimpleNamespace(
        mode="plan",
        project="demo-proj",
        zone="us-east1-b",
        subnet="private-east",
        storage="gs://demo-bucket/run",
        scratch_storage=None,
        image="magnetar-smoke:local",
        accelerator="auto",
        preferred_gpu="G4",
        pipeline_profile="fast",
        somatic_shards=6,
        coding_first_shard=False,
        coding_bed=None,
        coding_intervals=None,
        remote_subnet=None,
        h100_provisioning="flex_start",
        g4_provisioning="flex_start",
        colocate_dna_region=False,
        gpu_align=False,
        gpu_align_chunks=1,
        use_gds=False,
        wgs_format="bam",
        rna_antigen_subset=False,
        retain_rna_subset=False,
        personal_normal_refine=False,
        pangenome_gfa=None,
        stream_reads=False,
        internal_ssh=True,
        deepvariant_max_partitions=2,
        deepvariant_t4_cpus=None,
        baked_env=None,
        native_image=None,
        native_image_id=None,
        gcs_composite_parts=0,
    )
    meta = {"run_id": "2026-12-24-fast-sv-221"}
    roles = benchmark.fast_roles(6)
    spec_sv = benchmark.build(tmp_path, roles, base_args, meta)
    rank_stage = next(s for s in spec_sv.stages if s.stage_id == "rank_unified")
    assert "sv.vcf.gz" in rank_stage.inputs
    assert "sv.vcf.gz.tbi" in rank_stage.inputs
    stages_sv = {s.stage_id: s.to_dict() for s in spec_sv.stages}
    links_sv = benchmark.handoffs(stages_sv, spec_sv, base_args)
    # Phase early checkpoint only covers phased.vcf.gz(.tbi), NOT sv.vcf.gz, so early handoff MUST be disabled!
    assert "checkpoint" not in links_sv["phase"]

    # Legacy profile stays on the historical coding small-variant baseline (no sv.vcf.gz in evidence inputs).
    legacy_args = SimpleNamespace(**{**vars(base_args), "pipeline_profile": "legacy", "somatic_shards": 1})
    legacy_roles = (*benchmark.ALIGN, "germline", "somatic", "phase", "evidence", "rank")
    spec_legacy = benchmark.build(tmp_path, legacy_roles, legacy_args, meta)
    evidence_stage = next(s for s in spec_legacy.stages if s.stage_id == "evidence")
    assert "sv.vcf.gz" not in evidence_stage.inputs

    # Ranking contract NEVER marks zero-record SV file as ranked=True when omitted from Vaxrank argv!
    sv_file = tmp_path / "empty_sv.vcf.gz"
    sv_file.write_bytes(b"##fileformat=VCFv4.2\n")
    zero_contract = worker.build_ranking_contract(
        coding_vcf="coding.vcf.gz",
        germline_context_vcf="germline-context.vcf",
        rna_bam="rna.bam",
        expression_tsv="expression.tsv",
        include_sv_fusion_candidates=True,
        sv_vcf=sv_file,
        sanitized_sv_vcf=sv_file,
        sv_passed_to_vaxrank=False,
        sv_record_count=0,
    )
    assert not any(s["kind"] == "somatic_sv" for s in zero_contract["candidate_sources"])
    assert any(
        u["kind"] == "somatic_sv"
        and u["ranked"] is False
        and u["passed_to_vaxrank"] is False
        and u["reason"] == "zero_sv_records_omitted_from_vaxrank_argv"
        for u in zero_contract["unranked_evidence_artifacts"]
    )


def test_sanitize_sv_vcf_preserves_ins_sequence_and_ignores_non_ins_ref_n(tmp_path: Path):
    """#223: sanitize_sv_vcf_for_varcode requires SVTYPE=INS and preserves resolved bases in MAGNETAR_ORIG_ALT."""
    sv_in = tmp_path / "mixed.vcf"
    sv_in.write_text(
        "##fileformat=VCFv4.2\n"
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n"
        "chr1\t10\tins\tN\tNACGT\t90\tPASS\tSVTYPE=INS;SVLEN=4\n"
        "chr1\t12\tother\tN\tC\t90\tPASS\t.\n"
        "chr1\t20\tdel_lit\tN\tACGT\t90\tPASS\tSVTYPE=DEL;SVLEN=-3\n",
        encoding="utf-8",
    )
    sv_out = tmp_path / "mixed.sanitized.vcf"
    _, rewritten, total = sanitize_sv_vcf_for_varcode(sv_in, sv_out)
    assert total == 3
    assert rewritten == 1
    text = sv_out.read_text(encoding="utf-8")
    assert "##INFO=<ID=MAGNETAR_ORIG_ALT," in text
    rows = [ln.split("\t") for ln in text.splitlines() if ln and not ln.startswith("#")]
    by_id = {r[2]: r for r in rows}
    # Resolved SVTYPE=INS becomes <INS> with reversible MAGNETAR_ORIG_ALT=NACGT preserved!
    assert by_id["ins"][4] == "<INS>"
    assert "MAGNETAR_ORIG_ALT=NACGT" in by_id["ins"][7]
    # Non-INS REF=N records are NEVER fabricated into <INS>!
    assert by_id["other"][4] == "C"
    assert by_id["del_lit"][4] == "ACGT"
