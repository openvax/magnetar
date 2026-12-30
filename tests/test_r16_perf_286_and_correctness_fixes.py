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

"""Regression tests for COLO829 r16 placement (#286), Wave 2/3 speedups, and correctness fixes."""

from __future__ import annotations

import importlib.util
import shutil
import subprocess
import sys
import threading
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace

from runplz import CapacityExhausted, quota

from magnetar.fusion_reconcile import (
    immune_receptor_locus,
    is_physiological_immune_receptor_rearrangement,
    load_gtf_coding_transcripts,
    parse_pbfusion_breakpoints,
    reconcile_and_translate_fusions,
)
from magnetar.locality import Flow, Locality, Route, Site
from magnetar.matching import capability_rank_key
from magnetar.placement import PlacementPool, PrewarmController, StockoutLedger, candidate_gpu_family
from magnetar.sample_report import build_sample_report
from magnetar.workflow import ResourceProfile


def _load_colo829_worker():
    root = Path(__file__).resolve().parents[1]
    worker_path = root / "magnetar" / "cloud_pipeline" / "worker.py"
    spec = importlib.util.spec_from_file_location("colo829_worker_r16_fixes", worker_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _make_gcp_plan(
    machine: str,
    region: str,
    zones: tuple[str, ...],
    *,
    gpu: str,
    gpu_count: int,
    vcpus: int,
    memory_gb: int,
    provisioning: str = "on_demand",
    preferred_match: bool = False,
    meets_desired: bool = True,
) -> dict:
    return {
        "ok": True,
        "equivalence": {
            "eligible": True,
            "preferred_match": preferred_match,
            "meets_desired": meets_desired,
            "summary": f"{machine} ({gpu_count}x{gpu})",
        },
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
                "vcpus": vcpus,
                "memory_gb": memory_gb,
                "boot_type": "pd-ssd",
                "boot_gb": 1000,
                "provisioning": provisioning,
                "worker_lifetime_seconds": 2700,
            }
            for zone in zones
        ],
    }


def test_stockout_ledger_monotonic_gpu_family_and_proven_available():
    """#286: Smaller GPU-count stockout blocks >=k in same regional family; larger count never blocks <k."""
    ledger = StockoutLedger(ttl_seconds=1800.0)
    l4_1_east = {
        "provider": "gcp",
        "region": "us-east1",
        "machine": "g2-standard-32",
        "gpu": "L4",
        "gpu_count": 1,
        "provisioning": "on_demand",
    }
    l4_4_east = {
        "provider": "gcp",
        "region": "us-east1",
        "machine": "g2-standard-48",
        "gpu": "L4",
        "gpu_count": 4,
        "provisioning": "on_demand",
    }
    l4_8_east = {
        "provider": "gcp",
        "region": "us-east1",
        "machine": "g2-standard-96",
        "gpu": "L4",
        "gpu_count": 8,
        "provisioning": "on_demand",
    }
    l4_1_central = {**l4_1_east, "region": "us-central1"}
    l4_4_spot = {**l4_4_east, "provisioning": "spot"}
    h100_2_central = {
        "provider": "gcp",
        "region": "us-central1",
        "machine": "a3-highgpu-2g",
        "gpu": "NVIDIA-H100-80GB",
        "gpu_count": 2,
        "provisioning": "flex_start",
    }
    h100_1_central = {
        "provider": "gcp",
        "region": "us-central1",
        "machine": "a3-highgpu-1g",
        "gpu": "H100",
        "gpu_count": 1,
        "provisioning": "flex_start",
    }

    assert candidate_gpu_family(h100_2_central) == "H100"
    assert candidate_gpu_family({"provider": "gcp", "machine": "n2d-standard-224"}) == ""

    # 8x L4 stockout must NOT block 1x or 4x L4 in the same region.
    ledger.mark_stockout(l4_8_east, now=100.0)
    assert ledger.is_stocked_out(l4_8_east, now=120.0) is True
    assert ledger.is_stocked_out(l4_4_east, now=120.0) is False
    assert ledger.is_stocked_out(l4_1_east, now=120.0) is False

    # 1x L4 stockout in us-east1 on_demand monotonically blocks 4x and 8x L4 in us-east1 on_demand,
    # while leaving us-central1, spot provisioning, and H100 unaffected.
    ledger.mark_stockout(l4_1_east, now=200.0)
    assert ledger.is_stocked_out(l4_1_east, now=210.0) is True
    assert ledger.is_stocked_out(l4_4_east, now=210.0) is True
    assert ledger.is_stocked_out(l4_8_east, now=210.0) is True
    assert ledger.is_stocked_out(l4_1_central, now=210.0) is False
    assert ledger.is_stocked_out(l4_4_spot, now=210.0) is False
    assert ledger.is_stocked_out(h100_1_central, now=210.0) is False

    # Proving 2x H100 available in us-central1 flex_start marks 1x H100 proven available too.
    ledger.mark_available(h100_2_central, now=300.0)
    assert ledger.is_proven_available(h100_1_central, now=350.0) is True
    assert ledger.is_proven_available(l4_1_central, now=350.0) is False

    # If 1x H100 later stocks out, proven-available is cleared immediately.
    ledger.mark_stockout(h100_1_central, now=400.0)
    assert ledger.is_stocked_out(h100_2_central, now=410.0) is True
    assert ledger.is_proven_available(h100_1_central, now=410.0) is False


def test_placement_pool_prefers_proven_wave2_gpu_over_unverified_l4(tmp_path: Path, monkeypatch):
    """#286: When preferred G4 is stocked out and Wave 2 proved H100, rank_unified skips unverified L4s."""

    class _Fn:
        def __init__(self, machine: str):
            self.machine = machine
            self.app = SimpleNamespace(gcp_config=SimpleNamespace(zone="us-east1-b", fallback_zones=()))
            self.spawned = 0

        def spawn(self, *args, retries=0):
            self.spawned += 1
            return f"handle:{self.machine}"

    g4_plan = _make_gcp_plan(
        "g4-standard-48", "us-east1", ("us-east1-b",),
        gpu="G4", gpu_count=1, vcpus=48, memory_gb=192,
        provisioning="flex_start", preferred_match=True, meets_desired=True,
    )
    l4_1_plan = _make_gcp_plan(
        "g2-standard-32", "us-east1", ("us-east1-b",),
        gpu="L4", gpu_count=1, vcpus=32, memory_gb=128,
        provisioning="on_demand", preferred_match=False, meets_desired=True,
    )
    l4_4_plan = _make_gcp_plan(
        "g2-standard-48", "us-east1", ("us-east1-b",),
        gpu="L4", gpu_count=4, vcpus=48, memory_gb=192,
        provisioning="on_demand", preferred_match=False, meets_desired=True,
    )
    h100_1_plan = _make_gcp_plan(
        "a3-highgpu-1g", "us-central1", ("us-central1-a",),
        gpu="H100", gpu_count=1, vcpus=26, memory_gb=234,
        provisioning="flex_start", preferred_match=False, meets_desired=False,
    )

    profile = ResourceProfile(
        min_cpu=24, desired_cpu=32, min_memory_gb=96, desired_memory_gb=128,
        min_gpus=1, desired_gpus=1, min_gpu_memory_gb=16, desired_gpu_memory_gb=24,
        preferred_gpu="G4", bottleneck="balanced",
    )
    rank_key = lambda cand, _plan: capability_rank_key(cand, profile=profile)
    locality = Locality(
        workers=(Site("gcp", "us-east1"), Site("gcp", "us-central1")),
        routes=(Route(Site("gcp", "us-east1"), Site("gcp", "us-central1"), 0.02),),
        max_bytes=100 * 1024**3,
        max_usd=10.0,
    )
    flows = lambda _b: (Flow(Site("gcp", "us-east1"), 5 * 1024**3, "read"),)

    monkeypatch.setattr(quota, "snapshot", lambda c: {"region": c["region"], "regional_quotas": {"CPUS": {}}})
    monkeypatch.setattr(quota, "assess", lambda c, s, pending=(), max_age=60: {"status": "fits", "checks": []})

    ledger = StockoutLedger()
    # Baseline with G4 stocked out and NO proven family yet: picks right-sized local L4 first.
    ledger.mark_stockout(g4_plan["candidates"][0])
    fn_g4_a, fn_l4_1_a, fn_l4_4_a, fn_h100_a = _Fn("g4-standard-48"), _Fn("g2-standard-32"), _Fn("g2-standard-48"), _Fn("a3-highgpu-1g")
    pool_unproven = PlacementPool(
        [(fn_g4_a, g4_plan), (fn_l4_1_a, l4_1_plan), (fn_l4_4_a, l4_4_plan), (fn_h100_a, h100_1_plan)],
        tmp_path / "unproven.jsonl",
        locality=locality,
        flows=flows,
        rank_key=rank_key,
        stockout_ledger=ledger,
    )
    assert pool_unproven.spawn({}) == "handle:g2-standard-32"

    # Once Wave 2 proves a3-highgpu-2g (H100 flex_start in us-central1) is live, rank_unified
    # jumps straight to a3-highgpu-1g ahead of unverified L4 shapes.
    ledger.mark_available({
        "provider": "gcp",
        "region": "us-central1",
        "machine": "a3-highgpu-2g",
        "gpu": "H100",
        "gpu_count": 2,
        "provisioning": "flex_start",
    })
    fn_g4_b, fn_l4_1_b, fn_l4_4_b, fn_h100_b = _Fn("g4-standard-48"), _Fn("g2-standard-32"), _Fn("g2-standard-48"), _Fn("a3-highgpu-1g")
    pool_proven = PlacementPool(
        [(fn_g4_b, g4_plan), (fn_l4_1_b, l4_1_plan), (fn_l4_4_b, l4_4_plan), (fn_h100_b, h100_1_plan)],
        tmp_path / "proven.jsonl",
        locality=locality,
        flows=flows,
        rank_key=rank_key,
        stockout_ledger=ledger,
    )
    assert pool_proven.spawn({}) == "handle:a3-highgpu-1g"
    assert fn_l4_1_b.spawned == 0
    assert fn_l4_4_b.spawned == 0
    assert fn_h100_b.spawned == 1


def test_prewarm_controller_fallback_rewarms_proven_gpu_on_stockout(tmp_path: Path):
    """#286: When G4 prewarm hits CapacityExhausted, PrewarmController automatically warms Wave 2's proven H100."""
    warmed_machines: list[str] = []
    futures_by_machine: dict[str, Future] = {}
    second_warm_started = threading.Event()

    class _WarmApp:
        def __init__(self, machine: str):
            self.machine = machine
            self.gcp_config = SimpleNamespace(zone="us-east1-b", fallback_zones=())
            self.worker_pool = self

        def warm(self, _fn):
            warmed_machines.append(self.machine)
            fut: Future = Future()
            futures_by_machine[self.machine] = fut
            if len(warmed_machines) >= 2:
                second_warm_started.set()
            return fut

    class _WarmFn:
        def __init__(self, machine: str):
            self.machine = machine
            self.app = _WarmApp(machine)

    g4_1_plan = _make_gcp_plan(
        "g4-standard-48", "us-east1", ("us-east1-b",),
        gpu="G4", gpu_count=1, vcpus=48, memory_gb=192,
        provisioning="flex_start", preferred_match=True, meets_desired=True,
    )
    g4_2_plan = _make_gcp_plan(
        "g4-standard-96", "us-east1", ("us-east1-b",),
        gpu="G4", gpu_count=2, vcpus=96, memory_gb=384,
        provisioning="flex_start", preferred_match=True, meets_desired=True,
    )
    l4_1_plan = _make_gcp_plan(
        "g2-standard-32", "us-east1", ("us-east1-b",),
        gpu="L4", gpu_count=1, vcpus=32, memory_gb=128,
        provisioning="on_demand", preferred_match=False, meets_desired=True,
    )
    h100_1_plan = _make_gcp_plan(
        "a3-highgpu-1g", "us-central1", ("us-central1-a",),
        gpu="H100", gpu_count=1, vcpus=26, memory_gb=234,
        provisioning="flex_start", preferred_match=False, meets_desired=False,
    )
    wave2_plan = _make_gcp_plan(
        "a3-highgpu-2g", "us-central1", ("us-central1-a",),
        gpu="H100", gpu_count=2, vcpus=52, memory_gb=468,
        provisioning="flex_start", preferred_match=False, meets_desired=True,
    )

    ledger = StockoutLedger()
    wave2_pool = PlacementPool([(_WarmFn("a3-highgpu-2g"), wave2_plan)], tmp_path / "w2.jsonl", stockout_ledger=ledger)
    wave2_pool._active_candidate = wave2_plan["candidates"][0]

    g4_1_fn = _WarmFn("g4-standard-48")
    g4_2_fn = _WarmFn("g4-standard-96")
    l4_1_fn = _WarmFn("g2-standard-32")
    h100_1_fn = _WarmFn("a3-highgpu-1g")
    locality = Locality(
        workers=(Site("gcp", "us-east1"), Site("gcp", "us-central1")),
        routes=(Route(Site("gcp", "us-east1"), Site("gcp", "us-central1"), 0.02),),
        max_bytes=100 * 1024**3,
        max_usd=10.0,
    )
    flows = lambda _b: (Flow(Site("gcp", "us-east1"), 5 * 1024**3, "read"),)
    rank_pool = PlacementPool(
        [(g4_1_fn, g4_1_plan), (g4_2_fn, g4_2_plan), (l4_1_fn, l4_1_plan), (h100_1_fn, h100_1_plan)],
        tmp_path / "rank.jsonl",
        locality=locality,
        flows=flows,
        stockout_ledger=ledger,
    )

    ctrl = PrewarmController(
        None,
        {"call_phase_shard_00": (("rank_unified", g4_1_fn),)},
        stockout_ledger=ledger,
        placement_pools={"call_phase_shard_00": wave2_pool, "rank_unified": rank_pool},
    )

    # Wave 2 shard allocates H100 -> on_allocation records H100 as proven available.
    ctrl.on_allocation("call_phase_shard_00", None, "allocated", {"machine": "a3-highgpu-2g"})
    assert ledger.is_proven_available(h100_1_plan["candidates"][0]) is True

    # Wave 2 publication triggers rank_unified prewarm -> tries preferred g4-standard-48 first.
    started = ctrl.on_publication("call_phase_shard_00")
    assert len(started) == 1
    assert warmed_machines == ["g4-standard-48"]

    # g4-standard-48 fails with CapacityExhausted -> monotonic stockout skips g4-standard-96 too,
    # and PrewarmController automatically re-warms proven a3-highgpu-1g instead of unverified L4!
    err = CapacityExhausted("G4 dry", attempts=1, waited_seconds=15.0)
    err.worker_created = False
    futures_by_machine["g4-standard-48"].set_exception(err)
    assert second_warm_started.wait(timeout=5.0), "Fallback prewarm did not trigger after stockout"
    assert warmed_machines == ["g4-standard-48", "a3-highgpu-1g"]
    assert ledger.is_stocked_out(g4_2_plan["candidates"][0]) is True
    assert ctrl._warmed_machine["rank_unified"] == "a3-highgpu-1g"
    assert rank_pool.has_active_warm(h100_1_fn) is True
    assert rank_pool.has_active_warm(g4_1_fn) is False

    # Warm H100 succeeds and rank_unified reuses it cleanly.
    futures_by_machine["a3-highgpu-1g"].set_result("warm-h100-worker")
    idle = ctrl.on_allocation("rank_unified", None, "reused", {"machine": "a3-highgpu-1g"})
    assert idle is not None
    assert ctrl.summary()["reused_count"] == 1
    assert ctrl.summary()["warm_failed_count"] == 0


def test_fusion_reconcile_filters_ig_tcr_vdj_preserves_oncogenic_and_strips_na(tmp_path: Path):
    """Physiological intra-locus IG/TCR V(D)J junctions are rejected; oncogenic IG translocations & N/A-cleaned genes survive."""
    # 1. Exact HGNC/IMGT locus classification and non-receptor lookalike safety
    assert immune_receptor_locus("IGHV3-43") == "IGH"
    assert immune_receptor_locus("IGHJ6") == "IGH"
    assert immune_receptor_locus("IGHM") == "IGH"
    assert immune_receptor_locus("IGKV3-11") == "IGK"
    assert immune_receptor_locus("IGKC") == "IGK"
    assert immune_receptor_locus("IGLV2-14") == "IGL"
    assert immune_receptor_locus("IGLC3") == "IGL"
    assert immune_receptor_locus("TRAV1-2") == "TRA/TRD"
    assert immune_receptor_locus("TRDJ1") == "TRA/TRD"
    assert immune_receptor_locus("TRBV20-1") == "TRB"
    assert immune_receptor_locus("TRGC2") == "TRG"
    # Non-receptor genes sharing prefixes must NOT be misclassified.
    for non_receptor in ("IGHMBP2", "IGLL1", "IGLON5", "TRAF1", "TRAP1", "TRDN", "MYC", "BCL2", "CCND1", "APC"):
        assert immune_receptor_locus(non_receptor) is None, f"Misclassified {non_receptor}"

    # Intra-locus V(D)J rearrangements -> True
    assert is_physiological_immune_receptor_rearrangement("IGHV3-43", "IGHV3-20,IGHJ6,IGHM") is True
    assert is_physiological_immune_receptor_rearrangement("IGKV3-11", "IGKJ2,IGKC") is True
    assert is_physiological_immune_receptor_rearrangement("IGLV2-14", "IGLJ3,IGLC3") is True
    assert is_physiological_immune_receptor_rearrangement("TRBV20-1", "TRBJ2-7,TRBC2") is True
    assert is_physiological_immune_receptor_rearrangement("TRAV1-2", "TRDJ1,TRDC") is True
    # Oncogenic translocations & non-receptor genes -> False
    assert is_physiological_immune_receptor_rearrangement("MYC", "IGHM") is False
    assert is_physiological_immune_receptor_rearrangement("BCL2", "IGHJ6") is False
    assert is_physiological_immune_receptor_rearrangement("CCND1", "IGHG1") is False
    assert is_physiological_immune_receptor_rearrangement("IGHMBP2", "IGHM") is False
    assert is_physiological_immune_receptor_rearrangement("IGHV3-43", "IGKC") is False

    # 2. End-to-end pbfusion BEDPE: strips ',N/A', matches multi-gene partner lists, rejects IG V(D)J,
    #    translates oncogenic MYC--IGHM and cleaned APC--HEATR5B, and matches non-standard GTF spacing.
    chr1 = "ATGGCTAAAGAT" + ("A" * 8) + "GAATTCTGCTAG" + ("C" * 30)  # 1..12 MAKD, 21..32 EFC*
    chr2 = "ATGGGCCCCTTTTAG" + ("T" * 30)  # 1..15 MGPF*
    chr14 = "ATGGGCCCCTTTTAG" + "ATGGCTAAAGAT" + ("G" * 30)  # 1..15 MGPF*, 16..27 MAKD
    fasta = tmp_path / "ref.fa"
    fasta.write_text(f">chr1\n{chr1}\n>chr2\n{chr2}\n>chr14\n{chr14}\n", encoding="utf-8")
    if shutil.which("samtools"):
        subprocess.run(["samtools", "faidx", str(fasta)], check=True)

    gtf = tmp_path / "genes.gtf"
    gtf.write_text(
        'chr1\tTEST\texon\t1\t12\t.\t+\t.\tgene_id "ENSG000001.1"; gene_name "APC"; transcript_id "ENST000001.1";\n'
        'chr1\tTEST\tCDS\t1\t12\t.\t+\t0\tgene_id "ENSG000001.1"; gene_name "APC"; transcript_id "ENST000001.1";\n'
        # Intentionally use double spaces after gene_name to verify O(1) prefilter regex fallback.
        'chr2\tTEST\texon\t1\t15\t.\t+\t.\tgene_id "ENSG000002.1"; gene_name  "HEATR5B"; transcript_id "ENST000002.1";\n'
        'chr2\tTEST\tCDS\t1\t15\t.\t+\t0\tgene_id "ENSG000002.1"; gene_name  "HEATR5B"; transcript_id "ENST000002.1";\n'
        'chr1\tTEST\texon\t1\t12\t.\t+\t.\tgene_id "ENSG000003.1"; gene_name "MYC"; transcript_id "ENST000003.1";\n'
        'chr1\tTEST\tCDS\t1\t12\t.\t+\t0\tgene_id "ENSG000003.1"; gene_name "MYC"; transcript_id "ENST000003.1";\n'
        'chr14\tTEST\texon\t1\t15\t.\t+\t.\tgene_id "ENSG000004.1"; gene_name "IGHM"; transcript_id "ENST000004.1";\n'
        'chr14\tTEST\tCDS\t1\t15\t.\t+\t0\tgene_id "ENSG000004.1"; gene_name "IGHM"; transcript_id "ENST000004.1";\n'
        'chr14\tTEST\texon\t16\t27\t.\t+\t.\tgene_id "ENSG000005.1"; gene_name "IGHV3-43"; transcript_id "ENST000005.1";\n'
        'chr14\tTEST\tCDS\t16\t27\t.\t+\t0\tgene_id "ENSG000005.1"; gene_name "IGHV3-43"; transcript_id "ENST000005.1";\n',
        encoding="utf-8",
    )

    # Verify fast GTF loader handles double-space gene_name and comma-separated multi-gene filters cleanly.
    loaded = load_gtf_coding_transcripts(gtf, target_genes=["HEATR5B,N/A"])
    assert [m.gene_name for m in loaded] == ["HEATR5B"]

    pbf = tmp_path / "pbfusion.breakpoints.groups.bed"
    pbf.write_text(
        "#chr1\ts1\te1\tchr2\ts2\te2\tid\tscore\tst1\tst2\tinfo\n"
        # Dirty ',N/A' suffix on 3' partner (real COLO829 BP21958 pattern)
        "chr1\t11\t12\tchr2\t3\t4\tBP21958\tHIGH\t+\t+\tRC=8;GN=APC,HEATR5B,N/A;GI=ENSG000001.1,ENSG000002.1,N/A\n"
        # Physiological B-cell IGH V(D)J recombination (real COLO829 BP6934 pattern)
        "chr14\t26\t27\tchr14\t3\t4\tBP6934\tHIGH\t+\t+\tRC=31;GN=IGHV3-43,IGHJ6,IGHM;GI=ENSG000005.1,ENSG000004.1\n"
        # True oncogenic MYC--IGHM translocation (must NOT be filtered!)
        "chr1\t11\t12\tchr14\t3\t4\tBP_MYC_IGH\tHIGH\t+\t+\tRC=19;GN=MYC,IGHM,N/A;GI=ENSG000003.1,ENSG000004.1,N/A\n"
        # Intergenic 5' N/A with 3' multi-gene list (real COLO829 BP13998 pattern)
        "chr1\t11\t12\tchr2\t3\t4\tBP13998\tLOW\t+\t+\tRC=6;GN=N/A,HEATR5B,N/A;GI=N/A,ENSG000002.1,N/A\n",
        encoding="utf-8",
    )

    parsed = {j.fusion_id: j for j in parse_pbfusion_breakpoints(pbf)}
    assert parsed["BP21958"].gene1 == "APC"
    assert parsed["BP21958"].gene2 == "HEATR5B"
    assert parsed["BP21958"].gene_id2 == "ENSG000002.1"
    assert parsed["BP13998"].gene1 == ""
    assert parsed["BP13998"].gene2 == "HEATR5B"

    res = reconcile_and_translate_fusions(
        (pbf,),
        reference_fasta=fasta,
        annotation_gtf=gtf,
        out_dir=tmp_path / "out",
    )
    by_id = {r.fusion_id: r for r in res.records}
    assert by_id["BP21958"].translatable is True
    assert by_id["BP21958"].gene2 == "HEATR5B"
    assert by_id["BP21958"].peptide_sequence == "MAKD|GPF*"

    assert by_id["BP6934"].translatable is False
    assert by_id["BP6934"].rejection_reason == "physiological_immune_receptor_vdj"

    assert by_id["BP_MYC_IGH"].translatable is True
    assert by_id["BP_MYC_IGH"].peptide_sequence == "MAKD|GPF*"


def test_sample_report_hla_badge_reports_unassessed_alleles_truthfully():
    """#137: Sample report never claims 'All typed HLA intact' when typed HLA alleles are unassessed."""
    # 1. Real COLO829 r16 pattern: 1 retained (homozygous HLA-A*01:01), 4 unassessed, 0 lost
    rep_partial = build_sample_report(
        patient_id="COLO829",
        specimen_id="COLO829",
        genome_build="GRCh38",
        cancer_type="SKCM",
        tumor_profile={
            "hla_apm": {
                "cn_evidence_available": True,
                "loh_alleles": [],
                "retained_alleles": ["HLA-A*01:01"],
                "unassessed_alleles": ["HLA-B*08:01", "HLA-B*40:02", "HLA-C*03:04", "HLA-C*07:06"],
                "b2m_loh": False,
                "somatic_variants": [],
            }
        },
    )
    hla_badge = next(b for b in rep_partial.badges if b.label == "HLA-LOH & APM")
    assert hla_badge.value == "1/5 intact (4 unassessed)"
    assert hla_badge.status == "warn"
    assert "All typed HLA intact" not in hla_badge.value

    # 2. All alleles unassessed (missing CN evidence)
    rep_none = build_sample_report(
        patient_id="P2",
        specimen_id="P2",
        genome_build="GRCh38",
        cancer_type="SKCM",
        tumor_profile={
            "hla_apm": {
                "cn_evidence_available": False,
                "loh_alleles": [],
                "retained_alleles": [],
                "unassessed_alleles": ["HLA-A*01:01", "HLA-B*08:01"],
                "b2m_loh": False,
                "somatic_variants": [],
            }
        },
    )
    hla_none = next(b for b in rep_none.badges if b.label == "HLA-LOH & APM")
    assert hla_none.value == "2 allele(s) unassessed"
    assert hla_none.status == "warn"

    # 3. Fully assessed with zero LOH and zero unassessed -> intact pass
    rep_intact = build_sample_report(
        patient_id="P3",
        specimen_id="P3",
        genome_build="GRCh38",
        cancer_type="SKCM",
        tumor_profile={
            "hla_apm": {
                "cn_evidence_available": True,
                "loh_alleles": [],
                "retained_alleles": ["HLA-A*01:01", "HLA-B*08:01"],
                "unassessed_alleles": [],
                "b2m_loh": False,
                "somatic_variants": [],
            }
        },
    )
    hla_intact = next(b for b in rep_intact.badges if b.label == "HLA-LOH & APM")
    assert hla_intact.value == "2/2 HLA alleles intact"
    assert hla_intact.status == "pass"

    # 4. Mixed LOH + unassessed
    rep_mixed = build_sample_report(
        patient_id="P4",
        specimen_id="P4",
        genome_build="GRCh38",
        cancer_type="SKCM",
        tumor_profile={
            "hla_apm": {
                "cn_evidence_available": True,
                "loh_alleles": ["HLA-B*08:01", "HLA-C*07:06"],
                "retained_alleles": ["HLA-A*01:01"],
                "unassessed_alleles": ["HLA-B*40:02"],
                "b2m_loh": False,
                "somatic_variants": [],
            }
        },
    )
    hla_mixed = next(b for b in rep_mixed.badges if b.label == "HLA-LOH & APM")
    assert hla_mixed.value == "2 allele(s) lost, 1 unassessed"
    assert hla_mixed.status == "warn"


def test_worker_rank_isovar_workers_and_balanced_hiphase_split():
    """Wave 2 uses 50/50 HiPhase/DeepSomatic split; Wave 3 uses full Isovar concurrency when SV finishes first."""
    worker = _load_colo829_worker()
    assert worker.compute_shard_overlap_thread_budget(52, 2) == (26, 26)
    assert worker.compute_shard_overlap_thread_budget(96, 2) == (48, 48)
    assert worker.compute_rank_isovar_workers(26, sv_blocks_vaxrank=True) == 24
    assert worker.compute_rank_isovar_workers(32, sv_blocks_vaxrank=True) == 24
    assert worker.compute_rank_isovar_workers(48, sv_blocks_vaxrank=True) == 36
    assert worker.compute_rank_isovar_workers(26, sv_blocks_vaxrank=False) == 14
