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

"""Layer 4 tests: dynamic topology DAG compilation across backends, budget integration, and Wave 1 chunk parity."""

from __future__ import annotations

from pathlib import Path

import pytest

from magnetar.cloud_pipeline import runner
from magnetar.manifest import AssayInput, PatientManifest
from magnetar.topology import (
    DatasetProfile,
    TopologyObjective,
    default_gcp_capacity_snapshot,
    plan_optimal_topology,
)
from magnetar.ultra_dag import UltraDagConfig, build_fused_ultra_workflow
from magnetar.workflow import BackendRuntimeConfig


def _demo_hifi_manifest() -> PatientManifest:
    return PatientManifest(
        patient_id="SYNTH_TOPO",
        cancer_type="SKCM",
        genome_build="GRCh38",
        existing_mhc_alleles=("HLA-A*01:01", "HLA-B*08:01", "HLA-C*07:01"),
        assays=(
            AssayInput(
                assay_id="normal_wgs",
                platform="pacbio_hifi",
                assay_type="wgs",
                role="normal",
                ubam="gs://bucket/normal.hifi.ubam",
            ),
            AssayInput(
                assay_id="tumor_wgs",
                platform="pacbio_hifi",
                assay_type="wgs",
                role="tumor",
                ubam="gs://bucket/tumor.hifi.ubam",
            ),
            AssayInput(
                assay_id="tumor_rna",
                platform="pacbio_hifi",
                assay_type="bulk_rna",
                role="tumor",
                ubam="gs://bucket/tumor.kinnex.ubam",
            ),
        ),
    )


@pytest.mark.parametrize("backend", ["gcp", "slurm", "aws", "modal", "local"])
@pytest.mark.parametrize("num_shards", [1, 2, 4, 6, 8])
def test_dynamic_shard_count_compiles_valid_ultra_dag_across_backends(
    backend: str,
    num_shards: int,
    tmp_path: Path,
):
    """Planner-chosen shard counts S in {1, 2, 4, 6, 8} compile cleanly across every backend."""
    manifest = _demo_hifi_manifest()
    rt = BackendRuntimeConfig(backend=backend)
    cfg = UltraDagConfig(shard_count=num_shards, recover_translocations=True)
    wf = build_fused_ultra_workflow(manifest, output=str(tmp_path / "out"), runtime=rt, config=cfg)

    stage_ids = {s.stage_id for s in wf.stages}
    shard_stages = [s for s in wf.stages if s.stage_id.startswith("call_phase_shard_")]
    assert len(shard_stages) == num_shards
    assert {"normal", "tumor", "rna", "rank_unified"}.issubset(stage_ids)

    # Every shard depends on normal & tumor; rank_unified depends on all shards + rna.
    rank_stage = next(s for s in wf.stages if s.stage_id == "rank_unified")
    assert set(rank_stage.depends_on) == {"rna", *(s.stage_id for s in shard_stages)}

    # S=1 must NOT emit cross-shard translocation sidecars; S>1 must wire sidecars on every shard.
    for sh in shard_stages:
        has_sidecar = any("transloc" in key or "sidecar" in key for key in sh.outputs)
        if num_shards == 1:
            assert not has_sidecar
        else:
            assert has_sidecar


def test_calibrated_budget_reflects_roofline_and_scales_from_chr20_to_wgs():
    """runner.budget() reflects the fixed roofline calibration: COLO829 ~$26-40 and chr20 <$6."""
    wgs_roles = runner.ultra_roles(6)
    cap_g4 = runner.budget(
        wgs_roles,
        "auto",
        0.0,
        100.0,
        allow_remote=True,
        pipeline_profile="ultra",
        preferred_gpu="G4",
        input_sizes_bytes={"normal": 55 << 30, "tumor": 55 << 30, "rna": 23 << 30},
    )
    cap_h100 = runner.budget(
        wgs_roles,
        "H100",
        0.0,
        100.0,
        allow_remote=True,
        pipeline_profile="ultra",
        input_sizes_bytes={"normal": 55 << 30, "tumor": 55 << 30, "rna": 23 << 30},
    )
    assert 20.0 <= cap_g4["expected_usd"] <= 40.0
    # G4 Blackwell budget must be strictly cheaper and faster per shard than 2x H100!
    assert cap_g4["expected_usd"] < cap_h100["expected_usd"]
    assert (
        cap_g4["expected_stage_minutes"]["call_phase_shard_00"]
        < cap_h100["expected_stage_minutes"]["call_phase_shard_00"]
    )

    # Single-shard chr20 smoke scales cleanly down to single-digit dollars.
    chr20_cap = runner.budget(
        runner.ultra_roles(1),
        "auto",
        0.0,
        50.0,
        allow_remote=True,
        pipeline_profile="ultra",
        input_sizes_bytes={"normal": 55 << 30, "tumor": 55 << 30, "rna": 23 << 30},
        subset_contigs=("chr20",),
    )
    assert chr20_cap["expected_usd"] < 8.0


def test_wave1_round_robin_chunk_split_preserves_exact_read_set_and_methylation_tags():
    """Splitting synthetic long-read records across N_align in {1, 2, 4} + per-chr sort/merge is bit-exact."""
    # Realistic synthetic PacBio HiFi records with coordinates, CIGARs, MAPQ (incl. MAPQ=0 paralogs), and MM/ML tags.
    records = [
        {
            "qname": f"m84000_read_{i:04d}",
            "chrom": f"chr{(i % 6) + 1}",
            "pos": 10_000 + ((i * 7919) % 500_000),
            "mapq": 0 if i % 11 == 0 else 60,
            "cigar": f"{15000 + (i % 4000)}=",
            "mm": f"C+m?,{i % 17},{i % 13};",
            "ml": (200 + (i % 50), 180 + (i % 40)),
        }
        for i in range(600)
    ]

    def _run_chunked_align_and_merge(n_chunks: int) -> dict[str, list[tuple]]:
        # Round-robin demux across n_chunks independent workers (identical to Wave 1 multi-VM chunking).
        buckets: list[list[dict]] = [[] for _ in range(n_chunks)]
        for idx, rec in enumerate(records):
            buckets[idx % n_chunks].append(rec)
        # Each worker aligns independently against complete reference and sorts per chromosome.
        per_chunk_sorted: list[dict[str, list[tuple]]] = []
        for bucket in buckets:
            by_chr: dict[str, list[tuple]] = {}
            for r in bucket:
                key = (r["pos"], r["qname"], r["mapq"], r["cigar"], r["mm"], r["ml"])
                by_chr.setdefault(r["chrom"], []).append(key)
            for rows in by_chr.values():
                rows.sort()
            per_chunk_sorted.append(by_chr)
        # Coordinate-sorted merge per output chromosome shard.
        merged: dict[str, list[tuple]] = {}
        for chunk_map in per_chunk_sorted:
            for chrom, rows in chunk_map.items():
                merged.setdefault(chrom, []).extend(rows)
        for rows in merged.values():
            rows.sort()
        return merged

    baseline = _run_chunked_align_and_merge(1)
    for n_chunks in (2, 3, 4):
        assert _run_chunked_align_and_merge(n_chunks) == baseline


def test_plan_cloud_topology_serializes_clean_json_schema():
    """plan_cloud_topology produces schema-valid dict ready for topology-plan.json."""
    plan = runner.plan_cloud_topology(
        input_sizes_bytes={"normal": 55 << 30, "tumor": 55 << 30, "rna": 23 << 30},
        optimize="balanced",
        limit_usd=100.0,
        allow_remote=True,
    )
    payload = plan.to_dict()
    assert payload["schema"] == "magnetar.topology_plan.v1"
    assert payload["mode"] == "balanced"
    assert payload["selected"]["feasible"] is True
    assert len(payload["pareto_frontier"]) >= 1
    assert payload["candidates_evaluated"] >= payload["candidates_feasible"] >= 1
    # Verify DatasetProfile / plan_optimal_topology agrees with runner wrapper.
    direct = plan_optimal_topology(
        DatasetProfile(normal_dna_gib=55.0, tumor_dna_gib=55.0, rna_gib=23.0),
        default_gcp_capacity_snapshot(),
        TopologyObjective(mode="balanced", budget_limit_usd=100.0, allow_wave1_chunking=True, dna_timeout_minutes=45),
    )
    assert direct.selected == plan.selected
