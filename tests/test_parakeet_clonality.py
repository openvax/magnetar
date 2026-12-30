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

"""Tests for first-party Parakeet GPU/multicore variational clonal deconvolution."""

from __future__ import annotations

import importlib
import json
import random
from pathlib import Path

import pytest

from magnetar import (
    PARAKEET_CLONALITY_SCHEMA,
    ParakeetClonalityConfig,
    ParakeetClonalityRunResult,
    PyCloneVIMatrix,
    PyCloneVIMatrixRow,
    PyCloneVIResultRow,
    PyCloneVIResults,
    check_clonality_fit_health,
    compute_matrix_sensitivity,
    resolve_parakeet_clonality_backend,
    run_parakeet_clonality_fit,
    verify_vaxrank_pyclone_vi_tsv,
)


def _synthetic_three_clone_matrix(*, per_clone: int = 15, seed: int = 7) -> tuple[PyCloneVIMatrix, dict[str, int]]:
    """Build a deterministic 3-sample, 3-clone nuclear-SNV count matrix."""
    rng = random.Random(seed)
    sample_ids = ("S_PRIMARY", "S_MET_LIVER", "S_RELAPSE")
    purities = (0.75, 0.65, 0.80)
    true_ccfs = (
        (0.95, 0.90, 0.90),  # Clone 0: truncal
        (0.55, 0.15, 0.60),  # Clone 1: relapse-dominant subclone
        (0.10, 0.70, 0.15),  # Clone 2: liver-met-enriched subclone
    )
    rows: list[PyCloneVIMatrixRow] = []
    truth: dict[str, int] = {}
    mut_idx = 0
    for clone_idx, ccfs in enumerate(true_ccfs):
        for _ in range(per_clone):
            mut_idx += 1
            mid = f"chr1:{100_000 + mut_idx * 1000}:A:G"
            truth[mid] = clone_idx
            major_cn = 2 if (mut_idx % 3 == 0) else 1
            minor_cn = 1
            tot_cn = major_cn + minor_cn
            mult = 1
            for sid, pur, phi in zip(sample_ids, purities, ccfs, strict=True):
                denom = (1.0 - pur) * 2.0 + pur * tot_cn
                vaf = max(0.001, min(0.999, (pur * mult * phi) / denom))
                depth = 160
                alt = sum(1 for _ in range(depth) if rng.random() < vaf)
                ref = depth - alt
                rows.append(
                    PyCloneVIMatrixRow(
                        mutation_id=mid,
                        sample_id=sid,
                        ref_counts=ref,
                        alt_counts=alt,
                        major_cn=major_cn,
                        minor_cn=minor_cn,
                        normal_cn=2,
                        tumour_content=pur,
                    )
                )
    retained_ids = tuple(sorted(truth))
    matrix = PyCloneVIMatrix(
        patient_id="PT_PARAKEET",
        genome_build="GRCh38",
        sample_ids=sample_ids,
        retained_mutation_ids=retained_ids,
        rows=tuple(rows),
        excluded_loci=(),
        exclusion_counts_by_reason={},
        callable_site_summary={"total_union_loci": mut_idx, "callable_loci": mut_idx, "excluded_loci": 0},
        sensitivity=compute_matrix_sensitivity(rows),
        validation_errors=(),
        input_provenance={"source": "synthetic_unit_test"},
    )
    return matrix, truth


def _cluster_purity(results_rows, truth: dict[str, int]) -> float:
    by_cluster: dict[str, dict[int, int]] = {}
    seen: set[str] = set()
    for r in results_rows:
        if r.mutation_id in seen:
            continue
        seen.add(r.mutation_id)
        counts = by_cluster.setdefault(r.cluster_id, {})
        t = truth[r.mutation_id]
        counts[t] = counts.get(t, 0) + 1
    correct = sum(max(c.values()) for c in by_cluster.values())
    return correct / max(1, len(seen))


def test_parakeet_clonality_config_validation():
    cfg = ParakeetClonalityConfig()
    assert cfg.density == "beta-binomial"
    assert cfg.backend == "auto"

    with pytest.raises(ValueError, match="num_clusters"):
        ParakeetClonalityConfig(num_clusters=0)
    with pytest.raises(ValueError, match="density"):
        ParakeetClonalityConfig(density="poisson")
    with pytest.raises(ValueError, match="backend"):
        ParakeetClonalityConfig(backend="bogus")
    with pytest.raises(ValueError, match="beta_binomial_precision"):
        ParakeetClonalityConfig(beta_binomial_precision=-1.0)
    with pytest.raises(ValueError, match="error_rate"):
        ParakeetClonalityConfig(error_rate=0.6)
    assert resolve_parakeet_clonality_backend("python") == "python"


@pytest.mark.parametrize("density", ["beta-binomial", "binomial"])
def test_parakeet_clonality_pure_python_recovery_and_vaxrank_export(tmp_path: Path, density: str):
    matrix, truth = _synthetic_three_clone_matrix(per_clone=12, seed=11)
    out_dir = tmp_path / f"out_{density}"
    run = run_parakeet_clonality_fit(
        matrix,
        config=ParakeetClonalityConfig(
            num_clusters=6,
            num_restarts=4,
            num_grid_points=50,
            max_iters=100,
            density=density,
            seed=42,
            backend="python",
        ),
        output_dir=out_dir,
        export_vaxrank=True,
    )
    assert run.backend_used == "python"
    assert run.converged is True
    assert 3 <= run.active_clusters <= 4
    assert _cluster_purity(run.results.rows, truth) >= 0.95
    # Verify the 3 largest clusters recover the 3 true multi-sample CCF trajectories closely.
    by_cid: dict[str, dict[str, float]] = {}
    cid_sizes: dict[str, int] = {}
    for r in run.results.rows:
        by_cid.setdefault(r.cluster_id, {})[r.sample_id] = r.cellular_prevalence
    for r in run.results.rows:
        if r.sample_id == matrix.sample_ids[0]:
            cid_sizes[r.cluster_id] = cid_sizes.get(r.cluster_id, 0) + 1
    top3 = [
        tuple(by_cid[cid][s] for s in matrix.sample_ids)
        for cid, _ in sorted(cid_sizes.items(), key=lambda kv: -kv[1])[:3]
    ]
    for target_ccf in ((0.95, 0.90, 0.90), (0.55, 0.15, 0.60), (0.10, 0.70, 0.15)):
        best_err = min(max(abs(a - b) for a, b in zip(est, target_ccf, strict=True)) for est in top3)
        assert best_err < 0.12, f"No recovered cluster matched {target_ccf}: got {top3}"
    assert run.results.ancestry_inferred is False
    assert run.to_dict()["schema"] == PARAKEET_CLONALITY_SCHEMA

    assert run.results_tsv is not None and run.results_tsv.is_file()
    assert run.provenance_json is not None and run.provenance_json.is_file()
    prov = json.loads(run.provenance_json.read_text(encoding="utf-8"))
    assert prov["solver"] == "magnetar.parakeet_clonality"
    assert prov["ancestry_inferred"] is False
    assert prov["backend_used"] == "python"

    assert run.vaxrank_export is not None
    assert run.vaxrank_export.results_tsv.is_file()
    assert run.vaxrank_export.provenance_json.is_file()
    check = verify_vaxrank_pyclone_vi_tsv(run.vaxrank_export.results_tsv)
    assert check["mutation_count"] == len(truth)
    assert check["ancestry_inferred"] is False


def test_parakeet_clonality_numpy_and_parakeet_backend_parity():
    matrix, truth = _synthetic_three_clone_matrix(per_clone=12, seed=19)
    py_run = run_parakeet_clonality_fit(
        matrix,
        config=ParakeetClonalityConfig(
            num_clusters=6,
            num_restarts=4,
            num_grid_points=50,
            max_iters=100,
            density="beta-binomial",
            seed=7,
            backend="python",
        ),
        export_vaxrank=False,
    )
    assert py_run.active_clusters == 3

    try:
        importlib.import_module("numpy")
        has_numpy = True
    except ImportError:
        has_numpy = False

    if has_numpy:
        np_run = run_parakeet_clonality_fit(
            matrix,
            config=ParakeetClonalityConfig(
                num_clusters=6,
                num_restarts=4,
                num_grid_points=50,
                max_iters=100,
                density="beta-binomial",
                seed=7,
                backend="numpy",
            ),
            export_vaxrank=False,
        )
        assert np_run.backend_used == "numpy"
        assert np_run.active_clusters == 3
        assert _cluster_purity(np_run.results.rows, truth) >= 0.95
        assert abs(np_run.elbo - py_run.elbo) < 2.0

    try:
        par = importlib.import_module("parakeet")
    except ImportError:
        return

    avail = par.available_backends()
    for sub in ("openmp", "metal", "cuda"):
        if avail.get(sub) != "ok":
            continue
        par_run = run_parakeet_clonality_fit(
            matrix,
            config=ParakeetClonalityConfig(
                num_clusters=6,
                num_restarts=4,
                num_grid_points=50,
                max_iters=100,
                density="beta-binomial",
                seed=7,
                backend=f"parakeet:{sub}",
            ),
            export_vaxrank=False,
        )
        assert par_run.backend_used == f"parakeet:{sub}"
        assert par_run.active_clusters == 3
        assert _cluster_purity(par_run.results.rows, truth) >= 0.95
        assert abs(par_run.elbo - py_run.elbo) < 2.5


def test_parakeet_clonality_single_sample_large_n_no_symmetry_collapse():
    """#314: Single-sample large-N WGS fit must not collapse onto 1/K symmetric posteriors."""
    rng = random.Random(314)
    rows: list[PyCloneVIMatrixRow] = []
    mut_ids: list[str] = []
    # 480 clonal SNVs (CCF=0.95) + 120 subclonal SNVs (CCF=0.45) at 100% purity, CN=2 (1+1).
    for idx in range(480):
        mid = f"chr1:{100_000 + idx * 500}:A:G"
        mut_ids.append(mid)
        dp = 60
        alt = sum(1 for _ in range(dp) if rng.random() < 0.475)
        rows.append(PyCloneVIMatrixRow(mid, "TUMOR", dp - alt, alt, major_cn=1, minor_cn=1, normal_cn=2, tumour_content=1.0))
    for idx in range(120):
        mid = f"chr2:{100_000 + idx * 500}:C:T"
        mut_ids.append(mid)
        dp = 60
        alt = sum(1 for _ in range(dp) if rng.random() < 0.225)
        rows.append(PyCloneVIMatrixRow(mid, "TUMOR", dp - alt, alt, major_cn=1, minor_cn=1, normal_cn=2, tumour_content=1.0))

    matrix = PyCloneVIMatrix(
        patient_id="PT_SINGLE_WGS",
        genome_build="GRCh38",
        sample_ids=("TUMOR",),
        retained_mutation_ids=tuple(sorted(mut_ids)),
        rows=tuple(rows),
        excluded_loci=(),
        exclusion_counts_by_reason={},
        callable_site_summary={"total_union_loci": len(rows), "callable_loci": len(rows), "excluded_loci": 0},
        sensitivity=compute_matrix_sensitivity(rows),
        validation_errors=(),
        input_provenance={"source": "single_sample_regression_314"},
    )
    cfg = ParakeetClonalityConfig(num_clusters=8, num_restarts=5, num_grid_points=50, seed=42, backend="auto")
    fit = run_parakeet_clonality_fit(matrix, config=cfg, export_vaxrank=False)
    health = check_clonality_fit_health(fit)
    assert health["healthy"] is True
    assert health["symmetry_collapse"] is False
    assert health["median_assignment_prob"] >= 0.80
    assert fit.active_clusters >= 2
    assert fit.provenance["fit_health"] == health

    # Verify clonal (~0.95) and subclonal (~0.45) modes are recovered cleanly.
    cluster_ccfs = sorted({round(r.cellular_prevalence, 3) for r in fit.results.rows})
    assert any(abs(c - 0.95) <= 0.08 for c in cluster_ccfs), f"Missing clonal peak in {cluster_ccfs}"
    assert any(abs(c - 0.45) <= 0.10 for c in cluster_ccfs), f"Missing subclonal peak in {cluster_ccfs}"


def test_check_clonality_fit_health_detects_one_over_k_collapse():
    """#314: Explicitly reject collapsed fits where every mutation sits at ~1/K assignment prob."""
    collapsed_rows = tuple(
        PyCloneVIResultRow(
            mutation_id=f"chr1:{1000 + i}:A:G",
            sample_id="TUMOR",
            cluster_id="0",
            cellular_prevalence=0.99,
            cellular_prevalence_std=0.0,
            cluster_assignment_prob=0.127287,
        )
        for i in range(50)
    )
    res = PyCloneVIResults(
        patient_id="PT_BAD",
        genome_build="GRCh38",
        sample_ids=("TUMOR",),
        rows=collapsed_rows,
        fit_provenance={"config": {"num_clusters": 8}},
        input_provenance={},
        ancestry_inferred=False,
    )
    run = ParakeetClonalityRunResult(
        patient_id="PT_BAD",
        results=res,
        backend_used="parakeet:openmp",
        elbo=-9000.0,
        best_restart=0,
        iterations=2,
        converged=True,
        wall_seconds=1.0,
        active_clusters=1,
        provenance={"config": {"num_clusters": 8}},
    )
    health = check_clonality_fit_health(run)
    assert health["healthy"] is False
    assert health["symmetry_collapse"] is True
    assert any("posterior_symmetry_collapse" in issue for issue in health["issues"])
