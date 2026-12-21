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
    PyCloneVIMatrix,
    PyCloneVIMatrixRow,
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
