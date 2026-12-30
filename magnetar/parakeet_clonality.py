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

"""Parakeet GPU/multicore variational clonal deconstructor (PyClone-VI compatible).

Solves the exact same multi-sample nuclear-SNV genotype-state binomial /
beta-binomial variational mixture model as PyClone-VI, consuming Magnetar's
validated :class:`~magnetar.pyclone.PyCloneVIMatrix` (with technical-rerun
separation and full callable-site exclusion accounting) and emitting identical
:class:`~magnetar.pyclone.PyCloneVIResults` and Vaxrank ``--clonality-input``
tables (`ancestry_inferred=False`).

Execution tiers (strictly zero-dependency core; optional accelerators loaded lazily):
  1. **Parakeet** (``cuda`` -> ``openmp``/``gcd``/``threads``/``c`` -> ``metal``):
     fuses genotype-state log-likelihood computation and matrix-backed CAVI
     updates across CPU cores or NVIDIA CUDA / Apple Metal GPUs via ``@par.jit``.
  2. **NumPy** vectorized fallback when ``numpy`` is installed without ``parakeet``.
  3. **Pure-Python stdlib** exact reference fallback when neither is installed.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import logging
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

from .pyclone import (
    PYCLONE_VI_CAVEATS,
    PYCLONE_VI_PROVENANCE_SCHEMA,
    PYCLONE_VI_PROVENANCE_SCHEMA_VERSION,
    PYCLONE_VI_RESULT_COLUMNS,
    PyCloneVIMatrix,
    PyCloneVIResultRow,
    PyCloneVIResults,
    PyCloneVIVaxrankExport,
    export_pyclone_vi_for_vaxrank,
    validate_pyclone_vi_matrix,
)

np: Any
try:
    np = importlib.import_module("numpy")
except ImportError:  # pragma: no cover - zero-dep stdlib fallback
    np = None

PARAKEET_CLONALITY_SCHEMA = "magnetar.parakeet_clonality.v1"
VALID_PARAKEET_DENSITIES = frozenset({"binomial", "beta-binomial"})
VALID_PARAKEET_BACKENDS = frozenset(
    {
        "auto",
        "parakeet",
        "parakeet:cuda",
        "parakeet:metal",
        "parakeet:openmp",
        "parakeet:gcd",
        "parakeet:threads",
        "parakeet:c",
        "numpy",
        "python",
    }
)


@dataclass(frozen=True)
class ParakeetClonalityConfig:
    """Configuration for GPU/multicore variational multi-sample clonal clustering."""

    num_clusters: int = 20
    num_restarts: int = 10
    num_grid_points: int = 100
    max_iters: int = 200
    convergence_tol: float = 1e-6
    density: str = "beta-binomial"
    beta_binomial_precision: float = 1000.0
    dirichlet_alpha: float = 1.0
    error_rate: float = 0.001
    seed: int = 42
    backend: str = "auto"

    def __post_init__(self) -> None:
        for name in ("num_clusters", "num_restarts", "num_grid_points", "max_iters", "seed"):
            val = getattr(self, name)
            if type(val) is not int or val < 1:
                raise ValueError(f"{name} must be an integer >= 1; got {val!r}")
        if self.density not in VALID_PARAKEET_DENSITIES:
            raise ValueError(f"density must be one of {sorted(VALID_PARAKEET_DENSITIES)}; got {self.density!r}")
        if self.backend not in VALID_PARAKEET_BACKENDS:
            raise ValueError(f"backend must be one of {sorted(VALID_PARAKEET_BACKENDS)}; got {self.backend!r}")
        if not math.isfinite(self.beta_binomial_precision) or self.beta_binomial_precision <= 0:
            raise ValueError("beta_binomial_precision must be finite and > 0")
        if not math.isfinite(self.dirichlet_alpha) or self.dirichlet_alpha <= 0:
            raise ValueError("dirichlet_alpha must be finite and > 0")
        if not math.isfinite(self.error_rate) or not (0.0 < self.error_rate < 0.5):
            raise ValueError("error_rate must be finite and in (0, 0.5)")
        if not math.isfinite(self.convergence_tol) or self.convergence_tol <= 0:
            raise ValueError("convergence_tol must be finite and > 0")

    def to_dict(self) -> dict[str, Any]:
        return {
            "num_clusters": self.num_clusters,
            "num_restarts": self.num_restarts,
            "num_grid_points": self.num_grid_points,
            "max_iters": self.max_iters,
            "convergence_tol": self.convergence_tol,
            "density": self.density,
            "beta_binomial_precision": self.beta_binomial_precision,
            "dirichlet_alpha": self.dirichlet_alpha,
            "error_rate": self.error_rate,
            "seed": self.seed,
            "backend": self.backend,
        }


@dataclass(frozen=True)
class ParakeetClonalityRunResult:
    """Output of variational clonal deconvolution with backend & ELBO provenance."""

    patient_id: str
    results: PyCloneVIResults
    backend_used: str
    elbo: float
    best_restart: int
    iterations: int
    converged: bool
    wall_seconds: float
    active_clusters: int
    provenance: dict[str, Any]
    results_tsv: Path | None = None
    provenance_json: Path | None = None
    vaxrank_export: PyCloneVIVaxrankExport | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": PARAKEET_CLONALITY_SCHEMA,
            "patient_id": self.patient_id,
            "backend_used": self.backend_used,
            "elbo": self.elbo,
            "best_restart": self.best_restart,
            "iterations": self.iterations,
            "converged": self.converged,
            "wall_seconds": self.wall_seconds,
            "active_clusters": self.active_clusters,
            "num_mutations": len({r.mutation_id for r in self.results.rows}),
            "num_samples": len(self.results.sample_ids),
            "results_tsv": str(self.results_tsv) if self.results_tsv else None,
            "provenance_json": str(self.provenance_json) if self.provenance_json else None,
            "vaxrank_export": self.vaxrank_export.to_dict() if self.vaxrank_export else None,
            "provenance": self.provenance,
        }


def _try_import_numpy() -> Any | None:
    return np


def _try_import_parakeet() -> Any | None:
    try:
        return importlib.import_module("parakeet")
    except ImportError:
        return None


def resolve_parakeet_clonality_backend(requested: str = "auto") -> str:
    """Resolve the fastest available execution backend for clonal deconvolution."""
    if requested not in VALID_PARAKEET_BACKENDS:
        raise ValueError(f"Unsupported backend {requested!r}")
    if requested == "python":
        return "python"
    np_mod = _try_import_numpy()
    if requested == "numpy":
        if np_mod is None:
            raise RuntimeError("numpy backend requested, but numpy is not installed")
        return "numpy"
    par_mod = _try_import_parakeet()
    if requested.startswith("parakeet:"):
        sub = requested.split(":", 1)[1]
        if par_mod is None or np_mod is None:
            raise RuntimeError(f"{requested} requested, but parakeet/numpy is not installed")
        avail = par_mod.available_backends()
        if avail.get(sub) != "ok":
            raise RuntimeError(f"Parakeet backend {sub!r} is unavailable: {avail.get(sub)}")
        return requested
    if par_mod is not None and np_mod is not None:
        avail = par_mod.available_backends()
        for candidate in ("cuda", "openmp", "gcd", "threads", "c", "metal"):
            if avail.get(candidate) == "ok":
                return f"parakeet:{candidate}"
    if requested == "parakeet":
        raise RuntimeError("parakeet backend requested, but parakeet/numpy is unavailable")
    if np_mod is not None:
        return "numpy"
    return "python"


# ---------------------------------------------------------------------------
# Parakeet-compilable pure array kernels (module-level functions with source)
# ---------------------------------------------------------------------------


def _lgamma_lanczos_array(x: Any) -> Any:
    """9-term Lanczos approximation of ``lgamma(x)`` in pure array arithmetic (exact to ~1e-15)."""
    z = x - 1.0
    acc = (
        0.99999999999980993
        + 676.5203681218851 / (z + 1.0)
        - 1259.1392167224028 / (z + 2.0)
        + 771.32342877765313 / (z + 3.0)
        - 176.61502916214059 / (z + 4.0)
        + 12.507343278686905 / (z + 5.0)
        - 0.13857109526572012 / (z + 6.0)
        + 9.9843695780195716e-6 / (z + 7.0)
        + 1.5056327351493116e-7 / (z + 8.0)
    )
    t = z + 7.5
    return 0.9189385332046727 + (z + 0.5) * np.log(t) - t + np.log(acc)


def _binomial_loglik_single_mult(
    ref_counts: Any,
    alt_counts: Any,
    normal_cn: Any,
    total_cn: Any,
    purity: Any,
    error_rate: Any,
    grid: Any,
    mult: float,
) -> Any:
    """Binomial log-likelihood tensor ``[N, S, G]`` (up to data-only constant) for multiplicity ``mult``."""
    denom = (1.0 - purity) * normal_cn + purity * total_cn
    f_raw = (purity * mult * grid) / denom
    f_clamped = np.minimum(np.maximum(f_raw, 0.0), 1.0)
    mu = (1.0 - error_rate) * f_clamped + error_rate * (1.0 - f_clamped)
    mu = np.minimum(np.maximum(mu, 1e-9), 1.0 - 1e-9)
    return alt_counts * np.log(mu) + ref_counts * np.log(1.0 - mu)


def _beta_binomial_loglik_single_mult(
    ref_counts: Any,
    alt_counts: Any,
    normal_cn: Any,
    total_cn: Any,
    purity: Any,
    error_rate: Any,
    grid: Any,
    mult: float,
    precision: float,
) -> Any:
    """Beta-binomial log-likelihood tensor ``[N, S, G]`` (up to data-only constant) for multiplicity ``mult``."""
    denom = (1.0 - purity) * normal_cn + purity * total_cn
    f_raw = (purity * mult * grid) / denom
    f_clamped = np.minimum(np.maximum(f_raw, 0.0), 1.0)
    mu = (1.0 - error_rate) * f_clamped + error_rate * (1.0 - f_clamped)
    mu = np.minimum(np.maximum(mu, 1e-9), 1.0 - 1e-9)
    alpha = precision * mu
    beta = precision * (1.0 - mu)
    return (
        _lgamma_lanczos_array(alt_counts + alpha)
        + _lgamma_lanczos_array(ref_counts + beta)
        - _lgamma_lanczos_array(alt_counts + ref_counts + precision)
        - _lgamma_lanczos_array(alpha)
        - _lgamma_lanczos_array(beta)
        + _lgamma_lanczos_array(precision + 0.0 * mu)
    )


def _lgamma_lanczos_f32(x: Any) -> Any:
    """Float32 Lanczos approximation of ``lgamma(x)`` for Apple Metal GPUs (no float64)."""
    z = x - np.float32(1.0)
    acc = (
        np.float32(0.99999999999980993)
        + np.float32(676.5203681218851) / (z + np.float32(1.0))
        - np.float32(1259.1392167224028) / (z + np.float32(2.0))
        + np.float32(771.32342877765313) / (z + np.float32(3.0))
        - np.float32(176.61502916214059) / (z + np.float32(4.0))
        + np.float32(12.507343278686905) / (z + np.float32(5.0))
        - np.float32(0.13857109526572012) / (z + np.float32(6.0))
        + np.float32(9.9843695780195716e-6) / (z + np.float32(7.0))
        + np.float32(1.5056327351493116e-7) / (z + np.float32(8.0))
    )
    t = z + np.float32(7.5)
    return np.float32(0.9189385332046727) + (z + np.float32(0.5)) * np.log(t) - t + np.log(acc)


def _binomial_loglik_single_mult_f32(
    ref_counts: Any,
    alt_counts: Any,
    normal_cn: Any,
    total_cn: Any,
    purity: Any,
    error_rate: Any,
    grid: Any,
    mult: Any,
) -> Any:
    """Float32 binomial log-likelihood tensor ``[N, S, G]`` for Apple Metal GPUs."""
    one = np.float32(1.0)
    zero = np.float32(0.0)
    eps = np.float32(1e-6)
    denom = (one - purity) * normal_cn + purity * total_cn
    f_raw = (purity * mult * grid) / denom
    f_clamped = np.minimum(np.maximum(f_raw, zero), one)
    mu = (one - error_rate) * f_clamped + error_rate * (one - f_clamped)
    mu = np.minimum(np.maximum(mu, eps), one - eps)
    return alt_counts * np.log(mu) + ref_counts * np.log(one - mu)


def _beta_binomial_loglik_single_mult_f32(
    ref_counts: Any,
    alt_counts: Any,
    normal_cn: Any,
    total_cn: Any,
    purity: Any,
    error_rate: Any,
    grid: Any,
    mult: Any,
    precision: Any,
) -> Any:
    """Float32 beta-binomial log-likelihood tensor ``[N, S, G]`` for Apple Metal GPUs."""
    one = np.float32(1.0)
    zero = np.float32(0.0)
    eps = np.float32(1e-6)
    denom = (one - purity) * normal_cn + purity * total_cn
    f_raw = (purity * mult * grid) / denom
    f_clamped = np.minimum(np.maximum(f_raw, zero), one)
    mu = (one - error_rate) * f_clamped + error_rate * (one - f_clamped)
    mu = np.minimum(np.maximum(mu, eps), one - eps)
    alpha = precision * mu
    beta = precision * (one - mu)
    return (
        _lgamma_lanczos_f32(alt_counts + alpha)
        + _lgamma_lanczos_f32(ref_counts + beta)
        - _lgamma_lanczos_f32(alt_counts + ref_counts + precision)
        - _lgamma_lanczos_f32(alpha)
        - _lgamma_lanczos_f32(beta)
        + _lgamma_lanczos_f32(precision + zero * mu)
    )


def _log_softmax_last_axis(logits: Any) -> Any:
    """Numerically stable log-softmax along the last dimension of a 2D array."""
    m = np.max(logits, axis=1, keepdims=True)
    shifted = logits - m
    lse = np.log(np.sum(np.exp(shifted), axis=1, keepdims=True))
    return shifted - lse


def _cavi_theta_update(gamma: Any, log_lik_flat: Any) -> Any:
    """Compute unnormalized cluster grid log-posteriors ``gamma.T @ log_lik_flat`` -> ``[K, S*G]``."""
    return np.dot(gamma.T, log_lik_flat)


def _cavi_gamma_logits(log_lik_flat: Any, theta_flat: Any, log_pi: Any) -> Any:
    """Compute unnormalized mutation-cluster log-responsibilities ``log_lik_flat @ theta_flat.T + log_pi``."""
    return np.dot(log_lik_flat, theta_flat.T) + log_pi


# Cache compiled Parakeet specializations per backend name.
_COMPILED_CACHE: dict[tuple[str, str], Any] = {}


def _get_parakeet_kernel(par_mod: Any, sub_backend: str, fn: Any) -> Any:
    key = (sub_backend, fn.__name__)
    cached = _COMPILED_CACHE.get(key)
    if cached is not None:
        return cached
    compiled = par_mod.jit(fn, backend=sub_backend)
    _COMPILED_CACHE[key] = compiled
    return compiled


def _digamma_scalar(x: float) -> float:
    """Accurate pure-Python digamma ``psi(x)`` for positive real ``x``."""
    result = 0.0
    while x < 8.0:
        result -= 1.0 / x
        x += 1.0
    inv = 1.0 / x
    inv2 = inv * inv
    result += math.log(x) - 0.5 * inv - inv2 * (1.0 / 12.0 - inv2 * (1.0 / 120.0 - inv2 / 252.0))
    return result


def check_clonality_fit_health(result: ParakeetClonalityRunResult) -> dict[str, Any]:
    """Audit a fitted clonal deconvolution result for convergence and posterior collapse (#314).

    Parameters
    ----------
    result : ParakeetClonalityRunResult
        Completed fit returned by :func:`run_parakeet_clonality_fit`.

    Returns
    -------
    dict[str, Any]
        Structured health summary with ``healthy``, ``converged``,
        ``symmetry_collapse``, ``valid_ccf_range``, ``median_assignment_prob``,
        ``min_assignment_prob``, and ``issues``.
    """
    rows = result.results.rows
    issues: list[str] = []
    if not rows:
        return {
            "healthy": False,
            "converged": bool(result.converged),
            "symmetry_collapse": False,
            "valid_ccf_range": False,
            "median_assignment_prob": 0.0,
            "min_assignment_prob": 0.0,
            "num_clusters_configured": int((result.provenance.get("config") or {}).get("num_clusters", 1)),
            "issues": ["empty_clonality_results"],
        }

    # Deduplicate per-mutation assignment probabilities across multi-sample rows.
    prob_by_mut: dict[str, float] = {}
    ccfs_valid = True
    for row in rows:
        if not math.isfinite(row.cellular_prevalence) or not (0.0 <= row.cellular_prevalence <= 1.0):
            ccfs_valid = False
        if row.mutation_id not in prob_by_mut:
            prob_by_mut[row.mutation_id] = float(row.cluster_assignment_prob)

    probs = sorted(prob_by_mut.values())
    mid = len(probs) // 2
    median_prob = probs[mid] if len(probs) % 2 == 1 else 0.5 * (probs[mid - 1] + probs[mid])
    min_prob = probs[0]
    cfg_k = max(1, int((result.provenance.get("config") or {}).get("num_clusters", 1)))
    eff_k = min(cfg_k, len(probs))
    collapse_thresh = 1.5 / float(eff_k) if eff_k > 1 else 0.0
    symmetry_collapse = eff_k > 1 and median_prob <= collapse_thresh

    if not result.converged:
        issues.append("cavi_did_not_converge")
    if symmetry_collapse:
        issues.append(
            f"posterior_symmetry_collapse(median_prob={median_prob:.4f} <= {collapse_thresh:.4f} for K={eff_k})"
        )
    if not ccfs_valid:
        issues.append("invalid_ccf_range")

    return {
        "healthy": len(issues) == 0,
        "converged": bool(result.converged),
        "symmetry_collapse": symmetry_collapse,
        "valid_ccf_range": ccfs_valid,
        "median_assignment_prob": round(median_prob, 6),
        "min_assignment_prob": round(min_prob, 6),
        "num_clusters_configured": eff_k,
        "issues": issues,
    }


def _select_initial_ccf_centers(
    phi_hat: list[list[float]],
    n_clust: int,
    restart_idx: int,
    py_rng: random.Random,
) -> list[list[float]]:
    """Build symmetry-breaking initial cluster CCF centers ``[K][S]`` in ``[0.01, 0.99]`` (#314)."""
    n_mut = len(phi_hat)
    n_samp = len(phi_hat[0])
    if restart_idx == 0:
        if n_samp == 1:
            if n_clust == 1:
                return [[0.5]]
            return [[0.08 + (0.88 * k) / (n_clust - 1)] for k in range(n_clust)]
        # Deterministic farthest-point seeding across multi-sample empirical MAP CCFs.
        chosen_idx = [0]
        for _ in range(1, n_clust):
            best_i = 0
            best_d = -1.0
            for i in range(n_mut):
                d_min = min(
                    sum((phi_hat[i][s] - phi_hat[c][s]) ** 2 for s in range(n_samp))
                    for c in chosen_idx
                )
                if d_min > best_d:
                    best_d = d_min
                    best_i = i
            chosen_idx.append(best_i)
        return [[min(0.99, max(0.01, phi_hat[idx][s])) for s in range(n_samp)] for idx in chosen_idx]

    # Randomized k-means++ seeding over empirical MAP CCFs with mild jitter.
    chosen_idx = [py_rng.randrange(n_mut)]
    for _ in range(1, n_clust):
        d2 = [
            min(
                sum((phi_hat[i][s] - phi_hat[c][s]) ** 2 for s in range(n_samp))
                for c in chosen_idx
            )
            for i in range(n_mut)
        ]
        tot = sum(d2)
        if tot > 1e-12:
            target = py_rng.random() * tot
            acc = 0.0
            pick = n_mut - 1
            for i, w in enumerate(d2):
                acc += w
                if acc >= target:
                    pick = i
                    break
            chosen_idx.append(pick)
        else:
            chosen_idx.append(py_rng.randrange(n_mut))
    centers: list[list[float]] = []
    for idx in chosen_idx:
        centers.append(
            [min(0.99, max(0.01, phi_hat[idx][s] + py_rng.gauss(0.0, 0.03))) for s in range(n_samp)]
        )
    return centers


def _prepare_matrix_tensors(
    matrix: PyCloneVIMatrix,
    *,
    error_rate: float = 0.001,
) -> tuple[list[str], list[str], list[list[dict[str, float]]]]:
    """Order a validated PyCloneVIMatrix into canonical ``[N_mut][S_sample]`` grid records."""
    by_mut: dict[str, dict[str, dict[str, float]]] = {}
    sample_set: set[str] = set()
    for row in matrix.rows:
        sample_set.add(row.sample_id)
        by_mut.setdefault(row.mutation_id, {})[row.sample_id] = {
            "ref_counts": float(row.ref_counts),
            "alt_counts": float(row.alt_counts),
            "normal_cn": float(row.normal_cn),
            "major_cn": float(row.major_cn),
            "minor_cn": float(row.minor_cn),
            "purity": float(row.tumour_content),
            "error_rate": float(error_rate),
        }
    mut_ids = sorted(by_mut)
    sample_ids = sorted(sample_set)
    table = [[by_mut[m][s] for s in sample_ids] for m in mut_ids]
    return mut_ids, sample_ids, table


def _fit_array_backend(
    mut_ids: list[str],
    sample_ids: list[str],
    table: list[list[dict[str, float]]],
    cfg: ParakeetClonalityConfig,
    backend_used: str,
) -> tuple[list[int], list[float], list[list[float]], list[list[float]], float, int, int, bool]:
    """Run vectorized emission + multi-restart CAVI on Parakeet (GPU/multicore) or NumPy."""
    np = _try_import_numpy()
    assert np is not None
    use_parakeet = backend_used.startswith("parakeet:")
    par_mod = _try_import_parakeet() if use_parakeet else None
    sub_backend = backend_used.split(":", 1)[1] if use_parakeet else ""
    dtype = np.float32 if sub_backend == "metal" else np.float64

    n_mut = len(mut_ids)
    n_samp = len(sample_ids)
    n_grid = cfg.num_grid_points
    n_clust = min(cfg.num_clusters, n_mut)

    ref_arr = np.array([[[cell["ref_counts"]] for cell in row] for row in table], dtype=dtype)
    alt_arr = np.array([[[cell["alt_counts"]] for cell in row] for row in table], dtype=dtype)
    norm_arr = np.array([[[cell["normal_cn"]] for cell in row] for row in table], dtype=dtype)
    maj_arr = np.array([[[max(1.0, cell["major_cn"])] for cell in row] for row in table], dtype=dtype)
    tot_arr = np.array([[[max(1.0, cell["major_cn"] + cell["minor_cn"])] for cell in row] for row in table], dtype=dtype)
    pur_arr = np.array([[[cell["purity"]] for cell in row] for row in table], dtype=dtype)
    err_arr = np.array([[[cell["error_rate"]] for cell in row] for row in table], dtype=dtype)

    grid_1d = np.linspace(0.5 / n_grid, 1.0 - 0.5 / n_grid, n_grid, dtype=dtype)
    grid_3d = grid_1d.reshape((1, 1, n_grid))

    max_mult = max(1, int(np.max(maj_arr)))
    use_f32 = sub_backend == "metal"
    binom_impl = _binomial_loglik_single_mult_f32 if use_f32 else _binomial_loglik_single_mult
    bb_impl = _beta_binomial_loglik_single_mult_f32 if use_f32 else _beta_binomial_loglik_single_mult

    def _safe_parakeet_kernel(impl_fn):
        if not (use_parakeet and par_mod is not None):
            return impl_fn
        try:
            compiled = _get_parakeet_kernel(par_mod, sub_backend, impl_fn)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Parakeet kernel compilation failed for %s (%s); falling back to NumPy", impl_fn.__name__, exc)
            return impl_fn

        def _wrapped(*args, **kwargs):
            try:
                return compiled(*args, **kwargs)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Parakeet kernel execution failed for %s (%s); falling back to NumPy", impl_fn.__name__, exc)
                return impl_fn(*args, **kwargs)

        return _wrapped

    binom_fn = _safe_parakeet_kernel(binom_impl)
    bb_fn = _safe_parakeet_kernel(bb_impl)
    theta_fn = _safe_parakeet_kernel(_cavi_theta_update)
    gamma_fn = _safe_parakeet_kernel(_cavi_gamma_logits)
    lsm_fn = _safe_parakeet_kernel(_log_softmax_last_axis)

    # Marginalize uniformly over valid multiplicity states v in {1 .. max(1, major_cn)}.
    mult_terms = []
    prec_scalar = dtype(cfg.beta_binomial_precision) if use_f32 else float(cfg.beta_binomial_precision)
    for mult_v in range(1, max_mult + 1):
        mult_scalar = dtype(mult_v) if use_f32 else float(mult_v)
        if cfg.density == "binomial":
            ll_v = np.asarray(
                binom_fn(ref_arr, alt_arr, norm_arr, tot_arr, pur_arr, err_arr, grid_3d, mult_scalar),
                dtype=dtype,
            )
        else:
            ll_v = np.asarray(
                bb_fn(
                    ref_arr,
                    alt_arr,
                    norm_arr,
                    tot_arr,
                    pur_arr,
                    err_arr,
                    grid_3d,
                    mult_scalar,
                    prec_scalar,
                ),
                dtype=dtype,
            )
        valid_mask = maj_arr >= float(mult_v)
        ll_v = np.where(valid_mask, ll_v, dtype(-1e30))
        mult_terms.append(ll_v)

    stacked = np.stack(mult_terms, axis=0)  # [V, N, S, G]
    m_max = np.max(stacked, axis=0)
    log_lik = m_max + np.log(np.sum(np.exp(stacked - m_max), axis=0)) - np.log(maj_arr)
    log_lik_flat = np.ascontiguousarray(log_lik.reshape((n_mut, n_samp * n_grid)), dtype=dtype)

    # Constant log binomial coefficient term per (n, s) for exact ELBO reporting.
    log_comb_const = 0.0
    for row in table:
        for cell in row:
            a_i = int(cell["alt_counts"])
            r_i = int(cell["ref_counts"])
            log_comb_const += math.lgamma(a_i + r_i + 1) - math.lgamma(a_i + 1) - math.lgamma(r_i + 1)

    alpha0 = float(cfg.dirichlet_alpha)
    alpha_k = alpha0 / float(n_clust)
    log_prior_g = -math.log(float(n_grid))
    merge_tol = max(0.025, 1.5 / float(n_grid))
    py_rng = random.Random(cfg.seed)

    # Empirical MAP CCF per (mutation, sample) for symmetry-breaking k-means++ initialization (#314).
    map_idx = np.argmax(log_lik, axis=2)  # [N, S]
    phi_hat_list = [
        [float(grid_1d[int(map_idx[n_i, s_i])]) for s_i in range(n_samp)]
        for n_i in range(n_mut)
    ]

    best_elbo = -math.inf
    best_restart = 0
    best_iters = 0
    best_converged = False
    best_gamma: Any = None
    best_theta: Any = None

    for restart_idx in range(cfg.num_restarts):
        centers = np.array(
            _select_initial_ccf_centers(phi_hat_list, n_clust, restart_idx, py_rng),
            dtype=dtype,
        )  # [K, S]
        diff = grid_1d.reshape((1, 1, n_grid)) - centers.reshape((n_clust, n_samp, 1))
        sigma = dtype(0.05) if use_f32 else 0.05
        init_logits_2d = np.ascontiguousarray(
            (-dtype(0.5) * (diff / sigma) * (diff / sigma)).reshape((n_clust * n_samp, n_grid)),
            dtype=dtype,
        )
        log_theta_2d = np.asarray(lsm_fn(init_logits_2d), dtype=dtype)
        theta_2d = np.exp(log_theta_2d)
        theta_3d = theta_2d.reshape((n_clust, n_samp, n_grid))
        theta_flat = np.ascontiguousarray(theta_3d.reshape((n_clust, n_samp * n_grid)), dtype=dtype)
        log_pi = np.full((1, n_clust), -math.log(float(n_clust)), dtype=dtype)
        active_mask = np.ones(n_clust, dtype=bool)
        gamma: Any = None
        prev_elbo = -math.inf
        converged = False
        iters_done = 0

        for it in range(1, cfg.max_iters + 1):
            iters_done = it
            # 1. E-step first: update mutation cluster responsibilities gamma [N, K] over active clusters.
            gamma_logits = np.asarray(gamma_fn(log_lik_flat, theta_flat, log_pi), dtype=dtype)
            gamma_logits = np.where(active_mask.reshape((1, n_clust)), gamma_logits, dtype(-1e30))
            log_gamma = np.asarray(lsm_fn(gamma_logits), dtype=dtype)
            gamma = np.ascontiguousarray(np.exp(log_gamma), dtype=dtype)

            # 2. M-step: update variational grid posteriors theta [K, S, G].
            theta_logits_flat = np.asarray(theta_fn(gamma, log_lik_flat), dtype=dtype)
            theta_logits_2d = np.ascontiguousarray(theta_logits_flat.reshape((n_clust * n_samp, n_grid)), dtype=dtype)
            log_theta_2d = np.asarray(lsm_fn(theta_logits_2d), dtype=dtype)
            theta_2d = np.exp(log_theta_2d)
            theta_3d = theta_2d.reshape((n_clust, n_samp, n_grid))
            nk = np.sum(gamma, axis=0)

            # 3. ELBO-monotone pruning/merging of empty or duplicate grid-mode clusters (#314).
            means_ks = np.tensordot(theta_3d, grid_1d, axes=([2], [0]))  # [K, S]
            merged = False
            order = sorted((k for k in range(n_clust) if bool(active_mask[k])), key=lambda k: -float(nk[k]))
            kept: list[int] = []
            for k in order:
                if float(nk[k]) < 1e-6 and len(kept) >= 1:
                    gamma[:, k] = dtype(0.0)
                    active_mask[k] = False
                    merged = True
                    continue
                dup = next(
                    (
                        j
                        for j in kept
                        if float(np.max(np.abs(means_ks[k] - means_ks[j]))) <= merge_tol
                    ),
                    None,
                )
                if dup is not None:
                    gamma[:, dup] = gamma[:, dup] + gamma[:, k]
                    gamma[:, k] = dtype(0.0)
                    active_mask[k] = False
                    merged = True
                else:
                    kept.append(k)
            if merged:
                gamma = np.ascontiguousarray(gamma, dtype=dtype)
                theta_logits_flat = np.asarray(theta_fn(gamma, log_lik_flat), dtype=dtype)
                theta_logits_2d = np.ascontiguousarray(
                    theta_logits_flat.reshape((n_clust * n_samp, n_grid)), dtype=dtype
                )
                log_theta_2d = np.asarray(lsm_fn(theta_logits_2d), dtype=dtype)
                theta_2d = np.exp(log_theta_2d)
                theta_3d = theta_2d.reshape((n_clust, n_samp, n_grid))
                nk = np.sum(gamma, axis=0)
            theta_flat = np.ascontiguousarray(theta_3d.reshape((n_clust, n_samp * n_grid)), dtype=dtype)

            # 4. Update variational sparse Dirichlet weights log_pi [1, K].
            alpha_post = alpha_k + nk
            alpha_sum = float(np.sum(alpha_post))
            psi_sum = _digamma_scalar(alpha_sum)
            log_pi = np.array(
                [[_digamma_scalar(float(a)) - psi_sum for a in alpha_post]],
                dtype=dtype,
            )

            # 5. Exact ELBO (masking inactive 0-weight clusters to prevent 0 * -1e30).
            safe_gl = np.where(gamma > dtype(0.0), gamma_logits, dtype(0.0))
            safe_lg = np.where(gamma > dtype(0.0), log_gamma, dtype(0.0))
            expected_ll = float(np.sum(gamma * safe_gl)) + log_comb_const
            entropy_z = -float(np.sum(gamma * safe_lg))
            kl_theta = float(np.sum(theta_2d * (log_theta_2d - log_prior_g)))
            kl_pi = (
                math.lgamma(alpha_sum)
                - math.lgamma(n_clust * alpha_k)
                - sum(math.lgamma(float(a)) - math.lgamma(alpha_k) for a in alpha_post)
                + sum((float(a) - alpha_k) * (_digamma_scalar(float(a)) - psi_sum) for a in alpha_post)
            )
            elbo = expected_ll + entropy_z - kl_theta - kl_pi
            if not merged and it > 1 and abs(elbo - prev_elbo) <= cfg.convergence_tol * max(1.0, abs(prev_elbo)):
                converged = True
                prev_elbo = elbo
                break
            prev_elbo = elbo

        if prev_elbo > best_elbo and gamma is not None:
            best_elbo = prev_elbo
            best_restart = restart_idx
            best_iters = iters_done
            best_converged = converged
            best_gamma = gamma.copy()
            best_theta = theta_3d.copy()

    assert best_gamma is not None and best_theta is not None
    raw_assign = [int(k) for k in np.argmax(best_gamma, axis=1)]
    assign_probs = [float(best_gamma[i, raw_assign[i]]) for i in range(n_mut)]

    # Compact active cluster IDs deterministically ordered by descending mean prevalence.
    mean_prev_by_k = np.tensordot(best_theta, grid_1d, axes=([2], [0]))  # [K, S]
    sq_prev_by_k = np.tensordot(best_theta, grid_1d * grid_1d, axes=([2], [0]))  # [K, S]
    std_prev_by_k = np.sqrt(np.maximum(0.0, sq_prev_by_k - mean_prev_by_k * mean_prev_by_k))
    used_k = sorted(
        set(raw_assign),
        key=lambda k: (-float(np.mean(mean_prev_by_k[k])), k),
    )
    remap = {old_k: new_k for new_k, old_k in enumerate(used_k)}
    compact_assign = [remap[k] for k in raw_assign]
    cluster_means: list[list[float]] = [
        [float(mean_prev_by_k[old_k, s]) for s in range(n_samp)]
        for old_k in used_k
    ]
    cluster_stds: list[list[float]] = [
        [float(std_prev_by_k[old_k, s]) for s in range(n_samp)]
        for old_k in used_k
    ]
    return compact_assign, assign_probs, cluster_means, cluster_stds, best_elbo, best_restart, best_iters, best_converged


def _fit_python_fallback(
    mut_ids: list[str],
    sample_ids: list[str],
    table: list[list[dict[str, float]]],
    cfg: ParakeetClonalityConfig,
) -> tuple[list[int], list[float], list[list[float]], list[list[float]], float, int, int, bool]:
    """Pure-Python stdlib exact fallback when neither parakeet nor numpy is installed."""
    n_mut = len(mut_ids)
    n_samp = len(sample_ids)
    n_grid = cfg.num_grid_points
    n_clust = min(cfg.num_clusters, n_mut)
    grid = [(g + 0.5) / n_grid for g in range(n_grid)]
    prec = cfg.beta_binomial_precision
    lgamma_prec = math.lgamma(prec)

    # Precompute log_lik[n][s][g]
    log_lik: list[list[list[float]]] = []
    log_comb_const = 0.0
    for row in table:
        row_ll: list[list[float]] = []
        for cell in row:
            a = cell["alt_counts"]
            r = cell["ref_counts"]
            a_i, r_i = int(a), int(r)
            log_comb_const += math.lgamma(a_i + r_i + 1) - math.lgamma(a_i + 1) - math.lgamma(r_i + 1)
            c_n = cell["normal_cn"]
            c_m = max(1, int(cell["major_cn"]))
            c_t = max(1.0, cell["major_cn"] + cell["minor_cn"])
            t = cell["purity"]
            eps = cell["error_rate"]
            denom = (1.0 - t) * c_n + t * c_t
            lgamma_tot = math.lgamma(a + r + prec)
            log_cm = math.log(float(c_m))
            g_ll: list[float] = []
            for phi in grid:
                terms: list[float] = []
                for v in range(1, c_m + 1):
                    f = min(max((t * v * phi) / denom, 0.0), 1.0)
                    mu = min(max((1.0 - eps) * f + eps * (1.0 - f), 1e-9), 1.0 - 1e-9)
                    if cfg.density == "binomial":
                        terms.append(a * math.log(mu) + r * math.log(1.0 - mu))
                    else:
                        al = prec * mu
                        be = prec * (1.0 - mu)
                        terms.append(
                            math.lgamma(a + al)
                            + math.lgamma(r + be)
                            - lgamma_tot
                            - math.lgamma(al)
                            - math.lgamma(be)
                            + lgamma_prec
                        )
                m_t = max(terms)
                g_ll.append(m_t + math.log(sum(math.exp(x - m_t) for x in terms)) - log_cm)
            row_ll.append(g_ll)
        log_lik.append(row_ll)

    alpha0 = cfg.dirichlet_alpha
    alpha_k = alpha0 / float(n_clust)
    log_prior_g = -math.log(float(n_grid))
    merge_tol = max(0.025, 1.5 / float(n_grid))
    py_rng = random.Random(cfg.seed)

    phi_hat_list = [
        [grid[max(range(n_grid), key=lambda g: log_lik[n_i][s_i][g])] for s_i in range(n_samp)]
        for n_i in range(n_mut)
    ]

    best_elbo = -math.inf
    best_restart = 0
    best_iters = 0
    best_converged = False
    best_gamma: list[list[float]] = []
    best_theta: list[list[list[float]]] = []

    def _compute_theta_py(cur_gamma: list[list[float]]) -> tuple[list[list[list[float]]], float]:
        out_theta: list[list[list[float]]] = []
        kl_t = 0.0
        for k in range(n_clust):
            k_samples: list[list[float]] = []
            for s in range(n_samp):
                logits = [0.0] * n_grid
                for n in range(n_mut):
                    g_nk = cur_gamma[n][k]
                    if g_nk == 0.0:
                        continue
                    ll_ns = log_lik[n][s]
                    for g in range(n_grid):
                        logits[g] += g_nk * ll_ns[g]
                m_l = max(logits)
                lse = m_l + math.log(sum(math.exp(v - m_l) for v in logits))
                log_t = [v - lse for v in logits]
                t_vec = [math.exp(v) for v in log_t]
                kl_t += sum(tv * (lt - log_prior_g) for tv, lt in zip(t_vec, log_t, strict=True))
                k_samples.append(t_vec)
            out_theta.append(k_samples)
        return out_theta, kl_t

    for restart_idx in range(cfg.num_restarts):
        centers = _select_initial_ccf_centers(phi_hat_list, n_clust, restart_idx, py_rng)
        theta: list[list[list[float]]] = []
        for k in range(n_clust):
            k_s: list[list[float]] = []
            for s in range(n_samp):
                c_ks = centers[k][s]
                raw_l = [-0.5 * ((phi - c_ks) / 0.05) ** 2 for phi in grid]
                m_l = max(raw_l)
                lse = m_l + math.log(sum(math.exp(v - m_l) for v in raw_l))
                k_s.append([math.exp(v - lse) for v in raw_l])
            theta.append(k_s)
        log_pi = [-math.log(float(n_clust))] * n_clust
        active_mask = [True] * n_clust
        gamma: list[list[float]] = []
        prev_elbo = -math.inf
        converged = False
        iters_done = 0

        for it in range(1, cfg.max_iters + 1):
            iters_done = it
            expected_ll = log_comb_const
            entropy_z = 0.0
            new_gamma: list[list[float]] = []
            for n in range(n_mut):
                g_logits = []
                for k in range(n_clust):
                    if not active_mask[k]:
                        g_logits.append(-1e30)
                        continue
                    acc = log_pi[k]
                    for s in range(n_samp):
                        acc += sum(theta[k][s][g] * log_lik[n][s][g] for g in range(n_grid))
                    g_logits.append(acc)
                m_g = max(g_logits)
                lse_g = m_g + math.log(sum(math.exp(v - m_g) for v in g_logits))
                log_g = [v - lse_g for v in g_logits]
                probs = [math.exp(v) if active_mask[k] else 0.0 for k, v in enumerate(log_g)]
                for p_k, gl_k, lg_k in zip(probs, g_logits, log_g, strict=True):
                    if p_k > 0.0:
                        expected_ll += p_k * gl_k
                        entropy_z -= p_k * lg_k
                new_gamma.append(probs)
            gamma = new_gamma

            theta, kl_theta = _compute_theta_py(gamma)
            nk = [sum(gamma[n][k] for n in range(n_mut)) for k in range(n_clust)]
            means_ks = [
                [sum(theta[k][s][g] * grid[g] for g in range(n_grid)) for s in range(n_samp)]
                for k in range(n_clust)
            ]
            merged = False
            order = sorted((k for k in range(n_clust) if active_mask[k]), key=lambda k: -nk[k])
            kept: list[int] = []
            for k in order:
                if nk[k] < 1e-6 and len(kept) >= 1:
                    for n in range(n_mut):
                        gamma[n][k] = 0.0
                    active_mask[k] = False
                    merged = True
                    continue
                dup = next(
                    (
                        j
                        for j in kept
                        if max(abs(means_ks[k][s] - means_ks[j][s]) for s in range(n_samp)) <= merge_tol
                    ),
                    None,
                )
                if dup is not None:
                    for n in range(n_mut):
                        gamma[n][dup] += gamma[n][k]
                        gamma[n][k] = 0.0
                    active_mask[k] = False
                    merged = True
                else:
                    kept.append(k)
            if merged:
                theta, kl_theta = _compute_theta_py(gamma)
                nk = [sum(gamma[n][k] for n in range(n_mut)) for k in range(n_clust)]

            alpha_post = [alpha_k + v for v in nk]
            alpha_sum = sum(alpha_post)
            psi_sum = _digamma_scalar(alpha_sum)
            log_pi = [_digamma_scalar(a) - psi_sum for a in alpha_post]

            kl_pi = (
                math.lgamma(alpha_sum)
                - math.lgamma(n_clust * alpha_k)
                - sum(math.lgamma(a) - math.lgamma(alpha_k) for a in alpha_post)
                + sum((a - alpha_k) * (_digamma_scalar(a) - psi_sum) for a in alpha_post)
            )
            elbo = expected_ll + entropy_z - kl_theta - kl_pi
            if not merged and it > 1 and abs(elbo - prev_elbo) <= cfg.convergence_tol * max(1.0, abs(prev_elbo)):
                converged = True
                prev_elbo = elbo
                break
            prev_elbo = elbo

        if prev_elbo > best_elbo:
            best_elbo = prev_elbo
            best_restart = restart_idx
            best_iters = iters_done
            best_converged = converged
            best_gamma = [list(r) for r in gamma]
            best_theta = [[list(sv) for sv in kv] for kv in theta]

    raw_assign = [max(range(n_clust), key=lambda k: best_gamma[i][k]) for i in range(n_mut)]
    assign_probs = [best_gamma[i][raw_assign[i]] for i in range(n_mut)]
    mean_prev_by_k = [
        [sum(best_theta[k][s][g] * grid[g] for g in range(n_grid)) for s in range(n_samp)]
        for k in range(n_clust)
    ]
    std_prev_by_k = [
        [
            math.sqrt(
                max(
                    0.0,
                    sum(best_theta[k][s][g] * (grid[g] - mean_prev_by_k[k][s]) ** 2 for g in range(n_grid)),
                )
            )
            for s in range(n_samp)
        ]
        for k in range(n_clust)
    ]
    used_k = sorted(
        set(raw_assign),
        key=lambda k: (-(sum(mean_prev_by_k[k]) / max(1, n_samp)), k),
    )
    remap = {old_k: new_k for new_k, old_k in enumerate(used_k)}
    compact_assign = [remap[k] for k in raw_assign]
    cluster_means = [mean_prev_by_k[old_k] for old_k in used_k]
    cluster_stds = [std_prev_by_k[old_k] for old_k in used_k]
    return compact_assign, assign_probs, cluster_means, cluster_stds, best_elbo, best_restart, best_iters, best_converged


def run_parakeet_clonality_fit(
    matrix: PyCloneVIMatrix,
    *,
    config: ParakeetClonalityConfig | None = None,
    output_dir: str | Path | None = None,
    export_vaxrank: bool = True,
) -> ParakeetClonalityRunResult:
    """Fit multi-sample variational clonal clusters via Parakeet (GPU/multicore), NumPy, or stdlib.

    Consumes a validated :class:`~magnetar.pyclone.PyCloneVIMatrix` and produces
    identical :class:`~magnetar.pyclone.PyCloneVIResults` and Vaxrank
    ``--clonality-input`` outputs as ``run_pyclone_vi_fit``.
    """
    validate_pyclone_vi_matrix(matrix)
    cfg = config or ParakeetClonalityConfig()
    backend_used = resolve_parakeet_clonality_backend(cfg.backend)

    t0 = time.perf_counter()
    mut_ids, sample_ids, table = _prepare_matrix_tensors(matrix, error_rate=cfg.error_rate)
    if backend_used == "python":
        assign, probs, cluster_means, cluster_stds, elbo, best_restart, iters, converged = _fit_python_fallback(
            mut_ids, sample_ids, table, cfg
        )
    else:
        assign, probs, cluster_means, cluster_stds, elbo, best_restart, iters, converged = _fit_array_backend(
            mut_ids, sample_ids, table, cfg, backend_used
        )
    wall_s = round(max(time.perf_counter() - t0, 1e-9), 6)

    result_rows: list[PyCloneVIResultRow] = []
    for idx, mid in enumerate(mut_ids):
        cid = assign[idx]
        prob = probs[idx]
        for s_idx, sid in enumerate(sample_ids):
            result_rows.append(
                PyCloneVIResultRow(
                    mutation_id=mid,
                    sample_id=sid,
                    cluster_id=str(cid),
                    cellular_prevalence=round(cluster_means[cid][s_idx], 6),
                    cellular_prevalence_std=round(cluster_stds[cid][s_idx], 6),
                    cluster_assignment_prob=round(prob, 6),
                )
            )

    active_clusters = len(set(assign))
    input_hash = hashlib.sha256(matrix.render_tsv().encode("utf-8")).hexdigest()
    provenance: dict[str, Any] = {
        "schema": PYCLONE_VI_PROVENANCE_SCHEMA,
        "schema_version": PYCLONE_VI_PROVENANCE_SCHEMA_VERSION,
        "solver": "magnetar.parakeet_clonality",
        "backend_used": backend_used,
        "patient_id": matrix.patient_id,
        "genome_build": matrix.genome_build,
        "input_matrix_sha256": input_hash,
        "config": cfg.to_dict(),
        "elbo": round(elbo, 6),
        "best_restart": best_restart,
        "iterations": iters,
        "converged": converged,
        "wall_seconds": wall_s,
        "active_clusters": active_clusters,
        "ancestry_inferred": False,
        "caveats": list(PYCLONE_VI_CAVEATS),
    }

    results = PyCloneVIResults(
        patient_id=matrix.patient_id,
        genome_build=matrix.genome_build,
        sample_ids=tuple(sample_ids),
        rows=tuple(result_rows),
        fit_provenance=provenance,
        input_provenance=dict(matrix.input_provenance),
        ancestry_inferred=False,
    )
    provisional_run = ParakeetClonalityRunResult(
        patient_id=matrix.patient_id,
        results=results,
        backend_used=backend_used,
        elbo=round(elbo, 6),
        best_restart=best_restart,
        iterations=iters,
        converged=converged,
        wall_seconds=wall_s,
        active_clusters=active_clusters,
        provenance=provenance,
    )
    provenance["fit_health"] = check_clonality_fit_health(provisional_run)

    results_tsv_path: Path | None = None
    provenance_json_path: Path | None = None
    vaxrank_export: PyCloneVIVaxrankExport | None = None

    if output_dir is not None:
        out_root = Path(output_dir)
        out_root.mkdir(parents=True, exist_ok=True)
        results_tsv_path = out_root / f"{matrix.patient_id}.parakeet_clonality.results.tsv"
        lines = ["\t".join(PYCLONE_VI_RESULT_COLUMNS)]
        for r in results.rows:
            lines.append("\t".join(r.to_tsv_row()))
        results_tsv_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        provenance_json_path = out_root / f"{matrix.patient_id}.parakeet_clonality.provenance.json"
        provenance_json_path.write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
        if export_vaxrank:
            vaxrank_export = export_pyclone_vi_for_vaxrank(
                results,
                out_root,
                excluded_loci=matrix.excluded_loci,
                callable_site_summary=matrix.callable_site_summary,
                sensitivity=matrix.sensitivity,
            )

    return ParakeetClonalityRunResult(
        patient_id=matrix.patient_id,
        results=results,
        backend_used=backend_used,
        elbo=round(elbo, 6),
        best_restart=best_restart,
        iterations=iters,
        converged=converged,
        wall_seconds=wall_s,
        active_clusters=active_clusters,
        provenance=provenance,
        results_tsv=results_tsv_path,
        provenance_json=provenance_json_path,
        vaxrank_export=vaxrank_export,
    )
