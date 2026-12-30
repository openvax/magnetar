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

"""Optional multi-sample PyClone-VI adapter with explicit callable-site accounting (#40).

Bridges Magnetar's per-patient somatic SNV VCFs, indexed DNA alignments, local
allele-specific copy-number segments, and specimen-specific DNA purity evidence
(``magnetar.purity``) into a pinned external PyClone-VI release via existing
``runplz`` stages, and exports Vaxrank-compatible results with full fit/input
provenance.

Key invariants:
- Begins with supported **nuclear SNVs** only; mitochondrial contigs, alt/decoy
  contigs, indels, MNVs, and SVs are excluded with explicit reason codes.
- Separates duplicate **technical reruns** (same library/aliquot/alignment) from
  independent **biological samples** so correlated reads are never double-counted.
- **An uncalled VCF record is never treated as a reference read**, and missing
  or uncallable sites are **never forced to zero**.
- Explicitly accounts for PyClone-VI's complete-matrix requirement via a full
  exclusion ledger and reports sensitivity to low depth, copy number, and purity.
- Runs the joint model only after strict matrix validation, bounds native BLAS /
  OpenMP / Numba threads per fit, pins random seeds, and supports concurrent
  multi-patient execution without cross-patient state sharing.
- **Cluster prevalence alone does not specify phylogenetic ancestry**: tree
  inference remains strictly optional (``ancestry_inferred=False``).
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import importlib
import json
import math
import os
import re
import shlex
import shutil
import statistics
import subprocess
import tempfile
import time
import tracemalloc
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .consensus import normalize_allele
from .io import DataURI
from .preflight import AlignmentHeaderSummary
from .purity import (
    PurityEstimate,
    PurityEvidenceRecord,
    compute_ccf_purity_sensitivity,
    select_purity_for_dna_ccf,
)
from .registry import TOOL_TARGETS
from .workflow import BackendRuntimeConfig, Pipeline, ResourceProfile, StageSpec, WorkflowSpec

PYCLONE_VI_PROVENANCE_SCHEMA = "magnetar.pyclone_vi_provenance.v1"
PYCLONE_VI_PROVENANCE_SCHEMA_VERSION = 1

PYCLONE_VI_VERSION: str = TOOL_TARGETS["pyclone_vi"].target_version or "0.1.6"
PYCLONE_VI_IMAGE: str = TOOL_TARGETS["pyclone_vi"].container_image

PYCLONE_VI_INPUT_COLUMNS: tuple[str, ...] = (
    "mutation_id",
    "sample_id",
    "ref_counts",
    "alt_counts",
    "major_cn",
    "minor_cn",
    "normal_cn",
    "tumour_content",
)
PYCLONE_VI_RESULT_COLUMNS: tuple[str, ...] = (
    "mutation_id",
    "sample_id",
    "cluster_id",
    "cellular_prevalence",
    "cellular_prevalence_std",
    "cluster_assignment_prob",
)

VALID_PYCLONE_VI_DENSITIES: tuple[str, ...] = ("beta-binomial", "binomial")
NUCLEAR_CONTIGS: frozenset[str] = frozenset({*(str(i) for i in range(1, 23)), "X", "Y"})
MITOCHONDRIAL_CONTIGS: frozenset[str] = frozenset({"M", "MT", "CHRM", "CHRMT", "MITO", "CHRMITO"})
VALID_DNA_BASES: frozenset[str] = frozenset({"A", "C", "G", "T"})

EXCLUSION_REASONS: frozenset[str] = frozenset({
    "non_nuclear_contig",
    "non_snv",
    "non_pass_filter",
    "duplicate_locus",
    "invalid_coordinates",
    "missing_coverage_uncalled",
    "low_depth",
    "low_alt_count",
    "subsampled_genome_wide",
    "missing_cn_segment",
    "ambiguous_cn_segment",
    "invalid_cn_segment",
    "zero_major_cn",
    "zero_normal_cn",
    "conflicting_purity",
    "incomplete_sample_matrix",
})

PYCLONE_VI_CAVEATS: tuple[str, ...] = (
    "cluster_prevalence_does_not_specify_phylogenetic_ancestry",
    "cluster_ids_are_fit_local_do_not_join_across_independent_fits",
    "tree_inference_is_optional_and_not_inferred_by_pyclone_vi",
)

_NATIVE_THREAD_VARS: tuple[str, ...] = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "NUMBA_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
)

_MUTATION_ID_RE = re.compile(r"^(?:chr)?([1-9]|1[0-9]|2[0-2]|X|Y):([1-9]\d*):([ACGT]):([ACGT])$")
_BUILD_ALIASES: dict[str, str] = {
    "grch37": "GRCh37",
    "hg19": "GRCh37",
    "b37": "GRCh37",
    "grch38": "GRCh38",
    "hg38": "GRCh38",
    "t2t-chm13": "T2T-CHM13",
    "chm13": "T2T-CHM13",
}
_VCF_CONTIG_RE = re.compile(r"##contig=<[^>]*ID=([^,>]+)(?:,[^>]*length=(\d+))?")
_VCF_BUILD_SIGNATURES: dict[str, dict[str, int]] = {
    "GRCh38": {"1": 248956422, "2": 242193529, "17": 83257441},
    "GRCh37": {"1": 249250621, "2": 243199373, "17": 81195210},
    "T2T-CHM13": {"1": 248387328, "2": 242696752, "17": 84276897},
}


def _open_text(path: Path):
    with open(path, "rb") as fh:
        magic = fh.read(2)
    if magic == b"\x1f\x8b":
        return gzip.open(path, "rt", encoding="utf-8", errors="replace")
    return open(path, encoding="utf-8", errors="replace")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _normalize_build(raw: str | None) -> str:
    cleaned = str(raw or "").strip()
    if not cleaned:
        return ""
    return _BUILD_ALIASES.get(cleaned.lower(), cleaned)


def _normalize_contig(contig: str | None) -> str:
    text = str(contig or "").strip()
    if not text:
        return ""
    if text.lower().startswith("chr"):
        return text[3:].upper()
    return text.upper()


def _is_mitochondrial_contig(contig: str | None) -> bool:
    raw = str(contig or "").strip().upper()
    return raw in MITOCHONDRIAL_CONTIGS or _normalize_contig(raw) in MITOCHONDRIAL_CONTIGS


def _contig_sort_key(contig: str) -> tuple[int, int, str]:
    norm = _normalize_contig(contig)
    if norm.isdigit():
        return (0, int(norm), norm)
    if norm == "X":
        return (1, 23, norm)
    if norm == "Y":
        return (1, 24, norm)
    return (2, 0, norm)


def normal_cn_for_contig(contig: str, *, sex: str | None = None) -> int:
    """Return expected integer normal diploid copy number (``normal_cn``) for a nuclear contig.

    Autosomes return ``2``. Sex-chromosome normal copy number respects patient
    ``sex`` when supplied (male/XY: X=1, Y=1; female/XX: X=2, Y=0). When ``sex``
    is unknown, defaults conservatively to X=2, Y=1.
    """
    norm = _normalize_contig(contig)
    if norm not in NUCLEAR_CONTIGS:
        raise ValueError(f"normal_cn_for_contig only supports nuclear contigs, got {contig!r}")
    sex_norm = str(sex or "").strip().lower()
    if norm == "X":
        return 1 if sex_norm in {"male", "m", "xy"} else 2
    if norm == "Y":
        if sex_norm in {"female", "f", "xx"}:
            return 0
        return 1
    return 2


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _safe_float(raw: Any) -> float | None:
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        val = float(raw)
        return val if math.isfinite(val) else None
    text = str(raw).strip()
    if not text or text.lower() in {"na", "nan", "none", "null", "."}:
        return None
    try:
        val = float(text)
    except ValueError:
        return None
    return val if math.isfinite(val) else None


def _safe_int(raw: Any) -> int | None:
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, int):
        return raw
    f = _safe_float(raw)
    if f is None:
        return None
    if abs(f - round(f)) > 1e-6:
        return None
    return round(f)


# ---------------------------------------------------------------------------
# 1. Pinned PyClone-VI Fit Spec, Bounded Native Threads & runplz Stage Builder
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PyCloneVIFitConfig:
    """Pinned execution parameters for an external PyClone-VI model fit."""

    num_clusters: int = 40
    density: str = "beta-binomial"
    num_restarts: int = 10
    num_grid_points: int = 100
    max_iters: int = 10000
    seed: int = 42
    threads_per_fit: int = 1
    pyclone_vi_bin: str = "pyclone-vi"
    version: str = PYCLONE_VI_VERSION
    container_image: str = PYCLONE_VI_IMAGE
    tree_inference_enabled: bool = False

    def __post_init__(self) -> None:
        for attr, floor in (
            ("num_clusters", 1),
            ("num_restarts", 1),
            ("num_grid_points", 10),
            ("max_iters", 1),
            ("threads_per_fit", 1),
        ):
            val = getattr(self, attr)
            if type(val) is not int or val < floor:
                raise ValueError(f"{attr} must be an integer >= {floor}; got {val!r}")
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError(f"seed must be a non-negative integer; got {self.seed!r}")
        density_norm = str(self.density or "").strip().lower()
        if density_norm not in VALID_PYCLONE_VI_DENSITIES:
            raise ValueError(
                f"density must be one of {VALID_PYCLONE_VI_DENSITIES}; got {self.density!r}"
            )
        object.__setattr__(self, "density", density_norm)
        if not str(self.pyclone_vi_bin or "").strip():
            raise ValueError("pyclone_vi_bin must be non-empty")
        if not str(self.version or "").strip():
            raise ValueError("version must be pinned and non-empty")
        if not str(self.container_image or "").strip():
            raise ValueError("container_image must be non-empty")
        if type(self.tree_inference_enabled) is not bool:
            raise ValueError("tree_inference_enabled must be a bool")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def bounded_native_thread_env(
    threads_per_fit: int = 1,
    *,
    seed: int | None = None,
    parent_env: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Return an environment dictionary with native BLAS/OpenMP/Numba threads strictly bounded.

    Respects lower existing site limits (never raises an existing lower cap)
    so independent concurrent PyClone-VI fits cannot oversubscribe CPU cores.
    """
    if type(threads_per_fit) is not int or threads_per_fit < 1:
        raise ValueError(f"threads_per_fit must be an integer >= 1; got {threads_per_fit!r}")
    env = dict(os.environ if parent_env is None else parent_env)
    for var in _NATIVE_THREAD_VARS:
        current = env.get(var)
        if current and current.isdecimal() and 0 < int(current) < threads_per_fit:
            continue
        env[var] = str(threads_per_fit)
    env["OMP_MAX_ACTIVE_LEVELS"] = "1"
    if seed is not None:
        env["PYTHONHASHSEED"] = str(int(seed))
    return env


@dataclass(frozen=True)
class PyCloneVICommandPlan:
    """Concrete, pinned ``pyclone-vi fit`` + ``write-results-file`` command plan."""

    fit_argv: tuple[str, ...]
    write_results_argv: tuple[str, ...]
    env: dict[str, str]
    container_image: str
    tool_version: str
    seed: int
    threads_per_fit: int
    shell_script: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "fit_argv": list(self.fit_argv),
            "write_results_argv": list(self.write_results_argv),
            "thread_env": {k: self.env[k] for k in _NATIVE_THREAD_VARS if k in self.env},
            "container_image": self.container_image,
            "tool_version": self.tool_version,
            "seed": self.seed,
            "threads_per_fit": self.threads_per_fit,
            "shell_script": self.shell_script,
        }


def build_pyclone_vi_commands(
    input_tsv: str | Path,
    fit_h5: str | Path,
    results_tsv: str | Path,
    *,
    config: PyCloneVIFitConfig | None = None,
    parent_env: Mapping[str, str] | None = None,
) -> PyCloneVICommandPlan:
    """Build pinned ``pyclone-vi fit`` and ``pyclone-vi write-results-file`` invocations."""
    cfg = config or PyCloneVIFitConfig()
    in_s = str(input_tsv)
    h5_s = str(fit_h5)
    out_s = str(results_tsv)
    fit_argv: tuple[str, ...] = (
        cfg.pyclone_vi_bin,
        "fit",
        "--in-file",
        in_s,
        "--out-file",
        h5_s,
        "--num-clusters",
        str(cfg.num_clusters),
        "--density",
        cfg.density,
        "--num-restarts",
        str(cfg.num_restarts),
        "--num-grid-points",
        str(cfg.num_grid_points),
        "--max-iters",
        str(cfg.max_iters),
        "--seed",
        str(cfg.seed),
    )
    write_argv: tuple[str, ...] = (
        cfg.pyclone_vi_bin,
        "write-results-file",
        "--in-file",
        h5_s,
        "--out-file",
        out_s,
    )
    env = bounded_native_thread_env(
        cfg.threads_per_fit,
        seed=cfg.seed,
        parent_env=parent_env if parent_env is not None else {},
    )
    exports = [f"export {k}={shlex.quote(env[k])}" for k in (*_NATIVE_THREAD_VARS, "OMP_MAX_ACTIVE_LEVELS", "PYTHONHASHSEED") if k in env]
    shell_lines = [
        "set -euo pipefail",
        *exports,
        shlex.join(fit_argv),
        shlex.join(write_argv),
    ]
    return PyCloneVICommandPlan(
        fit_argv=fit_argv,
        write_results_argv=write_argv,
        env=env,
        container_image=cfg.container_image,
        tool_version=cfg.version,
        seed=cfg.seed,
        threads_per_fit=cfg.threads_per_fit,
        shell_script="\n".join(shell_lines),
    )


def build_pyclone_vi_stage_spec(
    *,
    stage_id: str = "pyclone_vi_fit",
    input_matrix_uri: str = "pyclone_vi/input.tsv",
    fit_h5_relpath: str = "pyclone_vi/fit.h5",
    results_tsv_relpath: str = "pyclone_vi/results.tsv",
    depends_on: Sequence[str] = (),
    config: PyCloneVIFitConfig | None = None,
    ram_gb: int = 8,
    timeout_seconds: int = 7200,
) -> StageSpec:
    """Build a ``magnetar.workflow.StageSpec`` for running pinned PyClone-VI on ``runplz``."""
    cfg = config or PyCloneVIFitConfig()
    # Emit shell template placeholders compatible with WorkflowSpec / runplz drivers.
    exports = [f"export {var}={cfg.threads_per_fit}" for var in _NATIVE_THREAD_VARS]
    exports.append("export OMP_MAX_ACTIVE_LEVELS=1")
    exports.append(f"export PYTHONHASHSEED={cfg.seed}")
    shell = "\n".join([
        "set -euo pipefail",
        *exports,
        (
            f"{shlex.quote(cfg.pyclone_vi_bin)} fit "
            "--in-file {matrix_tsv} --out-file {fit_h5} "
            f"--num-clusters {cfg.num_clusters} --density {shlex.quote(cfg.density)} "
            f"--num-restarts {cfg.num_restarts} --num-grid-points {cfg.num_grid_points} "
            f"--max-iters {cfg.max_iters} --seed {cfg.seed}"
        ),
        f"{shlex.quote(cfg.pyclone_vi_bin)} write-results-file --in-file {{fit_h5}} --out-file {{results_tsv}}",
    ])
    return StageSpec(
        stage_id=stage_id,
        tool="pyclone_vi",
        modality="multi_sample_dna",
        container_image=cfg.container_image,
        resources=ResourceProfile(
            min_cpu=cfg.threads_per_fit,
            min_memory_gb=ram_gb,
            timeout_seconds=timeout_seconds,
        ),
        depends_on=tuple(depends_on),
        inputs={"matrix_tsv": input_matrix_uri},
        outputs={"fit_h5": fit_h5_relpath, "results_tsv": results_tsv_relpath},
        shell=shell,
        params={
            "pyclone_vi_version": cfg.version,
            "density": cfg.density,
            "num_clusters": str(cfg.num_clusters),
            "num_restarts": str(cfg.num_restarts),
            "seed": str(cfg.seed),
            "threads_per_fit": str(cfg.threads_per_fit),
            "ancestry_inferred": "false",
        },
        notes=(
            f"Pinned PyClone-VI {cfg.version} multi-sample SNV clustering "
            f"(seed={cfg.seed}, threads_per_fit={cfg.threads_per_fit}; tree inference optional)."
        ),
    )


def build_pyclone_vi_workflow(
    patient_id: str,
    input_matrix_uri: str,
    *,
    genome_build: str = "GRCh38",
    output_uri: str = "./magnetar_out",
    runtime: BackendRuntimeConfig | None = None,
    config: PyCloneVIFitConfig | None = None,
    ram_gb: int = 8,
    timeout_seconds: int = 7200,
) -> WorkflowSpec:
    """Compile a standalone ``runplz``-ready :class:`WorkflowSpec` wrapping the PyClone-VI stage."""
    cfg = config or PyCloneVIFitConfig()
    stage = build_pyclone_vi_stage_spec(
        stage_id=f"pyclone_vi_{patient_id}",
        input_matrix_uri=input_matrix_uri,
        fit_h5_relpath=f"pyclone_vi/{patient_id}.pyclone_vi.fit.h5",
        results_tsv_relpath=f"pyclone_vi/{patient_id}.pyclone_vi.results.tsv",
        config=cfg,
        ram_gb=ram_gb,
        timeout_seconds=timeout_seconds,
    )
    pipe = Pipeline(
        patient_id=patient_id,
        name=f"magnetar-pyclone-vi-{patient_id}",
        genome_build=genome_build,
        output_uri=output_uri,
        runtime=runtime or BackendRuntimeConfig(backend="local"),
        metadata={
            "adapter": "pyclone_vi",
            "pyclone_vi_version": cfg.version,
            "seed": cfg.seed,
            "ancestry_inferred": False,
        },
    )
    pipe._stages.append(stage)
    return pipe.build()


# ---------------------------------------------------------------------------
# 2. Nuclear SNV Normalization & Patient-Level Union
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class NormalizedSNV:
    """Normalized nuclear SNV using Vaxrank's canonical ``contig:pos:ref:alt`` ID."""

    mutation_id: str
    contig: str
    raw_contig: str
    pos: int
    ref: str
    alt: str
    source_samples: tuple[str, ...] = ()
    genome_build: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "mutation_id": self.mutation_id,
            "contig": self.contig,
            "raw_contig": self.raw_contig,
            "pos": self.pos,
            "ref": self.ref,
            "alt": self.alt,
            "source_samples": list(self.source_samples),
            "genome_build": self.genome_build,
        }


@dataclass(frozen=True)
class ExcludedLocus:
    """Explicit exclusion ledger entry recording which locus was excluded and why."""

    mutation_id: str
    contig: str
    pos: int | None
    ref: str
    alt: str
    reason: str
    detail: str
    sample_id: str | None = None
    affected_samples: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.reason not in EXCLUSION_REASONS:
            raise ValueError(
                f"Unsupported exclusion reason {self.reason!r}; expected one of {sorted(EXCLUSION_REASONS)}"
            )
        object.__setattr__(self, "affected_samples", tuple(dict.fromkeys(self.affected_samples)))

    def to_dict(self) -> dict[str, Any]:
        return {
            "mutation_id": self.mutation_id,
            "contig": self.contig,
            "pos": self.pos,
            "ref": self.ref,
            "alt": self.alt,
            "reason": self.reason,
            "detail": self.detail,
            "sample_id": self.sample_id,
            "affected_samples": list(self.affected_samples),
        }


def normalize_nuclear_snv(
    contig: str,
    pos: int,
    ref: str,
    alt: str,
    *,
    genome_build: str | None = None,
    sample_id: str | None = None,
) -> tuple[NormalizedSNV | None, ExcludedLocus | None]:
    """Normalize a variant record and enforce nuclear SNV-only eligibility.

    Returns ``(NormalizedSNV, None)`` when eligible, or ``(None, ExcludedLocus)``
    with an explicit reason code (``non_nuclear_contig``, ``non_snv``, or
    ``invalid_coordinates``).
    """
    raw_contig = str(contig or "").strip()
    norm_contig = _normalize_contig(raw_contig)
    raw_ref = str(ref or "").strip().upper()
    raw_alt = str(alt or "").strip().upper()
    raw_id = f"{norm_contig or raw_contig}:{pos}:{raw_ref}:{raw_alt}"

    if not raw_contig or _is_mitochondrial_contig(raw_contig) or norm_contig not in NUCLEAR_CONTIGS:
        kind = "mitochondrial" if _is_mitochondrial_contig(raw_contig) else "non-nuclear/alt/decoy"
        return None, ExcludedLocus(
            mutation_id=raw_id,
            contig=raw_contig,
            pos=pos if isinstance(pos, int) else None,
            ref=raw_ref,
            alt=raw_alt,
            reason="non_nuclear_contig",
            detail=f"Excluded {kind} contig {raw_contig!r}; PyClone-VI adapter supports nuclear contigs (1-22, X, Y) only.",
            sample_id=sample_id,
        )

    if isinstance(pos, bool) or not isinstance(pos, int) or pos <= 0:
        return None, ExcludedLocus(
            mutation_id=raw_id,
            contig=norm_contig,
            pos=pos if isinstance(pos, int) and not isinstance(pos, bool) else None,
            ref=raw_ref,
            alt=raw_alt,
            reason="invalid_coordinates",
            detail=f"Genomic position must be a positive 1-based integer; got {pos!r}.",
            sample_id=sample_id,
        )

    if not raw_ref or not raw_alt or raw_alt.startswith("<") or "[" in raw_alt or "]" in raw_alt or raw_alt == "*":
        return None, ExcludedLocus(
            mutation_id=raw_id,
            contig=norm_contig,
            pos=pos,
            ref=raw_ref,
            alt=raw_alt,
            reason="non_snv",
            detail=f"Symbolic/SV/spanning allele {raw_ref}->{raw_alt} is not a nuclear SNV.",
            sample_id=sample_id,
        )

    _c, norm_pos, norm_ref, norm_alt = normalize_allele(norm_contig, pos, raw_ref, raw_alt)
    if len(norm_ref) != 1 or len(norm_alt) != 1:
        return None, ExcludedLocus(
            mutation_id=f"{norm_contig}:{norm_pos}:{norm_ref}:{norm_alt}",
            contig=norm_contig,
            pos=norm_pos,
            ref=norm_ref,
            alt=norm_alt,
            reason="non_snv",
            detail=f"Indel or MNV ({norm_ref}->{norm_alt}) excluded; PyClone-VI adapter begins with nuclear SNVs only.",
            sample_id=sample_id,
        )
    if norm_ref not in VALID_DNA_BASES or norm_alt not in VALID_DNA_BASES:
        return None, ExcludedLocus(
            mutation_id=f"{norm_contig}:{norm_pos}:{norm_ref}:{norm_alt}",
            contig=norm_contig,
            pos=norm_pos,
            ref=norm_ref,
            alt=norm_alt,
            reason="non_snv",
            detail=f"Non-ACGT allele ({norm_ref}->{norm_alt}) excluded.",
            sample_id=sample_id,
        )
    if norm_ref == norm_alt:
        return None, ExcludedLocus(
            mutation_id=f"{norm_contig}:{norm_pos}:{norm_ref}:{norm_alt}",
            contig=norm_contig,
            pos=norm_pos,
            ref=norm_ref,
            alt=norm_alt,
            reason="invalid_coordinates",
            detail=f"Reference and alternate alleles are identical ({norm_ref}=={norm_alt}).",
            sample_id=sample_id,
        )

    mut_id = f"{norm_contig}:{norm_pos}:{norm_ref}:{norm_alt}"
    return (
        NormalizedSNV(
            mutation_id=mut_id,
            contig=norm_contig,
            raw_contig=raw_contig,
            pos=norm_pos,
            ref=norm_ref,
            alt=norm_alt,
            source_samples=(sample_id,) if sample_id else (),
            genome_build=_normalize_build(genome_build) or None,
        ),
        None,
    )


@dataclass(frozen=True)
class PatientSNVUnion:
    """Patient-level union of normalized nuclear SNVs plus excluded candidate records."""

    patient_id: str
    genome_build: str
    loci: tuple[NormalizedSNV, ...]
    excluded: tuple[ExcludedLocus, ...]
    source_sample_ids: tuple[str, ...]
    raw_record_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "patient_id": self.patient_id,
            "genome_build": self.genome_build,
            "source_sample_ids": list(self.source_sample_ids),
            "raw_record_count": self.raw_record_count,
            "retained_snv_count": len(self.loci),
            "excluded_count": len(self.excluded),
            "loci": [loc.to_dict() for loc in self.loci],
            "excluded": [ex.to_dict() for ex in self.excluded],
        }


def _infer_vcf_header_build(header_lines: Sequence[str]) -> str | None:
    contigs: dict[str, int] = {}
    ref_hint: str | None = None
    for line in header_lines:
        if line.startswith("##reference="):
            low = line.lower()
            if any(tok in low for tok in ("grch38", "hg38")):
                ref_hint = "GRCh38"
            elif any(tok in low for tok in ("grch37", "hg19", "b37", "hs37")):
                ref_hint = "GRCh37"
            elif "chm13" in low:
                ref_hint = "T2T-CHM13"
        elif line.startswith("##contig="):
            m = _VCF_CONTIG_RE.search(line)
            if m and m.group(2):
                contigs[_normalize_contig(m.group(1))] = int(m.group(2))
    for build, sig in _VCF_BUILD_SIGNATURES.items():
        matched = [contigs.get(c) == ln for c, ln in sig.items() if c in contigs]
        if matched and all(matched):
            return build
    return ref_hint


def build_patient_snv_union(
    patient_id: str,
    *,
    genome_build: str = "GRCh38",
    sample_vcfs: Mapping[str, str | Path] | None = None,
    sample_variants: Mapping[str, Iterable[tuple[str, int, str, str] | Mapping[str, Any]]] | None = None,
    pass_only: bool = True,
) -> PatientSNVUnion:
    """Build the deduplicated union of normalized nuclear SNVs for one patient.

    Accepts either per-sample VCF paths (``sample_vcfs``), structured variant
    sequences (``sample_variants``), or both. Raises ``ValueError`` if any VCF
    header declares a genome build conflicting with ``genome_build``.
    """
    pid = str(patient_id or "").strip()
    if not pid:
        raise ValueError("patient_id must be non-empty")
    build = _normalize_build(genome_build) or "GRCh38"

    merged: dict[str, tuple[NormalizedSNV, set[str]]] = {}
    excluded: list[ExcludedLocus] = []
    source_ids: list[str] = []
    raw_count = 0

    def _add_candidate(sample_id: str, chrom: str, pos: int, ref: str, alt: str) -> None:
        nonlocal raw_count
        raw_count += 1
        snv, excl = normalize_nuclear_snv(
            chrom,
            pos,
            ref,
            alt,
            genome_build=build,
            sample_id=sample_id,
        )
        if excl is not None:
            excluded.append(excl)
            return
        assert snv is not None
        if snv.mutation_id not in merged:
            merged[snv.mutation_id] = (snv, {sample_id})
        else:
            merged[snv.mutation_id][1].add(sample_id)

    for sid, vcf_raw in sorted((sample_vcfs or {}).items()):
        source_ids.append(str(sid))
        vpath = Path(vcf_raw).expanduser().resolve()
        if not vpath.is_file():
            raise FileNotFoundError(f"Somatic VCF not found for sample {sid!r}: {vpath}")
        header_lines: list[str] = []
        with _open_text(vpath) as fh:
            for line in fh:
                if line.startswith("##"):
                    header_lines.append(line.strip())
                    continue
                if line.startswith("#"):
                    inferred = _infer_vcf_header_build(header_lines)
                    if inferred is not None and inferred != build:
                        raise ValueError(
                            f"Genome build mismatch in VCF {vpath.name} for sample {sid!r}: "
                            f"VCF declares {inferred}, expected {build}."
                        )
                    continue
                cols = line.rstrip("\r\n").split("\t")
                if len(cols) < 5:
                    continue
                filt = cols[6] if len(cols) > 6 else "PASS"
                if pass_only and filt not in ("PASS", "."):
                    continue
                chrom = cols[0]
                pos_parsed = _safe_int(cols[1])
                ref = cols[3]
                alts = [a.strip() for a in cols[4].split(",") if a.strip() and a.strip() != "."]
                if pos_parsed is None:
                    raw_count += max(1, len(alts))
                    excluded.append(
                        ExcludedLocus(
                            mutation_id=f"{chrom}:{cols[1]}:{ref}:{cols[4]}",
                            contig=chrom,
                            pos=None,
                            ref=ref,
                            alt=cols[4],
                            reason="invalid_coordinates",
                            detail=f"Unparseable VCF POS {cols[1]!r} in {vpath.name}.",
                            sample_id=str(sid),
                        )
                    )
                    continue
                for alt in alts:
                    _add_candidate(str(sid), chrom, pos_parsed, ref, alt)

    for sid, records in sorted((sample_variants or {}).items()):
        if str(sid) not in source_ids:
            source_ids.append(str(sid))
        for rec in records:
            if isinstance(rec, Mapping):
                chrom = str(rec.get("contig") or rec.get("chrom") or rec.get("chr") or "")
                pos_val = int(rec["pos"]) if "pos" in rec else int(rec["start"])
                ref = str(rec["ref"])
                alt = str(rec["alt"])
            else:
                chrom, pos_val, ref, alt = rec
            _add_candidate(str(sid), str(chrom), pos_val, str(ref), str(alt))

    ordered_loci: list[NormalizedSNV] = []
    for _mid, (snv, samples) in sorted(
        merged.items(),
        key=lambda kv: (_contig_sort_key(kv[1][0].contig), kv[1][0].pos, kv[1][0].ref, kv[1][0].alt),
    ):
        ordered_loci.append(
            NormalizedSNV(
                mutation_id=snv.mutation_id,
                contig=snv.contig,
                raw_contig=snv.raw_contig,
                pos=snv.pos,
                ref=snv.ref,
                alt=snv.alt,
                source_samples=tuple(sorted(samples)),
                genome_build=build,
            )
        )

    return PatientSNVUnion(
        patient_id=pid,
        genome_build=build,
        loci=tuple(ordered_loci),
        excluded=tuple(excluded),
        source_sample_ids=tuple(sorted(dict.fromkeys(source_ids))),
        raw_record_count=raw_count,
    )


# ---------------------------------------------------------------------------
# 3. Copy-Number Segments, Specimen Identity & Technical Rerun Separation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CopyNumberInterval:
    """Allele-specific integer copy-number segment (1-based inclusive coordinates)."""

    contig: str
    start: int
    end: int
    major_cn: int
    minor_cn: int
    total_cn: int | None = None
    source_tool: str = ""
    segment_id: str = ""

    def __post_init__(self) -> None:
        norm = _normalize_contig(self.contig)
        if not norm:
            raise ValueError("CopyNumberInterval.contig must be non-empty")
        object.__setattr__(self, "contig", norm)
        if type(self.start) is not int or type(self.end) is not int or self.start < 1 or self.end < self.start:
            raise ValueError(f"Invalid interval [{self.start}, {self.end}] on {norm}")
        if type(self.major_cn) is not int or type(self.minor_cn) is not int:
            raise ValueError("major_cn and minor_cn must be integers")
        if self.major_cn < 0 or self.minor_cn < 0:
            raise ValueError(f"Copy numbers must be >= 0; got major={self.major_cn}, minor={self.minor_cn}")
        if self.major_cn < self.minor_cn:
            raise ValueError(f"major_cn ({self.major_cn}) must be >= minor_cn ({self.minor_cn})")
        tot = self.total_cn if self.total_cn is not None else (self.major_cn + self.minor_cn)
        if type(tot) is not int or tot != (self.major_cn + self.minor_cn):
            raise ValueError(
                f"total_cn ({tot}) must equal major_cn + minor_cn ({self.major_cn + self.minor_cn})"
            )
        object.__setattr__(self, "total_cn", tot)

    def contains(self, contig: str, pos: int) -> bool:
        return self.contig == _normalize_contig(contig) and self.start <= pos <= self.end

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_cn_segments_tsv(path: str | Path, *, source_tool: str = "") -> tuple[CopyNumberInterval, ...]:
    """Load allele-specific copy-number intervals from Sequenza, PURPLE, FACETS, or canonical TSV."""
    p = Path(path).expanduser().resolve()
    segments: list[CopyNumberInterval] = []
    with _open_text(p) as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        for idx, row in enumerate(reader, start=1):
            chrom = str(
                row.get("chromosome") or row.get("chrom") or row.get("chr") or row.get("contig") or ""
            ).strip().strip('"')
            start = _safe_int(row.get("start.pos") or row.get("start") or row.get("Start"))
            end = _safe_int(row.get("end.pos") or row.get("end") or row.get("End"))
            if not chrom or start is None or end is None:
                continue
            raw_major = row.get("cn_major") or row.get("major_cn") or row.get("A") or row.get("majorAlleleCopyNumber")
            raw_minor = (
                row.get("cn_minor")
                or row.get("minor_cn")
                or row.get("B")
                or row.get("minorAlleleCopyNumber")
                or row.get("lcn.em")
            )
            raw_total = (
                row.get("cn_total")
                or row.get("total_cn")
                or row.get("CNt")
                or row.get("copyNumber")
                or row.get("tcn.em")
            )
            f_maj = _safe_float(raw_major)
            f_min = _safe_float(raw_minor)
            f_tot = _safe_float(raw_total)
            if f_maj is None and f_tot is not None and f_min is not None:
                f_maj = max(0.0, f_tot - f_min)
            if f_min is None and f_tot is not None and f_maj is not None:
                f_min = max(0.0, f_tot - f_maj)
            if f_maj is None or f_min is None:
                continue
            maj_i = max(0, round(f_maj))
            min_i = max(0, round(f_min))
            if maj_i < min_i:
                maj_i, min_i = min_i, maj_i
            segments.append(
                CopyNumberInterval(
                    contig=chrom,
                    start=start,
                    end=end,
                    major_cn=maj_i,
                    minor_cn=min_i,
                    source_tool=source_tool or p.name,
                    segment_id=str(row.get("segment_id") or f"seg_{idx}"),
                )
            )
    return tuple(segments)


def resolve_copy_number_for_locus(
    contig: str,
    pos: int,
    segments: Sequence[CopyNumberInterval],
) -> tuple[CopyNumberInterval | None, str, tuple[CopyNumberInterval, ...]]:
    """Match one locus against ``segments``, rejecting conflicting overlapping segments.

    Returns ``(matched_segment, status, overlapping_hits)`` where ``status`` is
    one of ``"matched"``, ``"missing_cn_segment"``, ``"ambiguous_cn_segment"``,
    or ``"zero_major_cn"``.
    """
    hits = tuple(seg for seg in segments if seg.contains(contig, pos))
    if not hits:
        return None, "missing_cn_segment", ()
    distinct_states = {(s.major_cn, s.minor_cn) for s in hits}
    if len(distinct_states) > 1:
        return None, "ambiguous_cn_segment", hits
    chosen = hits[0]
    if chosen.major_cn <= 0:
        return chosen, "zero_major_cn", hits
    return chosen, "matched", hits


@dataclass(frozen=True)
class SpecimenCopyNumberInput:
    """Specimen metadata, indexed alignment, DNA purity, and local CN segments for PyClone-VI."""

    sample_id: str
    patient_id: str
    genome_build: str
    alignment_uri: str
    index_uri: str | None = None
    index_sha256: str | None = None
    sex: str | None = None
    specimen_id: str | None = None
    aliquot_id: str | None = None
    library_id: str | None = None
    processing_run_id: str | None = None
    is_technical_rerun: bool = False
    timepoint_index: int = 0
    timepoint_label: str = "T0"
    region_label: str = ""
    purity: float | None = None
    purity_ci: tuple[float, float] | None = None
    purity_evidence: PurityEvidenceRecord | None = None
    purity_source: str = ""
    cn_segments: tuple[CopyNumberInterval, ...] = ()
    contamination_fraction: float | None = None
    identity_fingerprint: str | None = None
    germline_concordance: float | None = None
    mean_coverage: float | None = None
    alignment_header: AlignmentHeaderSummary | None = None

    def __post_init__(self) -> None:
        sid = str(self.sample_id or "").strip()
        if not sid:
            raise ValueError("SpecimenCopyNumberInput.sample_id must be non-empty")
        pid = str(self.patient_id or "").strip()
        if not pid:
            raise ValueError("SpecimenCopyNumberInput.patient_id must be non-empty")
        aln = str(self.alignment_uri or "").strip()
        if not aln:
            raise ValueError("SpecimenCopyNumberInput.alignment_uri must be non-empty")
        object.__setattr__(self, "sample_id", sid)
        object.__setattr__(self, "patient_id", pid)
        object.__setattr__(self, "genome_build", _normalize_build(self.genome_build) or "GRCh38")
        object.__setattr__(self, "alignment_uri", aln)
        object.__setattr__(self, "cn_segments", tuple(self.cn_segments))
        if self.purity_ci is not None:
            lo, hi = float(self.purity_ci[0]), float(self.purity_ci[1])
            if not (0.0 <= lo <= hi <= 1.0):
                raise ValueError(f"purity_ci must satisfy 0.0 <= lo <= hi <= 1.0; got {self.purity_ci!r}")
            object.__setattr__(self, "purity_ci", (lo, hi))
        if self.contamination_fraction is not None:
            c = float(self.contamination_fraction)
            if not (0.0 <= c <= 1.0):
                raise ValueError(f"contamination_fraction must be in [0.0, 1.0]; got {c!r}")
            object.__setattr__(self, "contamination_fraction", c)
        if self.germline_concordance is not None:
            g = float(self.germline_concordance)
            if not (0.0 <= g <= 1.0):
                raise ValueError(f"germline_concordance must be in [0.0, 1.0]; got {g!r}")
            object.__setattr__(self, "germline_concordance", g)

    def biological_identity_key(self) -> tuple[str, ...]:
        """Stable key identifying the underlying physical aliquot/library.

        Two entries with the same biological identity key (e.g., recalibrated
        or realigned BAMs from the same library/aliquot) are treated as
        technical reruns rather than independent biological samples.
        """
        if self.specimen_id and self.aliquot_id and self.library_id:
            return ("spec_aliquot_lib", self.specimen_id, self.aliquot_id, self.library_id)
        if self.specimen_id and self.aliquot_id:
            return ("spec_aliquot", self.specimen_id, self.aliquot_id, self.timepoint_label, self.region_label)
        if self.library_id:
            return ("library", self.library_id)
        return ("sample", self.sample_id)

    def expected_index_uri(self) -> str:
        if self.index_uri:
            return self.index_uri
        low = self.alignment_uri.lower()
        if low.endswith(".cram"):
            return self.alignment_uri + ".crai"
        return self.alignment_uri + ".bai"


@dataclass(frozen=True)
class TechnicalRerunGroup:
    """Audit record documenting duplicate technical processing separated from biological samples."""

    biological_sample_id: str
    dedup_key: tuple[str, ...]
    selected_run_id: str
    excluded_run_ids: tuple[str, ...]
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "biological_sample_id": self.biological_sample_id,
            "dedup_key": list(self.dedup_key),
            "selected_run_id": self.selected_run_id,
            "excluded_run_ids": list(self.excluded_run_ids),
            "reason": self.reason,
        }


@dataclass(frozen=True)
class SpecimenValidationIssue:
    """Validation error or warning detected on a specimen before recounting/clustering."""

    severity: str  # "error" | "warning"
    code: str
    sample_id: str
    message: str
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class BiologicalSampleSelection:
    """Validated set of unique biological samples with separated technical reruns and resolved DNA purities."""

    patient_id: str
    genome_build: str
    biological_samples: tuple[SpecimenCopyNumberInput, ...]
    resolved_purities: dict[str, float]
    resolved_purity_intervals: dict[str, tuple[float, float] | None]
    resolved_purity_sources: dict[str, str]
    technical_reruns: tuple[TechnicalRerunGroup, ...]
    issues: tuple[SpecimenValidationIssue, ...]

    @property
    def ok(self) -> bool:
        return not any(item.severity == "error" for item in self.issues)

    @property
    def errors(self) -> tuple[SpecimenValidationIssue, ...]:
        return tuple(item for item in self.issues if item.severity == "error")

    @property
    def warnings(self) -> tuple[SpecimenValidationIssue, ...]:
        return tuple(item for item in self.issues if item.severity == "warning")

    def to_dict(self) -> dict[str, Any]:
        return {
            "patient_id": self.patient_id,
            "genome_build": self.genome_build,
            "ok": self.ok,
            "biological_sample_ids": [s.sample_id for s in self.biological_samples],
            "resolved_purities": dict(self.resolved_purities),
            "resolved_purity_intervals": {
                k: list(v) if v is not None else None for k, v in self.resolved_purity_intervals.items()
            },
            "resolved_purity_sources": dict(self.resolved_purity_sources),
            "technical_reruns": [g.to_dict() for g in self.technical_reruns],
            "issues": [i.to_dict() for i in self.issues],
        }


def _resolve_specimen_dna_purity(
    spec: SpecimenCopyNumberInput,
    *,
    discordance_threshold: float,
) -> tuple[float | None, tuple[float, float] | None, str, SpecimenValidationIssue | None]:
    """Resolve specimen-specific DNA purity, rejecting conflicts and unapproved RNA proxies."""
    ev_purity: float | None = None
    ev_interval: tuple[float, float] | None = None
    ev_source: str = ""

    if spec.purity_evidence is not None:
        has_tp_scope = any(e.specimen.collection_timepoint is not None for e in spec.purity_evidence.estimates)
        has_reg_scope = any(e.specimen.anatomic_region is not None for e in spec.purity_evidence.estimates)
        sel = select_purity_for_dna_ccf(
            spec.purity_evidence,
            target_aliquot_id=spec.aliquot_id,
            target_timepoint=(spec.timepoint_label or None) if has_tp_scope else None,
            target_region=(spec.region_label or None) if has_reg_scope else None,
            allow_rna_proxy=False,
            conflict_policy="fail_ambiguous",
            discordance_threshold=discordance_threshold,
        )
        if sel.status == "ambiguous":
            return (
                None,
                None,
                "",
                SpecimenValidationIssue(
                    severity="error",
                    code="conflicting_purity",
                    sample_id=spec.sample_id,
                    message=(
                        f"Specimen {spec.sample_id!r} has ambiguous/conflicting DNA purity estimates: "
                        + "; ".join(c.summary for c in sel.conflicts)
                    ),
                    details={"conflicts": [c.to_dict() for c in sel.conflicts]},
                ),
            )
        if sel.status in ("missing", "rna_proxy_requires_opt_in") or sel.selected_purity is None:
            return (
                None,
                None,
                "",
                SpecimenValidationIssue(
                    severity="error",
                    code="missing_dna_purity",
                    sample_id=spec.sample_id,
                    message=(
                        f"Specimen {spec.sample_id!r} lacks a validated DNA purity estimate "
                        f"(status={sel.status!r}); PyClone-VI requires specimen-specific DNA purity."
                    ),
                    details={"selection_status": sel.status, "warnings": list(sel.warnings)},
                ),
            )
        ev_purity = float(sel.selected_purity)
        ev_interval = sel.selected_interval
        selected_est: PurityEstimate | None = sel.selected
        if selected_est is not None:
            ev_source = f"{selected_est.method.name}:{selected_est.estimate_id}"
        else:
            ev_source = "purity_evidence"

    explicit_purity: float | None = None
    if spec.purity is not None:
        p = _safe_float(spec.purity)
        if p is None or not (0.0 < p <= 1.0):
            return (
                None,
                None,
                "",
                SpecimenValidationIssue(
                    severity="error",
                    code="conflicting_purity",
                    sample_id=spec.sample_id,
                    message=f"Specimen {spec.sample_id!r} purity must be in (0.0, 1.0]; got {spec.purity!r}.",
                ),
            )
        explicit_purity = p

    if ev_purity is not None and explicit_purity is not None:
        diff = abs(ev_purity - explicit_purity)
        if diff >= discordance_threshold:
            return (
                None,
                None,
                "",
                SpecimenValidationIssue(
                    severity="error",
                    code="conflicting_purity",
                    sample_id=spec.sample_id,
                    message=(
                        f"Specimen {spec.sample_id!r} explicit purity ({explicit_purity:.3f}) conflicts with "
                        f"DNA purity evidence ({ev_purity:.3f}, delta={diff:.3f} >= {discordance_threshold:.2f})."
                    ),
                    details={"explicit_purity": explicit_purity, "evidence_purity": ev_purity, "delta": round(diff, 4)},
                ),
            )
        return ev_purity, ev_interval or spec.purity_ci, ev_source, None

    if ev_purity is not None:
        return ev_purity, ev_interval or spec.purity_ci, ev_source, None
    if explicit_purity is not None:
        return explicit_purity, spec.purity_ci, spec.purity_source or "explicit_dna_purity", None

    return (
        None,
        None,
        "",
        SpecimenValidationIssue(
            severity="error",
            code="missing_dna_purity",
            sample_id=spec.sample_id,
            message=f"Specimen {spec.sample_id!r} has neither explicit DNA purity nor PurityEvidenceRecord.",
        ),
    )


def _check_segment_overlaps(spec: SpecimenCopyNumberInput) -> list[dict[str, Any]]:
    """Detect conflicting overlapping copy-number intervals within one specimen."""
    by_contig: dict[str, list[CopyNumberInterval]] = defaultdict(list)
    for seg in spec.cn_segments:
        by_contig[seg.contig].append(seg)
    conflicts: list[dict[str, Any]] = []
    for contig, segs in sorted(by_contig.items()):
        ordered = sorted(segs, key=lambda s: (s.start, s.end))
        for i in range(len(ordered)):
            a = ordered[i]
            for j in range(i + 1, len(ordered)):
                b = ordered[j]
                if b.start > a.end:
                    break
                if (a.major_cn, a.minor_cn) != (b.major_cn, b.minor_cn):
                    conflicts.append({
                        "contig": contig,
                        "overlap_start": max(a.start, b.start),
                        "overlap_end": min(a.end, b.end),
                        "segment_a": a.to_dict(),
                        "segment_b": b.to_dict(),
                    })
    return conflicts


def separate_biological_samples(
    specimens: Sequence[SpecimenCopyNumberInput],
    *,
    expected_patient_id: str | None = None,
    expected_genome_build: str | None = None,
    max_contamination: float = 0.05,
    min_germline_concordance: float = 0.85,
    purity_discordance_threshold: float = 0.15,
    rerun_policy: str = "select_best",
    fail_on_overlapping_cn_segments: bool = False,
) -> BiologicalSampleSelection:
    """Validate specimen identity/build/contamination/purity and separate technical reruns.

    - Checks patient ID consistency, reference build (declared and BAM/CRAM header),
      germline identity fingerprint/concordance, and cross-sample contamination.
    - Detects duplicate technical processing of the same biological aliquot/library
      or alignment URI so correlated reads are never entered twice into PyClone-VI.
    - Resolves specimen-specific DNA purity without averaging conflicting estimates.
    """
    if not specimens:
        raise ValueError("At least one SpecimenCopyNumberInput is required.")
    if rerun_policy not in ("select_best", "reject"):
        raise ValueError(f"rerun_policy must be 'select_best' or 'reject'; got {rerun_policy!r}")

    patient_id = str(expected_patient_id or specimens[0].patient_id).strip()
    genome_build = _normalize_build(expected_genome_build or specimens[0].genome_build) or "GRCh38"
    issues: list[SpecimenValidationIssue] = []

    # Step 1: Group potential technical reruns by biological identity key AND shared alignment URI
    groups_by_key: dict[tuple[str, ...], list[SpecimenCopyNumberInput]] = {}
    aln_to_key: dict[str, tuple[str, ...]] = {}
    for spec in specimens:
        bio_key = spec.biological_identity_key()
        if spec.alignment_uri in aln_to_key:
            bio_key = aln_to_key[spec.alignment_uri]
        else:
            aln_to_key[spec.alignment_uri] = bio_key
        groups_by_key.setdefault(bio_key, []).append(spec)

    # Also merge groups that share identical sample_id
    by_sample_id: dict[str, list[tuple[str, ...]]] = defaultdict(list)
    for key, members in groups_by_key.items():
        for m in members:
            if key not in by_sample_id[m.sample_id]:
                by_sample_id[m.sample_id].append(key)
    for keys in by_sample_id.values():
        if len(keys) > 1:
            primary_key = keys[0]
            for extra_key in keys[1:]:
                if extra_key in groups_by_key:
                    groups_by_key[primary_key].extend(groups_by_key.pop(extra_key))

    fingerprints: dict[str, str] = {}
    selected_samples: list[SpecimenCopyNumberInput] = []
    resolved_purities: dict[str, float] = {}
    resolved_intervals: dict[str, tuple[float, float] | None] = {}
    resolved_sources: dict[str, str] = {}
    rerun_groups: list[TechnicalRerunGroup] = []

    for dedup_key, group in groups_by_key.items():
        # Validate every member for patient/build/identity/contamination
        group_purities: list[tuple[str, float]] = []
        for member in group:
            if member.patient_id != patient_id:
                issues.append(
                    SpecimenValidationIssue(
                        severity="error",
                        code="patient_id_mismatch",
                        sample_id=member.sample_id,
                        message=(
                            f"Specimen {member.sample_id!r} belongs to patient {member.patient_id!r}, "
                            f"expected {patient_id!r}."
                        ),
                    )
                )
            if member.genome_build != genome_build:
                issues.append(
                    SpecimenValidationIssue(
                        severity="error",
                        code="genome_build_mismatch",
                        sample_id=member.sample_id,
                        message=(
                            f"Specimen {member.sample_id!r} genome build {member.genome_build!r} "
                            f"does not match patient build {genome_build!r}."
                        ),
                    )
                )
            if member.alignment_header is not None:
                inferred = member.alignment_header.inferred_genome_build
                if inferred is not None and inferred != genome_build:
                    issues.append(
                        SpecimenValidationIssue(
                            severity="error",
                            code="header_build_mismatch",
                            sample_id=member.sample_id,
                            message=(
                                f"Alignment header for {member.sample_id!r} matches {inferred!r}, "
                                f"conflicting with expected build {genome_build!r}."
                            ),
                        )
                    )
                if member.alignment_header.is_unaligned:
                    issues.append(
                        SpecimenValidationIssue(
                            severity="error",
                            code="unaligned_bam",
                            sample_id=member.sample_id,
                            message=f"Alignment for {member.sample_id!r} has 0 @SQ contigs (unaligned uBAM).",
                        )
                    )
            if member.contamination_fraction is not None and member.contamination_fraction > max_contamination:
                issues.append(
                    SpecimenValidationIssue(
                        severity="error",
                        code="contamination_exceeded",
                        sample_id=member.sample_id,
                        message=(
                            f"Specimen {member.sample_id!r} contamination {member.contamination_fraction:.4f} "
                            f"exceeds threshold {max_contamination:.4f}."
                        ),
                        details={
                            "contamination_fraction": member.contamination_fraction,
                            "max_contamination": max_contamination,
                        },
                    )
                )
            if member.germline_concordance is not None and member.germline_concordance < min_germline_concordance:
                issues.append(
                    SpecimenValidationIssue(
                        severity="error",
                        code="identity_swap_detected",
                        sample_id=member.sample_id,
                        message=(
                            f"Specimen {member.sample_id!r} germline concordance {member.germline_concordance:.4f} "
                            f"is below threshold {min_germline_concordance:.4f} (possible sample swap)."
                        ),
                    )
                )
            if member.identity_fingerprint:
                fingerprints[member.sample_id] = member.identity_fingerprint
            if member.purity is not None and 0.0 < member.purity <= 1.0:
                group_purities.append((member.processing_run_id or member.sample_id, member.purity))

        # Check purity consistency across technical reruns of the SAME aliquot
        if len(group_purities) >= 2:
            vals = [v for _, v in group_purities]
            delta = max(vals) - min(vals)
            if delta >= purity_discordance_threshold:
                issues.append(
                    SpecimenValidationIssue(
                        severity="error",
                        code="conflicting_purity",
                        sample_id=group[0].sample_id,
                        message=(
                            f"Technical reruns of biological sample {group[0].sample_id!r} report conflicting "
                            f"purities (delta={delta:.3f} >= {purity_discordance_threshold:.2f}); "
                            "resolve discrepancy before clustering."
                        ),
                        details={"run_purities": dict(group_purities), "delta": round(delta, 4)},
                    )
                )

        # Select primary biological representative if duplicate technical processing detected
        if len(group) > 1:
            ranked = sorted(
                group,
                key=lambda s: (
                    1 if s.is_technical_rerun else 0,
                    -(s.mean_coverage if s.mean_coverage is not None else -1.0),
                    s.processing_run_id or "",
                    s.sample_id,
                ),
            )
            chosen = ranked[0]
            excluded_runs = tuple(r.processing_run_id or r.sample_id for r in ranked[1:])
            rerun_rec = TechnicalRerunGroup(
                biological_sample_id=chosen.sample_id,
                dedup_key=dedup_key,
                selected_run_id=chosen.processing_run_id or chosen.sample_id,
                excluded_run_ids=excluded_runs,
                reason=(
                    "Separated duplicate technical processing of the same biological aliquot/library "
                    "to avoid double-counting correlated sequencing reads in PyClone-VI."
                ),
            )
            rerun_groups.append(rerun_rec)
            issues.append(
                SpecimenValidationIssue(
                    severity="error" if rerun_policy == "reject" else "warning",
                    code="duplicate_technical_rerun",
                    sample_id=chosen.sample_id,
                    message=(
                        f"Detected {len(group)} technical runs for biological sample {chosen.sample_id!r}; "
                        f"{'rejecting due to rerun_policy=reject' if rerun_policy == 'reject' else f'selected {rerun_rec.selected_run_id!r} and excluded {list(excluded_runs)}'}."
                    ),
                    details=rerun_rec.to_dict(),
                )
            )
        else:
            chosen = group[0]

        # Resolve specimen-specific DNA purity on the selected biological sample
        purity_val, purity_ci, purity_src, purity_issue = _resolve_specimen_dna_purity(
            chosen,
            discordance_threshold=purity_discordance_threshold,
        )
        if purity_issue is not None:
            issues.append(purity_issue)
        elif purity_val is not None:
            resolved_purities[chosen.sample_id] = round(purity_val, 6)
            resolved_intervals[chosen.sample_id] = purity_ci
            resolved_sources[chosen.sample_id] = purity_src

        # Check specimen-level overlapping conflicting CN segments
        cn_conflicts = _check_segment_overlaps(chosen)
        if cn_conflicts:
            issues.append(
                SpecimenValidationIssue(
                    severity="error" if fail_on_overlapping_cn_segments else "warning",
                    code="ambiguous_cn_segments",
                    sample_id=chosen.sample_id,
                    message=(
                        f"Specimen {chosen.sample_id!r} contains {len(cn_conflicts)} conflicting overlapping "
                        "copy-number segment region(s); overlapping loci will be excluded as ambiguous_cn_segment."
                    ),
                    details={"conflict_count": len(cn_conflicts), "conflicts": cn_conflicts[:5]},
                )
            )

        selected_samples.append(chosen)

    # Cross-specimen germline identity fingerprint agreement
    distinct_fps = set(fingerprints.values())
    if len(distinct_fps) > 1:
        issues.append(
            SpecimenValidationIssue(
                severity="error",
                code="identity_swap_detected",
                sample_id=",".join(sorted(fingerprints)),
                message=(
                    f"Specimens carry conflicting patient identity fingerprints ({sorted(distinct_fps)}); "
                    "refusing joint clustering across potentially mismatched individuals."
                ),
                details={"fingerprints_by_sample": dict(sorted(fingerprints.items()))},
            )
        )

    ordered_samples = tuple(
        sorted(selected_samples, key=lambda s: (s.timepoint_index, s.timepoint_label, s.sample_id))
    )
    return BiologicalSampleSelection(
        patient_id=patient_id,
        genome_build=genome_build,
        biological_samples=ordered_samples,
        resolved_purities=resolved_purities,
        resolved_purity_intervals=resolved_intervals,
        resolved_purity_sources=resolved_sources,
        technical_reruns=tuple(rerun_groups),
        issues=tuple(issues),
    )


# ---------------------------------------------------------------------------
# 4. Shared Verified Index Cache, Interval Sharding & Parallel/Serial Recount
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class VerifiedAlignmentIndex:
    """Immutable verified alignment + index descriptor shared safely across worker threads."""

    sample_id: str
    alignment_uri: str
    index_uri: str
    verified: bool
    index_sha256: str | None = None
    index_size_bytes: int | None = None


class SharedIndexRegistry:
    """Verifies each alignment's ``.bai``/``.crai`` index once and shares it across parallel interval tasks."""

    def __init__(self) -> None:
        self._verified: dict[str, VerifiedAlignmentIndex] = {}
        self.verification_calls: int = 0

    def verify_all(
        self,
        specimens: Sequence[SpecimenCopyNumberInput],
        *,
        require_local_files: bool = False,
    ) -> dict[str, VerifiedAlignmentIndex]:
        for spec in specimens:
            if spec.sample_id in self._verified:
                continue
            self.verification_calls += 1
            idx_uri = spec.expected_index_uri()
            parsed_aln = DataURI.parse(spec.alignment_uri)
            parsed_idx = DataURI.parse(idx_uri)

            digest: str | None = spec.index_sha256
            size_bytes: int | None = None
            verified = False

            if not parsed_aln.is_remote and not parsed_idx.is_remote:
                aln_path = Path(parsed_aln.key)
                idx_path = Path(parsed_idx.key)
                if aln_path.is_file() and idx_path.is_file():
                    size_bytes = idx_path.stat().st_size
                    if size_bytes <= 0:
                        raise ValueError(f"Empty alignment index for {spec.sample_id!r}: {idx_path}")
                    actual_sha = _sha256_file(idx_path)
                    if spec.index_sha256 and actual_sha != spec.index_sha256:
                        raise ValueError(
                            f"Alignment index checksum mismatch for {spec.sample_id!r}: "
                            f"expected {spec.index_sha256}, got {actual_sha}"
                        )
                    digest = actual_sha
                    verified = True
                elif require_local_files:
                    if not aln_path.is_file():
                        raise FileNotFoundError(f"Alignment file missing for {spec.sample_id!r}: {aln_path}")
                    raise FileNotFoundError(f"Alignment index missing for {spec.sample_id!r}: {idx_path}")
            else:
                verified = bool(spec.index_uri or idx_uri)

            self._verified[spec.sample_id] = VerifiedAlignmentIndex(
                sample_id=spec.sample_id,
                alignment_uri=spec.alignment_uri,
                index_uri=idx_uri,
                verified=verified,
                index_sha256=digest,
                index_size_bytes=size_bytes,
            )
        return dict(self._verified)

    def get(self, sample_id: str) -> VerifiedAlignmentIndex:
        return self._verified[sample_id]


@dataclass(frozen=True)
class GenomicIntervalShard:
    """One deterministic genomic interval shard of loci for parallel recounting."""

    interval_id: str
    contig: str
    start: int
    end: int
    loci: tuple[NormalizedSNV, ...]


def partition_loci_into_intervals(
    loci: Sequence[NormalizedSNV],
    *,
    interval_size_bp: int = 10_000_000,
    max_loci_per_interval: int = 500,
) -> tuple[GenomicIntervalShard, ...]:
    """Partition sorted nuclear SNVs into independent contig/interval shards."""
    if interval_size_bp < 1 or max_loci_per_interval < 1:
        raise ValueError("interval_size_bp and max_loci_per_interval must be >= 1")
    ordered = sorted(loci, key=lambda loc: (_contig_sort_key(loc.contig), loc.pos, loc.ref, loc.alt))
    by_bucket: dict[tuple[str, int], list[NormalizedSNV]] = defaultdict(list)
    for loc in ordered:
        bin_idx = (loc.pos - 1) // interval_size_bp
        by_bucket[(loc.contig, bin_idx)].append(loc)

    shards: list[GenomicIntervalShard] = []
    for (contig, bin_idx), bucket in sorted(by_bucket.items(), key=lambda kv: (_contig_sort_key(kv[0][0]), kv[0][1])):
        for chunk_idx in range(0, len(bucket), max_loci_per_interval):
            chunk = tuple(bucket[chunk_idx : chunk_idx + max_loci_per_interval])
            shards.append(
                GenomicIntervalShard(
                    interval_id=f"{contig}:{chunk[0].pos}-{chunk[-1].pos}_b{bin_idx}_{chunk_idx // max_loci_per_interval}",
                    contig=contig,
                    start=chunk[0].pos,
                    end=chunk[-1].pos,
                    loci=chunk,
                )
            )
    return tuple(shards)


@dataclass(frozen=True)
class RecountRecord:
    """Actual per-locus reference/alternate allele recount from an indexed alignment.

    ``ref_counts=None`` / ``alt_counts=None`` or ``callable=False`` explicitly
    denotes an uncallable or missing locus (never coerced to zero).
    """

    mutation_id: str
    sample_id: str
    contig: str
    pos: int
    ref: str
    alt: str
    ref_counts: int | None
    alt_counts: int | None
    other_counts: int = 0
    callable: bool = True
    uncalled_vcf_only: bool = False
    source: str = "alignment_recount"
    interval_id: str | None = None

    @property
    def total_depth(self) -> int | None:
        if self.ref_counts is None or self.alt_counts is None:
            return None
        return self.ref_counts + self.alt_counts

    def to_dict(self) -> dict[str, Any]:
        return {
            **asdict(self),
            "total_depth": self.total_depth,
        }


LocusRecounter = Callable[
    [SpecimenCopyNumberInput, VerifiedAlignmentIndex, GenomicIntervalShard],
    Sequence[RecountRecord],
]


def parse_mpileup_bases(ref_base: str, pileup_bases: str) -> tuple[int, dict[str, int], int]:
    """Parse SAMtools mpileup column 5 into ``(ref_count, alt_counts_by_base, other_count)``.

    Properly skips read-start markers (``^<mapq>``), read-end markers (``$``),
    and multi-digit indel payloads (``+<N><seq>`` / ``-<N><seq>``).
    """
    ref_u = ref_base.upper()
    ref_count = 0
    base_counts: dict[str, int] = {"A": 0, "C": 0, "G": 0, "T": 0}
    other_count = 0

    i = 0
    n = len(pileup_bases)
    while i < n:
        ch = pileup_bases[i]
        if ch == "^":
            # Read start marker + 1 ASCII mapping quality byte
            i += 2
            continue
        if ch == "$":
            i += 1
            continue
        if ch in "+-":
            # Indel immediately following previous base: +<digits><seq>
            j = i + 1
            while j < n and pileup_bases[j].isdigit():
                j += 1
            indel_len = int(pileup_bases[i + 1 : j]) if j > i + 1 else 0
            i = j + indel_len
            continue
        if ch in ".,":
            ref_count += 1
        elif ch in "ACGTacgt":
            u = ch.upper()
            if u == ref_u:
                ref_count += 1
            else:
                base_counts[u] += 1
        elif ch in "*#Nn":
            other_count += 1
        # Reference skips ('>' / '<') do not represent aligned DNA bases at the site
        i += 1
    return ref_count, base_counts, other_count


def make_samtools_mpileup_recounter(
    reference_fasta: str | Path,
    *,
    min_baseq: int = 20,
    min_mapq: int = 20,
    max_depth: int = 10000,
    samtools_bin: str = "samtools",
) -> LocusRecounter:
    """Create a pure-stdlib ``samtools mpileup`` recounter sharing verified alignment indexes."""
    ref_path = str(Path(reference_fasta).expanduser().resolve())

    def _recount(
        specimen: SpecimenCopyNumberInput,
        verified_index: VerifiedAlignmentIndex,
        shard: GenomicIntervalShard,
    ) -> list[RecountRecord]:
        if not shutil.which(samtools_bin):
            raise FileNotFoundError(f"{samtools_bin!r} not found on PATH for alignment recounting.")

        # Match contig naming convention of the alignment header if known
        use_chr = (
            specimen.alignment_header.has_chr_prefix
            if specimen.alignment_header is not None
            else any(loc.raw_contig.startswith("chr") for loc in shard.loci)
        )
        pos_map: dict[tuple[str, int], list[NormalizedSNV]] = defaultdict(list)
        bed_lines: list[str] = []
        for loc in shard.loci:
            aln_contig = f"chr{loc.contig}" if use_chr else loc.contig
            pos_map[(loc.contig, loc.pos)].append(loc)
            bed_lines.append(f"{aln_contig}\t{loc.pos - 1}\t{loc.pos}\n")

        observed: dict[tuple[str, int], tuple[str, int, str]] = {}
        with tempfile.NamedTemporaryFile("w", suffix=".bed", encoding="utf-8", delete=True) as bed_fh:
            bed_fh.writelines(bed_lines)
            bed_fh.flush()
            cmd = [
                samtools_bin,
                "mpileup",
                "-aa",
                "-B",
                "-d",
                str(max_depth),
                "-Q",
                str(min_baseq),
                "-q",
                str(min_mapq),
                "-f",
                ref_path,
                "-l",
                bed_fh.name,
                verified_index.alignment_uri,
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if proc.returncode != 0:
                raise RuntimeError(
                    f"samtools mpileup failed on {specimen.sample_id} ({shard.interval_id}): {proc.stderr.strip()}"
                )
            for line in proc.stdout.splitlines():
                cols = line.split("\t")
                if len(cols) < 4:
                    continue
                c_norm = _normalize_contig(cols[0])
                p_int = _safe_int(cols[1])
                dp_int = _safe_int(cols[3])
                if p_int is None or dp_int is None:
                    continue
                bases_col = cols[4] if len(cols) > 4 else ""
                observed[(c_norm, p_int)] = (cols[2].upper(), dp_int, bases_col)

        records: list[RecountRecord] = []
        for loc in shard.loci:
            hit = observed.get((loc.contig, loc.pos))
            if hit is None or hit[1] <= 0:
                records.append(
                    RecountRecord(
                        mutation_id=loc.mutation_id,
                        sample_id=specimen.sample_id,
                        contig=loc.contig,
                        pos=loc.pos,
                        ref=loc.ref,
                        alt=loc.alt,
                        ref_counts=None,
                        alt_counts=None,
                        callable=False,
                        source="samtools_mpileup",
                        interval_id=shard.interval_id,
                    )
                )
                continue
            ref_b, _dp_val, bases_str = hit
            ref_c, alt_map, other_c = parse_mpileup_bases(ref_b or loc.ref, bases_str)
            alt_c = alt_map.get(loc.alt, 0)
            extra_other = other_c + sum(cnt for b, cnt in alt_map.items() if b != loc.alt)
            is_callable = (ref_c + alt_c) > 0
            records.append(
                RecountRecord(
                    mutation_id=loc.mutation_id,
                    sample_id=specimen.sample_id,
                    contig=loc.contig,
                    pos=loc.pos,
                    ref=loc.ref,
                    alt=loc.alt,
                    ref_counts=ref_c if is_callable else None,
                    alt_counts=alt_c if is_callable else None,
                    other_counts=extra_other,
                    callable=is_callable,
                    source="samtools_mpileup",
                    interval_id=shard.interval_id,
                )
            )
        return records

    return _recount


@dataclass(frozen=True)
class RecountBatchResult:
    """Deterministically ordered recount records + index-sharing & throughput telemetry."""

    records: tuple[RecountRecord, ...]
    verified_indexes: dict[str, VerifiedAlignmentIndex]
    index_verification_calls: int
    task_count: int
    workers: int
    wall_seconds: float
    peak_memory_bytes: int
    throughput_loci_per_second: float


def _run_recount_batch(
    specimens: Sequence[SpecimenCopyNumberInput],
    loci: Sequence[NormalizedSNV],
    recounter: LocusRecounter,
    *,
    max_workers: int,
    interval_size_bp: int = 10_000_000,
    max_loci_per_interval: int = 500,
    require_local_indexes: bool = False,
) -> RecountBatchResult:
    if max_workers < 1:
        raise ValueError(f"max_workers must be >= 1; got {max_workers!r}")
    registry = SharedIndexRegistry()
    verified = registry.verify_all(specimens, require_local_files=require_local_indexes)
    shards = partition_loci_into_intervals(
        loci,
        interval_size_bp=interval_size_bp,
        max_loci_per_interval=max_loci_per_interval,
    )
    tasks: list[tuple[SpecimenCopyNumberInput, VerifiedAlignmentIndex, GenomicIntervalShard]] = [
        (spec, verified[spec.sample_id], shard) for spec in specimens for shard in shards
    ]

    tracing_here = not tracemalloc.is_tracing()
    if tracing_here:
        tracemalloc.start()
    t0 = time.perf_counter()
    collected: list[RecountRecord] = []

    if max_workers == 1 or len(tasks) <= 1:
        for spec, vidx, shard in tasks:
            collected.extend(recounter(spec, vidx, shard))
    else:
        with ThreadPoolExecutor(max_workers=min(max_workers, len(tasks))) as pool:
            futures = [pool.submit(recounter, spec, vidx, shard) for spec, vidx, shard in tasks]
            for fut in as_completed(futures):
                collected.extend(fut.result())

    elapsed = max(time.perf_counter() - t0, 1e-9)
    peak_bytes = tracemalloc.get_traced_memory()[1] if tracemalloc.is_tracing() else 0
    if tracing_here:
        tracemalloc.stop()

    ordered = tuple(
        sorted(
            collected,
            key=lambda r: (_contig_sort_key(r.contig), r.pos, r.ref, r.alt, r.sample_id),
        )
    )
    total_evals = len(specimens) * len(loci)
    return RecountBatchResult(
        records=ordered,
        verified_indexes=verified,
        index_verification_calls=registry.verification_calls,
        task_count=len(tasks),
        workers=max_workers,
        wall_seconds=round(elapsed, 6),
        peak_memory_bytes=int(peak_bytes),
        throughput_loci_per_second=round(total_evals / elapsed, 2),
    )


def recount_loci_serial(
    specimens: Sequence[SpecimenCopyNumberInput],
    loci: Sequence[NormalizedSNV],
    recounter: LocusRecounter,
    *,
    interval_size_bp: int = 10_000_000,
    max_loci_per_interval: int = 500,
    require_local_indexes: bool = False,
) -> RecountBatchResult:
    """Single-worker reference recount across all ``(specimen, interval)`` pairs."""
    return _run_recount_batch(
        specimens,
        loci,
        recounter,
        max_workers=1,
        interval_size_bp=interval_size_bp,
        max_loci_per_interval=max_loci_per_interval,
        require_local_indexes=require_local_indexes,
    )


def recount_loci_parallel(
    specimens: Sequence[SpecimenCopyNumberInput],
    loci: Sequence[NormalizedSNV],
    recounter: LocusRecounter,
    *,
    max_workers: int = 4,
    interval_size_bp: int = 10_000_000,
    max_loci_per_interval: int = 500,
    require_local_indexes: bool = False,
) -> RecountBatchResult:
    """Parallel recount across independent ``(specimen, interval)`` tasks sharing verified indexes."""
    return _run_recount_batch(
        specimens,
        loci,
        recounter,
        max_workers=max_workers,
        interval_size_bp=interval_size_bp,
        max_loci_per_interval=max_loci_per_interval,
        require_local_indexes=require_local_indexes,
    )


# ---------------------------------------------------------------------------
# 5. Matrix Construction, Callable-Site Accounting, Sensitivity & Validation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PyCloneVIMatrixRow:
    """One validated ``(mutation_id, sample_id)`` row in a PyClone-VI input TSV."""

    mutation_id: str
    sample_id: str
    ref_counts: int
    alt_counts: int
    major_cn: int
    minor_cn: int
    normal_cn: int
    tumour_content: float

    @property
    def total_depth(self) -> int:
        return self.ref_counts + self.alt_counts

    @property
    def vaf(self) -> float:
        return (self.alt_counts / self.total_depth) if self.total_depth > 0 else 0.0

    def to_tsv_row(self) -> list[str]:
        return [
            self.mutation_id,
            self.sample_id,
            str(self.ref_counts),
            str(self.alt_counts),
            str(self.major_cn),
            str(self.minor_cn),
            str(self.normal_cn),
            f"{self.tumour_content:.6f}",
        ]


@dataclass(frozen=True)
class SpecimenSensitivityDetail:
    """Per-specimen low-depth, copy-number, and purity sensitivity diagnostics."""

    sample_id: str
    purity: float
    purity_lower: float
    purity_upper: float
    purity_interval_source: str
    n_rows: int
    min_depth: int
    median_depth: float
    low_depth_rows: int
    low_depth_fraction: float
    power_at_vaf_05: float
    power_at_vaf_10: float
    purity_label_flip_fraction: float
    max_purity_ccf_span: float
    cn_label_flip_fraction: float
    max_cn_ccf_delta: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class MatrixSensitivityReport:
    """Structured sensitivity report covering low depth, copy number, and purity."""

    low_depth_threshold: int
    purity_delta: float
    clonal_threshold: float
    total_rows: int
    low_depth_rows: int
    low_depth_fraction: float
    mean_purity_ccf_span: float
    max_purity_ccf_span: float
    purity_label_flip_fraction: float
    mean_cn_ccf_delta: float
    max_cn_ccf_delta: float
    cn_label_flip_fraction: float
    per_specimen: tuple[SpecimenSensitivityDetail, ...]
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "low_depth_threshold": self.low_depth_threshold,
            "purity_delta": self.purity_delta,
            "clonal_threshold": self.clonal_threshold,
            "total_rows": self.total_rows,
            "low_depth_rows": self.low_depth_rows,
            "low_depth_fraction": self.low_depth_fraction,
            "mean_purity_ccf_span": self.mean_purity_ccf_span,
            "max_purity_ccf_span": self.max_purity_ccf_span,
            "purity_label_flip_fraction": self.purity_label_flip_fraction,
            "mean_cn_ccf_delta": self.mean_cn_ccf_delta,
            "max_cn_ccf_delta": self.max_cn_ccf_delta,
            "cn_label_flip_fraction": self.cn_label_flip_fraction,
            "per_specimen": [s.to_dict() for s in self.per_specimen],
            "warnings": list(self.warnings),
        }


def _naive_ccf(vaf: float, purity: float, total_cn: int, normal_cn: int) -> float:
    if purity <= 0.0:
        return 0.0
    ccf = vaf * (purity * total_cn + (1.0 - purity) * normal_cn) / purity
    return _clamp01(ccf)


def _binomial_detect_power(depth: int, vaf: float, min_alt: int = 3) -> float:
    """Probability of observing >= ``min_alt`` alternate reads at depth ``depth`` and true ``vaf``."""
    if depth < min_alt or vaf <= 0.0:
        return 0.0
    if vaf >= 1.0:
        return 1.0
    cdf = 0.0
    for k in range(min_alt):
        cdf += math.comb(depth, k) * (vaf**k) * ((1.0 - vaf) ** (depth - k))
    return _clamp01(1.0 - cdf)


def compute_matrix_sensitivity(
    rows: Sequence[PyCloneVIMatrixRow],
    *,
    purity_intervals: Mapping[str, tuple[float, float] | None] | None = None,
    low_depth_threshold: int = 30,
    purity_delta: float = 0.10,
    clonal_threshold: float = 0.85,
) -> MatrixSensitivityReport:
    """Evaluate sensitivity of the prepared PyClone-VI matrix to low depth, CN +/-1, and purity shifts."""
    if not rows:
        return MatrixSensitivityReport(
            low_depth_threshold=low_depth_threshold,
            purity_delta=purity_delta,
            clonal_threshold=clonal_threshold,
            total_rows=0,
            low_depth_rows=0,
            low_depth_fraction=0.0,
            mean_purity_ccf_span=0.0,
            max_purity_ccf_span=0.0,
            purity_label_flip_fraction=0.0,
            mean_cn_ccf_delta=0.0,
            max_cn_ccf_delta=0.0,
            cn_label_flip_fraction=0.0,
            per_specimen=(),
            warnings=("Empty PyClone-VI matrix; no rows available for sensitivity analysis.",),
        )

    by_sample: dict[str, list[PyCloneVIMatrixRow]] = defaultdict(list)
    for r in rows:
        by_sample[r.sample_id].append(r)

    all_purity_spans: list[float] = []
    all_cn_deltas: list[float] = []
    total_purity_flips = 0
    total_cn_flips = 0
    total_low_depth = 0
    per_spec: list[SpecimenSensitivityDetail] = []
    warnings_list: list[str] = []

    for sid in sorted(by_sample):
        srows = by_sample[sid]
        p_pt = srows[0].tumour_content
        supplied_ci = (purity_intervals or {}).get(sid)
        if supplied_ci is not None:
            p_lo, p_hi = max(0.05, supplied_ci[0]), min(1.0, supplied_ci[1])
            p_src = "specimen_purity_interval"
        else:
            p_lo = max(0.05, round(p_pt - purity_delta, 4))
            p_hi = min(1.0, round(p_pt + purity_delta, 4))
            p_src = f"symmetric_delta_{purity_delta:.2f}"

        depths = [r.total_depth for r in srows]
        low_cnt = sum(1 for d in depths if d < low_depth_threshold)
        total_low_depth += low_cnt

        spec_purity_spans: list[float] = []
        spec_purity_flips = 0
        spec_cn_deltas: list[float] = []
        spec_cn_flips = 0
        pow05: list[float] = []
        pow10: list[float] = []

        for r in srows:
            pow05.append(_binomial_detect_power(r.total_depth, 0.05))
            pow10.append(_binomial_detect_power(r.total_depth, 0.10))

            tot_cn = r.major_cn + r.minor_cn
            sens = compute_ccf_purity_sensitivity(
                r.tumour_content,
                lower_purity=p_lo,
                upper_purity=p_hi,
                interval_source=p_src,
                alt_reads=r.alt_counts,
                total_depth=r.total_depth,
                cn_total=float(tot_cn),
                cn_normal=float(r.normal_cn),
                multiplicity=1.0,
                clonal_threshold=clonal_threshold,
            )
            pt_sens = sens.profiles[0]
            spec_purity_spans.append(pt_sens.ccf_span)
            all_purity_spans.append(pt_sens.ccf_span)
            if pt_sens.clonality_label_changes:
                spec_purity_flips += 1
                total_purity_flips += 1

            # Copy-number sensitivity: perturb total CN by -1 (floor 1) and +1
            ccf_base = _naive_ccf(r.vaf, r.tumour_content, tot_cn, r.normal_cn)
            ccf_minus = _naive_ccf(r.vaf, r.tumour_content, max(1, tot_cn - 1), r.normal_cn)
            ccf_plus = _naive_ccf(r.vaf, r.tumour_content, tot_cn + 1, r.normal_cn)
            cn_delta = max(abs(ccf_plus - ccf_base), abs(ccf_minus - ccf_base))
            spec_cn_deltas.append(cn_delta)
            all_cn_deltas.append(cn_delta)
            labels = {c >= clonal_threshold for c in (ccf_base, ccf_minus, ccf_plus)}
            if len(labels) > 1:
                spec_cn_flips += 1
                total_cn_flips += 1

        n_s = len(srows)
        low_frac = low_cnt / n_s
        p_flip_frac = spec_purity_flips / n_s
        cn_flip_frac = spec_cn_flips / n_s
        if low_frac > 0.20:
            warnings_list.append(
                f"Sample {sid!r} has {low_cnt}/{n_s} ({low_frac:.0%}) rows below depth {low_depth_threshold}x."
            )
        if p_flip_frac > 0.15:
            warnings_list.append(
                f"Sample {sid!r} clonal classification flips across purity [{p_lo:.2f}, {p_hi:.2f}] for {p_flip_frac:.0%} of loci."
            )
        if cn_flip_frac > 0.15:
            warnings_list.append(
                f"Sample {sid!r} clonal classification flips under +/-1 CN perturbation for {cn_flip_frac:.0%} of loci."
            )

        per_spec.append(
            SpecimenSensitivityDetail(
                sample_id=sid,
                purity=round(p_pt, 4),
                purity_lower=round(p_lo, 4),
                purity_upper=round(p_hi, 4),
                purity_interval_source=p_src,
                n_rows=n_s,
                min_depth=min(depths),
                median_depth=round(float(statistics.median(depths)), 2),
                low_depth_rows=low_cnt,
                low_depth_fraction=round(low_frac, 4),
                power_at_vaf_05=round(sum(pow05) / n_s, 4),
                power_at_vaf_10=round(sum(pow10) / n_s, 4),
                purity_label_flip_fraction=round(p_flip_frac, 4),
                max_purity_ccf_span=round(max(spec_purity_spans), 4),
                cn_label_flip_fraction=round(cn_flip_frac, 4),
                max_cn_ccf_delta=round(max(spec_cn_deltas), 4),
            )
        )

    n_all = len(rows)
    return MatrixSensitivityReport(
        low_depth_threshold=low_depth_threshold,
        purity_delta=purity_delta,
        clonal_threshold=clonal_threshold,
        total_rows=n_all,
        low_depth_rows=total_low_depth,
        low_depth_fraction=round(total_low_depth / n_all, 4),
        mean_purity_ccf_span=round(sum(all_purity_spans) / n_all, 4),
        max_purity_ccf_span=round(max(all_purity_spans), 4),
        purity_label_flip_fraction=round(total_purity_flips / n_all, 4),
        mean_cn_ccf_delta=round(sum(all_cn_deltas) / n_all, 4),
        max_cn_ccf_delta=round(max(all_cn_deltas), 4),
        cn_label_flip_fraction=round(total_cn_flips / n_all, 4),
        per_specimen=tuple(per_spec),
        warnings=tuple(warnings_list),
    )


@dataclass(frozen=True)
class PyCloneVIMatrix:
    """Validated complete-matrix PyClone-VI input bundle with explicit exclusion accounting."""

    patient_id: str
    genome_build: str
    sample_ids: tuple[str, ...]
    retained_mutation_ids: tuple[str, ...]
    rows: tuple[PyCloneVIMatrixRow, ...]
    excluded_loci: tuple[ExcludedLocus, ...]
    exclusion_counts_by_reason: dict[str, int]
    callable_site_summary: dict[str, Any]
    sensitivity: MatrixSensitivityReport
    validation_errors: tuple[str, ...]
    input_provenance: dict[str, Any]

    @property
    def is_valid(self) -> bool:
        return (
            not self.validation_errors
            and bool(self.rows)
            and bool(self.sample_ids)
            and len(self.rows) == len(self.retained_mutation_ids) * len(self.sample_ids)
        )

    def render_tsv(self) -> str:
        lines = ["\t".join(PYCLONE_VI_INPUT_COLUMNS)]
        for row in self.rows:
            lines.append("\t".join(row.to_tsv_row()))
        return "\n".join(lines) + "\n"

    def write_tsv(self, path: str | Path) -> tuple[Path, str]:
        p = Path(path).expanduser().resolve()
        p.parent.mkdir(parents=True, exist_ok=True)
        text = self.render_tsv()
        p.write_text(text, encoding="utf-8")
        return p, _sha256_text(text)

    def to_provenance_dict(self) -> dict[str, Any]:
        return {
            "patient_id": self.patient_id,
            "genome_build": self.genome_build,
            "sample_ids": list(self.sample_ids),
            "retained_mutation_count": len(self.retained_mutation_ids),
            "row_count": len(self.rows),
            "is_valid": self.is_valid,
            "validation_errors": list(self.validation_errors),
            "callable_site_summary": dict(self.callable_site_summary),
            "exclusion_counts_by_reason": dict(self.exclusion_counts_by_reason),
            "excluded_loci": [e.to_dict() for e in self.excluded_loci],
            "sensitivity": self.sensitivity.to_dict(),
            "input_provenance": dict(self.input_provenance),
        }


def build_pyclone_vi_matrix(
    union: PatientSNVUnion,
    selection: BiologicalSampleSelection,
    recounts: Sequence[RecountRecord],
    *,
    min_depth: int = 10,
    low_depth_threshold: int = 30,
    purity_delta: float = 0.10,
    allow_diploid_cn_fallback: bool = False,
) -> PyCloneVIMatrix:
    """Assemble a complete PyClone-VI sample x mutation matrix with explicit exclusion ledger.

    Rules enforced:
    - Rejects unvalidated/conflicting specimen selections immediately via ``validation_errors``.
    - Never treats an uncalled VCF record as a reference read; never forces missing sites to zero.
    - Matches each locus to local ``major_cn`` / ``minor_cn`` segments and rejects ambiguous overlaps
      or ``major_cn <= 0``.
    - Drops loci missing in any biological sample so PyClone-VI never silently filters rows,
      recording both the per-sample root cause and ``incomplete_sample_matrix``.
    """
    if min_depth < 1:
        raise ValueError(f"min_depth must be >= 1; got {min_depth!r}")

    validation_errors: list[str] = []
    if union.patient_id != selection.patient_id:
        validation_errors.append(
            f"Patient ID mismatch between SNV union ({union.patient_id!r}) and specimens ({selection.patient_id!r})."
        )
    if union.genome_build != selection.genome_build:
        validation_errors.append(
            f"Genome build mismatch between SNV union ({union.genome_build!r}) and specimens ({selection.genome_build!r})."
        )
    for err in selection.errors:
        validation_errors.append(f"[{err.code}] {err.sample_id}: {err.message}")

    specimens = selection.biological_samples
    sample_ids = tuple(s.sample_id for s in specimens)
    spec_by_id = {s.sample_id: s for s in specimens}

    # Index recounts by (mutation_id, sample_id)
    recount_map: dict[tuple[str, str], RecountRecord] = {}
    for rec in recounts:
        if rec.sample_id not in spec_by_id:
            continue
        key = (rec.mutation_id, rec.sample_id)
        if key in recount_map:
            validation_errors.append(
                f"Duplicate recount record for mutation={rec.mutation_id!r}, sample={rec.sample_id!r}."
            )
            continue
        recount_map[key] = rec

    excluded_ledger: list[ExcludedLocus] = list(union.excluded)
    per_sample_callable_counts: dict[str, int] = {sid: 0 for sid in sample_ids}
    candidate_rows_by_mut: dict[str, dict[str, PyCloneVIMatrixRow]] = {}
    failed_samples_by_mut: dict[str, list[tuple[str, str]]] = defaultdict(list)

    for loc in union.loci:
        per_mut_rows: dict[str, PyCloneVIMatrixRow] = {}
        for sid in sample_ids:
            spec = spec_by_id[sid]
            purity = selection.resolved_purities.get(sid)
            if purity is None:
                excluded_ledger.append(
                    ExcludedLocus(
                        mutation_id=loc.mutation_id,
                        contig=loc.contig,
                        pos=loc.pos,
                        ref=loc.ref,
                        alt=loc.alt,
                        reason="conflicting_purity",
                        detail=f"Sample {sid!r} lacks a valid resolved DNA purity.",
                        sample_id=sid,
                    )
                )
                failed_samples_by_mut[loc.mutation_id].append((sid, "conflicting_purity"))
                continue

            rec = recount_map.get((loc.mutation_id, sid))
            if (
                rec is None
                or rec.uncalled_vcf_only
                or not rec.callable
                or rec.ref_counts is None
                or rec.alt_counts is None
            ):
                why = (
                    "Uncalled VCF record without alignment recount (an uncalled VCF record is not a reference read)."
                    if (rec is not None and rec.uncalled_vcf_only)
                    else (
                        f"Missing alignment recount in sample {sid!r} (never forced to zero)."
                        if rec is None
                        else f"Uncallable locus in sample {sid!r} (callable={rec.callable}, ref={rec.ref_counts}, alt={rec.alt_counts})."
                    )
                )
                excluded_ledger.append(
                    ExcludedLocus(
                        mutation_id=loc.mutation_id,
                        contig=loc.contig,
                        pos=loc.pos,
                        ref=loc.ref,
                        alt=loc.alt,
                        reason="missing_coverage_uncalled",
                        detail=why,
                        sample_id=sid,
                    )
                )
                failed_samples_by_mut[loc.mutation_id].append((sid, "missing_coverage_uncalled"))
                continue

            if rec.ref_counts < 0 or rec.alt_counts < 0:
                excluded_ledger.append(
                    ExcludedLocus(
                        mutation_id=loc.mutation_id,
                        contig=loc.contig,
                        pos=loc.pos,
                        ref=loc.ref,
                        alt=loc.alt,
                        reason="missing_coverage_uncalled",
                        detail=f"Negative read counts ({rec.ref_counts}, {rec.alt_counts}) in sample {sid!r}.",
                        sample_id=sid,
                    )
                )
                failed_samples_by_mut[loc.mutation_id].append((sid, "missing_coverage_uncalled"))
                continue

            depth = rec.ref_counts + rec.alt_counts
            if depth == 0:
                excluded_ledger.append(
                    ExcludedLocus(
                        mutation_id=loc.mutation_id,
                        contig=loc.contig,
                        pos=loc.pos,
                        ref=loc.ref,
                        alt=loc.alt,
                        reason="missing_coverage_uncalled",
                        detail=f"Zero sequencing depth at locus in sample {sid!r} (uncallable; never forced to zero).",
                        sample_id=sid,
                    )
                )
                failed_samples_by_mut[loc.mutation_id].append((sid, "missing_coverage_uncalled"))
                continue

            if depth < min_depth:
                excluded_ledger.append(
                    ExcludedLocus(
                        mutation_id=loc.mutation_id,
                        contig=loc.contig,
                        pos=loc.pos,
                        ref=loc.ref,
                        alt=loc.alt,
                        reason="low_depth",
                        detail=f"Observed depth {depth}x < min_depth={min_depth}x in sample {sid!r}.",
                        sample_id=sid,
                    )
                )
                failed_samples_by_mut[loc.mutation_id].append((sid, "low_depth"))
                continue

            norm_cn = normal_cn_for_contig(loc.contig, sex=spec.sex)
            if norm_cn <= 0:
                excluded_ledger.append(
                    ExcludedLocus(
                        mutation_id=loc.mutation_id,
                        contig=loc.contig,
                        pos=loc.pos,
                        ref=loc.ref,
                        alt=loc.alt,
                        reason="zero_normal_cn",
                        detail=f"Normal copy number is 0 on contig {loc.contig!r} for sex={spec.sex!r} in sample {sid!r}.",
                        sample_id=sid,
                    )
                )
                failed_samples_by_mut[loc.mutation_id].append((sid, "zero_normal_cn"))
                continue

            if spec.cn_segments:
                matched_seg, seg_status, _hits = resolve_copy_number_for_locus(loc.contig, loc.pos, spec.cn_segments)
                if seg_status != "matched" or matched_seg is None:
                    detail_map = {
                        "missing_cn_segment": f"No copy-number segment covers {loc.mutation_id} in sample {sid!r}.",
                        "ambiguous_cn_segment": (
                            f"Multiple overlapping copy-number segments disagree at {loc.mutation_id} in sample {sid!r}."
                        ),
                        "zero_major_cn": (
                            f"Local major_cn=0 (homozygous deletion) at {loc.mutation_id} in sample {sid!r}; "
                            "PyClone-VI requires major_cn > 0."
                        ),
                    }
                    excluded_ledger.append(
                        ExcludedLocus(
                            mutation_id=loc.mutation_id,
                            contig=loc.contig,
                            pos=loc.pos,
                            ref=loc.ref,
                            alt=loc.alt,
                            reason=seg_status,
                            detail=detail_map.get(seg_status, f"Copy-number error {seg_status} in sample {sid!r}."),
                            sample_id=sid,
                        )
                    )
                    failed_samples_by_mut[loc.mutation_id].append((sid, seg_status))
                    continue
                major_cn = matched_seg.major_cn
                minor_cn = matched_seg.minor_cn
            elif allow_diploid_cn_fallback:
                major_cn = 1
                minor_cn = max(0, norm_cn - 1)
            else:
                excluded_ledger.append(
                    ExcludedLocus(
                        mutation_id=loc.mutation_id,
                        contig=loc.contig,
                        pos=loc.pos,
                        ref=loc.ref,
                        alt=loc.alt,
                        reason="missing_cn_segment",
                        detail=f"Sample {sid!r} supplied no copy-number segments and diploid fallback is disabled.",
                        sample_id=sid,
                    )
                )
                failed_samples_by_mut[loc.mutation_id].append((sid, "missing_cn_segment"))
                continue

            per_sample_callable_counts[sid] += 1
            per_mut_rows[sid] = PyCloneVIMatrixRow(
                mutation_id=loc.mutation_id,
                sample_id=sid,
                ref_counts=rec.ref_counts,
                alt_counts=rec.alt_counts,
                major_cn=major_cn,
                minor_cn=minor_cn,
                normal_cn=norm_cn,
                tumour_content=purity,
            )

        candidate_rows_by_mut[loc.mutation_id] = per_mut_rows

    # Enforce PyClone-VI complete-matrix requirement explicitly
    retained_ids: list[str] = []
    final_rows: list[PyCloneVIMatrixRow] = []
    incomplete_dropped = 0
    for loc in union.loci:
        per_mut = candidate_rows_by_mut.get(loc.mutation_id, {})
        if len(per_mut) == len(sample_ids) and sample_ids:
            retained_ids.append(loc.mutation_id)
            for sid in sample_ids:
                final_rows.append(per_mut[sid])
        else:
            incomplete_dropped += 1
            missing_desc = ", ".join(f"{s}({r})" for s, r in failed_samples_by_mut.get(loc.mutation_id, ()))
            excluded_ledger.append(
                ExcludedLocus(
                    mutation_id=loc.mutation_id,
                    contig=loc.contig,
                    pos=loc.pos,
                    ref=loc.ref,
                    alt=loc.alt,
                    reason="incomplete_sample_matrix",
                    detail=(
                        f"Callable in {len(per_mut)}/{len(sample_ids)} biological samples; "
                        f"dropped before PyClone-VI fit due to: {missing_desc or 'missing samples'}."
                    ),
                    affected_samples=tuple(s for s, _ in failed_samples_by_mut.get(loc.mutation_id, ())),
                )
            )

    if not final_rows:
        validation_errors.append(
            "No complete nuclear SNVs remained after callable-site, copy-number, and purity filtering."
        )

    reason_counts: dict[str, int] = defaultdict(int)
    for ex in excluded_ledger:
        reason_counts[ex.reason] += 1

    sensitivity = compute_matrix_sensitivity(
        final_rows,
        purity_intervals=selection.resolved_purity_intervals,
        low_depth_threshold=low_depth_threshold,
        purity_delta=purity_delta,
    )

    union_n = len(union.loci)
    callable_summary = {
        "raw_candidate_records": union.raw_record_count,
        "nuclear_snv_union_count": union_n,
        "retained_complete_matrix_loci": len(retained_ids),
        "excluded_incomplete_matrix_loci": incomplete_dropped,
        "excluded_union_non_nuclear_or_non_snv": len(union.excluded),
        "complete_matrix_callability_fraction": round(len(retained_ids) / union_n, 4) if union_n > 0 else 0.0,
        "per_sample_callable_counts": dict(per_sample_callable_counts),
        "biological_sample_count": len(sample_ids),
        "technical_reruns_excluded_count": sum(len(g.excluded_run_ids) for g in selection.technical_reruns),
    }

    input_provenance = {
        "patient_id": union.patient_id,
        "genome_build": union.genome_build,
        "biological_samples": [
            {
                "sample_id": s.sample_id,
                "specimen_id": s.specimen_id,
                "aliquot_id": s.aliquot_id,
                "library_id": s.library_id,
                "processing_run_id": s.processing_run_id,
                "timepoint_index": s.timepoint_index,
                "timepoint_label": s.timepoint_label,
                "region_label": s.region_label,
                "alignment_uri": s.alignment_uri,
                "index_uri": s.expected_index_uri(),
                "sex": s.sex,
                "purity": selection.resolved_purities.get(s.sample_id),
                "purity_interval": (
                    list(iv) if (iv := selection.resolved_purity_intervals.get(s.sample_id)) is not None else None
                ),
                "purity_source": selection.resolved_purity_sources.get(s.sample_id, ""),
                "contamination_fraction": s.contamination_fraction,
                "cn_segment_count": len(s.cn_segments),
            }
            for s in specimens
        ],
        "technical_reruns_separated": [g.to_dict() for g in selection.technical_reruns],
        "filter_thresholds": {
            "min_depth": min_depth,
            "low_depth_threshold": low_depth_threshold,
            "allow_diploid_cn_fallback": allow_diploid_cn_fallback,
        },
        "zero_fill_policy": "never_force_missing_sites_to_zero",
    }

    return PyCloneVIMatrix(
        patient_id=union.patient_id,
        genome_build=union.genome_build,
        sample_ids=sample_ids,
        retained_mutation_ids=tuple(retained_ids),
        rows=tuple(final_rows),
        excluded_loci=tuple(excluded_ledger),
        exclusion_counts_by_reason=dict(sorted(reason_counts.items())),
        callable_site_summary=callable_summary,
        sensitivity=sensitivity,
        validation_errors=tuple(validation_errors),
        input_provenance=input_provenance,
    )


def validate_pyclone_vi_matrix(matrix_or_tsv: PyCloneVIMatrix | str | Path) -> tuple[str, ...]:
    """Validate a :class:`PyCloneVIMatrix` or PyClone-VI TSV file before running the joint model.

    Returns a tuple of validation error strings (empty tuple means valid).
    """
    errors: list[str] = []
    if isinstance(matrix_or_tsv, PyCloneVIMatrix):
        errors.extend(matrix_or_tsv.validation_errors)
        if not matrix_or_tsv.sample_ids:
            errors.append("Matrix has no biological samples.")
        if not matrix_or_tsv.rows:
            errors.append("Matrix has zero rows.")
            return tuple(errors)
        rows_iter: list[dict[str, Any]] = [
            {
                "mutation_id": r.mutation_id,
                "sample_id": r.sample_id,
                "ref_counts": r.ref_counts,
                "alt_counts": r.alt_counts,
                "major_cn": r.major_cn,
                "minor_cn": r.minor_cn,
                "normal_cn": r.normal_cn,
                "tumour_content": r.tumour_content,
            }
            for r in matrix_or_tsv.rows
        ]
    else:
        p = Path(matrix_or_tsv).expanduser().resolve()
        if not p.is_file():
            return (f"PyClone-VI input TSV does not exist: {p}",)
        with _open_text(p) as fh:
            reader = csv.DictReader(fh, delimiter="\t")
            cols = tuple(reader.fieldnames or ())
            missing_cols = [c for c in PYCLONE_VI_INPUT_COLUMNS if c not in cols]
            if missing_cols:
                return (f"PyClone-VI input TSV missing required column(s): {missing_cols}",)
            rows_iter = list(reader)
        if not rows_iter:
            return ("PyClone-VI input TSV has zero data rows.",)

    seen_pairs: set[tuple[str, str]] = set()
    samples_by_mut: dict[str, set[str]] = defaultdict(set)
    all_samples: set[str] = set()

    for idx, row in enumerate(rows_iter, start=1):
        mid = str(row.get("mutation_id") or "").strip()
        sid = str(row.get("sample_id") or "").strip()
        if not mid or not _MUTATION_ID_RE.match(mid):
            errors.append(f"Row {idx}: invalid nuclear SNV mutation_id {mid!r}.")
        if not sid:
            errors.append(f"Row {idx}: empty sample_id.")
        pair = (mid, sid)
        if pair in seen_pairs:
            errors.append(f"Row {idx}: duplicate (mutation_id, sample_id) pair {pair!r}.")
        seen_pairs.add(pair)
        samples_by_mut[mid].add(sid)
        all_samples.add(sid)

        ref_c = _safe_int(row.get("ref_counts"))
        alt_c = _safe_int(row.get("alt_counts"))
        maj_cn = _safe_int(row.get("major_cn"))
        min_cn = _safe_int(row.get("minor_cn"))
        norm_cn = _safe_int(row.get("normal_cn"))
        purity = _safe_float(row.get("tumour_content"))

        if ref_c is None or ref_c < 0 or alt_c is None or alt_c < 0:
            errors.append(f"Row {idx} ({mid}/{sid}): ref_counts and alt_counts must be non-negative integers.")
        elif (ref_c + alt_c) <= 0:
            errors.append(f"Row {idx} ({mid}/{sid}): total depth must be > 0 (missing sites cannot be zero-filled).")
        if maj_cn is None or maj_cn < 1:
            errors.append(f"Row {idx} ({mid}/{sid}): major_cn must be an integer >= 1; got {row.get('major_cn')!r}.")
        if min_cn is None or min_cn < 0:
            errors.append(f"Row {idx} ({mid}/{sid}): minor_cn must be an integer >= 0; got {row.get('minor_cn')!r}.")
        if maj_cn is not None and min_cn is not None and maj_cn < min_cn:
            errors.append(f"Row {idx} ({mid}/{sid}): major_cn ({maj_cn}) < minor_cn ({min_cn}).")
        if norm_cn is None or norm_cn < 1:
            errors.append(f"Row {idx} ({mid}/{sid}): normal_cn must be an integer >= 1; got {row.get('normal_cn')!r}.")
        if purity is None or not (0.0 < purity <= 1.0):
            errors.append(f"Row {idx} ({mid}/{sid}): tumour_content must be in (0.0, 1.0]; got {row.get('tumour_content')!r}.")

    for mid, sset in sorted(samples_by_mut.items()):
        if sset != all_samples:
            missing = sorted(all_samples - sset)
            errors.append(f"Incomplete sample matrix for mutation {mid!r}: missing sample(s) {missing}.")

    return tuple(errors)


# ---------------------------------------------------------------------------
# 6. Output Parsing, Provenance, Vaxrank Handoff & Concurrent Execution
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PyCloneVIResultRow:
    """One per-mutation, per-sample PyClone-VI posterior estimate."""

    mutation_id: str
    sample_id: str
    cluster_id: str
    cellular_prevalence: float
    cellular_prevalence_std: float
    cluster_assignment_prob: float

    def to_tsv_row(self) -> list[str]:
        return [
            self.mutation_id,
            self.sample_id,
            self.cluster_id,
            f"{self.cellular_prevalence:.6f}",
            f"{self.cellular_prevalence_std:.6f}",
            f"{self.cluster_assignment_prob:.6f}",
        ]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PyCloneVIResults:
    """Parsed multi-sample PyClone-VI output with full provenance and ancestry caveats."""

    patient_id: str
    genome_build: str
    sample_ids: tuple[str, ...]
    rows: tuple[PyCloneVIResultRow, ...]
    fit_provenance: dict[str, Any]
    input_provenance: dict[str, Any]
    ancestry_inferred: bool = False
    tree_inference_status: str = "not_run_optional"
    caveats: tuple[str, ...] = PYCLONE_VI_CAVEATS

    def __post_init__(self) -> None:
        if self.ancestry_inferred:
            raise ValueError(
                "PyClone-VI cluster prevalence alone does not specify phylogenetic ancestry; "
                "ancestry_inferred must remain False unless an explicit optional tree-inference adapter runs."
            )

    def by_mutation(self) -> dict[str, tuple[PyCloneVIResultRow, ...]]:
        grouped: dict[str, list[PyCloneVIResultRow]] = defaultdict(list)
        for r in self.rows:
            grouped[r.mutation_id].append(r)
        return {k: tuple(v) for k, v in sorted(grouped.items())}

    def cluster_prevalence_trajectories(self) -> dict[str, dict[str, float]]:
        """Mean cellular prevalence per ``(cluster_id, sample_id)`` across assigned mutations."""
        buckets: dict[tuple[str, str], list[float]] = defaultdict(list)
        for r in self.rows:
            buckets[(r.cluster_id, r.sample_id)].append(r.cellular_prevalence)
        out: dict[str, dict[str, float]] = defaultdict(dict)
        for (cid, sid), vals in sorted(buckets.items()):
            out[cid][sid] = round(sum(vals) / len(vals), 4)
        return dict(out)

    def render_tsv(self) -> str:
        lines = ["\t".join(PYCLONE_VI_RESULT_COLUMNS)]
        for r in self.rows:
            lines.append("\t".join(r.to_tsv_row()))
        return "\n".join(lines) + "\n"

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": PYCLONE_VI_PROVENANCE_SCHEMA,
            "schema_version": PYCLONE_VI_PROVENANCE_SCHEMA_VERSION,
            "patient_id": self.patient_id,
            "genome_build": self.genome_build,
            "sample_ids": list(self.sample_ids),
            "mutation_count": len({r.mutation_id for r in self.rows}),
            "cluster_count": len({r.cluster_id for r in self.rows}),
            "ancestry_inferred": self.ancestry_inferred,
            "tree_inference_status": self.tree_inference_status,
            "caveats": list(self.caveats),
            "cluster_prevalence_trajectories": self.cluster_prevalence_trajectories(),
            "fit_provenance": dict(self.fit_provenance),
            "input_provenance": dict(self.input_provenance),
        }


def parse_pyclone_vi_results(
    results_tsv: str | Path,
    *,
    patient_id: str = "",
    genome_build: str = "GRCh38",
    fit_provenance: Mapping[str, Any] | None = None,
    input_provenance: Mapping[str, Any] | None = None,
) -> PyCloneVIResults:
    """Parse a PyClone-VI results TSV, validating schema, IDs, and ``[0, 1]`` scale."""
    p = Path(results_tsv).expanduser().resolve()
    if not p.is_file():
        raise FileNotFoundError(f"PyClone-VI results TSV not found: {p}")

    rows: list[PyCloneVIResultRow] = []
    sample_order: list[str] = []
    seen_pairs: set[tuple[str, str]] = set()

    with _open_text(p) as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        cols = tuple(reader.fieldnames or ())
        missing = [c for c in PYCLONE_VI_RESULT_COLUMNS if c not in cols]
        if missing:
            raise ValueError(f"PyClone-VI results TSV {p.name} missing column(s): {missing}")

        for idx, raw in enumerate(reader, start=1):
            mid = str(raw.get("mutation_id") or "").strip()
            sid = str(raw.get("sample_id") or "").strip()
            cid = str(raw.get("cluster_id") or "").strip()
            prev = _safe_float(raw.get("cellular_prevalence"))
            std = _safe_float(raw.get("cellular_prevalence_std"))
            prob = _safe_float(raw.get("cluster_assignment_prob"))

            if not mid or not sid or not cid:
                raise ValueError(f"Row {idx} in {p.name} has empty mutation_id/sample_id/cluster_id.")
            if prev is None or not (0.0 <= prev <= 1.0):
                raise ValueError(
                    f"Row {idx} ({mid}/{sid}) cellular_prevalence must be in [0.0, 1.0]; got {raw.get('cellular_prevalence')!r}"
                )
            if std is None or std < 0.0:
                raise ValueError(
                    f"Row {idx} ({mid}/{sid}) cellular_prevalence_std must be >= 0.0; got {raw.get('cellular_prevalence_std')!r}"
                )
            if prob is None or not (0.0 <= prob <= 1.0):
                raise ValueError(
                    f"Row {idx} ({mid}/{sid}) cluster_assignment_prob must be in [0.0, 1.0]; got {raw.get('cluster_assignment_prob')!r}"
                )
            pair = (mid, sid)
            if pair in seen_pairs:
                raise ValueError(f"Duplicate (mutation_id, sample_id) row {pair!r} in {p.name}.")
            seen_pairs.add(pair)
            if sid not in sample_order:
                sample_order.append(sid)
            rows.append(
                PyCloneVIResultRow(
                    mutation_id=mid,
                    sample_id=sid,
                    cluster_id=cid,
                    cellular_prevalence=round(prev, 6),
                    cellular_prevalence_std=round(std, 6),
                    cluster_assignment_prob=round(prob, 6),
                )
            )

    if not rows:
        raise ValueError(f"PyClone-VI results TSV {p.name} contains zero result rows.")

    fit_prov = dict(fit_provenance or {})
    fit_prov.setdefault("tool", "pyclone_vi")
    fit_prov.setdefault("tool_version", PYCLONE_VI_VERSION)
    fit_prov.setdefault("container_image", PYCLONE_VI_IMAGE)
    fit_prov["results_tsv"] = str(p)
    fit_prov["results_tsv_sha256"] = _sha256_file(p)

    return PyCloneVIResults(
        patient_id=patient_id,
        genome_build=_normalize_build(genome_build) or "GRCh38",
        sample_ids=tuple(sample_order),
        rows=tuple(rows),
        fit_provenance=fit_prov,
        input_provenance=dict(input_provenance or {}),
        ancestry_inferred=False,
        tree_inference_status="not_run_optional",
    )


def verify_vaxrank_pyclone_vi_tsv(
    results_tsv: str | Path,
    *,
    expected_samples: Sequence[str] | None = None,
    expected_mutations: Sequence[str] | None = None,
    vaxrank_clonality_module: Any = None,
) -> dict[str, Any]:
    """Verify mutation IDs, sample columns, completeness, and ``[0, 1]`` scale for Vaxrank.

    When ``vaxrank`` is installed (or ``vaxrank_clonality_module`` is supplied),
    also runs ``vaxrank.clonality.load_pyclone_vi`` directly to confirm seamless
    round-trip parsing.
    """
    p = Path(results_tsv).expanduser().resolve()
    parsed = parse_pyclone_vi_results(p)

    mutations_seen = sorted({r.mutation_id for r in parsed.rows})
    samples_seen = sorted({r.sample_id for r in parsed.rows})
    for mid in mutations_seen:
        if not _MUTATION_ID_RE.match(mid):
            raise ValueError(
                f"Mutation ID {mid!r} does not match Vaxrank nuclear SNV key format '<contig>:<pos>:<ref>:<alt>'."
            )

    if expected_samples is not None:
        exp_s = sorted(expected_samples)
        if samples_seen != exp_s:
            raise ValueError(f"Sample set mismatch in {p.name}: expected {exp_s}, got {samples_seen}.")
    if expected_mutations is not None:
        exp_m = sorted(expected_mutations)
        if mutations_seen != exp_m:
            raise ValueError(f"Mutation set mismatch in {p.name}: expected {exp_m}, got {mutations_seen}.")

    by_mut = parsed.by_mutation()
    for mid, mrows in by_mut.items():
        if sorted(r.sample_id for r in mrows) != samples_seen:
            raise ValueError(f"Mutation {mid!r} in {p.name} does not cover all samples {samples_seen}.")

    vaxrank_reader_verified = False
    vaxrank_mutation_count: int | None = None
    mod = vaxrank_clonality_module
    if mod is None:
        try:
            mod = importlib.import_module("vaxrank.clonality")
        except ImportError:
            mod = None
    if mod is not None and hasattr(mod, "load_pyclone_vi"):
        loaded = mod.load_pyclone_vi(p)
        if sorted(loaded.keys()) != mutations_seen:
            raise ValueError(
                f"Vaxrank load_pyclone_vi returned mismatched mutation IDs: {sorted(loaded.keys())} vs {mutations_seen}"
            )
        for mid, ests in loaded.items():
            if sorted(e.sample_id for e in ests) != samples_seen:
                raise ValueError(f"Vaxrank load_pyclone_vi sample columns mismatched for {mid!r}.")
            for e in ests:
                if e.source_tool != "pyclone_vi":
                    raise ValueError(f"Unexpected Vaxrank source_tool {e.source_tool!r}.")
                if e.ccf is None or not (0.0 <= e.ccf <= 1.0):
                    raise ValueError(f"Vaxrank CCF out of [0, 1] scale for {mid!r}/{e.sample_id!r}: {e.ccf!r}")
        vaxrank_reader_verified = True
        vaxrank_mutation_count = len(loaded)

    return {
        "results_tsv": str(p),
        "results_tsv_sha256": _sha256_file(p),
        "columns": list(PYCLONE_VI_RESULT_COLUMNS),
        "mutation_count": len(mutations_seen),
        "sample_ids": samples_seen,
        "prevalence_scale": "[0.0, 1.0]",
        "vaxrank_reader_verified": vaxrank_reader_verified,
        "vaxrank_mutation_count": vaxrank_mutation_count,
        "ancestry_inferred": False,
    }


@dataclass(frozen=True)
class PyCloneVIPerformanceReport:
    """Memory, throughput, and reproducibility telemetry for a PyClone-VI adapter run."""

    patient_id: str
    wall_seconds: float
    recount_seconds: float
    fit_seconds: float
    peak_memory_bytes: int
    peak_memory_mb: float
    loci_evaluated: int
    loci_retained: int
    samples_processed: int
    throughput_loci_per_second: float
    workers: int
    threads_per_fit: int
    seed: int
    input_matrix_sha256: str
    results_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PyCloneVIVaxrankExport:
    """Paths and verification receipts for the Vaxrank handoff artifacts."""

    results_tsv: Path
    provenance_json: Path
    vaxrank_verification: dict[str, Any]
    ancestry_inferred: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "results_tsv": str(self.results_tsv),
            "provenance_json": str(self.provenance_json),
            "vaxrank_verification": dict(self.vaxrank_verification),
            "ancestry_inferred": self.ancestry_inferred,
        }


def export_pyclone_vi_for_vaxrank(
    results: PyCloneVIResults,
    out_dir: str | Path,
    *,
    prefix: str | None = None,
    excluded_loci: Sequence[ExcludedLocus] = (),
    callable_site_summary: Mapping[str, Any] | None = None,
    sensitivity: MatrixSensitivityReport | None = None,
    performance: PyCloneVIPerformanceReport | None = None,
    vaxrank_clonality_module: Any = None,
) -> PyCloneVIVaxrankExport:
    """Write Vaxrank-readable PyClone-VI TSV + provenance/exclusion JSON sidecar and verify."""
    root = Path(out_dir).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    stem = prefix or results.patient_id or "patient"

    tsv_path = root / f"{stem}.pyclone_vi.results.tsv"
    tsv_text = results.render_tsv()
    tsv_path.write_text(tsv_text, encoding="utf-8")

    verification = verify_vaxrank_pyclone_vi_tsv(
        tsv_path,
        expected_samples=results.sample_ids,
        expected_mutations=sorted({r.mutation_id for r in results.rows}),
        vaxrank_clonality_module=vaxrank_clonality_module,
    )

    prov_payload = {
        **results.to_dict(),
        "results_tsv": str(tsv_path),
        "results_tsv_sha256": verification["results_tsv_sha256"],
        "vaxrank_verification": verification,
        "callable_site_summary": dict(callable_site_summary or {}),
        "excluded_loci": [e.to_dict() for e in excluded_loci],
        "sensitivity": sensitivity.to_dict() if sensitivity is not None else None,
        "performance": performance.to_dict() if performance is not None else None,
    }
    prov_path = root / f"{stem}.pyclone_vi.provenance.json"
    prov_path.write_text(json.dumps(prov_payload, indent=2) + "\n", encoding="utf-8")

    return PyCloneVIVaxrankExport(
        results_tsv=tsv_path,
        provenance_json=prov_path,
        vaxrank_verification=verification,
        ancestry_inferred=False,
    )


PyCloneVIExecutor = Callable[[PyCloneVICommandPlan, Path, Path, Path], None]


def _default_subprocess_executor(
    plan: PyCloneVICommandPlan,
    input_tsv: Path,
    fit_h5: Path,
    results_tsv: Path,
) -> None:
    _ = (input_tsv, fit_h5, results_tsv)
    if not shutil.which(plan.fit_argv[0]):
        raise FileNotFoundError(
            f"External PyClone-VI binary {plan.fit_argv[0]!r} not found on PATH; "
            f"run inside pinned container {plan.container_image!r} via build_pyclone_vi_stage_spec()."
        )
    for step_name, argv in (("fit", plan.fit_argv), ("write-results-file", plan.write_results_argv)):
        proc = subprocess.run(argv, env=plan.env, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"pyclone-vi {step_name} failed (exit {proc.returncode}): {proc.stderr.strip()}")


@dataclass(frozen=True)
class PyCloneVIRunResult:
    """Complete outcome of one validated patient PyClone-VI run."""

    patient_id: str
    input_tsv: Path
    fit_h5: Path
    results: PyCloneVIResults
    export: PyCloneVIVaxrankExport
    command_plan: PyCloneVICommandPlan
    performance: PyCloneVIPerformanceReport


def run_pyclone_vi_fit(
    matrix: PyCloneVIMatrix,
    output_dir: str | Path,
    *,
    config: PyCloneVIFitConfig | None = None,
    executor: PyCloneVIExecutor | None = None,
    recount_seconds: float = 0.0,
    recount_workers: int = 1,
    vaxrank_clonality_module: Any = None,
) -> PyCloneVIRunResult:
    """Validate ``matrix``, execute pinned PyClone-VI, parse results, and export for Vaxrank.

    Never invokes the joint clustering model if ``validate_pyclone_vi_matrix`` reports any error.
    """
    errors = validate_pyclone_vi_matrix(matrix)
    if errors:
        raise ValueError(
            f"Refusing to run PyClone-VI for patient {matrix.patient_id!r} on invalid matrix:\n- "
            + "\n- ".join(errors)
        )

    cfg = config or PyCloneVIFitConfig()
    out_root = Path(output_dir).expanduser().resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    input_tsv, input_sha = matrix.write_tsv(out_root / f"{matrix.patient_id}.pyclone_vi.input.tsv")
    # Re-validate the written TSV on disk before launching external model fit
    disk_errors = validate_pyclone_vi_matrix(input_tsv)
    if disk_errors:
        raise ValueError(f"Written PyClone-VI TSV failed pre-fit validation: {disk_errors}")

    fit_h5 = out_root / f"{matrix.patient_id}.pyclone_vi.fit.h5"
    raw_results_tsv = out_root / f"{matrix.patient_id}.pyclone_vi.raw_results.tsv"
    plan = build_pyclone_vi_commands(input_tsv, fit_h5, raw_results_tsv, config=cfg)

    tracing_here = not tracemalloc.is_tracing()
    if tracing_here:
        tracemalloc.start()
    t_start = time.perf_counter()

    run_fn = executor or _default_subprocess_executor
    run_fn(plan, input_tsv, fit_h5, raw_results_tsv)

    fit_elapsed = max(time.perf_counter() - t_start, 1e-9)
    peak_bytes = tracemalloc.get_traced_memory()[1] if tracemalloc.is_tracing() else 0
    if tracing_here:
        tracemalloc.stop()

    fit_id = _sha256_text(
        f"{matrix.patient_id}|{input_sha}|{cfg.version}|{cfg.density}|{cfg.num_clusters}|{cfg.num_restarts}|{cfg.seed}"
    )[:16]
    fit_prov = {
        "fit_id": fit_id,
        "tool": "pyclone_vi",
        "tool_version": cfg.version,
        "container_image": cfg.container_image,
        "density": cfg.density,
        "num_clusters": cfg.num_clusters,
        "num_restarts": cfg.num_restarts,
        "num_grid_points": cfg.num_grid_points,
        "max_iters": cfg.max_iters,
        "seed": cfg.seed,
        "threads_per_fit": cfg.threads_per_fit,
        "bounded_thread_env": {k: plan.env[k] for k in _NATIVE_THREAD_VARS if k in plan.env},
        "input_matrix_tsv": str(input_tsv),
        "input_matrix_sha256": input_sha,
        "fit_h5": str(fit_h5),
        "tree_inference_enabled": cfg.tree_inference_enabled,
    }
    parsed = parse_pyclone_vi_results(
        raw_results_tsv,
        patient_id=matrix.patient_id,
        genome_build=matrix.genome_build,
        fit_provenance=fit_prov,
        input_provenance=matrix.input_provenance,
    )

    total_wall = round(recount_seconds + fit_elapsed, 6)
    n_eval = int(matrix.callable_site_summary.get("nuclear_snv_union_count", len(matrix.retained_mutation_ids)))
    perf = PyCloneVIPerformanceReport(
        patient_id=matrix.patient_id,
        wall_seconds=total_wall,
        recount_seconds=round(recount_seconds, 6),
        fit_seconds=round(fit_elapsed, 6),
        peak_memory_bytes=int(peak_bytes),
        peak_memory_mb=round(peak_bytes / (1024 * 1024), 4),
        loci_evaluated=n_eval,
        loci_retained=len(matrix.retained_mutation_ids),
        samples_processed=len(matrix.sample_ids),
        throughput_loci_per_second=round(max(n_eval, len(matrix.retained_mutation_ids)) / max(total_wall, 1e-9), 2),
        workers=recount_workers,
        threads_per_fit=cfg.threads_per_fit,
        seed=cfg.seed,
        input_matrix_sha256=input_sha,
        results_sha256=str(parsed.fit_provenance["results_tsv_sha256"]),
    )

    exported = export_pyclone_vi_for_vaxrank(
        parsed,
        out_root,
        prefix=matrix.patient_id,
        excluded_loci=matrix.excluded_loci,
        callable_site_summary=matrix.callable_site_summary,
        sensitivity=matrix.sensitivity,
        performance=perf,
        vaxrank_clonality_module=vaxrank_clonality_module,
    )
    return PyCloneVIRunResult(
        patient_id=matrix.patient_id,
        input_tsv=input_tsv,
        fit_h5=fit_h5,
        results=parsed,
        export=exported,
        command_plan=plan,
        performance=perf,
    )


@dataclass(frozen=True)
class PatientPyCloneJob:
    """Self-contained patient workload for concurrent multi-patient processing."""

    patient_id: str
    matrix: PyCloneVIMatrix
    config: PyCloneVIFitConfig | None = None


@dataclass(frozen=True)
class CohortPyCloneResult:
    """Isolated per-patient results + aggregate concurrency & thread-budget summary."""

    results_by_patient: dict[str, PyCloneVIRunResult]
    max_concurrent_patients: int
    threads_per_fit: int
    total_cpu_budget: int
    wall_seconds: float
    total_loci_retained: int
    aggregate_throughput_loci_per_second: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "patient_ids": sorted(self.results_by_patient),
            "max_concurrent_patients": self.max_concurrent_patients,
            "threads_per_fit": self.threads_per_fit,
            "total_cpu_budget": self.total_cpu_budget,
            "wall_seconds": self.wall_seconds,
            "total_loci_retained": self.total_loci_retained,
            "aggregate_throughput_loci_per_second": self.aggregate_throughput_loci_per_second,
            "per_patient_performance": {
                pid: res.performance.to_dict() for pid, res in sorted(self.results_by_patient.items())
            },
        }


def run_patients_concurrently(
    jobs: Sequence[PatientPyCloneJob],
    output_root: str | Path,
    *,
    max_concurrent_patients: int = 2,
    total_cpu_budget: int = 4,
    executor: PyCloneVIExecutor | None = None,
    vaxrank_clonality_module: Any = None,
) -> CohortPyCloneResult:
    """Process independent patients concurrently with bounded per-fit native threads and isolated outputs."""
    if not jobs:
        raise ValueError("jobs must contain at least one PatientPyCloneJob.")
    if max_concurrent_patients < 1 or total_cpu_budget < 1:
        raise ValueError("max_concurrent_patients and total_cpu_budget must be >= 1.")

    seen_pids: set[str] = set()
    for job in jobs:
        if job.patient_id in seen_pids:
            raise ValueError(f"Duplicate patient_id {job.patient_id!r} in concurrent batch.")
        if job.matrix.patient_id != job.patient_id:
            raise ValueError(
                f"Job patient_id {job.patient_id!r} does not match matrix.patient_id {job.matrix.patient_id!r}."
            )
        seen_pids.add(job.patient_id)

    effective_concurrency = min(max_concurrent_patients, len(jobs), total_cpu_budget)
    bounded_threads = max(1, total_cpu_budget // effective_concurrency)
    root = Path(output_root).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)

    def _run_one(job: PatientPyCloneJob) -> tuple[str, PyCloneVIRunResult]:
        base_cfg = job.config or PyCloneVIFitConfig()
        eff_threads = min(base_cfg.threads_per_fit, bounded_threads)
        cfg = PyCloneVIFitConfig(
            num_clusters=base_cfg.num_clusters,
            density=base_cfg.density,
            num_restarts=base_cfg.num_restarts,
            num_grid_points=base_cfg.num_grid_points,
            max_iters=base_cfg.max_iters,
            seed=base_cfg.seed,
            threads_per_fit=eff_threads,
            pyclone_vi_bin=base_cfg.pyclone_vi_bin,
            version=base_cfg.version,
            container_image=base_cfg.container_image,
            tree_inference_enabled=base_cfg.tree_inference_enabled,
        )
        res = run_pyclone_vi_fit(
            job.matrix,
            root / job.patient_id,
            config=cfg,
            executor=executor,
            vaxrank_clonality_module=vaxrank_clonality_module,
        )
        return job.patient_id, res

    t0 = time.perf_counter()
    results_map: dict[str, PyCloneVIRunResult] = {}
    with ThreadPoolExecutor(max_workers=effective_concurrency) as pool:
        futures = [pool.submit(_run_one, job) for job in jobs]
        for fut in as_completed(futures):
            pid, res = fut.result()
            results_map[pid] = res
    elapsed = max(time.perf_counter() - t0, 1e-9)

    ordered_results = {pid: results_map[pid] for pid in sorted(results_map)}
    total_loci = sum(res.performance.loci_retained for res in ordered_results.values())
    return CohortPyCloneResult(
        results_by_patient=ordered_results,
        max_concurrent_patients=effective_concurrency,
        threads_per_fit=bounded_threads,
        total_cpu_budget=total_cpu_budget,
        wall_seconds=round(elapsed, 6),
        total_loci_retained=total_loci,
        aggregate_throughput_loci_per_second=round(total_loci / elapsed, 2),
    )
