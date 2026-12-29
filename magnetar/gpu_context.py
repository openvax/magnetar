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

"""Persistent single-context GPU/accelerator pipeline for tumor profiling & ranking (#97 §4).

Eliminates repeated CUDA/Metal runtime startup, disk/CSV round-trips, and MHCflurry model
reloads across multi-policy HLA passes (e.g., all typed alleles vs HLA-LOH) by holding one
persistent compute context in memory across:

1. :func:`~magnetar.tumor_profiler.run_unified_tumor_profile` (CN/purity/ploidy/LOH + HLA/APM + Parakeet clonality)
2. Reusable presentation predictor model loading (loaded once per context lifetime)
3. Batched peptide presentation scoring across multiple HLA allele sets using the in-memory
   tumor profile arrays directly
"""

from __future__ import annotations

import importlib
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .parakeet_clonality import resolve_parakeet_clonality_backend
from .pyclone import PyCloneVIMatrix
from .tumor_profiler import DepthBin, TumorProfilerConfig, UnifiedTumorProfile, run_unified_tumor_profile


@dataclass(frozen=True)
class PolicyScoringResult:
    """Result of scoring candidate peptides under one HLA allele policy inside a persistent context."""

    policy_name: str
    alleles: tuple[str, ...]
    num_peptides: int
    top_predictions: tuple[dict[str, Any], ...]
    wall_seconds: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PersistentContextRunSummary:
    """End-to-end summary of one persistent single-context profiling + multi-policy scoring run."""

    patient_id: str
    backend_used: str
    model_load_count: int
    model_load_seconds: float
    profile_wall_seconds: float
    policy_results: dict[str, PolicyScoringResult] = field(default_factory=dict)
    total_wall_seconds: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "patient_id": self.patient_id,
            "backend_used": self.backend_used,
            "model_load_count": self.model_load_count,
            "model_load_seconds": self.model_load_seconds,
            "profile_wall_seconds": self.profile_wall_seconds,
            "policy_results": {k: v.to_dict() for k, v in self.policy_results.items()},
            "total_wall_seconds": self.total_wall_seconds,
        }


class PersistentTumorRankingContext:
    """Persistent single-process accelerator context chaining tumor profiling and MHC scoring.

    Parameters
    ----------
    backend : str
        Preferred Parakeet/accelerator backend (``"auto"``, ``"cuda"``, ``"metal"``, ``"openmp"``, ``"python"``).
    predictor_loader : Callable[[], Any], optional
        Factory returning a presentation predictor object (defaults to ``mhcflurry.Class1PresentationPredictor.load``).
        Loaded lazily at most once and reused across every HLA policy pass in this context.
    """

    def __init__(
        self,
        *,
        backend: str = "auto",
        predictor_loader: Callable[[], Any] | None = None,
    ) -> None:
        self.requested_backend = backend
        self.backend_used = resolve_parakeet_clonality_backend(backend)
        self._predictor_loader = predictor_loader
        self._predictor: Any | None = None
        self.model_load_count: int = 0
        self.model_load_seconds: float = 0.0
        self.cached_profiles: dict[str, UnifiedTumorProfile] = {}

    def get_predictor(self) -> Any:
        """Load the MHC presentation predictor once and reuse its device weights on subsequent calls."""
        if self._predictor is not None:
            return self._predictor
        t0 = time.perf_counter()
        if self._predictor_loader is not None:
            self._predictor = self._predictor_loader()
        else:
            mhcflurry = importlib.import_module("mhcflurry")
            self._predictor = mhcflurry.Class1PresentationPredictor.load()
        self.model_load_seconds += round(max(time.perf_counter() - t0, 1e-9), 6)
        self.model_load_count += 1
        return self._predictor

    def profile_tumor(
        self,
        bins: Sequence[DepthBin],
        *,
        patient_id: str,
        specimen_id: str | None = None,
        genome_build: str = "GRCh38",
        typed_alleles: Sequence[str] = (),
        typing_source: str = "supplied",
        hla_dna_allele_counts: Mapping[str, int] | None = None,
        hla_rna_allele_counts: Mapping[str, int] | None = None,
        somatic_vcf: str | Path | None = None,
        gene_expression_tsv: str | Path | None = None,
        clonality_matrix: PyCloneVIMatrix | None = None,
        config: TumorProfilerConfig | None = None,
        output_dir: str | Path | None = None,
    ) -> UnifiedTumorProfile:
        """Run unified tumor profiling inside this context and retain the profile in memory."""
        cfg = config or TumorProfilerConfig(backend=self.requested_backend)
        profile = run_unified_tumor_profile(
            bins,
            patient_id=patient_id,
            specimen_id=specimen_id,
            genome_build=genome_build,
            typed_alleles=typed_alleles,
            typing_source=typing_source,
            hla_dna_allele_counts=hla_dna_allele_counts,
            hla_rna_allele_counts=hla_rna_allele_counts,
            somatic_vcf=somatic_vcf,
            gene_expression_tsv=gene_expression_tsv,
            clonality_matrix=clonality_matrix,
            config=cfg,
            output_dir=output_dir,
        )
        self.cached_profiles[patient_id] = profile
        return profile

    def score_hla_policy(
        self,
        policy_name: str,
        peptides: Sequence[str],
        alleles: Sequence[str],
        *,
        score_fn: Callable[[Any, Sequence[str], Sequence[str]], Sequence[Mapping[str, Any]]] | None = None,
        top_k: int = 25,
    ) -> PolicyScoringResult:
        """Score candidate peptides against one HLA allele set reusing loaded device weights."""
        t0 = time.perf_counter()
        predictor = self.get_predictor()
        pep_list = [p for p in peptides if p]
        allele_tuple = tuple(a for a in alleles if a)
        if not pep_list or not allele_tuple:
            return PolicyScoringResult(
                policy_name=policy_name,
                alleles=allele_tuple,
                num_peptides=len(pep_list),
                top_predictions=(),
                wall_seconds=round(max(time.perf_counter() - t0, 1e-9), 6),
            )
        if score_fn is not None:
            raw_preds = [dict(r) for r in score_fn(predictor, pep_list, allele_tuple)]
        else:
            df = predictor.predict(peptides=pep_list, alleles=list(allele_tuple), verbose=0)
            raw_preds = df.to_dict(orient="records") if hasattr(df, "to_dict") else list(df)
        raw_preds.sort(
            key=lambda r: float(r.get("presentation_score", r.get("score", 0.0))),
            reverse=True,
        )
        return PolicyScoringResult(
            policy_name=policy_name,
            alleles=allele_tuple,
            num_peptides=len(pep_list),
            top_predictions=tuple(raw_preds[:top_k]),
            wall_seconds=round(max(time.perf_counter() - t0, 1e-9), 6),
        )

    def run_profile_and_policies(
        self,
        bins: Sequence[DepthBin],
        *,
        patient_id: str,
        peptides: Sequence[str],
        hla_policies: Mapping[str, Sequence[str]] | None = None,
        score_fn: Callable[[Any, Sequence[str], Sequence[str]], Sequence[Mapping[str, Any]]] | None = None,
        **profile_kwargs: Any,
    ) -> tuple[UnifiedTumorProfile, PersistentContextRunSummary]:
        """Execute tumor profiling followed by all HLA policies inside one persistent context."""
        t_all = time.perf_counter()
        profile = self.profile_tumor(bins, patient_id=patient_id, **profile_kwargs)
        policies: dict[str, Sequence[str]]
        if hla_policies is not None:
            policies = dict(hla_policies)
        else:
            policies = {}
            if profile.hla_apm.typed_alleles:
                policies["all_typed"] = profile.hla_apm.typed_alleles
            if profile.hla_apm.retained_alleles:
                policies["retained_non_loh"] = profile.hla_apm.retained_alleles

        results: dict[str, PolicyScoringResult] = {}
        for pname, alleles in policies.items():
            results[pname] = self.score_hla_policy(pname, peptides, alleles, score_fn=score_fn)

        summary = PersistentContextRunSummary(
            patient_id=patient_id,
            backend_used=self.backend_used,
            model_load_count=self.model_load_count,
            model_load_seconds=round(self.model_load_seconds, 6),
            profile_wall_seconds=profile.total_wall_seconds,
            policy_results=results,
            total_wall_seconds=round(max(time.perf_counter() - t_all, 1e-9), 6),
        )
        return profile, summary
