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

"""Explicit CPU, GPU, memory, scratch, thread, and input-access requirements for every tool.

Audits the entire ``magnetar`` tool registry, helper binaries, composite typed stages,
downstream ranking stack (Isovar / Topiary / MHCflurry / Vaxrank), and compiled
:class:`~magnetar.workflow.WorkflowSpec` stages to prevent drift between resource
declarations, actual command flags, nested thread budgets, and delivery semantics.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import shlex
import shutil
import time
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .execution import thread_budget
from .registry import PRESETS, STAGE_ONLY_TARGETS, TOOL_TARGETS, TOOLS, ToolSpec

if TYPE_CHECKING:
    from .planner import PipelinePlan, PipelineStage
    from .workflow import StageSpec, WorkflowSpec

REQUIREMENTS_AUDIT_SCHEMA = "magnetar.tool_requirements_audit.v1"

VALID_OPERATING_MODES: tuple[str, ...] = ("cpu_only", "optional_gpu", "required_gpu")
VALID_INPUT_ACCESS_KINDS: tuple[str, ...] = (
    "sequential_stream",
    "random_indexed",
    "directory",
    "reference_index",
)
VALID_SCATTER_UNITS: tuple[str, ...] = (
    "none",
    "chromosome",
    "interval_bed",
    "sample",
    "shard_pair",
    "fastq_chunk",
)
VALID_REDUCTION_UNITS: tuple[str, ...] = (
    "none",
    "vcf_concat_sort",
    "bam_merge",
    "tsv_merge",
)
VALID_RESERVATION_SCOPES: tuple[str, ...] = ("whole_worker", "device_overlap")
VALID_WORK_PHASES: tuple[str, ...] = ("prep", "io", "verify", "compute")

_RUNTIME_PROFILE_TO_MODE: dict[str, str] = {
    "cpu": "cpu_only",
    "gpu_optional": "optional_gpu",
    "gpu": "required_gpu",
}

_CONSERVATIVE_UNMEASURED_HEADROOM = 0.25
_CONSERVATIVE_UNMEASURED_SCALE = 1.25

_EXTRA_THREAD_FLAGS: frozenset[str] = frozenset({"-@"})
_EXTRA_THREAD_TOOLS: frozenset[str] = frozenset({"samtools", "bcftools", "bgzip", "htsfile"})
_THREAD_FLAG_NAMES: tuple[str, ...] = (
    "-t",
    "--threads",
    "-@",
    "--runThreadN",
    "--num_shards",
    "--num-threads",
    "--localcores",
    "-j",
    "-p",
    "--cpu",
    "--cpus",
    "--nthreads",
    "-n",
    "--ncpus",
)
_GPU_FLAG_NAMES: tuple[str, ...] = (
    "--num-gpus",
    "--gpus",
    "--gpu",
    "--use-gpu",
    "--use_gpu",
    "--cuda-devices",
)
_BOOLEAN_GPU_FLAGS: frozenset[str] = frozenset({"--use-gpu", "--use_gpu", "--gpusort", "--gpuwrite"})
_THREAD_PLACEHOLDERS: tuple[str, ...] = ("{cpus}", "{map_threads}", "{sort_extra}", "{extra_threads}")

_DEFAULT_NATIVE_ENV_VARS: tuple[str, ...] = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)
_RUST_NATIVE_ENV_VARS: tuple[str, ...] = (
    "RAYON_NUM_THREADS",
    *_DEFAULT_NATIVE_ENV_VARS,
)
_ML_GPU_ENV_VARS: tuple[str, ...] = (
    "CUDA_VISIBLE_DEVICES",
    "TF_NUM_INTRAOP_THREADS",
    "TF_NUM_INTEROP_THREADS",
    "TORCH_NUM_THREADS",
)


@dataclass(frozen=True)
class InputAccessSpec:
    """Per-input access semantics and companion index requirements for a tool."""

    kind: str
    required_indexes: tuple[str, ...] = ()
    supports_streaming: bool = False
    cram_supported: bool = True
    notes: str = ""

    def __post_init__(self) -> None:
        if self.kind not in VALID_INPUT_ACCESS_KINDS:
            raise ValueError(
                f"Invalid InputAccessSpec.kind {self.kind!r}; expected one of {VALID_INPUT_ACCESS_KINDS}"
            )
        if type(self.supports_streaming) is not bool:
            raise ValueError("supports_streaming must be a bool")
        if type(self.cram_supported) is not bool:
            raise ValueError("cram_supported must be a bool")
        if self.supports_streaming and self.kind != "sequential_stream":
            raise ValueError(
                f"supports_streaming=True is only valid for kind='sequential_stream', got {self.kind!r}"
            )
        cleaned_idx = tuple(str(ext).strip() for ext in self.required_indexes)
        for ext in cleaned_idx:
            if not ext.startswith(".") or len(ext) < 2:
                raise ValueError(f"Invalid index suffix {ext!r}; must start with '.' (e.g. '.bai')")
        object.__setattr__(self, "required_indexes", cleaned_idx)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ThreadControlSpec:
    """Explicit CLI flags, environment variables, nested pipe threads, and GPU device controls."""

    cli_flags: tuple[str, ...] = ()
    env_vars: tuple[str, ...] = _DEFAULT_NATIVE_ENV_VARS
    nested_pipe_threads: int = 0
    gpu_flags: tuple[str, ...] = ()
    gpu_env_vars: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if type(self.nested_pipe_threads) is not int or self.nested_pipe_threads < 0:
            raise ValueError(f"nested_pipe_threads must be an integer >= 0; got {self.nested_pipe_threads!r}")
        for attr in ("cli_flags", "env_vars", "gpu_flags", "gpu_env_vars"):
            vals = tuple(str(v).strip() for v in getattr(self, attr))
            if any(not v for v in vals):
                raise ValueError(f"ThreadControlSpec.{attr} cannot contain empty entries")
            object.__setattr__(self, attr, vals)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ToolRequirementSpec:
    """Explicit resource, operating-mode, thread, scatter, and input-access declaration for a tool."""

    tool_id: str
    implementation: str
    pinned_version: str | None
    operating_mode: str
    min_cpu: int
    max_useful_cpu: int
    min_memory_gb: int
    min_scratch_gb: int
    min_gpus: int
    min_gpu_memory_gb: int
    thread_control: ThreadControlSpec
    safe_scatter_unit: str
    reduction_unit: str
    input_access: dict[str, InputAccessSpec]
    overlap_safe: bool
    memory_headroom_fraction: float = 0.20
    measured: bool = True
    reservation_scope: str = ""
    max_useful_gpus: int = 0
    helper_binaries: tuple[str, ...] = ()
    notes: str = ""

    def __post_init__(self) -> None:
        tid = str(self.tool_id or "").strip().lower()
        if not tid:
            raise ValueError("tool_id must be non-empty")
        object.__setattr__(self, "tool_id", tid)
        if not str(self.implementation or "").strip():
            raise ValueError(f"{tid}: implementation must be non-empty")
        if self.operating_mode not in VALID_OPERATING_MODES:
            raise ValueError(
                f"{tid}: invalid operating_mode {self.operating_mode!r}; expected one of {VALID_OPERATING_MODES}"
            )
        for name in ("min_cpu", "max_useful_cpu", "min_memory_gb", "min_scratch_gb", "min_gpus", "min_gpu_memory_gb"):
            val = getattr(self, name)
            if type(val) is not int or val < 0:
                raise ValueError(f"{tid}: {name} must be a non-negative integer; got {val!r}")
        if self.min_cpu < 1:
            raise ValueError(f"{tid}: min_cpu must be >= 1")
        if self.max_useful_cpu < self.min_cpu:
            raise ValueError(f"{tid}: max_useful_cpu ({self.max_useful_cpu}) < min_cpu ({self.min_cpu})")
        if self.min_memory_gb < 1:
            raise ValueError(f"{tid}: min_memory_gb must be >= 1")
        if self.operating_mode == "cpu_only":
            if self.min_gpus != 0 or self.min_gpu_memory_gb != 0 or self.max_useful_gpus != 0:
                raise ValueError(f"{tid}: cpu_only tool must declare 0 GPUs and 0 GPU memory")
        elif self.operating_mode == "required_gpu":
            if self.min_gpus < 1 or self.min_gpu_memory_gb < 1:
                raise ValueError(f"{tid}: required_gpu tool must declare min_gpus >= 1 and min_gpu_memory_gb >= 1")
            if self.max_useful_gpus == 0:
                object.__setattr__(self, "max_useful_gpus", max(1, self.min_gpus))
        else:  # optional_gpu
            if self.min_gpu_memory_gb < 1:
                raise ValueError(f"{tid}: optional_gpu tool must declare min_gpu_memory_gb >= 1 for GPU mode")
            if self.max_useful_gpus == 0:
                object.__setattr__(self, "max_useful_gpus", max(1, self.min_gpus))
        if self.max_useful_gpus < self.min_gpus:
            raise ValueError(f"{tid}: max_useful_gpus ({self.max_useful_gpus}) < min_gpus ({self.min_gpus})")
        if self.safe_scatter_unit not in VALID_SCATTER_UNITS:
            raise ValueError(f"{tid}: invalid safe_scatter_unit {self.safe_scatter_unit!r}")
        if self.reduction_unit not in VALID_REDUCTION_UNITS:
            raise ValueError(f"{tid}: invalid reduction_unit {self.reduction_unit!r}")
        if self.safe_scatter_unit == "none" and self.reduction_unit != "none":
            raise ValueError(f"{tid}: reduction_unit must be 'none' when safe_scatter_unit is 'none'")
        if not isinstance(self.input_access, dict) or not self.input_access:
            raise ValueError(f"{tid}: input_access must be a non-empty dict of InputAccessSpec")
        for key, spec in self.input_access.items():
            if not isinstance(key, str) or not key.strip() or not isinstance(spec, InputAccessSpec):
                raise ValueError(f"{tid}: invalid input_access entry {key!r}")
        if type(self.overlap_safe) is not bool or type(self.measured) is not bool:
            raise ValueError(f"{tid}: overlap_safe and measured must be bools")
        if (
            type(self.memory_headroom_fraction) not in (int, float)
            or not math.isfinite(self.memory_headroom_fraction)
            or not (0.0 <= float(self.memory_headroom_fraction) < 0.9)
        ):
            raise ValueError(f"{tid}: memory_headroom_fraction must be in [0.0, 0.9)")
        object.__setattr__(self, "memory_headroom_fraction", float(self.memory_headroom_fraction))

        scope = self.reservation_scope or ("device_overlap" if (self.overlap_safe and self.measured) else "whole_worker")
        if scope not in VALID_RESERVATION_SCOPES:
            raise ValueError(f"{tid}: invalid reservation_scope {scope!r}")
        if not self.overlap_safe and scope != "whole_worker":
            raise ValueError(f"{tid}: overlap_safe=False requires reservation_scope='whole_worker'")
        object.__setattr__(self, "reservation_scope", scope)
        object.__setattr__(self, "helper_binaries", tuple(str(h).strip().lower() for h in self.helper_binaries if str(h).strip()))

    @property
    def supports_gpu(self) -> bool:
        return self.operating_mode in ("optional_gpu", "required_gpu")

    @property
    def requires_gpu(self) -> bool:
        return self.operating_mode == "required_gpu"

    @property
    def effective_overlap_safe(self) -> bool:
        """Conservative fallback: unmeasured tools default to whole-worker isolation."""
        return bool(self.overlap_safe and self.measured)

    @property
    def effective_reservation_scope(self) -> str:
        return "device_overlap" if (self.effective_overlap_safe and self.reservation_scope == "device_overlap") else "whole_worker"

    @property
    def effective_memory_headroom_fraction(self) -> float:
        return (
            self.memory_headroom_fraction
            if self.measured
            else max(self.memory_headroom_fraction, _CONSERVATIVE_UNMEASURED_HEADROOM)
        )

    @property
    def effective_min_memory_gb(self) -> int:
        return self.min_memory_gb if self.measured else math.ceil(self.min_memory_gb * _CONSERVATIVE_UNMEASURED_SCALE)

    @property
    def effective_min_scratch_gb(self) -> int:
        return self.min_scratch_gb if self.measured else math.ceil(self.min_scratch_gb * _CONSERVATIVE_UNMEASURED_SCALE)

    def to_dict(self) -> dict[str, Any]:
        return {
            "tool_id": self.tool_id,
            "implementation": self.implementation,
            "pinned_version": self.pinned_version,
            "operating_mode": self.operating_mode,
            "min_cpu": self.min_cpu,
            "max_useful_cpu": self.max_useful_cpu,
            "min_memory_gb": self.min_memory_gb,
            "effective_min_memory_gb": self.effective_min_memory_gb,
            "min_scratch_gb": self.min_scratch_gb,
            "effective_min_scratch_gb": self.effective_min_scratch_gb,
            "min_gpus": self.min_gpus,
            "max_useful_gpus": self.max_useful_gpus,
            "min_gpu_memory_gb": self.min_gpu_memory_gb,
            "thread_control": self.thread_control.to_dict(),
            "safe_scatter_unit": self.safe_scatter_unit,
            "reduction_unit": self.reduction_unit,
            "input_access": {k: v.to_dict() for k, v in self.input_access.items()},
            "overlap_safe": self.overlap_safe,
            "effective_overlap_safe": self.effective_overlap_safe,
            "reservation_scope": self.reservation_scope,
            "effective_reservation_scope": self.effective_reservation_scope,
            "memory_headroom_fraction": self.memory_headroom_fraction,
            "effective_memory_headroom_fraction": self.effective_memory_headroom_fraction,
            "measured": self.measured,
            "helper_binaries": list(self.helper_binaries),
            "notes": self.notes,
        }


# ---------------------------------------------------------------------------
# Reusable InputAccessSpec templates
# ---------------------------------------------------------------------------
_SEQ_FASTQ_STREAM = InputAccessSpec(kind="sequential_stream", required_indexes=(), supports_streaming=True)
_SEQ_FASTQ_LOCAL = InputAccessSpec(
    kind="sequential_stream",
    required_indexes=(),
    supports_streaming=False,
    notes="Multi-pass or NVMe-backed read access; materialize locally before invocation.",
)
_SEQ_UBAM_STREAM = InputAccessSpec(kind="sequential_stream", required_indexes=(), supports_streaming=True)
_SEQ_TEXT_LOCAL = InputAccessSpec(kind="sequential_stream", required_indexes=(), supports_streaming=False)
_SEQ_TEXT_STREAM = InputAccessSpec(kind="sequential_stream", required_indexes=(), supports_streaming=True)
_INDEXED_BAM_CRAM = InputAccessSpec(
    kind="random_indexed",
    required_indexes=(".bai", ".crai"),
    supports_streaming=False,
    cram_supported=True,
)
_INDEXED_BAM_ONLY = InputAccessSpec(
    kind="random_indexed",
    required_indexes=(".bai",),
    supports_streaming=False,
    cram_supported=False,
)
_INDEXED_VCF = InputAccessSpec(kind="random_indexed", required_indexes=(".tbi", ".csi"), supports_streaming=False)
_REF_FASTA = InputAccessSpec(kind="reference_index", required_indexes=(".fai",), supports_streaming=False)
_REF_INDEX_BUNDLE = InputAccessSpec(kind="reference_index", required_indexes=(), supports_streaming=False)
_DIR_INPUT = InputAccessSpec(kind="directory", required_indexes=(), supports_streaming=False)


def _pinned(tool: str) -> str | None:
    target = TOOL_TARGETS.get(tool) or STAGE_ONLY_TARGETS.get(tool)
    return target.target_version if target else None


# ---------------------------------------------------------------------------
# Complete Tool Requirements Catalog (100% registry + typed stages + helpers + downstream ranking)
# ---------------------------------------------------------------------------
_SPECS_LIST: tuple[ToolRequirementSpec, ...] = (
    # --- 1. DNA Alignment & Long-Read QC ---
    ToolRequirementSpec(
        tool_id="parabricks",
        implementation="CUDA/C++",
        pinned_version=_pinned("parabricks"),
        operating_mode="required_gpu",
        min_cpu=8,
        max_useful_cpu=64,
        min_memory_gb=32,
        min_scratch_gb=250,
        min_gpus=1,
        max_useful_gpus=4,
        min_gpu_memory_gb=16,
        thread_control=ThreadControlSpec(
            cli_flags=("--num-threads", "--bwa-cpu-thread-pool"),
            env_vars=_DEFAULT_NATIVE_ENV_VARS,
            nested_pipe_threads=2,
            gpu_flags=("--num-gpus",),
            gpu_env_vars=("CUDA_VISIBLE_DEVICES",),
        ),
        safe_scatter_unit="sample",
        reduction_unit="bam_merge",
        input_access={
            "reads": _SEQ_FASTQ_LOCAL,
            "ref": _REF_FASTA,
            "gtf": _REF_INDEX_BUNDLE,
        },
        overlap_safe=False,
        memory_headroom_fraction=0.20,
        measured=True,
        reservation_scope="whole_worker",
        helper_binaries=("samtools",),
        notes="GPU fq2bam / minimap2 / rna_fq2bam; saturates local NVMe and GPU memory.",
    ),
    ToolRequirementSpec(
        tool_id="minibwa",
        implementation="C/SIMD",
        pinned_version=_pinned("minibwa"),
        operating_mode="cpu_only",
        min_cpu=4,
        max_useful_cpu=64,
        min_memory_gb=12,
        min_scratch_gb=60,
        min_gpus=0,
        min_gpu_memory_gb=0,
        thread_control=ThreadControlSpec(
            cli_flags=("-t",),
            env_vars=_DEFAULT_NATIVE_ENV_VARS,
            nested_pipe_threads=2,
        ),
        safe_scatter_unit="fastq_chunk",
        reduction_unit="bam_merge",
        input_access={"reads": _SEQ_FASTQ_STREAM, "ref": _REF_FASTA},
        overlap_safe=True,
        memory_headroom_fraction=0.20,
        measured=False,
        helper_binaries=("samtools",),
    ),
    ToolRequirementSpec(
        tool_id="bwa-mem2",
        implementation="C++/SIMD",
        pinned_version=_pinned("bwa-mem2"),
        operating_mode="cpu_only",
        min_cpu=4,
        max_useful_cpu=64,
        min_memory_gb=16,
        min_scratch_gb=80,
        min_gpus=0,
        min_gpu_memory_gb=0,
        thread_control=ThreadControlSpec(
            cli_flags=("-t",),
            env_vars=_DEFAULT_NATIVE_ENV_VARS,
            nested_pipe_threads=2,
        ),
        safe_scatter_unit="fastq_chunk",
        reduction_unit="bam_merge",
        input_access={"reads": _SEQ_FASTQ_STREAM, "ref": _REF_FASTA},
        overlap_safe=True,
        memory_headroom_fraction=0.20,
        measured=True,
        helper_binaries=("samtools",),
    ),
    ToolRequirementSpec(
        tool_id="minimap2",
        implementation="C/SIMD",
        pinned_version=_pinned("minimap2"),
        operating_mode="cpu_only",
        min_cpu=4,
        max_useful_cpu=64,
        min_memory_gb=16,
        min_scratch_gb=80,
        min_gpus=0,
        min_gpu_memory_gb=0,
        thread_control=ThreadControlSpec(
            cli_flags=("-t",),
            env_vars=_DEFAULT_NATIVE_ENV_VARS,
            nested_pipe_threads=3,
        ),
        safe_scatter_unit="fastq_chunk",
        reduction_unit="bam_merge",
        input_access={"reads": _SEQ_FASTQ_STREAM, "ubam": _SEQ_UBAM_STREAM, "ref": _REF_FASTA},
        overlap_safe=True,
        memory_headroom_fraction=0.20,
        measured=True,
        helper_binaries=("samtools",),
        notes="Streams FASTQ/uBAM via samtools reset|fastq pipe into samtools sort -l 1.",
    ),
    ToolRequirementSpec(
        tool_id="chopper",
        implementation="Rust",
        pinned_version=_pinned("chopper"),
        operating_mode="cpu_only",
        min_cpu=1,
        max_useful_cpu=16,
        min_memory_gb=2,
        min_scratch_gb=10,
        min_gpus=0,
        min_gpu_memory_gb=0,
        thread_control=ThreadControlSpec(cli_flags=("-t", "--threads"), env_vars=_RUST_NATIVE_ENV_VARS),
        safe_scatter_unit="fastq_chunk",
        reduction_unit="none",
        input_access={"reads": _SEQ_FASTQ_STREAM},
        overlap_safe=True,
        memory_headroom_fraction=0.15,
        measured=True,
    ),
    ToolRequirementSpec(
        tool_id="cramino",
        implementation="Rust",
        pinned_version=_pinned("cramino"),
        operating_mode="cpu_only",
        min_cpu=1,
        max_useful_cpu=16,
        min_memory_gb=2,
        min_scratch_gb=2,
        min_gpus=0,
        min_gpu_memory_gb=0,
        thread_control=ThreadControlSpec(cli_flags=("-t", "--threads"), env_vars=_RUST_NATIVE_ENV_VARS),
        safe_scatter_unit="sample",
        reduction_unit="tsv_merge",
        input_access={"alignment": _INDEXED_BAM_CRAM, "ref": _REF_FASTA},
        overlap_safe=True,
        memory_headroom_fraction=0.15,
        measured=True,
    ),
    # --- 2. Somatic & Germline Small Variant Calling ---
    ToolRequirementSpec(
        tool_id="deepvariant",
        implementation="C++/TF-GPU",
        pinned_version=_pinned("deepvariant"),
        operating_mode="optional_gpu",
        min_cpu=8,
        max_useful_cpu=64,
        min_memory_gb=24,
        min_scratch_gb=100,
        min_gpus=0,
        max_useful_gpus=4,
        min_gpu_memory_gb=16,
        thread_control=ThreadControlSpec(
            cli_flags=("--num_shards",),
            env_vars=_DEFAULT_NATIVE_ENV_VARS,
            nested_pipe_threads=2,
            gpu_flags=(),
            gpu_env_vars=_ML_GPU_ENV_VARS,
        ),
        safe_scatter_unit="chromosome",
        reduction_unit="vcf_concat_sort",
        input_access={"normal_bam": _INDEXED_BAM_CRAM, "ref": _REF_FASTA},
        overlap_safe=True,
        memory_headroom_fraction=0.20,
        measured=True,
        helper_binaries=("bcftools", "tabix", "bgzip"),
    ),
    ToolRequirementSpec(
        tool_id="deepsomatic",
        implementation="C++/TF-GPU",
        pinned_version=_pinned("deepsomatic"),
        operating_mode="optional_gpu",
        min_cpu=8,
        max_useful_cpu=64,
        min_memory_gb=24,
        min_scratch_gb=120,
        min_gpus=0,
        max_useful_gpus=4,
        min_gpu_memory_gb=16,
        thread_control=ThreadControlSpec(
            cli_flags=("--num_shards",),
            env_vars=_DEFAULT_NATIVE_ENV_VARS,
            nested_pipe_threads=2,
            gpu_flags=(),
            gpu_env_vars=_ML_GPU_ENV_VARS,
        ),
        safe_scatter_unit="chromosome",
        reduction_unit="vcf_concat_sort",
        input_access={"tumor_bam": _INDEXED_BAM_CRAM, "normal_bam": _INDEXED_BAM_CRAM, "ref": _REF_FASTA},
        overlap_safe=True,
        memory_headroom_fraction=0.20,
        measured=True,
        helper_binaries=("bcftools", "tabix", "bgzip"),
    ),
    ToolRequirementSpec(
        tool_id="mutect2",
        implementation="Java/CUDA-optional",
        pinned_version=_pinned("mutect2"),
        operating_mode="optional_gpu",
        min_cpu=2,
        max_useful_cpu=8,
        min_memory_gb=8,
        min_scratch_gb=40,
        min_gpus=0,
        max_useful_gpus=1,
        min_gpu_memory_gb=16,
        thread_control=ThreadControlSpec(
            cli_flags=("--native-pair-hmm-threads",),
            env_vars=_DEFAULT_NATIVE_ENV_VARS,
            nested_pipe_threads=1,
            gpu_flags=("--num-gpus",),
            gpu_env_vars=("CUDA_VISIBLE_DEVICES",),
        ),
        safe_scatter_unit="chromosome",
        reduction_unit="vcf_concat_sort",
        input_access={"tumor_bam": _INDEXED_BAM_CRAM, "normal_bam": _INDEXED_BAM_CRAM, "ref": _REF_FASTA},
        overlap_safe=True,
        memory_headroom_fraction=0.20,
        measured=True,
        helper_binaries=("gatk", "samtools", "tabix"),
    ),
    ToolRequirementSpec(
        tool_id="clairs",
        implementation="Python/PyTorch-GPU",
        pinned_version=_pinned("clairs"),
        operating_mode="optional_gpu",
        min_cpu=4,
        max_useful_cpu=32,
        min_memory_gb=16,
        min_scratch_gb=60,
        min_gpus=0,
        max_useful_gpus=1,
        min_gpu_memory_gb=16,
        thread_control=ThreadControlSpec(
            cli_flags=("-t", "--threads"),
            env_vars=_DEFAULT_NATIVE_ENV_VARS,
            nested_pipe_threads=1,
            gpu_flags=("--use_gpu",),
            gpu_env_vars=_ML_GPU_ENV_VARS,
        ),
        safe_scatter_unit="chromosome",
        reduction_unit="vcf_concat_sort",
        input_access={"tumor_bam": _INDEXED_BAM_CRAM, "normal_bam": _INDEXED_BAM_CRAM, "ref": _REF_FASTA},
        overlap_safe=True,
        memory_headroom_fraction=0.20,
        measured=True,
        helper_binaries=("samtools", "bcftools", "tabix"),
    ),
    ToolRequirementSpec(
        tool_id="strelka2",
        implementation="C++/Python",
        pinned_version=_pinned("strelka2"),
        operating_mode="cpu_only",
        min_cpu=4,
        max_useful_cpu=32,
        min_memory_gb=8,
        min_scratch_gb=40,
        min_gpus=0,
        min_gpu_memory_gb=0,
        thread_control=ThreadControlSpec(cli_flags=("-j",), env_vars=_DEFAULT_NATIVE_ENV_VARS),
        safe_scatter_unit="interval_bed",
        reduction_unit="vcf_concat_sort",
        input_access={"tumor_bam": _INDEXED_BAM_CRAM, "normal_bam": _INDEXED_BAM_CRAM, "ref": _REF_FASTA},
        overlap_safe=True,
        memory_headroom_fraction=0.20,
        measured=False,
        helper_binaries=("tabix", "bgzip"),
    ),
    ToolRequirementSpec(
        tool_id="bcftools-germline",
        implementation="C/htslib",
        pinned_version=_pinned("bcftools-germline"),
        operating_mode="cpu_only",
        min_cpu=2,
        max_useful_cpu=16,
        min_memory_gb=4,
        min_scratch_gb=20,
        min_gpus=0,
        min_gpu_memory_gb=0,
        thread_control=ThreadControlSpec(
            cli_flags=("--threads",),
            env_vars=_DEFAULT_NATIVE_ENV_VARS,
            nested_pipe_threads=1,
        ),
        safe_scatter_unit="chromosome",
        reduction_unit="vcf_concat_sort",
        input_access={"normal_bam": _INDEXED_BAM_CRAM, "ref": _REF_FASTA},
        overlap_safe=True,
        memory_headroom_fraction=0.15,
        measured=True,
        helper_binaries=("bcftools", "samtools", "tabix", "bgzip"),
    ),
    # --- 3. Personal Normal Assembly & Long-Read Phasing ---
    ToolRequirementSpec(
        tool_id="hifiasm",
        implementation="C++",
        pinned_version=_pinned("hifiasm"),
        operating_mode="cpu_only",
        min_cpu=16,
        max_useful_cpu=64,
        min_memory_gb=48,
        min_scratch_gb=250,
        min_gpus=0,
        min_gpu_memory_gb=0,
        thread_control=ThreadControlSpec(cli_flags=("-t",), env_vars=_DEFAULT_NATIVE_ENV_VARS),
        safe_scatter_unit="none",
        reduction_unit="none",
        input_access={"normal_fq": _SEQ_FASTQ_LOCAL},
        overlap_safe=False,
        memory_headroom_fraction=0.25,
        measured=True,
        reservation_scope="whole_worker",
    ),
    ToolRequirementSpec(
        tool_id="hiphase",
        implementation="Rust",
        pinned_version=_pinned("hiphase"),
        operating_mode="cpu_only",
        min_cpu=4,
        max_useful_cpu=32,
        min_memory_gb=16,
        min_scratch_gb=100,
        min_gpus=0,
        min_gpu_memory_gb=0,
        thread_control=ThreadControlSpec(
            cli_flags=("-t", "--threads", "--io-threads"),
            env_vars=_RUST_NATIVE_ENV_VARS,
            nested_pipe_threads=1,
        ),
        safe_scatter_unit="chromosome",
        reduction_unit="vcf_concat_sort",
        input_access={
            "normal_bam": _INDEXED_BAM_ONLY,
            "tumor_bam": _INDEXED_BAM_ONLY,
            "germline_vcf": _INDEXED_VCF,
            "ref": _REF_FASTA,
        },
        overlap_safe=True,
        memory_headroom_fraction=0.20,
        measured=True,
        helper_binaries=("samtools", "tabix"),
    ),
    ToolRequirementSpec(
        tool_id="longphase",
        implementation="C++",
        pinned_version=_pinned("longphase"),
        operating_mode="cpu_only",
        min_cpu=4,
        max_useful_cpu=32,
        min_memory_gb=12,
        min_scratch_gb=80,
        min_gpus=0,
        min_gpu_memory_gb=0,
        thread_control=ThreadControlSpec(cli_flags=("-t", "--threads"), env_vars=_DEFAULT_NATIVE_ENV_VARS),
        safe_scatter_unit="chromosome",
        reduction_unit="vcf_concat_sort",
        input_access={"normal_bam": _INDEXED_BAM_ONLY, "germline_vcf": _INDEXED_VCF, "ref": _REF_FASTA},
        overlap_safe=True,
        memory_headroom_fraction=0.20,
        measured=False,
        helper_binaries=("samtools", "tabix"),
    ),
    # --- 4. Somatic Structural Variants ---
    ToolRequirementSpec(
        tool_id="manta",
        implementation="C++/Python",
        pinned_version=_pinned("manta"),
        operating_mode="cpu_only",
        min_cpu=4,
        max_useful_cpu=32,
        min_memory_gb=8,
        min_scratch_gb=40,
        min_gpus=0,
        min_gpu_memory_gb=0,
        thread_control=ThreadControlSpec(cli_flags=("-j",), env_vars=_DEFAULT_NATIVE_ENV_VARS),
        safe_scatter_unit="interval_bed",
        reduction_unit="vcf_concat_sort",
        input_access={"tumor_bam": _INDEXED_BAM_CRAM, "normal_bam": _INDEXED_BAM_CRAM, "ref": _REF_FASTA},
        overlap_safe=True,
        memory_headroom_fraction=0.20,
        measured=True,
        helper_binaries=("tabix", "bgzip"),
    ),
    ToolRequirementSpec(
        tool_id="delly",
        implementation="C++",
        pinned_version=_pinned("delly"),
        operating_mode="cpu_only",
        min_cpu=2,
        max_useful_cpu=16,
        min_memory_gb=8,
        min_scratch_gb=30,
        min_gpus=0,
        min_gpu_memory_gb=0,
        thread_control=ThreadControlSpec(cli_flags=(), env_vars=_DEFAULT_NATIVE_ENV_VARS),
        safe_scatter_unit="chromosome",
        reduction_unit="vcf_concat_sort",
        input_access={"tumor_bam": _INDEXED_BAM_CRAM, "normal_bam": _INDEXED_BAM_CRAM, "ref": _REF_FASTA},
        overlap_safe=True,
        memory_headroom_fraction=0.20,
        measured=False,
        helper_binaries=("bcftools", "tabix"),
    ),
    ToolRequirementSpec(
        tool_id="severus",
        implementation="Python/Cython",
        pinned_version=_pinned("severus"),
        operating_mode="cpu_only",
        min_cpu=4,
        max_useful_cpu=32,
        min_memory_gb=16,
        min_scratch_gb=40,
        min_gpus=0,
        min_gpu_memory_gb=0,
        thread_control=ThreadControlSpec(cli_flags=("-t", "--threads"), env_vars=_DEFAULT_NATIVE_ENV_VARS),
        safe_scatter_unit="none",
        reduction_unit="none",
        input_access={
            "tumor_bam": _INDEXED_BAM_CRAM,
            "normal_bam": _INDEXED_BAM_CRAM,
            "phasing_vcf": _INDEXED_VCF,
        },
        overlap_safe=True,
        memory_headroom_fraction=0.20,
        measured=True,
        helper_binaries=("samtools", "tabix"),
    ),
    ToolRequirementSpec(
        tool_id="minisv",
        implementation="JS/k8",
        pinned_version=_pinned("minisv"),
        operating_mode="cpu_only",
        min_cpu=2,
        max_useful_cpu=16,
        min_memory_gb=8,
        min_scratch_gb=40,
        min_gpus=0,
        min_gpu_memory_gb=0,
        thread_control=ThreadControlSpec(cli_flags=("-t",), env_vars=_DEFAULT_NATIVE_ENV_VARS, nested_pipe_threads=1),
        safe_scatter_unit="none",
        reduction_unit="none",
        input_access={"tumor_fq": _SEQ_FASTQ_LOCAL, "normal_hap1": _REF_FASTA},
        overlap_safe=True,
        memory_headroom_fraction=0.20,
        measured=True,
        helper_binaries=("k8", "minimap2", "minigraph"),
    ),
    ToolRequirementSpec(
        tool_id="savana",
        implementation="Python/Cython",
        pinned_version=_pinned("savana"),
        operating_mode="cpu_only",
        min_cpu=4,
        max_useful_cpu=32,
        min_memory_gb=16,
        min_scratch_gb=40,
        min_gpus=0,
        min_gpu_memory_gb=0,
        thread_control=ThreadControlSpec(cli_flags=("--threads",), env_vars=_DEFAULT_NATIVE_ENV_VARS),
        safe_scatter_unit="none",
        reduction_unit="none",
        input_access={"tumor_bam": _INDEXED_BAM_CRAM, "normal_bam": _INDEXED_BAM_CRAM, "ref": _REF_FASTA},
        overlap_safe=False,
        memory_headroom_fraction=0.25,
        measured=False,
        helper_binaries=("samtools",),
    ),
    ToolRequirementSpec(
        tool_id="nanomonsv",
        implementation="Python/C",
        pinned_version=_pinned("nanomonsv"),
        operating_mode="cpu_only",
        min_cpu=4,
        max_useful_cpu=16,
        min_memory_gb=12,
        min_scratch_gb=40,
        min_gpus=0,
        min_gpu_memory_gb=0,
        thread_control=ThreadControlSpec(cli_flags=("--processes",), env_vars=_DEFAULT_NATIVE_ENV_VARS),
        safe_scatter_unit="chromosome",
        reduction_unit="vcf_concat_sort",
        input_access={"tumor_bam": _INDEXED_BAM_CRAM, "normal_bam": _INDEXED_BAM_CRAM, "ref": _REF_FASTA},
        overlap_safe=False,
        memory_headroom_fraction=0.25,
        measured=False,
        helper_binaries=("samtools", "tabix", "bgzip", "minimap2"),
    ),
    ToolRequirementSpec(
        tool_id="sniffles2",
        implementation="Python/C",
        pinned_version=_pinned("sniffles2"),
        operating_mode="cpu_only",
        min_cpu=4,
        max_useful_cpu=32,
        min_memory_gb=8,
        min_scratch_gb=20,
        min_gpus=0,
        min_gpu_memory_gb=0,
        thread_control=ThreadControlSpec(cli_flags=("-t", "--threads"), env_vars=_DEFAULT_NATIVE_ENV_VARS),
        safe_scatter_unit="chromosome",
        reduction_unit="vcf_concat_sort",
        input_access={"tumor_bam": _INDEXED_BAM_CRAM, "ref": _REF_FASTA},
        overlap_safe=True,
        memory_headroom_fraction=0.20,
        measured=False,
        helper_binaries=("samtools", "tabix"),
    ),
    # --- 5. Purity / Ploidy / Copy Number & Clonal Deconvolution ---
    ToolRequirementSpec(
        tool_id="parakeet_clonality",
        implementation="Python/Parakeet-GPU",
        pinned_version=_pinned("parakeet_clonality"),
        operating_mode="optional_gpu",
        min_cpu=2,
        max_useful_cpu=32,
        min_memory_gb=4,
        min_scratch_gb=5,
        min_gpus=0,
        max_useful_gpus=1,
        min_gpu_memory_gb=4,
        thread_control=ThreadControlSpec(
            cli_flags=(),
            env_vars=(*_DEFAULT_NATIVE_ENV_VARS, "VECLIB_MAXIMUM_THREADS"),
            gpu_flags=(),
            gpu_env_vars=("CUDA_VISIBLE_DEVICES",),
        ),
        safe_scatter_unit="none",
        reduction_unit="none",
        input_access={
            "somatic_vcf": _INDEXED_VCF,
            "tumor_bam": _INDEXED_BAM_CRAM,
            "cn_segments": _SEQ_TEXT_LOCAL,
            "purity_evidence": _SEQ_TEXT_LOCAL,
        },
        overlap_safe=True,
        memory_headroom_fraction=0.15,
        measured=True,
        notes="First-party Parakeet GPU (CUDA/Metal) + multicore (OpenMP/GCD) variational multi-sample clonal deconstructor.",
    ),
    ToolRequirementSpec(
        tool_id="parakeet_profiler",
        implementation="Python/Parakeet-GPU",
        pinned_version=_pinned("parakeet_profiler"),
        operating_mode="optional_gpu",
        min_cpu=2,
        max_useful_cpu=32,
        min_memory_gb=4,
        min_scratch_gb=10,
        min_gpus=0,
        max_useful_gpus=1,
        min_gpu_memory_gb=4,
        thread_control=ThreadControlSpec(
            cli_flags=(),
            env_vars=(*_DEFAULT_NATIVE_ENV_VARS, "VECLIB_MAXIMUM_THREADS"),
            gpu_flags=(),
            gpu_env_vars=("CUDA_VISIBLE_DEVICES",),
        ),
        safe_scatter_unit="none",
        reduction_unit="none",
        input_access={
            "tumor_bam": _INDEXED_BAM_CRAM,
            "normal_bam": _INDEXED_BAM_CRAM,
            "somatic_vcf": _INDEXED_VCF,
            "germline_vcf": _INDEXED_VCF,
            "rna_bam": _INDEXED_BAM_CRAM,
            "gene_expression": _SEQ_TEXT_LOCAL,
        },
        overlap_safe=True,
        memory_headroom_fraction=0.15,
        measured=True,
        helper_binaries=("samtools", "bcftools"),
        notes="Unified Parakeet GPU/multicore tumor profiler: CN, purity/ploidy, LOH, HLA typing/variants/LOH/RNA-ASE, and clonality in one pass.",
    ),
    ToolRequirementSpec(
        tool_id="amber",
        implementation="Java",
        pinned_version="4.0.1",
        operating_mode="cpu_only",
        min_cpu=4,
        max_useful_cpu=32,
        min_memory_gb=16,
        min_scratch_gb=20,
        min_gpus=0,
        min_gpu_memory_gb=0,
        thread_control=ThreadControlSpec(cli_flags=("-threads",), env_vars=_DEFAULT_NATIVE_ENV_VARS),
        safe_scatter_unit="none",
        reduction_unit="none",
        input_access={"tumor_bam": _INDEXED_BAM_CRAM, "normal_bam": _INDEXED_BAM_CRAM, "ref": _REF_FASTA},
        overlap_safe=True,
        memory_headroom_fraction=0.20,
        measured=False,
    ),
    ToolRequirementSpec(
        tool_id="cobalt",
        implementation="Java",
        pinned_version="1.16",
        operating_mode="cpu_only",
        min_cpu=4,
        max_useful_cpu=32,
        min_memory_gb=16,
        min_scratch_gb=20,
        min_gpus=0,
        min_gpu_memory_gb=0,
        thread_control=ThreadControlSpec(cli_flags=("-threads",), env_vars=_DEFAULT_NATIVE_ENV_VARS),
        safe_scatter_unit="none",
        reduction_unit="none",
        input_access={"tumor_bam": _INDEXED_BAM_CRAM, "normal_bam": _INDEXED_BAM_CRAM, "ref": _REF_FASTA},
        overlap_safe=True,
        memory_headroom_fraction=0.20,
        measured=False,
    ),
    ToolRequirementSpec(
        tool_id="purple",
        implementation="Java",
        pinned_version=_pinned("purple"),
        operating_mode="cpu_only",
        min_cpu=4,
        max_useful_cpu=32,
        min_memory_gb=16,
        min_scratch_gb=30,
        min_gpus=0,
        min_gpu_memory_gb=0,
        thread_control=ThreadControlSpec(cli_flags=("-threads",), env_vars=_DEFAULT_NATIVE_ENV_VARS),
        safe_scatter_unit="none",
        reduction_unit="none",
        input_access={
            "tumor_bam": _INDEXED_BAM_CRAM,
            "normal_bam": _INDEXED_BAM_CRAM,
            "ref": _REF_FASTA,
            "somatic_vcf": _INDEXED_VCF,
            "sv_vcf": _INDEXED_VCF,
        },
        overlap_safe=False,
        memory_headroom_fraction=0.25,
        measured=False,
        helper_binaries=("amber", "cobalt"),
        notes="Orchestrates AMBER + COBALT + PURPLE; specimen-specific calibration recommended.",
    ),
    ToolRequirementSpec(
        tool_id="pyclone_vi",
        implementation="Python/Numba",
        pinned_version=_pinned("pyclone_vi"),
        operating_mode="cpu_only",
        min_cpu=1,
        max_useful_cpu=8,
        min_memory_gb=8,
        min_scratch_gb=10,
        min_gpus=0,
        min_gpu_memory_gb=0,
        thread_control=ThreadControlSpec(
            cli_flags=(),
            env_vars=(*_DEFAULT_NATIVE_ENV_VARS, "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"),
        ),
        safe_scatter_unit="none",
        reduction_unit="none",
        input_access={
            "somatic_vcf": _INDEXED_VCF,
            "tumor_bam": _INDEXED_BAM_CRAM,
            "cn_segments": _SEQ_TEXT_LOCAL,
            "purity_evidence": _SEQ_TEXT_LOCAL,
        },
        overlap_safe=True,
        memory_headroom_fraction=0.25,
        measured=False,
        helper_binaries=("samtools",),
        notes="Opt-in pinned PyClone-VI multi-sample nuclear SNV clustering; native BLAS/OpenMP/Numba threads bounded per fit.",
    ),
    # --- 6. HLA Typing, DNA LOH, Epigenetics & Tandem Repeats ---
    ToolRequirementSpec(
        tool_id="lilac",
        implementation="Java",
        pinned_version=_pinned("lilac"),
        operating_mode="cpu_only",
        min_cpu=4,
        max_useful_cpu=16,
        min_memory_gb=8,
        min_scratch_gb=10,
        min_gpus=0,
        min_gpu_memory_gb=0,
        thread_control=ThreadControlSpec(cli_flags=("-threads",), env_vars=_DEFAULT_NATIVE_ENV_VARS),
        safe_scatter_unit="none",
        reduction_unit="none",
        input_access={"tumor_bam": _INDEXED_BAM_CRAM, "normal_bam": _INDEXED_BAM_CRAM, "ref": _REF_FASTA},
        overlap_safe=True,
        memory_headroom_fraction=0.20,
        measured=True,
        helper_binaries=("samtools",),
    ),
    ToolRequirementSpec(
        tool_id="t1k",
        implementation="C++",
        pinned_version=_pinned("t1k"),
        operating_mode="cpu_only",
        min_cpu=2,
        max_useful_cpu=16,
        min_memory_gb=4,
        min_scratch_gb=10,
        min_gpus=0,
        min_gpu_memory_gb=0,
        thread_control=ThreadControlSpec(cli_flags=("-t",), env_vars=_DEFAULT_NATIVE_ENV_VARS),
        safe_scatter_unit="sample",
        reduction_unit="tsv_merge",
        input_access={"reads": _SEQ_FASTQ_LOCAL, "alignment": _INDEXED_BAM_CRAM},
        overlap_safe=True,
        memory_headroom_fraction=0.20,
        measured=True,
        helper_binaries=("samtools",),
    ),
    ToolRequirementSpec(
        tool_id="pbstarphase",
        implementation="Rust",
        pinned_version="2.3.0",
        operating_mode="cpu_only",
        min_cpu=1,
        max_useful_cpu=1,
        min_memory_gb=8,
        min_scratch_gb=4,
        min_gpus=0,
        min_gpu_memory_gb=0,
        thread_control=ThreadControlSpec(env_vars=_DEFAULT_NATIVE_ENV_VARS),
        safe_scatter_unit="sample",
        reduction_unit="none",
        input_access={"alignment": _INDEXED_BAM_CRAM, "ref": _REF_FASTA},
        overlap_safe=True,
        memory_headroom_fraction=0.20,
        measured=False,
        helper_binaries=("samtools",),
    ),
    ToolRequirementSpec(
        tool_id="t1k-dna",
        implementation="C++",
        pinned_version=_pinned("t1k-dna"),
        operating_mode="cpu_only",
        min_cpu=2,
        max_useful_cpu=16,
        min_memory_gb=4,
        min_scratch_gb=10,
        min_gpus=0,
        min_gpu_memory_gb=0,
        thread_control=ThreadControlSpec(cli_flags=("-t",), env_vars=_DEFAULT_NATIVE_ENV_VARS),
        safe_scatter_unit="sample",
        reduction_unit="tsv_merge",
        input_access={"alignment": _INDEXED_BAM_CRAM, "ref": _REF_FASTA},
        overlap_safe=True,
        memory_headroom_fraction=0.20,
        measured=True,
        helper_binaries=("samtools", "t1k"),
    ),
    ToolRequirementSpec(
        tool_id="t1k-rna",
        implementation="C++",
        pinned_version=_pinned("t1k-rna"),
        operating_mode="cpu_only",
        min_cpu=2,
        max_useful_cpu=16,
        min_memory_gb=4,
        min_scratch_gb=10,
        min_gpus=0,
        min_gpu_memory_gb=0,
        thread_control=ThreadControlSpec(cli_flags=("-t",), env_vars=_DEFAULT_NATIVE_ENV_VARS),
        safe_scatter_unit="sample",
        reduction_unit="tsv_merge",
        input_access={"reads": _SEQ_FASTQ_LOCAL, "alignment": _INDEXED_BAM_CRAM},
        overlap_safe=True,
        memory_headroom_fraction=0.20,
        measured=True,
        helper_binaries=("samtools", "t1k"),
    ),
    ToolRequirementSpec(
        tool_id="mhc-baf",
        implementation="C/Python",
        pinned_version=_pinned("mhc-baf"),
        operating_mode="cpu_only",
        min_cpu=2,
        max_useful_cpu=8,
        min_memory_gb=4,
        min_scratch_gb=10,
        min_gpus=0,
        min_gpu_memory_gb=0,
        thread_control=ThreadControlSpec(cli_flags=("--threads",), env_vars=_DEFAULT_NATIVE_ENV_VARS),
        safe_scatter_unit="none",
        reduction_unit="none",
        input_access={"tumor_bam": _INDEXED_BAM_CRAM, "normal_bam": _INDEXED_BAM_CRAM, "ref": _REF_FASTA},
        overlap_safe=True,
        memory_headroom_fraction=0.15,
        measured=True,
        helper_binaries=("samtools", "bcftools"),
    ),
    ToolRequirementSpec(
        tool_id="arcashla",
        implementation="Python/C++",
        pinned_version=_pinned("arcashla"),
        operating_mode="cpu_only",
        min_cpu=2,
        max_useful_cpu=16,
        min_memory_gb=6,
        min_scratch_gb=15,
        min_gpus=0,
        min_gpu_memory_gb=0,
        thread_control=ThreadControlSpec(cli_flags=("-t", "--threads"), env_vars=_DEFAULT_NATIVE_ENV_VARS),
        safe_scatter_unit="sample",
        reduction_unit="tsv_merge",
        input_access={"rna_bam": _INDEXED_BAM_ONLY},
        overlap_safe=True,
        memory_headroom_fraction=0.20,
        measured=False,
        helper_binaries=("samtools", "kallisto"),
    ),
    ToolRequirementSpec(
        tool_id="modkit",
        implementation="Rust",
        pinned_version=_pinned("modkit"),
        operating_mode="cpu_only",
        min_cpu=2,
        max_useful_cpu=32,
        min_memory_gb=4,
        min_scratch_gb=10,
        min_gpus=0,
        min_gpu_memory_gb=0,
        thread_control=ThreadControlSpec(cli_flags=("-t", "--threads"), env_vars=_RUST_NATIVE_ENV_VARS),
        safe_scatter_unit="chromosome",
        reduction_unit="tsv_merge",
        input_access={"alignment": _INDEXED_BAM_CRAM, "ref": _REF_FASTA},
        overlap_safe=True,
        memory_headroom_fraction=0.15,
        measured=True,
        helper_binaries=("bgzip", "tabix"),
    ),
    ToolRequirementSpec(
        tool_id="trgt",
        implementation="Rust",
        pinned_version=_pinned("trgt"),
        operating_mode="cpu_only",
        min_cpu=2,
        max_useful_cpu=16,
        min_memory_gb=4,
        min_scratch_gb=15,
        min_gpus=0,
        min_gpu_memory_gb=0,
        thread_control=ThreadControlSpec(cli_flags=("--threads",), env_vars=_RUST_NATIVE_ENV_VARS),
        safe_scatter_unit="interval_bed",
        reduction_unit="vcf_concat_sort",
        input_access={"alignment": _INDEXED_BAM_CRAM, "ref": _REF_FASTA},
        overlap_safe=True,
        memory_headroom_fraction=0.20,
        measured=False,
        helper_binaries=("samtools", "bcftools", "tabix"),
    ),
    # --- 7. Bulk RNA Alignment, Fusions & Quantification ---
    ToolRequirementSpec(
        tool_id="star",
        implementation="C++",
        pinned_version=_pinned("star"),
        operating_mode="cpu_only",
        min_cpu=8,
        max_useful_cpu=32,
        min_memory_gb=32,
        min_scratch_gb=150,
        min_gpus=0,
        min_gpu_memory_gb=0,
        thread_control=ThreadControlSpec(cli_flags=("--runThreadN",), env_vars=_DEFAULT_NATIVE_ENV_VARS),
        safe_scatter_unit="sample",
        reduction_unit="bam_merge",
        input_access={"reads": _SEQ_FASTQ_STREAM, "star_index": _REF_INDEX_BUNDLE, "gtf": _REF_INDEX_BUNDLE},
        overlap_safe=False,
        memory_headroom_fraction=0.20,
        measured=True,
        reservation_scope="whole_worker",
        helper_binaries=("samtools",),
        notes="Pass-1 tee streaming allowed; genome suffix array pins ~32 GB RAM.",
    ),
    ToolRequirementSpec(
        tool_id="arriba",
        implementation="C++",
        pinned_version=_pinned("arriba"),
        operating_mode="cpu_only",
        min_cpu=2,
        max_useful_cpu=16,
        min_memory_gb=8,
        min_scratch_gb=20,
        min_gpus=0,
        min_gpu_memory_gb=0,
        thread_control=ThreadControlSpec(cli_flags=(), env_vars=_DEFAULT_NATIVE_ENV_VARS),
        safe_scatter_unit="sample",
        reduction_unit="tsv_merge",
        input_access={
            "rna_bam": _INDEXED_BAM_CRAM,
            "ref": _REF_FASTA,
            "gtf": _REF_INDEX_BUNDLE,
            "sv_vcf": _SEQ_TEXT_LOCAL,
        },
        overlap_safe=True,
        memory_headroom_fraction=0.20,
        measured=True,
    ),
    ToolRequirementSpec(
        tool_id="piscem",
        implementation="Rust",
        pinned_version=_pinned("piscem"),
        operating_mode="cpu_only",
        min_cpu=2,
        max_useful_cpu=16,
        min_memory_gb=4,
        min_scratch_gb=15,
        min_gpus=0,
        min_gpu_memory_gb=0,
        thread_control=ThreadControlSpec(cli_flags=("-t", "--threads"), env_vars=_RUST_NATIVE_ENV_VARS),
        safe_scatter_unit="sample",
        reduction_unit="tsv_merge",
        input_access={"reads": _SEQ_FASTQ_STREAM, "piscem_index": _REF_INDEX_BUNDLE},
        overlap_safe=True,
        memory_headroom_fraction=0.15,
        measured=True,
        helper_binaries=("piscem-infer",),
    ),
    ToolRequirementSpec(
        tool_id="piscem-infer",
        implementation="Rust",
        pinned_version=None,
        operating_mode="cpu_only",
        min_cpu=2,
        max_useful_cpu=16,
        min_memory_gb=4,
        min_scratch_gb=10,
        min_gpus=0,
        min_gpu_memory_gb=0,
        thread_control=ThreadControlSpec(cli_flags=("-t", "--threads"), env_vars=_RUST_NATIVE_ENV_VARS),
        safe_scatter_unit="sample",
        reduction_unit="tsv_merge",
        input_access={"rad_dir": _DIR_INPUT},
        overlap_safe=True,
        memory_headroom_fraction=0.15,
        measured=True,
    ),
    ToolRequirementSpec(
        tool_id="oarfish",
        implementation="Rust",
        pinned_version=_pinned("oarfish"),
        operating_mode="cpu_only",
        min_cpu=4,
        max_useful_cpu=16,
        min_memory_gb=8,
        min_scratch_gb=25,
        min_gpus=0,
        min_gpu_memory_gb=0,
        thread_control=ThreadControlSpec(cli_flags=("-j", "--threads"), env_vars=_RUST_NATIVE_ENV_VARS),
        safe_scatter_unit="sample",
        reduction_unit="tsv_merge",
        input_access={"reads": _SEQ_FASTQ_STREAM, "alignments": _SEQ_TEXT_LOCAL},
        overlap_safe=True,
        memory_headroom_fraction=0.20,
        measured=True,
    ),
    ToolRequirementSpec(
        tool_id="kallisto",
        implementation="C++",
        pinned_version=_pinned("kallisto"),
        operating_mode="cpu_only",
        min_cpu=2,
        max_useful_cpu=16,
        min_memory_gb=6,
        min_scratch_gb=15,
        min_gpus=0,
        min_gpu_memory_gb=0,
        thread_control=ThreadControlSpec(cli_flags=("-t", "--threads"), env_vars=_DEFAULT_NATIVE_ENV_VARS),
        safe_scatter_unit="sample",
        reduction_unit="tsv_merge",
        input_access={"reads": _SEQ_FASTQ_STREAM, "index": _REF_INDEX_BUNDLE},
        overlap_safe=True,
        memory_headroom_fraction=0.20,
        measured=False,
    ),
    ToolRequirementSpec(
        tool_id="salmon",
        implementation="C++",
        pinned_version=_pinned("salmon"),
        operating_mode="cpu_only",
        min_cpu=4,
        max_useful_cpu=16,
        min_memory_gb=8,
        min_scratch_gb=20,
        min_gpus=0,
        min_gpu_memory_gb=0,
        thread_control=ThreadControlSpec(cli_flags=("-p", "--threads"), env_vars=_DEFAULT_NATIVE_ENV_VARS),
        safe_scatter_unit="sample",
        reduction_unit="tsv_merge",
        input_access={"reads": _SEQ_FASTQ_STREAM, "index": _REF_INDEX_BUNDLE},
        overlap_safe=True,
        memory_headroom_fraction=0.20,
        measured=False,
    ),
    ToolRequirementSpec(
        tool_id="trufflepig",
        implementation="Python",
        pinned_version=_pinned("trufflepig"),
        operating_mode="cpu_only",
        min_cpu=1,
        max_useful_cpu=8,
        min_memory_gb=4,
        min_scratch_gb=5,
        min_gpus=0,
        min_gpu_memory_gb=0,
        thread_control=ThreadControlSpec(cli_flags=(), env_vars=_DEFAULT_NATIVE_ENV_VARS),
        safe_scatter_unit="sample",
        reduction_unit="tsv_merge",
        input_access={"gene_expression": _SEQ_TEXT_LOCAL},
        overlap_safe=True,
        memory_headroom_fraction=0.15,
        measured=True,
    ),
    # --- 8. Single-Cell RNA & Long-Read RNA ---
    ToolRequirementSpec(
        tool_id="simpleaf",
        implementation="Rust",
        pinned_version=_pinned("simpleaf"),
        operating_mode="cpu_only",
        min_cpu=4,
        max_useful_cpu=16,
        min_memory_gb=6,
        min_scratch_gb=30,
        min_gpus=0,
        min_gpu_memory_gb=0,
        thread_control=ThreadControlSpec(cli_flags=("-t", "--threads"), env_vars=_RUST_NATIVE_ENV_VARS),
        safe_scatter_unit="sample",
        reduction_unit="tsv_merge",
        input_access={"reads": _SEQ_FASTQ_LOCAL, "index": _REF_INDEX_BUNDLE},
        overlap_safe=True,
        memory_headroom_fraction=0.20,
        measured=True,
        helper_binaries=("piscem",),
    ),
    ToolRequirementSpec(
        tool_id="starsolo",
        implementation="C++",
        pinned_version=_pinned("starsolo"),
        operating_mode="cpu_only",
        min_cpu=8,
        max_useful_cpu=32,
        min_memory_gb=32,
        min_scratch_gb=150,
        min_gpus=0,
        min_gpu_memory_gb=0,
        thread_control=ThreadControlSpec(cli_flags=("--runThreadN",), env_vars=_DEFAULT_NATIVE_ENV_VARS),
        safe_scatter_unit="sample",
        reduction_unit="bam_merge",
        input_access={"reads": _SEQ_FASTQ_LOCAL, "whitelist": _SEQ_TEXT_LOCAL, "star_index": _REF_INDEX_BUNDLE},
        overlap_safe=False,
        memory_headroom_fraction=0.20,
        measured=True,
        reservation_scope="whole_worker",
        helper_binaries=("samtools",),
    ),
    ToolRequirementSpec(
        tool_id="cellsnp-lite",
        implementation="C/htslib",
        pinned_version=_pinned("cellsnp-lite"),
        operating_mode="cpu_only",
        min_cpu=2,
        max_useful_cpu=16,
        min_memory_gb=4,
        min_scratch_gb=15,
        min_gpus=0,
        min_gpu_memory_gb=0,
        thread_control=ThreadControlSpec(cli_flags=("-p", "--nproc"), env_vars=_DEFAULT_NATIVE_ENV_VARS),
        safe_scatter_unit="chromosome",
        reduction_unit="vcf_concat_sort",
        input_access={
            "scrna_bam": _INDEXED_BAM_ONLY,
            "barcodes": _SEQ_TEXT_LOCAL,
            "somatic_vcf": _INDEXED_VCF,
        },
        overlap_safe=True,
        memory_headroom_fraction=0.20,
        measured=True,
        helper_binaries=("bgzip", "tabix"),
    ),
    ToolRequirementSpec(
        tool_id="skera",
        implementation="C++",
        pinned_version=_pinned("skera"),
        operating_mode="cpu_only",
        min_cpu=4,
        max_useful_cpu=32,
        min_memory_gb=8,
        min_scratch_gb=80,
        min_gpus=0,
        min_gpu_memory_gb=0,
        thread_control=ThreadControlSpec(cli_flags=("-j", "--num-threads"), env_vars=_DEFAULT_NATIVE_ENV_VARS),
        safe_scatter_unit="shard_pair",
        reduction_unit="bam_merge",
        input_access={"input_reads": _INDEXED_BAM_ONLY, "adapters": _REF_INDEX_BUNDLE},
        overlap_safe=True,
        memory_headroom_fraction=0.20,
        measured=True,
    ),
    ToolRequirementSpec(
        tool_id="lima",
        implementation="C++",
        pinned_version=None,
        operating_mode="cpu_only",
        min_cpu=4,
        max_useful_cpu=32,
        min_memory_gb=8,
        min_scratch_gb=50,
        min_gpus=0,
        min_gpu_memory_gb=0,
        thread_control=ThreadControlSpec(cli_flags=("-j", "--num-threads"), env_vars=_DEFAULT_NATIVE_ENV_VARS),
        safe_scatter_unit="shard_pair",
        reduction_unit="bam_merge",
        input_access={"segmented_bam": _INDEXED_BAM_ONLY, "primers": _REF_INDEX_BUNDLE},
        overlap_safe=True,
        memory_headroom_fraction=0.20,
        measured=True,
    ),
    ToolRequirementSpec(
        tool_id="isoseq",
        implementation="C++",
        pinned_version=_pinned("isoseq"),
        operating_mode="cpu_only",
        min_cpu=8,
        max_useful_cpu=32,
        min_memory_gb=64,
        min_scratch_gb=200,
        min_gpus=0,
        min_gpu_memory_gb=0,
        thread_control=ThreadControlSpec(cli_flags=("-j", "--num-threads"), env_vars=_DEFAULT_NATIVE_ENV_VARS),
        safe_scatter_unit="none",
        reduction_unit="none",
        input_access={"segmented_bam": _INDEXED_BAM_ONLY, "ref": _REF_FASTA},
        overlap_safe=False,
        memory_headroom_fraction=0.25,
        measured=True,
        reservation_scope="whole_worker",
        helper_binaries=("lima", "minimap2", "samtools"),
    ),
    ToolRequirementSpec(
        tool_id="pbfusion",
        implementation="Rust",
        pinned_version=_pinned("pbfusion"),
        operating_mode="cpu_only",
        min_cpu=4,
        max_useful_cpu=32,
        min_memory_gb=8,
        min_scratch_gb=20,
        min_gpus=0,
        min_gpu_memory_gb=0,
        thread_control=ThreadControlSpec(cli_flags=("-t", "--threads"), env_vars=_RUST_NATIVE_ENV_VARS),
        safe_scatter_unit="sample",
        reduction_unit="tsv_merge",
        input_access={"reads": _INDEXED_BAM_ONLY, "gtf": _REF_INDEX_BUNDLE},
        overlap_safe=True,
        memory_headroom_fraction=0.20,
        measured=True,
    ),
    ToolRequirementSpec(
        tool_id="longcallr",
        implementation="Rust",
        pinned_version=_pinned("longcallr"),
        operating_mode="cpu_only",
        min_cpu=4,
        max_useful_cpu=16,
        min_memory_gb=8,
        min_scratch_gb=25,
        min_gpus=0,
        min_gpu_memory_gb=0,
        thread_control=ThreadControlSpec(cli_flags=("-t", "--threads"), env_vars=_RUST_NATIVE_ENV_VARS),
        safe_scatter_unit="chromosome",
        reduction_unit="vcf_concat_sort",
        input_access={"aligned_bam": _INDEXED_BAM_ONLY, "ref": _REF_FASTA},
        overlap_safe=True,
        memory_headroom_fraction=0.20,
        measured=True,
        helper_binaries=("samtools", "tabix"),
    ),
    # --- 9. TIL / T-Cell V(D)J Repertoire ---
    ToolRequirementSpec(
        tool_id="cellranger-vdj",
        implementation="Rust/C++",
        pinned_version=_pinned("cellranger-vdj"),
        operating_mode="cpu_only",
        min_cpu=8,
        max_useful_cpu=32,
        min_memory_gb=16,
        min_scratch_gb=80,
        min_gpus=0,
        min_gpu_memory_gb=0,
        thread_control=ThreadControlSpec(
            cli_flags=("--localcores", "--localmem"),
            env_vars=_RUST_NATIVE_ENV_VARS,
        ),
        safe_scatter_unit="sample",
        reduction_unit="none",
        input_access={"reads": _SEQ_FASTQ_LOCAL, "vdj_reference": _DIR_INPUT},
        overlap_safe=False,
        memory_headroom_fraction=0.20,
        measured=True,
        reservation_scope="whole_worker",
    ),
    ToolRequirementSpec(
        tool_id="trust4",
        implementation="C++",
        pinned_version=_pinned("trust4"),
        operating_mode="cpu_only",
        min_cpu=4,
        max_useful_cpu=16,
        min_memory_gb=8,
        min_scratch_gb=30,
        min_gpus=0,
        min_gpu_memory_gb=0,
        thread_control=ThreadControlSpec(cli_flags=("-t",), env_vars=_DEFAULT_NATIVE_ENV_VARS),
        safe_scatter_unit="sample",
        reduction_unit="tsv_merge",
        input_access={"reads": _SEQ_FASTQ_LOCAL, "vdj_reference": _REF_INDEX_BUNDLE},
        overlap_safe=True,
        memory_headroom_fraction=0.20,
        measured=True,
    ),
    ToolRequirementSpec(
        tool_id="tcrsift",
        implementation="Python",
        pinned_version=_pinned("tcrsift"),
        operating_mode="cpu_only",
        min_cpu=1,
        max_useful_cpu=8,
        min_memory_gb=4,
        min_scratch_gb=10,
        min_gpus=0,
        min_gpu_memory_gb=0,
        thread_control=ThreadControlSpec(cli_flags=(), env_vars=_DEFAULT_NATIVE_ENV_VARS),
        safe_scatter_unit="none",
        reduction_unit="none",
        input_access={"sample_sheet": _SEQ_TEXT_LOCAL, "vdj_dir": _DIR_INPUT, "gex_dir": _DIR_INPUT},
        overlap_safe=True,
        memory_headroom_fraction=0.15,
        measured=True,
    ),
    # --- 10. Helper Binaries & Support Tools ---
    ToolRequirementSpec(
        tool_id="samtools",
        implementation="C/htslib",
        pinned_version=_pinned("samtools"),
        operating_mode="cpu_only",
        min_cpu=1,
        max_useful_cpu=16,
        min_memory_gb=2,
        min_scratch_gb=40,
        min_gpus=0,
        min_gpu_memory_gb=0,
        thread_control=ThreadControlSpec(cli_flags=("-@", "--threads"), env_vars=_DEFAULT_NATIVE_ENV_VARS),
        safe_scatter_unit="chromosome",
        reduction_unit="bam_merge",
        input_access={"alignment": _INDEXED_BAM_CRAM, "ref": _REF_FASTA},
        overlap_safe=True,
        memory_headroom_fraction=0.15,
        measured=True,
    ),
    ToolRequirementSpec(
        tool_id="bcftools",
        implementation="C/htslib",
        pinned_version="1.18",
        operating_mode="cpu_only",
        min_cpu=1,
        max_useful_cpu=16,
        min_memory_gb=2,
        min_scratch_gb=15,
        min_gpus=0,
        min_gpu_memory_gb=0,
        thread_control=ThreadControlSpec(cli_flags=("--threads",), env_vars=_DEFAULT_NATIVE_ENV_VARS),
        safe_scatter_unit="chromosome",
        reduction_unit="vcf_concat_sort",
        input_access={"vcf": _INDEXED_VCF, "ref": _REF_FASTA},
        overlap_safe=True,
        memory_headroom_fraction=0.15,
        measured=True,
    ),
    ToolRequirementSpec(
        tool_id="tabix",
        implementation="C/htslib",
        pinned_version="1.18",
        operating_mode="cpu_only",
        min_cpu=1,
        max_useful_cpu=4,
        min_memory_gb=1,
        min_scratch_gb=2,
        min_gpus=0,
        min_gpu_memory_gb=0,
        thread_control=ThreadControlSpec(cli_flags=(), env_vars=_DEFAULT_NATIVE_ENV_VARS),
        safe_scatter_unit="sample",
        reduction_unit="none",
        input_access={"bgzip_file": _SEQ_TEXT_LOCAL},
        overlap_safe=True,
        memory_headroom_fraction=0.10,
        measured=True,
    ),
    ToolRequirementSpec(
        tool_id="bgzip",
        implementation="C/htslib",
        pinned_version="1.18",
        operating_mode="cpu_only",
        min_cpu=1,
        max_useful_cpu=16,
        min_memory_gb=1,
        min_scratch_gb=10,
        min_gpus=0,
        min_gpu_memory_gb=0,
        thread_control=ThreadControlSpec(cli_flags=("-@", "--threads"), env_vars=_DEFAULT_NATIVE_ENV_VARS),
        safe_scatter_unit="sample",
        reduction_unit="none",
        input_access={"stream": _SEQ_TEXT_STREAM},
        overlap_safe=True,
        memory_headroom_fraction=0.10,
        measured=True,
    ),
    ToolRequirementSpec(
        tool_id="bedtools",
        implementation="C++",
        pinned_version=None,
        operating_mode="cpu_only",
        min_cpu=1,
        max_useful_cpu=4,
        min_memory_gb=2,
        min_scratch_gb=10,
        min_gpus=0,
        min_gpu_memory_gb=0,
        thread_control=ThreadControlSpec(cli_flags=(), env_vars=_DEFAULT_NATIVE_ENV_VARS),
        safe_scatter_unit="chromosome",
        reduction_unit="tsv_merge",
        input_access={"intervals": _SEQ_TEXT_STREAM},
        overlap_safe=True,
        memory_headroom_fraction=0.15,
        measured=True,
    ),
    ToolRequirementSpec(
        tool_id="gatk",
        implementation="Java",
        pinned_version=_pinned("mutect2"),
        operating_mode="cpu_only",
        min_cpu=2,
        max_useful_cpu=8,
        min_memory_gb=8,
        min_scratch_gb=40,
        min_gpus=0,
        min_gpu_memory_gb=0,
        thread_control=ThreadControlSpec(
            cli_flags=("--native-pair-hmm-threads",),
            env_vars=_DEFAULT_NATIVE_ENV_VARS,
            nested_pipe_threads=1,
        ),
        safe_scatter_unit="chromosome",
        reduction_unit="vcf_concat_sort",
        input_access={"alignment": _INDEXED_BAM_CRAM, "vcf": _INDEXED_VCF, "ref": _REF_FASTA},
        overlap_safe=True,
        memory_headroom_fraction=0.20,
        measured=True,
    ),
    ToolRequirementSpec(
        tool_id="k8",
        implementation="V8/JS",
        pinned_version="1.2",
        operating_mode="cpu_only",
        min_cpu=1,
        max_useful_cpu=4,
        min_memory_gb=2,
        min_scratch_gb=5,
        min_gpus=0,
        min_gpu_memory_gb=0,
        thread_control=ThreadControlSpec(cli_flags=(), env_vars=_DEFAULT_NATIVE_ENV_VARS),
        safe_scatter_unit="none",
        reduction_unit="none",
        input_access={"script_input": _SEQ_TEXT_STREAM},
        overlap_safe=True,
        memory_headroom_fraction=0.15,
        measured=True,
    ),
    ToolRequirementSpec(
        tool_id="minigraph",
        implementation="C/SIMD",
        pinned_version=None,
        operating_mode="cpu_only",
        min_cpu=4,
        max_useful_cpu=32,
        min_memory_gb=16,
        min_scratch_gb=40,
        min_gpus=0,
        min_gpu_memory_gb=0,
        thread_control=ThreadControlSpec(cli_flags=("-t",), env_vars=_DEFAULT_NATIVE_ENV_VARS),
        safe_scatter_unit="fastq_chunk",
        reduction_unit="tsv_merge",
        input_access={"reads": _SEQ_FASTQ_STREAM, "graph": _REF_INDEX_BUNDLE},
        overlap_safe=True,
        memory_headroom_fraction=0.20,
        measured=False,
    ),
    ToolRequirementSpec(
        tool_id="sratoolkit",
        implementation="C/C++",
        pinned_version=None,
        operating_mode="cpu_only",
        min_cpu=2,
        max_useful_cpu=8,
        min_memory_gb=4,
        min_scratch_gb=100,
        min_gpus=0,
        min_gpu_memory_gb=0,
        thread_control=ThreadControlSpec(cli_flags=("-e", "--threads"), env_vars=_DEFAULT_NATIVE_ENV_VARS),
        safe_scatter_unit="sample",
        reduction_unit="none",
        input_access={"sra_accession": _SEQ_TEXT_LOCAL},
        overlap_safe=True,
        memory_headroom_fraction=0.20,
        measured=False,
    ),
    # --- 11. Downstream Ranking, Evidence, Consensus, Sleuth & Magnetar Native Stages ---
    ToolRequirementSpec(
        tool_id="isovar",
        implementation="Python/pysam",
        pinned_version=None,
        operating_mode="cpu_only",
        min_cpu=2,
        max_useful_cpu=16,
        min_memory_gb=8,
        min_scratch_gb=10,
        min_gpus=0,
        min_gpu_memory_gb=0,
        thread_control=ThreadControlSpec(cli_flags=(), env_vars=_DEFAULT_NATIVE_ENV_VARS),
        safe_scatter_unit="chromosome",
        reduction_unit="tsv_merge",
        input_access={
            "somatic_vcf": _INDEXED_VCF,
            "germline_vcf": _INDEXED_VCF,
            "rna_bam": _INDEXED_BAM_CRAM,
            "ref": _REF_FASTA,
        },
        overlap_safe=True,
        memory_headroom_fraction=0.20,
        measured=True,
        helper_binaries=("samtools",),
    ),
    ToolRequirementSpec(
        tool_id="mhcflurry",
        implementation="Python/PyTorch-GPU",
        pinned_version=None,
        operating_mode="optional_gpu",
        min_cpu=2,
        max_useful_cpu=16,
        min_memory_gb=4,
        min_scratch_gb=5,
        min_gpus=0,
        max_useful_gpus=2,
        min_gpu_memory_gb=8,
        thread_control=ThreadControlSpec(
            cli_flags=(),
            env_vars=_DEFAULT_NATIVE_ENV_VARS,
            gpu_flags=(),
            gpu_env_vars=_ML_GPU_ENV_VARS,
        ),
        safe_scatter_unit="shard_pair",
        reduction_unit="tsv_merge",
        input_access={"peptides": _SEQ_TEXT_LOCAL},
        overlap_safe=True,
        memory_headroom_fraction=0.20,
        measured=True,
    ),
    ToolRequirementSpec(
        tool_id="topiary",
        implementation="Python",
        pinned_version=None,
        operating_mode="optional_gpu",
        min_cpu=2,
        max_useful_cpu=16,
        min_memory_gb=8,
        min_scratch_gb=5,
        min_gpus=0,
        max_useful_gpus=2,
        min_gpu_memory_gb=8,
        thread_control=ThreadControlSpec(
            cli_flags=(),
            env_vars=_DEFAULT_NATIVE_ENV_VARS,
            gpu_flags=(),
            gpu_env_vars=_ML_GPU_ENV_VARS,
        ),
        safe_scatter_unit="shard_pair",
        reduction_unit="tsv_merge",
        input_access={"somatic_vcf": _INDEXED_VCF, "mhc_alleles": _SEQ_TEXT_LOCAL},
        overlap_safe=True,
        memory_headroom_fraction=0.20,
        measured=True,
        helper_binaries=("mhcflurry",),
    ),
    ToolRequirementSpec(
        tool_id="vaxrank",
        implementation="Python/PyTorch-GPU",
        pinned_version=None,
        operating_mode="optional_gpu",
        min_cpu=4,
        max_useful_cpu=32,
        min_memory_gb=16,
        min_scratch_gb=20,
        min_gpus=0,
        max_useful_gpus=2,
        min_gpu_memory_gb=8,
        thread_control=ThreadControlSpec(
            cli_flags=("--num-threads",),
            env_vars=_DEFAULT_NATIVE_ENV_VARS,
            gpu_flags=(),
            gpu_env_vars=_ML_GPU_ENV_VARS,
        ),
        safe_scatter_unit="shard_pair",
        reduction_unit="tsv_merge",
        input_access={
            "somatic_vcf": _INDEXED_VCF,
            "germline_vcf": _INDEXED_VCF,
            "rna_bam": _INDEXED_BAM_CRAM,
            "gene_expression": _SEQ_TEXT_LOCAL,
            "mhc_alleles": _SEQ_TEXT_LOCAL,
            "ref": _REF_FASTA,
        },
        overlap_safe=True,
        memory_headroom_fraction=0.20,
        measured=True,
        helper_binaries=("isovar", "topiary", "mhcflurry"),
    ),
    ToolRequirementSpec(
        tool_id="vaxrank+isovar+topiary",
        implementation="Python/PyTorch-GPU",
        pinned_version=None,
        operating_mode="optional_gpu",
        min_cpu=4,
        max_useful_cpu=32,
        min_memory_gb=16,
        min_scratch_gb=20,
        min_gpus=0,
        max_useful_gpus=2,
        min_gpu_memory_gb=8,
        thread_control=ThreadControlSpec(
            cli_flags=("--num-threads",),
            env_vars=_DEFAULT_NATIVE_ENV_VARS,
            gpu_flags=(),
            gpu_env_vars=_ML_GPU_ENV_VARS,
        ),
        safe_scatter_unit="shard_pair",
        reduction_unit="tsv_merge",
        input_access={
            "somatic_vcf": _INDEXED_VCF,
            "germline_vcf": _INDEXED_VCF,
            "rna_bam": _INDEXED_BAM_CRAM,
            "gene_expression": _SEQ_TEXT_LOCAL,
            "mhc_alleles": _SEQ_TEXT_LOCAL,
            "ref": _REF_FASTA,
        },
        overlap_safe=True,
        memory_headroom_fraction=0.20,
        measured=True,
        helper_binaries=("vaxrank", "isovar", "topiary", "mhcflurry"),
    ),
    ToolRequirementSpec(
        tool_id="assemble",
        implementation="Python stdlib",
        pinned_version=_pinned("assemble"),
        operating_mode="cpu_only",
        min_cpu=1,
        max_useful_cpu=4,
        min_memory_gb=2,
        min_scratch_gb=5,
        min_gpus=0,
        min_gpu_memory_gb=0,
        thread_control=ThreadControlSpec(cli_flags=(), env_vars=_DEFAULT_NATIVE_ENV_VARS),
        safe_scatter_unit="none",
        reduction_unit="none",
        input_access={"output_root": _DIR_INPUT},
        overlap_safe=True,
        memory_headroom_fraction=0.10,
        measured=True,
    ),
    ToolRequirementSpec(
        tool_id="consensus",
        implementation="Python stdlib",
        pinned_version=None,
        operating_mode="cpu_only",
        min_cpu=1,
        max_useful_cpu=4,
        min_memory_gb=2,
        min_scratch_gb=5,
        min_gpus=0,
        min_gpu_memory_gb=0,
        thread_control=ThreadControlSpec(cli_flags=(), env_vars=_DEFAULT_NATIVE_ENV_VARS),
        safe_scatter_unit="none",
        reduction_unit="none",
        input_access={"somatic_vcfs": _SEQ_TEXT_LOCAL, "sv_vcfs": _SEQ_TEXT_LOCAL},
        overlap_safe=True,
        memory_headroom_fraction=0.10,
        measured=True,
    ),
    ToolRequirementSpec(
        tool_id="magnetar-consensus",
        implementation="Python stdlib",
        pinned_version=None,
        operating_mode="cpu_only",
        min_cpu=1,
        max_useful_cpu=4,
        min_memory_gb=2,
        min_scratch_gb=5,
        min_gpus=0,
        min_gpu_memory_gb=0,
        thread_control=ThreadControlSpec(cli_flags=(), env_vars=_DEFAULT_NATIVE_ENV_VARS),
        safe_scatter_unit="none",
        reduction_unit="none",
        input_access={"somatic_vcfs": _SEQ_TEXT_LOCAL, "sv_vcfs": _SEQ_TEXT_LOCAL},
        overlap_safe=True,
        memory_headroom_fraction=0.10,
        measured=True,
        helper_binaries=("consensus",),
    ),
    ToolRequirementSpec(
        tool_id="sleuth",
        implementation="Python/pirlygenes",
        pinned_version=None,
        operating_mode="cpu_only",
        min_cpu=1,
        max_useful_cpu=4,
        min_memory_gb=2,
        min_scratch_gb=2,
        min_gpus=0,
        min_gpu_memory_gb=0,
        thread_control=ThreadControlSpec(cli_flags=(), env_vars=_DEFAULT_NATIVE_ENV_VARS),
        safe_scatter_unit="none",
        reduction_unit="none",
        input_access={"somatic_vcfs": _SEQ_TEXT_LOCAL, "gene_expression": _SEQ_TEXT_LOCAL},
        overlap_safe=True,
        memory_headroom_fraction=0.10,
        measured=True,
        helper_binaries=("pirlygenes",),
    ),
    ToolRequirementSpec(
        tool_id="pirlygenes",
        implementation="Python",
        pinned_version=None,
        operating_mode="cpu_only",
        min_cpu=1,
        max_useful_cpu=4,
        min_memory_gb=2,
        min_scratch_gb=2,
        min_gpus=0,
        min_gpu_memory_gb=0,
        thread_control=ThreadControlSpec(cli_flags=(), env_vars=_DEFAULT_NATIVE_ENV_VARS),
        safe_scatter_unit="sample",
        reduction_unit="tsv_merge",
        input_access={"gene_expression": _SEQ_TEXT_LOCAL},
        overlap_safe=True,
        memory_headroom_fraction=0.10,
        measured=True,
    ),
    ToolRequirementSpec(
        tool_id="magnetar-sleuth+pirlygenes",
        implementation="Python/pirlygenes",
        pinned_version=None,
        operating_mode="cpu_only",
        min_cpu=1,
        max_useful_cpu=4,
        min_memory_gb=2,
        min_scratch_gb=2,
        min_gpus=0,
        min_gpu_memory_gb=0,
        thread_control=ThreadControlSpec(cli_flags=(), env_vars=_DEFAULT_NATIVE_ENV_VARS),
        safe_scatter_unit="none",
        reduction_unit="none",
        input_access={"somatic_vcfs": _SEQ_TEXT_LOCAL, "gene_expression": _SEQ_TEXT_LOCAL},
        overlap_safe=True,
        memory_headroom_fraction=0.10,
        measured=True,
        helper_binaries=("sleuth", "pirlygenes"),
    ),
    ToolRequirementSpec(
        tool_id="preflight",
        implementation="Python stdlib",
        pinned_version=None,
        operating_mode="cpu_only",
        min_cpu=1,
        max_useful_cpu=4,
        min_memory_gb=1,
        min_scratch_gb=1,
        min_gpus=0,
        min_gpu_memory_gb=0,
        thread_control=ThreadControlSpec(cli_flags=(), env_vars=_DEFAULT_NATIVE_ENV_VARS),
        safe_scatter_unit="sample",
        reduction_unit="none",
        input_access={"manifest": _SEQ_TEXT_STREAM},
        overlap_safe=True,
        memory_headroom_fraction=0.10,
        measured=True,
    ),
    ToolRequirementSpec(
        tool_id="magnetar-preflight",
        implementation="Python stdlib",
        pinned_version=None,
        operating_mode="cpu_only",
        min_cpu=1,
        max_useful_cpu=4,
        min_memory_gb=1,
        min_scratch_gb=1,
        min_gpus=0,
        min_gpu_memory_gb=0,
        thread_control=ThreadControlSpec(cli_flags=(), env_vars=_DEFAULT_NATIVE_ENV_VARS),
        safe_scatter_unit="sample",
        reduction_unit="none",
        input_access={"manifest": _SEQ_TEXT_STREAM},
        overlap_safe=True,
        memory_headroom_fraction=0.10,
        measured=True,
        helper_binaries=("preflight",),
    ),
    ToolRequirementSpec(
        tool_id="publish",
        implementation="Python stdlib",
        pinned_version=None,
        operating_mode="cpu_only",
        min_cpu=1,
        max_useful_cpu=4,
        min_memory_gb=1,
        min_scratch_gb=1,
        min_gpus=0,
        min_gpu_memory_gb=0,
        thread_control=ThreadControlSpec(cli_flags=(), env_vars=_DEFAULT_NATIVE_ENV_VARS),
        safe_scatter_unit="none",
        reduction_unit="none",
        input_access={"artifacts": _DIR_INPUT},
        overlap_safe=True,
        memory_headroom_fraction=0.10,
        measured=True,
    ),
    ToolRequirementSpec(
        tool_id="magnetar-publish",
        implementation="Python stdlib",
        pinned_version=None,
        operating_mode="cpu_only",
        min_cpu=1,
        max_useful_cpu=4,
        min_memory_gb=1,
        min_scratch_gb=1,
        min_gpus=0,
        min_gpu_memory_gb=0,
        thread_control=ThreadControlSpec(cli_flags=(), env_vars=_DEFAULT_NATIVE_ENV_VARS),
        safe_scatter_unit="none",
        reduction_unit="none",
        input_access={"artifacts": _DIR_INPUT},
        overlap_safe=True,
        memory_headroom_fraction=0.10,
        measured=True,
        helper_binaries=("publish",),
    ),
    # --- 12. Composite Typed Stage Pipelines ---
    ToolRequirementSpec(
        tool_id="hifiasm+minisv",
        implementation="C++/k8",
        pinned_version=_pinned("hifiasm"),
        operating_mode="cpu_only",
        min_cpu=16,
        max_useful_cpu=64,
        min_memory_gb=48,
        min_scratch_gb=250,
        min_gpus=0,
        min_gpu_memory_gb=0,
        thread_control=ThreadControlSpec(cli_flags=("-t",), env_vars=_DEFAULT_NATIVE_ENV_VARS, nested_pipe_threads=1),
        safe_scatter_unit="none",
        reduction_unit="none",
        input_access={"normal_reads": _SEQ_FASTQ_LOCAL, "tumor_reads": _SEQ_FASTQ_LOCAL, "ref": _REF_FASTA},
        overlap_safe=False,
        memory_headroom_fraction=0.25,
        measured=True,
        reservation_scope="whole_worker",
        helper_binaries=("hifiasm", "minisv", "minimap2", "k8"),
    ),
    ToolRequirementSpec(
        tool_id="minimap2+oarfish",
        implementation="C/SIMD+Rust",
        pinned_version=_pinned("oarfish"),
        operating_mode="cpu_only",
        min_cpu=8,
        max_useful_cpu=32,
        min_memory_gb=16,
        min_scratch_gb=80,
        min_gpus=0,
        min_gpu_memory_gb=0,
        thread_control=ThreadControlSpec(
            cli_flags=("-t", "-j", "--threads"),
            env_vars=_RUST_NATIVE_ENV_VARS,
            nested_pipe_threads=3,
        ),
        safe_scatter_unit="sample",
        reduction_unit="tsv_merge",
        input_access={"long_rna_reads": _SEQ_FASTQ_STREAM, "ref": _REF_FASTA},
        overlap_safe=True,
        memory_headroom_fraction=0.20,
        measured=True,
        helper_binaries=("minimap2", "oarfish", "samtools"),
    ),
    ToolRequirementSpec(
        tool_id="isoseq+oarfish+longcallr",
        implementation="C++/Rust",
        pinned_version=_pinned("isoseq"),
        operating_mode="cpu_only",
        min_cpu=16,
        max_useful_cpu=32,
        min_memory_gb=64,
        min_scratch_gb=250,
        min_gpus=0,
        min_gpu_memory_gb=0,
        thread_control=ThreadControlSpec(
            cli_flags=("-j", "-t", "--threads"),
            env_vars=_RUST_NATIVE_ENV_VARS,
            nested_pipe_threads=2,
        ),
        safe_scatter_unit="none",
        reduction_unit="none",
        input_access={"kinnex_reads": _INDEXED_BAM_ONLY, "ref": _REF_FASTA},
        overlap_safe=False,
        memory_headroom_fraction=0.25,
        measured=True,
        reservation_scope="whole_worker",
        helper_binaries=("skera", "lima", "isoseq", "pbfusion", "oarfish", "longcallr", "samtools"),
    ),
)

TOOL_REQUIREMENTS: dict[str, ToolRequirementSpec] = {spec.tool_id: spec for spec in _SPECS_LIST}
if len(TOOL_REQUIREMENTS) != len(_SPECS_LIST):  # pragma: no cover - static sanity guard
    raise RuntimeError("Duplicate tool_id detected in TOOL_REQUIREMENTS")


def _conservative_unknown_spec(tool_id: str) -> ToolRequirementSpec:
    """Return a conservative CPU-only whole-worker spec for an unknown/unmeasured tool."""
    return ToolRequirementSpec(
        tool_id=tool_id,
        implementation="unknown",
        pinned_version=None,
        operating_mode="cpu_only",
        min_cpu=1,
        max_useful_cpu=8,
        min_memory_gb=8,
        min_scratch_gb=20,
        min_gpus=0,
        min_gpu_memory_gb=0,
        thread_control=ThreadControlSpec(cli_flags=(), env_vars=_DEFAULT_NATIVE_ENV_VARS),
        safe_scatter_unit="none",
        reduction_unit="none",
        input_access={"input": _SEQ_TEXT_LOCAL},
        overlap_safe=False,
        memory_headroom_fraction=_CONSERVATIVE_UNMEASURED_HEADROOM,
        measured=False,
        reservation_scope="whole_worker",
        notes="Unregistered tool treated conservatively (CPU-only, non-streaming, whole-worker isolation).",
    )


def get_tool_requirement(tool_id: str, *, strict: bool = False) -> ToolRequirementSpec:
    """Look up a tool's explicit requirements, or return a conservative unmeasured fallback."""
    key = str(tool_id or "").strip().lower()
    if key in TOOL_REQUIREMENTS:
        return TOOL_REQUIREMENTS[key]
    if strict:
        raise KeyError(f"Tool {tool_id!r} is missing from TOOL_REQUIREMENTS")
    return _conservative_unknown_spec(key or "unknown")


def list_tool_requirements() -> list[ToolRequirementSpec]:
    """Return all declared tool requirements sorted deterministically by tool_id."""
    return [TOOL_REQUIREMENTS[k] for k in sorted(TOOL_REQUIREMENTS)]


def build_native_thread_env(
    allocated_cpus: int,
    allocated_gpus: int,
    tool_spec: ToolRequirementSpec,
    *,
    parent_env: Mapping[str, str] | None = None,
    gpu_device_ids: Sequence[int] | None = None,
    allow_gpu_override: bool = False,
) -> dict[str, str]:
    """Build native thread- and device-capped environment variables for a subprocess.

    Never raises a tighter pre-existing site thread cap, forces single-level nested
    OpenMP/BLAS parallelism, and explicitly hides GPUs from CPU-only tools unless
    ``allow_gpu_override=True``.
    """
    if allocated_cpus < 1:
        raise ValueError(f"allocated_cpus must be >= 1; got {allocated_cpus!r}")
    if allocated_gpus < 0:
        raise ValueError(f"allocated_gpus must be >= 0; got {allocated_gpus!r}")

    env = dict(parent_env or {})
    env["MAGNETAR_CPUS"] = str(allocated_cpus)
    env["MAGNETAR_GPUS"] = str(allocated_gpus)

    outer_cap = max(1, allocated_cpus - tool_spec.thread_control.nested_pipe_threads)
    all_vars = tuple(dict.fromkeys((*_RUST_NATIVE_ENV_VARS, *tool_spec.thread_control.env_vars)))
    for var in all_vars:
        if var in ("OMP_NUM_THREADS", "RAYON_NUM_THREADS", "TORCH_NUM_THREADS", "TF_NUM_INTRAOP_THREADS"):
            limit = outer_cap
        elif var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "TF_NUM_INTEROP_THREADS"):
            limit = 1
        else:
            limit = outer_cap
        current = env.get(var)
        if not current or (current.isdecimal() and (int(current) == 0 or int(current) > limit)):
            env[var] = str(limit)

    env["OMP_MAX_ACTIVE_LEVELS"] = "1"
    env.setdefault("VECLIB_MAXIMUM_THREADS", "1")

    if tool_spec.operating_mode == "cpu_only" and not allow_gpu_override:
        env["CUDA_VISIBLE_DEVICES"] = ""
    elif gpu_device_ids is not None:
        env["CUDA_VISIBLE_DEVICES"] = ",".join(str(d) for d in gpu_device_ids)
    elif allocated_gpus == 0:
        env["CUDA_VISIBLE_DEVICES"] = ""

    return env


# ---------------------------------------------------------------------------
# Audit Findings & Registry / Workflow / Command Checks
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class AuditFinding:
    """One structured finding produced by registry, workflow, command, or index audits."""

    severity: str  # "error" | "warning" | "info"
    code: str
    stage_id: str | None
    tool_id: str
    message: str
    remediation: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RegistryCoverageReport:
    """CI-enforceable report verifying 100% tool registry requirement coverage."""

    ok: bool
    total_checked: int
    missing_tools: tuple[str, ...]
    mode_mismatches: tuple[str, ...]
    missing_helpers: tuple[str, ...]
    unmeasured_tools: tuple[str, ...]
    unpinned_tools: tuple[str, ...]
    findings: tuple[AuditFinding, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": REQUIREMENTS_AUDIT_SCHEMA,
            "ok": self.ok,
            "total_checked": self.total_checked,
            "missing_tools": list(self.missing_tools),
            "mode_mismatches": list(self.mode_mismatches),
            "missing_helpers": list(self.missing_helpers),
            "unmeasured_tools": list(self.unmeasured_tools),
            "unpinned_tools": list(self.unpinned_tools),
            "findings": [f.to_dict() for f in self.findings],
        }


def audit_registry_coverage(
    registry_tools: Mapping[str, ToolSpec] | None = None,
    *,
    include_targets: bool = True,
    include_stage_classes: bool = True,
) -> RegistryCoverageReport:
    """Verify that 100% of registry tools, targets, typed stages, and helpers declare requirements."""
    tools_map: Mapping[str, ToolSpec] = TOOLS if registry_tools is None else registry_tools
    checked_names: set[str] = set(tools_map)
    if include_targets:
        checked_names |= set(TOOL_TARGETS) | set(STAGE_ONLY_TARGETS)
    if include_stage_classes:
        from .stages import ALL_STAGE_CLASSES

        checked_names |= {cls().tool for cls in ALL_STAGE_CLASSES}

    missing: list[str] = []
    mode_mismatches: list[str] = []
    missing_helpers: list[str] = []
    unmeasured: list[str] = []
    unpinned: list[str] = []
    findings: list[AuditFinding] = []

    for name in sorted(checked_names):
        key = name.strip().lower()
        req = TOOL_REQUIREMENTS.get(key)
        if req is None:
            missing.append(name)
            findings.append(
                AuditFinding(
                    severity="error",
                    code="missing_requirement_spec",
                    stage_id=None,
                    tool_id=name,
                    message=f"Tool {name!r} is present in registry/stages but missing from TOOL_REQUIREMENTS.",
                    remediation="Add an explicit ToolRequirementSpec entry in magnetar/requirements.py.",
                )
            )
            continue

        reg_spec = tools_map.get(name)
        if reg_spec is not None:
            expected_mode = _RUNTIME_PROFILE_TO_MODE.get(reg_spec.runtime_profile, "cpu_only")
            if req.operating_mode != expected_mode:
                mode_mismatches.append(name)
                findings.append(
                    AuditFinding(
                        severity="error",
                        code="operating_mode_mismatch",
                        stage_id=None,
                        tool_id=name,
                        message=(
                            f"Tool {name!r} declares operating_mode={req.operating_mode!r}, "
                            f"contradicting registry runtime_profile={reg_spec.runtime_profile!r} ({expected_mode!r})."
                        ),
                        remediation="Align ToolRequirementSpec.operating_mode with ToolSpec.runtime_profile.",
                    )
                )
            if req.min_memory_gb > reg_spec.recommended_ram_gb:
                findings.append(
                    AuditFinding(
                        severity="error",
                        code="memory_floor_exceeds_registry_recommendation",
                        stage_id=None,
                        tool_id=name,
                        message=(
                            f"Tool {name!r} min_memory_gb={req.min_memory_gb} exceeds "
                            f"registry recommended_ram_gb={reg_spec.recommended_ram_gb}."
                        ),
                        remediation="Reconcile min_memory_gb and recommended_ram_gb.",
                    )
                )

        if not req.measured:
            unmeasured.append(name)
        if req.pinned_version is None:
            unpinned.append(name)

    for req in TOOL_REQUIREMENTS.values():
        for helper in req.helper_binaries:
            if helper not in TOOL_REQUIREMENTS:
                missing_helpers.append(f"{req.tool_id}->{helper}")
                findings.append(
                    AuditFinding(
                        severity="error",
                        code="missing_helper_requirement",
                        stage_id=None,
                        tool_id=req.tool_id,
                        message=f"Tool {req.tool_id!r} references helper binary {helper!r} missing from TOOL_REQUIREMENTS.",
                        remediation=f"Add a ToolRequirementSpec for helper binary {helper!r}.",
                    )
                )

    ok = not any(f.severity == "error" for f in findings)
    return RegistryCoverageReport(
        ok=ok,
        total_checked=len(checked_names),
        missing_tools=tuple(sorted(missing)),
        mode_mismatches=tuple(sorted(mode_mismatches)),
        missing_helpers=tuple(sorted(missing_helpers)),
        unmeasured_tools=tuple(sorted(unmeasured)),
        unpinned_tools=tuple(sorted(unpinned)),
        findings=tuple(findings),
    )


DEFAULT_FAST_PRESETS: tuple[str, ...] = (
    "mhc-rna",
    "rna-quant",
    "openvax",
    "openvax-bwa",
    "openvax-gpu",
    "openvax-longread",
    "scrna-10x",
    "scrna-10x-genotype",
    "scrna-kinnex",
    "til-tcr",
)

DISALLOWED_DEFAULT_RUNTIME_TOKENS: tuple[str, ...] = ("R", "Perl", "Java")


def _implementation_tokens(implementation: str) -> set[str]:
    """Tokenize an implementation label like ``'Java/CUDA-optional'`` or ``'R/Perl/C'``."""
    out: set[str] = set()
    for part in str(implementation or "").replace("-", "/").replace("+", "/").replace(" ", "/").split("/"):
        cleaned = part.strip()
        if cleaned:
            out.add(cleaned)
    return out


def audit_default_preset_runtime_stacks(
    presets: Sequence[str] = DEFAULT_FAST_PRESETS,
    *,
    disallowed_runtimes: Sequence[str] = DISALLOWED_DEFAULT_RUNTIME_TOKENS,
) -> list[AuditFinding]:
    """Verify that zero tools in default/auto presets rely on slow R, Perl, or Java runtimes."""
    disallowed = {tok.strip().lower() for tok in disallowed_runtimes if tok.strip()}
    findings: list[AuditFinding] = []
    for preset_name in presets:
        spec = PRESETS.get(preset_name)
        if spec is None:
            findings.append(
                AuditFinding(
                    severity="error",
                    code="unknown_default_preset",
                    stage_id=preset_name,
                    tool_id=preset_name,
                    message=f"Default preset {preset_name!r} is missing from PRESETS.",
                    remediation="Update DEFAULT_FAST_PRESETS or register the preset in magnetar/registry.py.",
                )
            )
            continue
        for tool_name in spec.tools:
            req = get_tool_requirement(tool_name)
            tokens = {t.lower() for t in _implementation_tokens(req.implementation)}
            bad = sorted(tokens & disallowed)
            if bad:
                findings.append(
                    AuditFinding(
                        severity="error",
                        code="disallowed_default_runtime",
                        stage_id=preset_name,
                        tool_id=tool_name,
                        message=(
                            f"Default preset {preset_name!r} includes tool {tool_name!r} "
                            f"(implementation={req.implementation!r}) using disallowed runtime(s): {', '.join(bad)}."
                        ),
                        remediation="Replace with a GPU or multicore C++/Rust/first-party Python tool, or move to an opt-in preset.",
                    )
                )
    for tool_name, tool_spec in sorted(TOOLS.items()):
        if not tool_spec.default_in_auto:
            continue
        req = get_tool_requirement(tool_name)
        tokens = {t.lower() for t in _implementation_tokens(req.implementation)}
        bad = sorted(tokens & disallowed)
        if bad:
            findings.append(
                AuditFinding(
                    severity="error",
                    code="disallowed_auto_default_runtime",
                    stage_id="auto",
                    tool_id=tool_name,
                    message=(
                        f"Auto-default tool {tool_name!r} (implementation={req.implementation!r}) "
                        f"uses disallowed runtime(s): {', '.join(bad)}."
                    ),
                    remediation="Set default_in_auto=False or replace with a faster native/GPU implementation.",
                )
            )
    return findings


def _split_shell_statements(cmd_str: str) -> list[list[str]]:
    """Split a shell command into sequential statements, each containing simultaneous pipe segments."""
    statements: list[list[str]] = []
    cur_pipes: list[str] = []
    buf: list[str] = []
    quote: str | None = None
    i = 0
    n = len(cmd_str)
    while i < n:
        ch = cmd_str[i]
        if quote is not None:
            buf.append(ch)
            if ch == quote and (quote == "'" or (i > 0 and cmd_str[i - 1] != "\\")):
                quote = None
            i += 1
            continue
        if ch in ("'", '"'):
            quote = ch
            buf.append(ch)
            i += 1
            continue
        if ch == "\\" and i + 1 < n:
            if cmd_str[i + 1] == "\n":
                i += 2
                continue
            buf.append(ch)
            buf.append(cmd_str[i + 1])
            i += 2
            continue
        if ch == "\n" or ch == ";":
            seg = "".join(buf).strip()
            if seg:
                cur_pipes.append(seg)
            if cur_pipes:
                statements.append(cur_pipes)
                cur_pipes = []
            buf = []
            i += 1
            continue
        if cmd_str[i : i + 2] in ("&&", "||"):
            seg = "".join(buf).strip()
            if seg:
                cur_pipes.append(seg)
            if cur_pipes:
                statements.append(cur_pipes)
                cur_pipes = []
            buf = []
            i += 2
            continue
        if ch == "|":
            seg = "".join(buf).strip()
            if seg:
                cur_pipes.append(seg)
            buf = []
            i += 1
            continue
        buf.append(ch)
        i += 1
    seg = "".join(buf).strip()
    if seg:
        cur_pipes.append(seg)
    if cur_pipes:
        statements.append(cur_pipes)
    return statements


def _resolve_int_token(raw: str, budget: Mapping[str, str]) -> int | None:
    cleaned = raw.strip().strip("'\"")
    if cleaned.startswith("{") and cleaned.endswith("}"):
        key = cleaned[1:-1]
        if key in budget and budget[key].isdigit():
            return int(budget[key])
        return None
    if cleaned.isdigit():
        return int(cleaned)
    return None


@dataclass(frozen=True)
class CommandResourceAudit:
    """Analysis of thread/GPU flag propagation and nested simultaneous pipe budgets."""

    stage_id: str
    tool_id: str
    allocated_cpus: int
    allocated_gpus: int
    estimated_peak_threads: int
    simultaneous_pipe_commands: int
    cli_thread_flags_found: tuple[str, ...]
    gpu_flags_found: tuple[str, ...]
    thread_propagation: str  # "command" | "environment" | "single_threaded" | "oversubscribed"
    gpu_propagation: str  # "not_applicable" | "command" | "environment" | "missing" | "oversubscribed"
    budget: dict[str, str]
    findings: tuple[AuditFinding, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage_id": self.stage_id,
            "tool_id": self.tool_id,
            "allocated_cpus": self.allocated_cpus,
            "allocated_gpus": self.allocated_gpus,
            "estimated_peak_threads": self.estimated_peak_threads,
            "simultaneous_pipe_commands": self.simultaneous_pipe_commands,
            "cli_thread_flags_found": list(self.cli_thread_flags_found),
            "gpu_flags_found": list(self.gpu_flags_found),
            "thread_propagation": self.thread_propagation,
            "gpu_propagation": self.gpu_propagation,
            "budget": dict(self.budget),
            "findings": [f.to_dict() for f in self.findings],
        }


def analyze_command_resources(
    stage_id: str,
    tool_id: str,
    command: str | Sequence[str],
    *,
    allocated_cpus: int,
    allocated_gpus: int,
    allocated_memory_gb: int = 16,
    req: ToolRequirementSpec | None = None,
) -> CommandResourceAudit:
    """Verify allocated CPU cores and GPU devices reach commands without pipe oversubscription."""
    spec = req or get_tool_requirement(tool_id)
    cmd_str = command if isinstance(command, str) else " ".join(str(tok) for tok in command)
    res_dict: dict[str, Any] = {
        "min_cpu": allocated_cpus,
        "min_memory_gb": allocated_memory_gb,
        "min_gpus": max(1, allocated_gpus),
        "gpu": "gpu" if allocated_gpus > 0 else None,
        "min_gpu_memory_gb": spec.min_gpu_memory_gb if allocated_gpus > 0 else None,
    }
    budget = thread_budget(res_dict, allocated_cpus, cmd_str)

    statements = _split_shell_statements(cmd_str)
    found_thread_flags: list[str] = []
    found_gpu_flags: list[str] = []
    peak_threads = 1
    max_pipe_width = 1
    explicit_gpu_counts: list[int] = []

    known_thread_flags = set(_THREAD_FLAG_NAMES) | set(spec.thread_control.cli_flags)
    known_gpu_flags = set(_GPU_FLAG_NAMES) | set(spec.thread_control.gpu_flags)

    for pipe_segments in statements:
        max_pipe_width = max(max_pipe_width, len(pipe_segments))
        stmt_threads = 0
        for seg in pipe_segments:
            try:
                tokens = shlex.split(seg)
            except ValueError:
                tokens = seg.split()
            if not tokens:
                continue
            exe = Path(tokens[0]).name.lower()
            seg_threads = 1
            idx = 0
            while idx < len(tokens):
                tok = tokens[idx]
                flag_name = tok
                val_raw: str | None = None
                if "=" in tok and tok.startswith("-"):
                    flag_name, val_raw = tok.split("=", 1)
                if flag_name in known_thread_flags:
                    if val_raw is None and idx + 1 < len(tokens):
                        val_raw = tokens[idx + 1]
                        idx += 1
                    if val_raw is not None:
                        resolved = _resolve_int_token(val_raw, budget)
                        found_thread_flags.append(f"{flag_name}={val_raw}")
                        if resolved is not None:
                            is_extra = flag_name in _EXTRA_THREAD_FLAGS or (
                                flag_name == "--threads" and exe in _EXTRA_THREAD_TOOLS
                            )
                            seg_threads = max(seg_threads, (1 + resolved) if is_extra else max(1, resolved))
                elif flag_name in known_gpu_flags:
                    if (
                        val_raw is None
                        and flag_name not in _BOOLEAN_GPU_FLAGS
                        and idx + 1 < len(tokens)
                        and not tokens[idx + 1].startswith("-")
                    ):
                        val_raw = tokens[idx + 1]
                        idx += 1
                    found_gpu_flags.append(f"{flag_name}={val_raw}" if val_raw is not None else flag_name)
                    if val_raw is not None:
                        resolved_g = _resolve_int_token(val_raw, budget)
                        if resolved_g is not None:
                            explicit_gpu_counts.append(resolved_g)
                idx += 1
            stmt_threads += seg_threads
        peak_threads = max(peak_threads, stmt_threads)

    findings: list[AuditFinding] = []
    has_thread_placeholder = any(ph in cmd_str for ph in _THREAD_PLACEHOLDERS)
    has_gpu_placeholder = "{gpus}" in cmd_str or "$MAGNETAR_GPUS" in cmd_str or "CUDA_VISIBLE_DEVICES" in cmd_str

    if peak_threads > allocated_cpus:
        thread_prop = "oversubscribed"
        findings.append(
            AuditFinding(
                severity="error",
                code="thread_oversubscription",
                stage_id=stage_id,
                tool_id=spec.tool_id,
                message=(
                    f"Stage {stage_id!r} ({spec.tool_id}) spawns ~{peak_threads} simultaneous threads "
                    f"across {max_pipe_width} piped command(s), exceeding allocated min_cpu={allocated_cpus}."
                ),
                remediation="Use {map_threads}/{sort_extra}/{extra_threads} or reduce explicit thread flags so total <= min_cpu.",
            )
        )
    elif found_thread_flags or has_thread_placeholder:
        thread_prop = "command"
    elif allocated_cpus == 1:
        thread_prop = "single_threaded"
    else:
        thread_prop = "environment"
        if spec.thread_control.cli_flags and cmd_str.strip():
            findings.append(
                AuditFinding(
                    severity="warning",
                    code="cli_thread_flag_missing",
                    stage_id=stage_id,
                    tool_id=spec.tool_id,
                    message=(
                        f"Stage {stage_id!r} ({spec.tool_id}) requests {allocated_cpus} CPUs without passing "
                        f"explicit CLI thread flag ({', '.join(spec.thread_control.cli_flags)}); "
                        "relying solely on native env vars."
                    ),
                    remediation=f"Pass one of {spec.thread_control.cli_flags} with '{{cpus}}' (or '{{map_threads}}').",
                )
            )

    if allocated_gpus == 0:
        gpu_prop = "not_applicable"
        if explicit_gpu_counts and max(explicit_gpu_counts) > 0:
            gpu_prop = "oversubscribed"
            findings.append(
                AuditFinding(
                    severity="error",
                    code="gpu_oversubscription",
                    stage_id=stage_id,
                    tool_id=spec.tool_id,
                    message=(
                        f"Stage {stage_id!r} ({spec.tool_id}) passes GPU flag count {max(explicit_gpu_counts)} "
                        "with 0 allocated GPUs."
                    ),
                    remediation="Remove GPU CLI flags or allocate GPUs for an eligible GPU tool.",
                )
            )
    else:
        if explicit_gpu_counts and max(explicit_gpu_counts) > allocated_gpus:
            gpu_prop = "oversubscribed"
            findings.append(
                AuditFinding(
                    severity="error",
                    code="gpu_oversubscription",
                    stage_id=stage_id,
                    tool_id=spec.tool_id,
                    message=(
                        f"Stage {stage_id!r} ({spec.tool_id}) requests {max(explicit_gpu_counts)} GPUs in command "
                        f"flags, exceeding allocated min_gpus={allocated_gpus}."
                    ),
                    remediation="Pass '{gpus}' or keep explicit GPU count <= min_gpus.",
                )
            )
        elif found_gpu_flags or has_gpu_placeholder:
            gpu_prop = "command"
        elif allocated_gpus > 1:
            gpu_prop = "missing"
            findings.append(
                AuditFinding(
                    severity="error",
                    code="missing_gpu_propagation",
                    stage_id=stage_id,
                    tool_id=spec.tool_id,
                    message=(
                        f"Stage {stage_id!r} ({spec.tool_id}) allocates {allocated_gpus} GPUs without propagating "
                        "device count/sharding via '{gpus}', GPU CLI flags, or CUDA_VISIBLE_DEVICES."
                    ),
                    remediation="Propagate '{gpus}' or explicit multi-GPU flags so allocated devices are utilized.",
                )
            )
        else:
            gpu_prop = "environment"

    return CommandResourceAudit(
        stage_id=stage_id,
        tool_id=spec.tool_id,
        allocated_cpus=allocated_cpus,
        allocated_gpus=allocated_gpus,
        estimated_peak_threads=peak_threads,
        simultaneous_pipe_commands=max_pipe_width,
        cli_thread_flags_found=tuple(found_thread_flags),
        gpu_flags_found=tuple(found_gpu_flags),
        thread_propagation=thread_prop,
        gpu_propagation=gpu_prop,
        budget=budget,
        findings=tuple(findings),
    )


def _expected_index_suffixes_for_path(path_value: str, access_spec: InputAccessSpec | None) -> tuple[str, ...]:
    low = path_value.strip().lower().split("?", 1)[0]
    if not low:
        return ()
    if low.endswith(".bam"):
        return (".bai", ".csi")
    if low.endswith(".cram"):
        return (".crai",)
    if low.endswith((".vcf.gz", ".bcf")):
        return (".tbi", ".csi")
    if low.endswith((".fa", ".fasta", ".fna")):
        return (".fai",)
    if access_spec is not None and access_spec.kind == "random_indexed":
        return access_spec.required_indexes
    return ()


def _match_input_access(input_key: str, path_value: str, req: ToolRequirementSpec) -> InputAccessSpec | None:
    if input_key in req.input_access:
        return req.input_access[input_key]
    low_k = input_key.lower()
    low_p = path_value.lower()
    for slot, spec in req.input_access.items():
        if slot in low_k or low_k in slot:
            return spec
    if low_p.endswith((".bam", ".cram")):
        for spec in req.input_access.values():
            if any(ext in spec.required_indexes for ext in (".bai", ".crai")):
                return spec
    if low_p.endswith((".vcf.gz", ".bcf")):
        for spec in req.input_access.values():
            if ".tbi" in spec.required_indexes or ".csi" in spec.required_indexes:
                return spec
    if low_p.endswith((".fa", ".fasta", ".fna")):
        for spec in req.input_access.values():
            if ".fai" in spec.required_indexes:
                return spec
    return None


def verify_local_input_indexes(tool_id: str, input_paths: Mapping[str, str | Path]) -> list[AuditFinding]:
    """Verify on local/synthetic files that every random-indexed input has its companion index on disk."""
    req = get_tool_requirement(tool_id)
    findings: list[AuditFinding] = []
    for key, raw_path in input_paths.items():
        p = Path(raw_path)
        access = _match_input_access(key, str(p), req)
        if access is None or access.kind not in ("random_indexed", "reference_index"):
            continue
        if access.kind == "random_indexed" and not access.cram_supported and p.name.lower().endswith(".cram"):
            findings.append(
                AuditFinding(
                    severity="error",
                    code="cram_unsupported",
                    stage_id=None,
                    tool_id=req.tool_id,
                    message=f"Tool {req.tool_id!r} input {key!r} ({p.name}) is BAM-only and does not support CRAM.",
                    remediation="Convert CRAM to BAM (samtools view -b -T ref.fa) before invoking this tool.",
                )
            )
        suffixes = _expected_index_suffixes_for_path(str(p), access)
        if not suffixes:
            continue
        if not p.exists():
            findings.append(
                AuditFinding(
                    severity="error",
                    code="missing_input_file",
                    stage_id=None,
                    tool_id=req.tool_id,
                    message=f"Tool {req.tool_id!r} input {key!r} does not exist: {p}",
                    remediation="Stage or verify the input file before execution.",
                )
            )
            continue
        if not any(Path(str(p) + ext).is_file() for ext in suffixes):
            findings.append(
                AuditFinding(
                    severity="error",
                    code="missing_required_index",
                    stage_id=None,
                    tool_id=req.tool_id,
                    message=(
                        f"Tool {req.tool_id!r} random-indexed input {key!r} ({p.name}) is missing "
                        f"companion index ({' or '.join(suffixes)})."
                    ),
                    remediation=f"Create companion index ({' / '.join(suffixes)}) alongside {p.name}.",
                )
            )
    return findings


@dataclass(frozen=True)
class StageAuditReport:
    """Per-stage audit report combining resource floors, GPU guards, threads, and indexes."""

    stage_id: str
    tool_id: str
    registered: bool
    requirement: ToolRequirementSpec
    effective_operating_mode: str
    reservation_scope: str
    memory_headroom_fraction: float
    command_audit: CommandResourceAudit
    required_input_indexes: dict[str, tuple[str, ...]]
    declared_input_indexes: dict[str, tuple[str, ...]]
    missing_input_indexes: dict[str, tuple[str, ...]]
    findings: tuple[AuditFinding, ...]

    @property
    def ok(self) -> bool:
        return not any(f.severity == "error" for f in self.findings)

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage_id": self.stage_id,
            "tool_id": self.tool_id,
            "ok": self.ok,
            "registered": self.registered,
            "effective_operating_mode": self.effective_operating_mode,
            "reservation_scope": self.reservation_scope,
            "memory_headroom_fraction": self.memory_headroom_fraction,
            "requirement": self.requirement.to_dict(),
            "command_audit": self.command_audit.to_dict(),
            "required_input_indexes": {k: list(v) for k, v in self.required_input_indexes.items()},
            "declared_input_indexes": {k: list(v) for k, v in self.declared_input_indexes.items()},
            "missing_input_indexes": {k: list(v) for k, v in self.missing_input_indexes.items()},
            "findings": [f.to_dict() for f in self.findings],
        }


@dataclass(frozen=True)
class WorkflowAuditReport:
    """Whole-workflow audit report verifying tool coverage, flags, GPU guards, and indexes."""

    workflow_name: str
    ok: bool
    unregistered_tools: tuple[str, ...]
    cpu_only_gpu_violations: tuple[str, ...]
    stage_reports: tuple[StageAuditReport, ...]
    findings: tuple[AuditFinding, ...]
    summary: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": REQUIREMENTS_AUDIT_SCHEMA,
            "workflow_name": self.workflow_name,
            "ok": self.ok,
            "unregistered_tools": list(self.unregistered_tools),
            "cpu_only_gpu_violations": list(self.cpu_only_gpu_violations),
            "summary": dict(self.summary),
            "stage_reports": [r.to_dict() for r in self.stage_reports],
            "findings": [f.to_dict() for f in self.findings],
        }


def _declared_artifact_set(spec: WorkflowSpec) -> set[str]:
    declared: set[str] = set()
    for st in spec.stages:
        for val in st.outputs.values():
            if val:
                declared.add(str(val))
        for val in st.inputs.values():
            if val:
                for token in str(val).split():
                    declared.add(token)
        for vals in st.file_lists.values():
            for v in vals:
                if v:
                    declared.add(str(v))
    return declared


def audit_workflow_stages(
    workflow_spec: WorkflowSpec,
    *,
    strict_registry: bool = True,
    allow_cpu_on_gpu_overrides: Mapping[str, str] | None = None,
) -> WorkflowAuditReport:
    """Audit every stage in a compiled :class:`WorkflowSpec` against ``TOOL_REQUIREMENTS``."""
    overrides = dict(allow_cpu_on_gpu_overrides or {})
    all_declared = _declared_artifact_set(workflow_spec)
    stage_reports: list[StageAuditReport] = []
    all_findings: list[AuditFinding] = []
    unregistered: list[str] = []
    cpu_gpu_violations: list[str] = []

    for st in workflow_spec.stages:
        key = st.tool.strip().lower()
        registered = key in TOOL_REQUIREMENTS
        req = get_tool_requirement(key, strict=False)
        findings: list[AuditFinding] = []

        if not registered:
            unregistered.append(st.tool)
            findings.append(
                AuditFinding(
                    severity="error" if strict_registry else "warning",
                    code="unregistered_tool",
                    stage_id=st.stage_id,
                    tool_id=st.tool,
                    message=f"Stage {st.stage_id!r} references unregistered tool {st.tool!r}; using conservative fallback.",
                    remediation="Register ToolRequirementSpec in magnetar/requirements.py.",
                )
            )
        if not req.measured:
            findings.append(
                AuditFinding(
                    severity="warning",
                    code="unmeasured_tool_conservative",
                    stage_id=st.stage_id,
                    tool_id=req.tool_id,
                    message=(
                        f"Stage {st.stage_id!r} ({req.tool_id}) is unmeasured; enforcing whole-worker isolation "
                        f"and {int(req.effective_memory_headroom_fraction * 100)}% memory headroom."
                    ),
                    remediation="Benchmark peak RSS, CPU scaling, and scratch on synthetic/reference inputs.",
                )
            )

        res = st.resources
        allocated_gpus = res.min_gpus if res.uses_gpu else 0
        override_reason = overrides.get(st.stage_id) or st.params.get("allow_gpu_override_reason")

        # Hard guard: never silently route CPU-only tools to GPU workers
        if req.operating_mode == "cpu_only" and res.uses_gpu:
            if override_reason and str(override_reason).strip():
                findings.append(
                    AuditFinding(
                        severity="warning",
                        code="cpu_only_gpu_override",
                        stage_id=st.stage_id,
                        tool_id=req.tool_id,
                        message=(
                            f"Stage {st.stage_id!r} ({req.tool_id}) is cpu_only but routed to GPU worker "
                            f"via explicit override: {override_reason}."
                        ),
                    )
                )
            else:
                cpu_gpu_violations.append(st.stage_id)
                findings.append(
                    AuditFinding(
                        severity="error",
                        code="cpu_only_on_gpu_worker",
                        stage_id=st.stage_id,
                        tool_id=req.tool_id,
                        message=(
                            f"Hard guard: CPU-only tool {req.tool_id!r} in stage {st.stage_id!r} cannot be "
                            "silently routed to a GPU worker."
                        ),
                        remediation="Remove gpu/min_gpu_memory_gb from stage resources or provide documented allow_gpu_override_reason.",
                    )
                )

        if req.operating_mode == "required_gpu" and not res.uses_gpu:
            findings.append(
                AuditFinding(
                    severity="error",
                    code="missing_required_gpu",
                    stage_id=st.stage_id,
                    tool_id=req.tool_id,
                    message=f"Stage {st.stage_id!r} ({req.tool_id}) requires GPU acceleration but requests 0 GPUs.",
                    remediation="Request min_gpu_memory_gb >= tool floor or switch to a CPU alternative tool.",
                )
            )

        if res.min_cpu < req.min_cpu:
            findings.append(
                AuditFinding(
                    severity="error",
                    code="below_min_cpu",
                    stage_id=st.stage_id,
                    tool_id=req.tool_id,
                    message=f"Stage {st.stage_id!r} allocates min_cpu={res.min_cpu} < required {req.min_cpu}.",
                    remediation=f"Increase min_cpu to at least {req.min_cpu}.",
                )
            )
        if res.min_cpu > req.max_useful_cpu:
            findings.append(
                AuditFinding(
                    severity="warning",
                    code="exceeds_max_useful_cpu",
                    stage_id=st.stage_id,
                    tool_id=req.tool_id,
                    message=(
                        f"Stage {st.stage_id!r} allocates min_cpu={res.min_cpu} > max_useful_cpu={req.max_useful_cpu}."
                    ),
                    remediation=f"Cap min_cpu at {req.max_useful_cpu} to avoid idle core waste.",
                )
            )
        if res.min_memory_gb < req.min_memory_gb:
            findings.append(
                AuditFinding(
                    severity="error",
                    code="below_min_memory",
                    stage_id=st.stage_id,
                    tool_id=req.tool_id,
                    message=f"Stage {st.stage_id!r} allocates min_memory_gb={res.min_memory_gb} < required {req.min_memory_gb}.",
                    remediation=f"Increase min_memory_gb to at least {req.min_memory_gb}.",
                )
            )
        if res.uses_gpu:
            if allocated_gpus < req.min_gpus:
                findings.append(
                    AuditFinding(
                        severity="error",
                        code="below_min_gpu_count",
                        stage_id=st.stage_id,
                        tool_id=req.tool_id,
                        message=f"Stage {st.stage_id!r} allocates {allocated_gpus} GPU(s) < required {req.min_gpus}.",
                    )
                )
            if res.min_gpu_memory_gb is not None and res.min_gpu_memory_gb < req.min_gpu_memory_gb:
                findings.append(
                    AuditFinding(
                        severity="error",
                        code="below_min_gpu_memory",
                        stage_id=st.stage_id,
                        tool_id=req.tool_id,
                        message=(
                            f"Stage {st.stage_id!r} requests {res.min_gpu_memory_gb} GiB VRAM "
                            f"< tool minimum {req.min_gpu_memory_gb} GiB."
                        ),
                    )
                )

        if st.is_scattered and st.scatter_by:
            if req.safe_scatter_unit == "none":
                findings.append(
                    AuditFinding(
                        severity="error",
                        code="unsupported_scatter_unit",
                        stage_id=st.stage_id,
                        tool_id=req.tool_id,
                        message=(
                            f"Stage {st.stage_id!r} scatters by {st.scatter_by!r}, "
                            f"but {req.tool_id!r} declares safe_scatter_unit='none'."
                        ),
                        remediation="Remove scatter_by or verify reduction semantics before scattering.",
                    )
                )
            elif st.scatter_by != req.safe_scatter_unit and not (
                req.safe_scatter_unit == "chromosome" and st.scatter_by in ("chrom", "chr", "contig")
            ):
                findings.append(
                    AuditFinding(
                        severity="warning",
                        code="scatter_unit_mismatch",
                        stage_id=st.stage_id,
                        tool_id=req.tool_id,
                        message=(
                            f"Stage {st.stage_id!r} scatters by {st.scatter_by!r}, "
                            f"whereas {req.tool_id!r} declares safe_scatter_unit={req.safe_scatter_unit!r}."
                        ),
                    )
                )

        if req.pinned_version is None and st.tool not in workflow_spec.runtime.tool_checks:
            findings.append(
                AuditFinding(
                    severity="warning",
                    code="unpinned_tool_version",
                    stage_id=st.stage_id,
                    tool_id=req.tool_id,
                    message=f"Stage {st.stage_id!r} ({req.tool_id}) uses an unpinned version/base image ({st.container_image}).",
                    remediation="Pin an explicit tool image release or configure runtime.tool_checks.",
                )
            )

        # Command & nested pipe thread/device propagation audit
        cmd_source: str | Sequence[str] = st.shell if st.shell else st.command_template
        cmd_audit = analyze_command_resources(
            st.stage_id,
            req.tool_id,
            cmd_source,
            allocated_cpus=res.min_cpu,
            allocated_gpus=allocated_gpus,
            allocated_memory_gb=res.min_memory_gb,
            req=req,
        )
        findings.extend(cmd_audit.findings)

        # Per-input access & companion index audit
        req_idx: dict[str, tuple[str, ...]] = {}
        decl_idx: dict[str, tuple[str, ...]] = {}
        miss_idx: dict[str, tuple[str, ...]] = {}
        for in_key, raw_val in st.inputs.items():
            path_val = str(raw_val or "").strip()
            if not path_val:
                continue
            access = _match_input_access(in_key, path_val, req)
            if access is None:
                continue
            if access.kind == "random_indexed" and not access.cram_supported and path_val.lower().endswith(".cram"):
                findings.append(
                    AuditFinding(
                        severity="error",
                        code="cram_unsupported",
                        stage_id=st.stage_id,
                        tool_id=req.tool_id,
                        message=f"Stage {st.stage_id!r} passes CRAM {path_val!r} to BAM-only tool {req.tool_id!r}.",
                        remediation="Insert a temporary CRAM->BAM conversion stage.",
                    )
                )
            if access.kind in ("random_indexed", "reference_index"):
                first_path = path_val.split()[0]
                suffixes = _expected_index_suffixes_for_path(first_path, access)
                if suffixes:
                    req_idx[in_key] = suffixes
                    present = tuple(ext for ext in suffixes if (first_path + ext) in all_declared)
                    if present:
                        decl_idx[in_key] = present
                    else:
                        miss_idx[in_key] = suffixes
                        findings.append(
                            AuditFinding(
                                severity="warning",
                                code="undeclared_input_index",
                                stage_id=st.stage_id,
                                tool_id=req.tool_id,
                                message=(
                                    f"Stage {st.stage_id!r} input {in_key!r} ({first_path}) requires companion "
                                    f"index ({' or '.join(suffixes)}) not explicitly listed in workflow artifacts."
                                ),
                                remediation="Declare companion index output/input explicitly so handoffs verify it.",
                            )
                        )

        eff_mode = "gpu" if res.uses_gpu else "cpu"
        sr = StageAuditReport(
            stage_id=st.stage_id,
            tool_id=req.tool_id,
            registered=registered,
            requirement=req,
            effective_operating_mode=eff_mode,
            reservation_scope=req.effective_reservation_scope,
            memory_headroom_fraction=req.effective_memory_headroom_fraction,
            command_audit=cmd_audit,
            required_input_indexes=req_idx,
            declared_input_indexes=decl_idx,
            missing_input_indexes=miss_idx,
            findings=tuple(findings),
        )
        stage_reports.append(sr)
        all_findings.extend(findings)

    err_count = sum(1 for f in all_findings if f.severity == "error")
    warn_count = sum(1 for f in all_findings if f.severity == "warning")
    return WorkflowAuditReport(
        workflow_name=workflow_spec.name,
        ok=(err_count == 0),
        unregistered_tools=tuple(sorted(set(unregistered))),
        cpu_only_gpu_violations=tuple(cpu_gpu_violations),
        stage_reports=tuple(stage_reports),
        findings=tuple(all_findings),
        summary={
            "total_stages": len(stage_reports),
            "error_count": err_count,
            "warning_count": warn_count,
            "gpu_stages": sum(1 for r in stage_reports if r.effective_operating_mode == "gpu"),
            "cpu_stages": sum(1 for r in stage_reports if r.effective_operating_mode == "cpu"),
            "whole_worker_stages": sum(1 for r in stage_reports if r.reservation_scope == "whole_worker"),
            "device_overlap_stages": sum(1 for r in stage_reports if r.reservation_scope == "device_overlap"),
            "unmeasured_stages": sum(1 for r in stage_reports if not r.requirement.measured),
        },
    )


# ---------------------------------------------------------------------------
# Planner Exposure: plan_tool_requirements()
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class StageRequirementDecision:
    """Planner-exposed resource, acceleration, reservation, and conservatism decision for one stage."""

    stage_id: str
    tool_id: str
    implementation: str
    pinned_version: str | None
    declared_operating_mode: str
    planned_worker_class: str  # "cpu" | "gpu"
    gpu_routing_decision: str
    reservation_scope: str
    overlap_safe: bool
    memory_headroom_fraction: float
    min_cpu: int
    max_useful_cpu: int
    effective_min_memory_gb: int
    effective_min_scratch_gb: int
    min_gpus: int
    min_gpu_memory_gb: int
    safe_scatter_unit: str
    reduction_unit: str
    measured: bool
    conservative_fallback: bool
    required_indexes: dict[str, tuple[str, ...]]
    warnings: tuple[str, ...]
    errors: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            **asdict(self),
            "required_indexes": {k: list(v) for k, v in self.required_indexes.items()},
            "warnings": list(self.warnings),
            "errors": list(self.errors),
        }


@dataclass(frozen=True)
class RequirementPlanReport:
    """Planner-exposed summary of tool requirement decisions across a workflow or pipeline plan."""

    ok: bool
    decisions: tuple[StageRequirementDecision, ...]
    cpu_only_gpu_guards_triggered: tuple[str, ...]
    unmeasured_tools: tuple[str, ...]
    warnings: tuple[str, ...]
    errors: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": REQUIREMENTS_AUDIT_SCHEMA,
            "ok": self.ok,
            "cpu_only_gpu_guards_triggered": list(self.cpu_only_gpu_guards_triggered),
            "unmeasured_tools": list(self.unmeasured_tools),
            "warnings": list(self.warnings),
            "errors": list(self.errors),
            "decisions": [d.to_dict() for d in self.decisions],
        }


def plan_tool_requirements(
    spec_or_stages: WorkflowSpec | PipelinePlan | Sequence[StageSpec | PipelineStage | str],
    *,
    use_gpu: bool | None = None,
    allow_cpu_on_gpu_overrides: Mapping[str, str] | None = None,
) -> RequirementPlanReport:
    """Expose explicit per-stage requirement, GPU-routing, overlap, and conservative decisions."""
    overrides = dict(allow_cpu_on_gpu_overrides or {})
    entries: list[tuple[str, str, bool | None, dict[str, str]]] = []
    inferred_gpu = bool(use_gpu)

    if hasattr(spec_or_stages, "stages") and hasattr(spec_or_stages, "runtime"):
        # WorkflowSpec
        wf: Any = spec_or_stages
        if use_gpu is None:
            inferred_gpu = bool(wf.runtime.use_gpu)
        for st in wf.stages:
            entries.append((st.stage_id, st.tool, bool(st.resources.uses_gpu), dict(st.params)))
    elif hasattr(spec_or_stages, "stages") and hasattr(spec_or_stages, "inputs"):
        # PipelinePlan
        plan: Any = spec_or_stages
        if use_gpu is None:
            inferred_gpu = bool(plan.inputs.use_gpu)
        for idx, st in enumerate(plan.stages, start=1):
            entries.append((f"{idx:02d}_{st.tool}", st.tool, None, {}))
    else:
        for idx, item in enumerate(spec_or_stages, start=1):  # type: ignore[arg-type]
            if isinstance(item, str):
                entries.append((item, item, None, {}))
            elif hasattr(item, "stage_id") and hasattr(item, "resources"):
                stage_obj: Any = item
                entries.append(
                    (
                        str(stage_obj.stage_id),
                        str(stage_obj.tool),
                        bool(stage_obj.resources.uses_gpu),
                        dict(getattr(stage_obj, "params", {})),
                    )
                )
            else:
                tool_name = getattr(item, "tool", str(item))
                entries.append((f"{idx:02d}_{tool_name}", tool_name, None, {}))

    decisions: list[StageRequirementDecision] = []
    guards: list[str] = []
    unmeasured: list[str] = []
    all_warnings: list[str] = []
    all_errors: list[str] = []

    for stage_id, tool_name, explicit_stage_gpu, params in entries:
        registered = tool_name.strip().lower() in TOOL_REQUIREMENTS
        req = get_tool_requirement(tool_name, strict=False)
        st_warnings: list[str] = []
        st_errors: list[str] = []
        override_reason = overrides.get(stage_id) or params.get("allow_gpu_override_reason")
        conservative_fallback = (not registered) or (not req.measured)

        if not registered:
            st_warnings.append(f"Tool {tool_name!r} is unregistered; applying conservative CPU-only whole-worker defaults.")
        if not req.measured:
            unmeasured.append(req.tool_id)
            st_warnings.append(
                f"Tool {req.tool_id!r} is unmeasured; enforcing whole-worker isolation and "
                f"{int(req.effective_memory_headroom_fraction * 100)}% memory headroom."
            )

        wants_gpu = explicit_stage_gpu if explicit_stage_gpu is not None else inferred_gpu

        if req.operating_mode == "cpu_only":
            if explicit_stage_gpu is True and override_reason:
                worker_class = "gpu"
                routing = "gpu_override_justified"
                st_warnings.append(f"CPU-only tool placed on GPU via documented override: {override_reason}")
            elif explicit_stage_gpu is True:
                worker_class = "cpu"
                routing = "cpu_only_guard_rejected_gpu"
                guards.append(stage_id)
                st_errors.append(
                    f"CPU-only tool {req.tool_id!r} cannot be routed to a GPU worker without a documented override."
                )
            else:
                worker_class = "cpu"
                if wants_gpu:
                    routing = "cpu_only_enforced_over_gpu_flag"
                    guards.append(stage_id)
                    st_warnings.append(
                        f"Global GPU requested, but {req.tool_id!r} is cpu_only; routed to CPU worker."
                    )
                else:
                    routing = "cpu_only_enforced"
        elif req.operating_mode == "required_gpu":
            if explicit_stage_gpu is False:
                worker_class = "gpu"
                routing = "missing_required_gpu"
                st_errors.append(f"Tool {req.tool_id!r} requires GPU acceleration but stage requested 0 GPUs.")
            else:
                worker_class = "gpu"
                routing = "gpu_required"
        else:  # optional_gpu
            if wants_gpu:
                worker_class = "gpu"
                routing = "gpu_accelerated"
            else:
                worker_class = "cpu"
                routing = "cpu_fallback_no_gpu"

        req_indexes = {
            slot: acc.required_indexes
            for slot, acc in req.input_access.items()
            if acc.required_indexes
        }
        decisions.append(
            StageRequirementDecision(
                stage_id=stage_id,
                tool_id=req.tool_id,
                implementation=req.implementation,
                pinned_version=req.pinned_version,
                declared_operating_mode=req.operating_mode,
                planned_worker_class=worker_class,
                gpu_routing_decision=routing,
                reservation_scope=req.effective_reservation_scope,
                overlap_safe=req.effective_overlap_safe,
                memory_headroom_fraction=req.effective_memory_headroom_fraction,
                min_cpu=req.min_cpu,
                max_useful_cpu=req.max_useful_cpu,
                effective_min_memory_gb=req.effective_min_memory_gb,
                effective_min_scratch_gb=req.effective_min_scratch_gb,
                min_gpus=max(1, req.min_gpus) if worker_class == "gpu" else 0,
                min_gpu_memory_gb=req.min_gpu_memory_gb if worker_class == "gpu" else 0,
                safe_scatter_unit=req.safe_scatter_unit,
                reduction_unit=req.reduction_unit,
                measured=req.measured,
                conservative_fallback=conservative_fallback,
                required_indexes=req_indexes,
                warnings=tuple(st_warnings),
                errors=tuple(st_errors),
            )
        )
        all_warnings.extend(st_warnings)
        all_errors.extend(st_errors)

    return RequirementPlanReport(
        ok=(len(all_errors) == 0),
        decisions=tuple(decisions),
        cpu_only_gpu_guards_triggered=tuple(guards),
        unmeasured_tools=tuple(sorted(set(unmeasured))),
        warnings=tuple(all_warnings),
        errors=tuple(all_errors),
    )


# ---------------------------------------------------------------------------
# Host Overlap Admission, Cross-Worker Caps, Efficiency Metrics & Parity Runner
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class WorkerNodeSpec:
    """Hardware capacity and rate profile of one worker node."""

    worker_id: str
    cpus: int
    memory_gb: int
    scratch_gb: int
    gpus: int = 0
    gpu_memory_gb: int = 0
    gpu_model: str | None = None
    hourly_usd: float = 0.0
    max_transfers: int = 2

    def __post_init__(self) -> None:
        if not self.worker_id.strip():
            raise ValueError("worker_id must be non-empty")
        if self.cpus < 1 or self.memory_gb < 1 or self.scratch_gb < 0 or self.gpus < 0 or self.gpu_memory_gb < 0:
            raise ValueError(f"Invalid WorkerNodeSpec capacity for {self.worker_id!r}")
        if self.gpus > 0 and self.gpu_memory_gb < 1:
            raise ValueError(f"GPU worker {self.worker_id!r} requires gpu_memory_gb >= 1")
        if self.max_transfers < 1:
            raise ValueError("max_transfers must be >= 1")

    @property
    def is_gpu_worker(self) -> bool:
        return self.gpus > 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ClusterResourceCaps:
    """Global resource caps enforced across all workers concurrently."""

    max_workers: int = 8
    max_cpus: int | None = None
    max_gpus: int | None = None
    max_memory_gb: int | None = None
    max_scratch_gb: int | None = None
    max_transfers: int | None = None

    def __post_init__(self) -> None:
        if self.max_workers < 1:
            raise ValueError("max_workers must be >= 1")
        for attr in ("max_cpus", "max_gpus", "max_memory_gb", "max_scratch_gb", "max_transfers"):
            v = getattr(self, attr)
            if v is not None and (type(v) is not int or v < 0):
                raise ValueError(f"{attr} must be a non-negative integer or None")


@dataclass(frozen=True)
class HostJobLease:
    """Active resource lease held by a running unit on a single host."""

    unit_id: str
    tool_id: str
    phase: str
    cpus: int
    memory_gb: int
    scratch_gb: int
    gpus: int
    gpu_device_ids: tuple[int, ...]
    transfers: int
    reservation_scope: str
    memory_headroom_fraction: float


@dataclass(frozen=True)
class OverlapDecision:
    """Result of checking whether a candidate job can overlap on a host."""

    allowed: bool
    reservation_scope: str
    reason: str
    blocked_by: tuple[str, ...]
    required_headroom_gb: float
    available_memory_for_overlap_gb: float
    assigned_gpu_devices: tuple[int, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def check_host_overlap(
    node: WorkerNodeSpec,
    active_leases: Sequence[HostJobLease],
    candidate_tool: str,
    *,
    phase: str = "compute",
    cpus: int,
    memory_gb: int,
    scratch_gb: int = 0,
    gpus: int = 0,
    gpu_memory_gb: int = 0,
    transfers: int = 0,
    reservation_scope: str | None = None,
    observed_free_memory_gb: float | None = None,
    observed_free_scratch_gb: float | None = None,
    observed_free_cpus: int | None = None,
    observed_healthy_gpu_ids: Sequence[int] | None = None,
    allow_gpu_override_reason: str | None = None,
) -> OverlapDecision:
    """Evaluate whole-worker vs device-level overlap and preserve host memory headroom."""
    if phase not in VALID_WORK_PHASES:
        raise ValueError(f"Invalid work phase {phase!r}; expected one of {VALID_WORK_PHASES}")
    req = get_tool_requirement(candidate_tool)
    eff_scope = reservation_scope or req.effective_reservation_scope
    if eff_scope not in VALID_RESERVATION_SCOPES:
        raise ValueError(f"Invalid reservation_scope {eff_scope!r}")
    if not req.effective_overlap_safe:
        eff_scope = "whole_worker"

    headroom_frac = max(
        (req.effective_memory_headroom_fraction, *(lease.memory_headroom_fraction for lease in active_leases)),
    )
    required_headroom_gb = round(node.memory_gb * headroom_frac, 3)

    # Hard guard: never route CPU-only tool onto a GPU worker unless explicitly overridden
    if req.operating_mode == "cpu_only" and (node.is_gpu_worker or gpus > 0) and not allow_gpu_override_reason:
        return OverlapDecision(
            allowed=False,
            reservation_scope=eff_scope,
            reason="CPU-only tool refused GPU worker placement",
            blocked_by=("cpu_only_on_gpu_worker",),
            required_headroom_gb=required_headroom_gb,
            available_memory_for_overlap_gb=0.0,
        )

    if req.operating_mode == "required_gpu" and (gpus < 1 or not node.is_gpu_worker):
        return OverlapDecision(
            allowed=False,
            reservation_scope=eff_scope,
            reason="Required-GPU tool cannot run without eligible GPU devices",
            blocked_by=("missing_required_gpu",),
            required_headroom_gb=required_headroom_gb,
            available_memory_for_overlap_gb=0.0,
        )

    # Whole-worker reservation exclusivity
    if any(lease.reservation_scope == "whole_worker" for lease in active_leases):
        return OverlapDecision(
            allowed=False,
            reservation_scope=eff_scope,
            reason="An active job holds a whole-worker reservation on this host",
            blocked_by=("whole_worker_reservation",),
            required_headroom_gb=required_headroom_gb,
            available_memory_for_overlap_gb=0.0,
        )
    if eff_scope == "whole_worker" and active_leases:
        return OverlapDecision(
            allowed=False,
            reservation_scope=eff_scope,
            reason="Candidate requires an exclusive whole-worker reservation; waiting for host to drain",
            blocked_by=("whole_worker_reservation",),
            required_headroom_gb=required_headroom_gb,
            available_memory_for_overlap_gb=0.0,
        )

    used_cpus = sum(lease.cpus for lease in active_leases)
    used_mem = sum(lease.memory_gb for lease in active_leases)
    used_scratch = sum(lease.scratch_gb for lease in active_leases)
    used_transfers = sum(lease.transfers for lease in active_leases)
    used_gpu_ids = {gid for lease in active_leases for gid in lease.gpu_device_ids}

    blocked: list[str] = []

    free_cpus = node.cpus - used_cpus
    if observed_free_cpus is not None:
        free_cpus = min(free_cpus, observed_free_cpus)
    if cpus > free_cpus:
        blocked.append("degraded_host_cpu" if (observed_free_cpus is not None and cpus <= node.cpus - used_cpus) else "host_cpu")

    # Preserve memory headroom BEFORE overlapping 2+ jobs on one host
    static_mem_free = float(node.memory_gb - used_mem)
    if active_leases:
        overlap_ceiling = float(node.memory_gb) - required_headroom_gb
        avail_mem = max(0.0, overlap_ceiling - used_mem)
        if observed_free_memory_gb is not None:
            avail_mem = min(avail_mem, max(0.0, float(observed_free_memory_gb) - required_headroom_gb))
        if float(memory_gb) > avail_mem:
            if observed_free_memory_gb is not None and float(memory_gb) <= max(0.0, overlap_ceiling - used_mem):
                blocked.append("degraded_host_ram")
            else:
                blocked.append("memory_headroom")
    else:
        avail_mem = static_mem_free
        if observed_free_memory_gb is not None:
            avail_mem = min(avail_mem, float(observed_free_memory_gb))
        if float(memory_gb) > avail_mem:
            blocked.append("degraded_host_ram" if (observed_free_memory_gb is not None and float(memory_gb) <= static_mem_free) else "host_memory")

    free_scratch = float(node.scratch_gb - used_scratch)
    if observed_free_scratch_gb is not None:
        free_scratch = min(free_scratch, float(observed_free_scratch_gb))
    if float(scratch_gb) > free_scratch:
        blocked.append("degraded_host_scratch" if (observed_free_scratch_gb is not None and scratch_gb <= node.scratch_gb - used_scratch) else "host_scratch")

    if transfers > (node.max_transfers - used_transfers):
        blocked.append("transfer_cap")

    assigned_gpus: tuple[int, ...] = ()
    if gpus > 0:
        healthy_ids = (
            list(observed_healthy_gpu_ids)
            if observed_healthy_gpu_ids is not None
            else list(range(node.gpus))
        )
        idle_gpu_ids = [gid for gid in healthy_ids if 0 <= gid < node.gpus and gid not in used_gpu_ids]
        if node.gpu_memory_gb < gpu_memory_gb:
            blocked.append("insufficient_gpu_memory")
        elif len(idle_gpu_ids) < gpus:
            blocked.append("missing_gpu" if len(healthy_ids) < gpus else "gpu_device_busy")
        else:
            assigned_gpus = tuple(idle_gpu_ids[:gpus])

    if blocked:
        return OverlapDecision(
            allowed=False,
            reservation_scope=eff_scope,
            reason=f"Blocked by {', '.join(blocked)}",
            blocked_by=tuple(blocked),
            required_headroom_gb=required_headroom_gb,
            available_memory_for_overlap_gb=round(avail_mem, 3),
        )

    return OverlapDecision(
        allowed=True,
        reservation_scope=eff_scope,
        reason="device_overlap admitted with headroom preserved" if active_leases else "admitted on idle host",
        blocked_by=(),
        required_headroom_gb=required_headroom_gb,
        available_memory_for_overlap_gb=round(avail_mem, 3),
        assigned_gpu_devices=assigned_gpus,
    )


@dataclass(frozen=True)
class ExecutionContext:
    """Runtime resource, device, environment, and atomic staging context passed to a WorkUnit."""

    unit_id: str
    stage_id: str
    tool_id: str
    phase: str
    worker_id: str
    attempt: int
    allocated_cpus: int
    allocated_gpus: int
    gpu_device_ids: tuple[int, ...]
    allocated_memory_gb: int
    allocated_scratch_gb: int
    using_gpu: bool
    degraded_from_gpu: bool
    env: dict[str, str]
    staging_dir: Path | None = None


@dataclass(frozen=True)
class WorkUnit:
    """One executable prep, I/O, verification, or compute unit in an overlapping pipeline."""

    unit_id: str
    stage_id: str
    tool_id: str
    phase: str
    fn: Callable[[ExecutionContext], Any]
    depends_on: tuple[str, ...] = ()
    cpus: int | None = None
    memory_gb: int | None = None
    scratch_gb: int | None = None
    gpus: int | None = None
    gpu_memory_gb: int | None = None
    transfers: int = 0
    reservation_scope: str | None = None
    retries: int = 0
    priority: int = 0
    bytes_processed: int = 0
    items_processed: int = 0
    output_path: Path | None = None
    prefer_gpu: bool = True
    allow_gpu_override_reason: str | None = None

    def __post_init__(self) -> None:
        if not self.unit_id.strip() or not self.stage_id.strip():
            raise ValueError("unit_id and stage_id must be non-empty")
        if self.phase not in VALID_WORK_PHASES:
            raise ValueError(f"Invalid phase {self.phase!r}; expected one of {VALID_WORK_PHASES}")
        if self.retries < 0 or self.transfers < 0 or self.bytes_processed < 0 or self.items_processed < 0:
            raise ValueError("retries, transfers, bytes_processed, and items_processed must be >= 0")


@dataclass(frozen=True)
class StageEfficiencyMetrics:
    """Efficiency, utilization, high-water mark, backpressure, and idle metrics for one stage/unit."""

    unit_id: str
    stage_id: str
    tool_id: str
    phase: str
    operating_mode: str
    reservation_scope: str
    worker_id: str | None
    status: str  # "completed" | "failed" | "skipped_upstream_failed"
    allocated_cpus: int
    allocated_gpus: int
    allocated_memory_gb: int
    using_gpu: bool
    degraded_from_gpu: bool
    attempts: int
    start_s: float
    end_s: float
    wall_seconds: float
    queue_wait_seconds: float
    bytes_processed: int
    items_processed: int
    throughput_mb_per_sec: float
    throughput_items_per_sec: float
    estimated_cost_usd: float
    gpu_busy_seconds: float
    gpu_utilization_ratio: float
    cpu_busy_seconds: float
    cpu_utilization_ratio: float
    memory_high_water_gb: float
    backpressure_count: int
    idle_reasons: tuple[str, ...]
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "idle_reasons": list(self.idle_reasons)}


@dataclass(frozen=True)
class RunEfficiencyReport:
    """End-to-end throughput, cost, utilization, overlap, backpressure, and output digest report."""

    mode: str  # "concurrent" | "serial_baseline"
    ok: bool
    wall_seconds: float
    total_cost_usd: float
    throughput_units_per_sec: float
    throughput_mb_per_sec: float
    gpu_busy_seconds: float
    gpu_utilization_ratio: float
    cpu_utilization_ratio: float
    memory_high_water_gb: float
    max_concurrent_units: int
    overlapped_phases: tuple[tuple[str, str], ...]
    backpressure_events: int
    idle_reasons: dict[str, int]
    stage_metrics: dict[str, StageEfficiencyMetrics]
    outputs: dict[str, Any]
    output_digests: dict[str, str]
    failed_units: tuple[str, ...]
    skipped_units: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "ok": self.ok,
            "wall_seconds": self.wall_seconds,
            "total_cost_usd": self.total_cost_usd,
            "throughput_units_per_sec": self.throughput_units_per_sec,
            "throughput_mb_per_sec": self.throughput_mb_per_sec,
            "gpu_busy_seconds": self.gpu_busy_seconds,
            "gpu_utilization_ratio": self.gpu_utilization_ratio,
            "cpu_utilization_ratio": self.cpu_utilization_ratio,
            "memory_high_water_gb": self.memory_high_water_gb,
            "max_concurrent_units": self.max_concurrent_units,
            "overlapped_phases": [list(p) for p in self.overlapped_phases],
            "backpressure_events": self.backpressure_events,
            "idle_reasons": dict(self.idle_reasons),
            "stage_metrics": {k: v.to_dict() for k, v in self.stage_metrics.items()},
            "output_digests": dict(self.output_digests),
            "failed_units": list(self.failed_units),
            "skipped_units": list(self.skipped_units),
        }


@dataclass(frozen=True)
class ParityComparisonReport:
    """Comparison of serial baseline vs concurrent overlapping outputs, throughput, cost, and utilization."""

    parity_ok: bool
    checked_keys: tuple[str, ...]
    mismatched_outputs: tuple[str, ...]
    missing_outputs: tuple[str, ...]
    speedup_ratio: float
    throughput_ratio: float
    cost_delta_usd: float
    gpu_busy_seconds_serial: float
    gpu_busy_seconds_concurrent: float
    memory_high_water_serial_gb: float
    memory_high_water_concurrent_gb: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _digest_value(value: Any, output_path: Path | None) -> str:
    if output_path is not None and output_path.is_file():
        return "sha256:" + hashlib.sha256(output_path.read_bytes()).hexdigest()
    if isinstance(value, bytes):
        raw = value
    elif isinstance(value, str):
        raw = value.encode("utf-8")
    else:
        raw = json.dumps(value, sort_keys=True, default=str).encode("utf-8")
    return "sha256:" + hashlib.sha256(raw).hexdigest()


def _merge_busy_intervals(intervals: Sequence[tuple[float, float]]) -> float:
    if not intervals:
        return 0.0
    ordered = sorted(intervals)
    cur_start, cur_end = ordered[0]
    total = 0.0
    for start, end in ordered[1:]:
        if start <= cur_end:
            cur_end = max(cur_end, end)
        else:
            total += max(0.0, cur_end - cur_start)
            cur_start, cur_end = start, end
    total += max(0.0, cur_end - cur_start)
    return total


def _unit_resources(unit: WorkUnit) -> tuple[ToolRequirementSpec, int, int, int, int, int, str]:
    req = get_tool_requirement(unit.tool_id)
    cpus = unit.cpus if unit.cpus is not None else req.min_cpu
    mem = unit.memory_gb if unit.memory_gb is not None else req.effective_min_memory_gb
    scratch = unit.scratch_gb if unit.scratch_gb is not None else req.effective_min_scratch_gb
    if req.operating_mode == "cpu_only":
        gpus = unit.gpus if (unit.gpus is not None and unit.allow_gpu_override_reason) else 0
        vram = unit.gpu_memory_gb if (gpus > 0 and unit.gpu_memory_gb is not None) else 0
    elif req.operating_mode == "required_gpu":
        gpus = unit.gpus if unit.gpus is not None else max(1, req.min_gpus)
        vram = unit.gpu_memory_gb if unit.gpu_memory_gb is not None else req.min_gpu_memory_gb
    else:  # optional_gpu
        gpus = (unit.gpus if unit.gpus is not None else (1 if unit.prefer_gpu else 0))
        vram = unit.gpu_memory_gb if unit.gpu_memory_gb is not None else (req.min_gpu_memory_gb if gpus > 0 else 0)
    scope = unit.reservation_scope or req.effective_reservation_scope
    if not req.effective_overlap_safe:
        scope = "whole_worker"
    return req, cpus, mem, scratch, gpus, vram, scope


def run_overlapping_pipeline(
    units: Sequence[WorkUnit],
    *,
    workers: Sequence[WorkerNodeSpec],
    caps: ClusterResourceCaps | None = None,
    observe_host: Callable[[str], Mapping[str, Any]] | None = None,
    staging_root: Path | None = None,
    poll_interval_s: float = 0.005,
    stall_timeout_s: float = 10.0,
    serial_baseline: bool = False,
    raise_on_failure: bool = False,
) -> RunEfficiencyReport:
    """Execute independent prep/I/O/verify/compute units with cross-worker caps, headroom, and retry safety.

    Enforces:
    - CPU-only tools are never silently routed to GPU workers.
    - Whole-worker reservations exclude overlap; device-level overlap preserves host memory headroom.
    - Optional-GPU tools degrade cleanly to CPU workers when GPUs are missing/unhealthy.
    - Failed attempts clean isolated staging directories before retry; upstream failures drain cleanly.
    """
    if not units:
        raise ValueError("units must be non-empty")
    if not workers:
        raise ValueError("workers must be non-empty")

    by_id: dict[str, WorkUnit] = {}
    for u in units:
        if u.unit_id in by_id:
            raise ValueError(f"Duplicate unit_id {u.unit_id!r}")
        by_id[u.unit_id] = u
    for u in units:
        for dep in u.depends_on:
            if dep not in by_id:
                raise ValueError(f"Unit {u.unit_id!r} depends on unknown unit {dep!r}")

    # Validate DAG acyclicity and pre-check CPU-only GPU routing hard guard
    in_deg = {u.unit_id: len(u.depends_on) for u in units}
    children: dict[str, list[str]] = defaultdict(list)
    for u in units:
        for dep in u.depends_on:
            children[dep].append(u.unit_id)
    topo_q = [uid for uid, d in in_deg.items() if d == 0]
    visited = 0
    deg_copy = dict(in_deg)
    while topo_q:
        cur = topo_q.pop()
        visited += 1
        for ch in children[cur]:
            deg_copy[ch] -= 1
            if deg_copy[ch] == 0:
                topo_q.append(ch)
    if visited != len(units):
        raise ValueError("WorkUnit graph contains a dependency cycle")

    cpu_workers = [w for w in workers if not w.is_gpu_worker]
    for u in units:
        req = get_tool_requirement(u.tool_id)
        if req.operating_mode == "cpu_only" and not u.allow_gpu_override_reason and not cpu_workers:
            raise ValueError(
                f"Hard guard: CPU-only tool {req.tool_id!r} (unit {u.unit_id!r}) cannot be scheduled "
                "onto a GPU-only worker pool without a documented allow_gpu_override_reason."
            )

    eff_caps = caps or ClusterResourceCaps(max_workers=len(workers) * 4)
    if serial_baseline:
        eff_caps = ClusterResourceCaps(
            max_workers=1,
            max_cpus=eff_caps.max_cpus,
            max_gpus=eff_caps.max_gpus,
            max_memory_gb=eff_caps.max_memory_gb,
            max_scratch_gb=eff_caps.max_scratch_gb,
            max_transfers=eff_caps.max_transfers,
        )

    worker_map = {w.worker_id: w for w in workers}
    active_by_worker: dict[str, list[HostJobLease]] = {w.worker_id: [] for w in workers}
    worker_busy_intervals: dict[str, list[tuple[float, float]]] = defaultdict(list)

    t0 = time.monotonic()
    remaining_deps: dict[str, set[str]] = {u.unit_id: set(u.depends_on) for u in units}
    ready_since: dict[str, float] = {}
    ready: list[str] = []
    for u in units:
        if not remaining_deps[u.unit_id]:
            ready.append(u.unit_id)
            ready_since[u.unit_id] = t0

    attempts_used: dict[str, int] = {u.unit_id: 0 for u in units}
    unit_idle_reasons: dict[str, list[str]] = defaultdict(list)
    unit_backpressure: Counter[str] = Counter()
    global_idle_reasons: Counter[str] = Counter()
    last_wait_signature: dict[str, tuple[str, ...]] = {}

    # Active futures: Future -> (unit_id, worker_id, lease, start_t, using_gpu, degraded, attempt, staging_dir)
    active_futures: dict[
        Future[Any],
        tuple[str, str, HostJobLease, float, bool, bool, int, Path | None],
    ] = {}

    stage_metrics: dict[str, StageEfficiencyMetrics] = {}
    outputs: dict[str, Any] = {}
    output_digests: dict[str, str] = {}
    failed_units: list[str] = []
    skipped_units: list[str] = []

    memory_high_water_gb = 0.0
    max_concurrent = 0
    overlapped_phase_pairs: set[tuple[str, str]] = set()
    stalled_since: float | None = None

    def _record_wait(uid: str, reasons: Sequence[str]) -> None:
        sig = tuple(sorted(set(reasons)))
        if last_wait_signature.get(uid) != sig:
            last_wait_signature[uid] = sig
            unit_backpressure[uid] += 1
            for r in sig:
                global_idle_reasons[r] += 1
                if r not in unit_idle_reasons[uid]:
                    unit_idle_reasons[uid].append(r)

    def _skip_descendants(failed_uid: str) -> None:
        stack = list(children[failed_uid])
        while stack:
            ch = stack.pop()
            if ch in stage_metrics or ch in skipped_units:
                continue
            skipped_units.append(ch)
            if ch in ready:
                ready.remove(ch)
            u_ch = by_id[ch]
            req_ch, _, _, _, _, _, sc_ch = _unit_resources(u_ch)
            stage_metrics[ch] = StageEfficiencyMetrics(
                unit_id=ch,
                stage_id=u_ch.stage_id,
                tool_id=req_ch.tool_id,
                phase=u_ch.phase,
                operating_mode=req_ch.operating_mode,
                reservation_scope=sc_ch,
                worker_id=None,
                status="skipped_upstream_failed",
                allocated_cpus=0,
                allocated_gpus=0,
                allocated_memory_gb=0,
                using_gpu=False,
                degraded_from_gpu=False,
                attempts=0,
                start_s=0.0,
                end_s=0.0,
                wall_seconds=0.0,
                queue_wait_seconds=0.0,
                bytes_processed=0,
                items_processed=0,
                throughput_mb_per_sec=0.0,
                throughput_items_per_sec=0.0,
                estimated_cost_usd=0.0,
                gpu_busy_seconds=0.0,
                gpu_utilization_ratio=0.0,
                cpu_busy_seconds=0.0,
                cpu_utilization_ratio=0.0,
                memory_high_water_gb=0.0,
                backpressure_count=unit_backpressure[ch],
                idle_reasons=("upstream_failed",),
                error=f"Skipped because upstream unit {failed_uid!r} failed.",
            )
            global_idle_reasons["upstream_failed"] += 1
            stack.extend(children[ch])

    def _execute_unit(unit: WorkUnit, ctx: ExecutionContext) -> Any:
        if ctx.staging_dir is not None:
            ctx.staging_dir.mkdir(parents=True, exist_ok=True)
        try:
            result = unit.fn(ctx)
            if unit.output_path is not None and ctx.staging_dir is not None:
                staged_file = ctx.staging_dir / unit.output_path.name
                if staged_file.is_file():
                    unit.output_path.parent.mkdir(parents=True, exist_ok=True)
                    os.replace(staged_file, unit.output_path)
            return result
        except BaseException:
            if ctx.staging_dir is not None and ctx.staging_dir.exists():
                shutil.rmtree(ctx.staging_dir, ignore_errors=True)
            raise
        finally:
            if ctx.staging_dir is not None and ctx.staging_dir.exists():
                shutil.rmtree(ctx.staging_dir, ignore_errors=True)

    def _cluster_usage() -> tuple[int, int, int, int, int, int]:
        leases = [lease for ls in active_by_worker.values() for lease in ls]
        return (
            len(leases),
            sum(ls.cpus for ls in leases),
            sum(ls.gpus for ls in leases),
            sum(ls.memory_gb for ls in leases),
            sum(ls.scratch_gb for ls in leases),
            sum(ls.transfers for ls in leases),
        )

    def _select_worker_for_unit(
        unit: WorkUnit,
        obs_by_worker: Mapping[str, Mapping[str, Any]],
    ) -> tuple[WorkerNodeSpec, OverlapDecision, bool, bool, int, int, int, int, str] | tuple[None, tuple[str, ...]]:
        req, cpus, mem, scratch, desired_gpus, desired_vram, scope = _unit_resources(unit)
        cur_w, cur_c, cur_g, cur_m, cur_s, cur_t = _cluster_usage()
        cluster_blocked: list[str] = []
        if cur_w + 1 > eff_caps.max_workers:
            cluster_blocked.append("cluster_worker_cap")
        if eff_caps.max_cpus is not None and cur_c + cpus > eff_caps.max_cpus:
            cluster_blocked.append("cluster_cpu_cap")
        if eff_caps.max_memory_gb is not None and cur_m + mem > eff_caps.max_memory_gb:
            cluster_blocked.append("cluster_memory_cap")
        if eff_caps.max_scratch_gb is not None and cur_s + scratch > eff_caps.max_scratch_gb:
            cluster_blocked.append("cluster_scratch_cap")
        if eff_caps.max_transfers is not None and cur_t + unit.transfers > eff_caps.max_transfers:
            cluster_blocked.append("transfer_cap")
        if cluster_blocked:
            return None, tuple(cluster_blocked)

        # Build ordered placement attempts: (candidate_workers, req_gpus, req_vram, degraded_from_gpu)
        attempts_plan: list[tuple[list[WorkerNodeSpec], int, int, bool]] = []
        if req.operating_mode == "cpu_only":
            if unit.allow_gpu_override_reason:
                attempts_plan.append((list(workers), desired_gpus, desired_vram, False))
            else:
                attempts_plan.append((cpu_workers, 0, 0, False))
        elif req.operating_mode == "required_gpu":
            gpu_workers = [w for w in workers if w.is_gpu_worker]
            if eff_caps.max_gpus is not None and eff_caps.max_gpus < desired_gpus:
                return None, ("missing_required_gpu",)
            attempts_plan.append((gpu_workers, desired_gpus, desired_vram, False))
        else:  # optional_gpu
            gpu_workers = [w for w in workers if w.is_gpu_worker]
            if desired_gpus > 0 and gpu_workers and (eff_caps.max_gpus is None or eff_caps.max_gpus >= desired_gpus):
                attempts_plan.append((gpu_workers, desired_gpus, desired_vram, False))
            if cpu_workers:
                # Degrade cleanly to CPU if GPU wanted but no GPU worker can take it now due to missing/unhealthy GPUs
                attempts_plan.append((cpu_workers, 0, 0, desired_gpus > 0))

        reasons_seen: list[str] = []
        for cand_nodes, req_gpus, req_vram, degraded in attempts_plan:
            if degraded and any(r == "gpu_device_busy" for r in reasons_seen):
                # If a healthy GPU exists and is merely busy, wait for GPU unless all GPUs are missing/unhealthy
                all_gpus_missing = all(
                    len(obs_by_worker.get(w.worker_id, {}).get("healthy_gpu_ids", list(range(w.gpus)))) < desired_gpus
                    for w in workers
                    if w.is_gpu_worker
                )
                if not all_gpus_missing:
                    continue
            if req_gpus > 0 and eff_caps.max_gpus is not None and cur_g + req_gpus > eff_caps.max_gpus:
                reasons_seen.append("cluster_gpu_cap")
                continue
            if not cand_nodes:
                reasons_seen.append("missing_required_gpu" if req.operating_mode == "required_gpu" else "missing_gpu")
                continue
            for node in cand_nodes:
                obs = obs_by_worker.get(node.worker_id, {})
                decision = check_host_overlap(
                    node,
                    active_by_worker[node.worker_id],
                    unit.tool_id,
                    phase=unit.phase,
                    cpus=cpus,
                    memory_gb=mem,
                    scratch_gb=scratch,
                    gpus=req_gpus,
                    gpu_memory_gb=req_vram,
                    transfers=unit.transfers,
                    reservation_scope=scope,
                    observed_free_memory_gb=obs.get("free_memory_gb"),
                    observed_free_scratch_gb=obs.get("free_scratch_gb"),
                    observed_free_cpus=obs.get("free_cpus"),
                    observed_healthy_gpu_ids=obs.get("healthy_gpu_ids"),
                    allow_gpu_override_reason=unit.allow_gpu_override_reason,
                )
                if decision.allowed:
                    return node, decision, (req_gpus > 0), degraded, cpus, mem, scratch, req_gpus, decision.reservation_scope
                reasons_seen.extend(decision.blocked_by)

        return None, tuple(reasons_seen or ("no_eligible_worker",))

    with ThreadPoolExecutor(max_workers=max(1, len(units))) as pool:
        while ready or active_futures:
            # 1. Reap completed futures
            done_futs = [f for f in active_futures if f.done()]
            for fut in done_futs:
                uid, wid, lease, start_t, using_gpu, degraded, attempt, _ = active_futures.pop(fut)
                end_t = time.monotonic()
                worker_busy_intervals[wid].append((start_t, end_t))
                active_by_worker[wid].remove(lease)
                u = by_id[uid]
                req = get_tool_requirement(u.tool_id)
                wall = max(1e-6, end_t - start_t)
                q_wait = max(0.0, start_t - ready_since.get(uid, start_t))
                node = worker_map[wid]

                try:
                    result = fut.result()
                except Exception as exc:  # noqa: BLE001
                    if attempt <= u.retries:
                        # Retry safely: clean staging already removed; requeue unit
                        ready.append(uid)
                        ready_since[uid] = time.monotonic()
                        unit_idle_reasons[uid].append(f"retry_after_error:{type(exc).__name__}")
                        global_idle_reasons["retry"] += 1
                        continue
                    failed_units.append(uid)
                    stage_metrics[uid] = StageEfficiencyMetrics(
                        unit_id=uid,
                        stage_id=u.stage_id,
                        tool_id=req.tool_id,
                        phase=u.phase,
                        operating_mode=req.operating_mode,
                        reservation_scope=lease.reservation_scope,
                        worker_id=wid,
                        status="failed",
                        allocated_cpus=lease.cpus,
                        allocated_gpus=lease.gpus,
                        allocated_memory_gb=lease.memory_gb,
                        using_gpu=using_gpu,
                        degraded_from_gpu=degraded,
                        attempts=attempt,
                        start_s=round(start_t - t0, 6),
                        end_s=round(end_t - t0, 6),
                        wall_seconds=round(wall, 6),
                        queue_wait_seconds=round(q_wait, 6),
                        bytes_processed=0,
                        items_processed=0,
                        throughput_mb_per_sec=0.0,
                        throughput_items_per_sec=0.0,
                        estimated_cost_usd=round((wall / 3600.0) * node.hourly_usd, 6),
                        gpu_busy_seconds=round(wall * lease.gpus, 6) if using_gpu else 0.0,
                        gpu_utilization_ratio=1.0 if using_gpu else 0.0,
                        cpu_busy_seconds=round(wall * lease.cpus, 6),
                        cpu_utilization_ratio=round(lease.cpus / node.cpus, 4),
                        memory_high_water_gb=float(lease.memory_gb),
                        backpressure_count=unit_backpressure[uid],
                        idle_reasons=tuple(unit_idle_reasons[uid]),
                        error=str(exc),
                    )
                    _skip_descendants(uid)
                    continue

                outputs[uid] = result
                output_digests[uid] = _digest_value(result, u.output_path)
                share = (
                    1.0
                    if lease.reservation_scope == "whole_worker"
                    else max(
                        lease.cpus / node.cpus,
                        lease.memory_gb / node.memory_gb,
                        (lease.gpus / node.gpus) if (node.gpus > 0 and using_gpu) else 0.0,
                    )
                )
                est_cost = (wall / 3600.0) * node.hourly_usd * share
                mb = u.bytes_processed / (1024.0 * 1024.0)
                reasons_final = list(unit_idle_reasons[uid])
                if degraded and "missing_gpu_cpu_fallback" not in reasons_final:
                    reasons_final.append("missing_gpu_cpu_fallback")
                    global_idle_reasons["missing_gpu_cpu_fallback"] += 1

                stage_metrics[uid] = StageEfficiencyMetrics(
                    unit_id=uid,
                    stage_id=u.stage_id,
                    tool_id=req.tool_id,
                    phase=u.phase,
                    operating_mode=req.operating_mode,
                    reservation_scope=lease.reservation_scope,
                    worker_id=wid,
                    status="completed",
                    allocated_cpus=lease.cpus,
                    allocated_gpus=lease.gpus,
                    allocated_memory_gb=lease.memory_gb,
                    using_gpu=using_gpu,
                    degraded_from_gpu=degraded,
                    attempts=attempt,
                    start_s=round(start_t - t0, 6),
                    end_s=round(end_t - t0, 6),
                    wall_seconds=round(wall, 6),
                    queue_wait_seconds=round(q_wait, 6),
                    bytes_processed=u.bytes_processed,
                    items_processed=u.items_processed,
                    throughput_mb_per_sec=round(mb / wall, 4) if mb > 0 else 0.0,
                    throughput_items_per_sec=round(u.items_processed / wall, 4) if u.items_processed > 0 else 0.0,
                    estimated_cost_usd=round(est_cost, 6),
                    gpu_busy_seconds=round(wall * lease.gpus, 6) if using_gpu else 0.0,
                    gpu_utilization_ratio=round((lease.gpus / node.gpus), 4) if (using_gpu and node.gpus > 0) else 0.0,
                    cpu_busy_seconds=round(wall * lease.cpus, 6),
                    cpu_utilization_ratio=round(lease.cpus / node.cpus, 4),
                    memory_high_water_gb=float(lease.memory_gb),
                    backpressure_count=unit_backpressure[uid],
                    idle_reasons=tuple(reasons_final),
                )
                for ch in children[uid]:
                    if ch in skipped_units:
                        continue
                    remaining_deps[ch].discard(uid)
                    if not remaining_deps[ch]:
                        ready.append(ch)
                        ready_since[ch] = time.monotonic()

            # 2. Admit ready units subject to host overlap, headroom, and cross-worker caps
            if ready:
                obs_by_worker = {w.worker_id: (observe_host(w.worker_id) if observe_host else {}) for w in workers}
                ordered_ready = sorted(
                    ready,
                    key=lambda uid: (
                        by_id[uid].priority,
                        1 if get_tool_requirement(by_id[uid].tool_id).supports_gpu else 0,
                        len(children[uid]),
                    ),
                    reverse=True,
                )
                admitted_any = False
                for uid in ordered_ready:
                    if serial_baseline and active_futures:
                        break
                    u = by_id[uid]
                    selection = _select_worker_for_unit(u, obs_by_worker)
                    if selection[0] is None:
                        block_reasons = selection[1]
                        # Check immediate unrecoverable required_gpu missing error
                        if "missing_required_gpu" in block_reasons and not any(w.is_gpu_worker for w in workers) or (
                            "missing_required_gpu" in block_reasons and eff_caps.max_gpus == 0
                        ):
                            ready.remove(uid)
                            failed_units.append(uid)
                            req_f, _, _, _, _, _, sc_f = _unit_resources(u)
                            global_idle_reasons["missing_required_gpu"] += 1
                            stage_metrics[uid] = StageEfficiencyMetrics(
                                unit_id=uid,
                                stage_id=u.stage_id,
                                tool_id=req_f.tool_id,
                                phase=u.phase,
                                operating_mode=req_f.operating_mode,
                                reservation_scope=sc_f,
                                worker_id=None,
                                status="failed",
                                allocated_cpus=0,
                                allocated_gpus=0,
                                allocated_memory_gb=0,
                                using_gpu=False,
                                degraded_from_gpu=False,
                                attempts=0,
                                start_s=0.0,
                                end_s=0.0,
                                wall_seconds=0.0,
                                queue_wait_seconds=0.0,
                                bytes_processed=0,
                                items_processed=0,
                                throughput_mb_per_sec=0.0,
                                throughput_items_per_sec=0.0,
                                estimated_cost_usd=0.0,
                                gpu_busy_seconds=0.0,
                                gpu_utilization_ratio=0.0,
                                cpu_busy_seconds=0.0,
                                cpu_utilization_ratio=0.0,
                                memory_high_water_gb=0.0,
                                backpressure_count=unit_backpressure[uid] + 1,
                                idle_reasons=("missing_required_gpu",),
                                error=f"Required-GPU tool {req_f.tool_id!r} has no eligible GPU workers.",
                            )
                            _skip_descendants(uid)
                            admitted_any = True
                            continue
                        _record_wait(uid, block_reasons)
                        continue

                    node, decision, using_gpu, degraded, cpus, mem, scratch, req_gpus, eff_scope = selection
                    ready.remove(uid)
                    attempts_used[uid] += 1
                    attempt = attempts_used[uid]
                    lease = HostJobLease(
                        unit_id=uid,
                        tool_id=u.tool_id,
                        phase=u.phase,
                        cpus=cpus,
                        memory_gb=mem,
                        scratch_gb=scratch,
                        gpus=req_gpus,
                        gpu_device_ids=decision.assigned_gpu_devices,
                        transfers=u.transfers,
                        reservation_scope=eff_scope,
                        memory_headroom_fraction=get_tool_requirement(u.tool_id).effective_memory_headroom_fraction,
                    )
                    active_by_worker[node.worker_id].append(lease)

                    # Update high-water marks and observed phase overlaps
                    all_active_leases = [ls for llist in active_by_worker.values() for ls in llist]
                    cur_mem_total = float(sum(ls.memory_gb for ls in all_active_leases))
                    memory_high_water_gb = max(memory_high_water_gb, cur_mem_total)
                    max_concurrent = max(max_concurrent, len(all_active_leases))
                    if len(all_active_leases) >= 2:
                        phases_now = [ls.phase for ls in all_active_leases]
                        for i in range(len(phases_now)):
                            for j in range(i + 1, len(phases_now)):
                                pair = (phases_now[i], phases_now[j]) if phases_now[i] <= phases_now[j] else (phases_now[j], phases_now[i])
                                overlapped_phase_pairs.add(pair)

                    req_spec = get_tool_requirement(u.tool_id)
                    env = build_native_thread_env(
                        cpus,
                        req_gpus,
                        req_spec,
                        gpu_device_ids=decision.assigned_gpu_devices if using_gpu else None,
                        allow_gpu_override=bool(u.allow_gpu_override_reason),
                    )
                    st_dir = (staging_root / f"{uid}.attempt_{attempt}") if staging_root is not None else None
                    ctx = ExecutionContext(
                        unit_id=uid,
                        stage_id=u.stage_id,
                        tool_id=req_spec.tool_id,
                        phase=u.phase,
                        worker_id=node.worker_id,
                        attempt=attempt,
                        allocated_cpus=cpus,
                        allocated_gpus=req_gpus,
                        gpu_device_ids=decision.assigned_gpu_devices,
                        allocated_memory_gb=mem,
                        allocated_scratch_gb=scratch,
                        using_gpu=using_gpu,
                        degraded_from_gpu=degraded,
                        env=env,
                        staging_dir=st_dir,
                    )
                    fut = pool.submit(_execute_unit, u, ctx)
                    active_futures[fut] = (uid, node.worker_id, lease, time.monotonic(), using_gpu, degraded, attempt, st_dir)
                    admitted_any = True

                if admitted_any:
                    stalled_since = None

            # 3. Wait or detect unrecoverable resource stall
            if active_futures:
                stalled_since = None
                wait(active_futures.keys(), timeout=poll_interval_s, return_when=FIRST_COMPLETED)
            elif ready:
                if stalled_since is None:
                    stalled_since = time.monotonic()
                if time.monotonic() - stalled_since >= stall_timeout_s:
                    for uid in list(ready):
                        ready.remove(uid)
                        failed_units.append(uid)
                        u = by_id[uid]
                        req_s, _, _, _, _, _, sc_s = _unit_resources(u)
                        stall_reasons = tuple(dict.fromkeys((*unit_idle_reasons[uid], "resource_stall_timeout")))
                        global_idle_reasons["resource_stall_timeout"] += 1
                        stage_metrics[uid] = StageEfficiencyMetrics(
                            unit_id=uid,
                            stage_id=u.stage_id,
                            tool_id=req_s.tool_id,
                            phase=u.phase,
                            operating_mode=req_s.operating_mode,
                            reservation_scope=sc_s,
                            worker_id=None,
                            status="failed",
                            allocated_cpus=0,
                            allocated_gpus=0,
                            allocated_memory_gb=0,
                            using_gpu=False,
                            degraded_from_gpu=False,
                            attempts=attempts_used[uid],
                            start_s=0.0,
                            end_s=0.0,
                            wall_seconds=0.0,
                            queue_wait_seconds=round(time.monotonic() - ready_since.get(uid, t0), 6),
                            bytes_processed=0,
                            items_processed=0,
                            throughput_mb_per_sec=0.0,
                            throughput_items_per_sec=0.0,
                            estimated_cost_usd=0.0,
                            gpu_busy_seconds=0.0,
                            gpu_utilization_ratio=0.0,
                            cpu_busy_seconds=0.0,
                            cpu_utilization_ratio=0.0,
                            memory_high_water_gb=0.0,
                            backpressure_count=unit_backpressure[uid],
                            idle_reasons=stall_reasons,
                            error=f"Unit {uid!r} blocked by host/cluster pressure for {stall_timeout_s}s.",
                        )
                        _skip_descendants(uid)
                    break
                time.sleep(poll_interval_s)

    total_wall = max(1e-6, time.monotonic() - t0)
    total_cost = sum(
        (_merge_busy_intervals(worker_busy_intervals.get(w.worker_id, ())) / 3600.0) * w.hourly_usd
        for w in workers
    )
    total_gpu_busy = sum(m.gpu_busy_seconds for m in stage_metrics.values())
    total_cpu_busy = sum(m.cpu_busy_seconds for m in stage_metrics.values())
    total_pool_gpus = sum(w.gpus for w in workers)
    total_pool_cpus = sum(w.cpus for w in workers)
    completed_count = sum(1 for m in stage_metrics.values() if m.status == "completed")
    total_mb = sum(m.bytes_processed for m in stage_metrics.values()) / (1024.0 * 1024.0)

    report = RunEfficiencyReport(
        mode="serial_baseline" if serial_baseline else "concurrent",
        ok=(len(failed_units) == 0 and len(skipped_units) == 0),
        wall_seconds=round(total_wall, 6),
        total_cost_usd=round(total_cost, 6),
        throughput_units_per_sec=round(completed_count / total_wall, 4),
        throughput_mb_per_sec=round(total_mb / total_wall, 4) if total_mb > 0 else 0.0,
        gpu_busy_seconds=round(total_gpu_busy, 6),
        gpu_utilization_ratio=(
            round(min(1.0, total_gpu_busy / (total_wall * total_pool_gpus)), 4) if total_pool_gpus > 0 else 0.0
        ),
        cpu_utilization_ratio=(
            round(min(1.0, total_cpu_busy / (total_wall * total_pool_cpus)), 4) if total_pool_cpus > 0 else 0.0
        ),
        memory_high_water_gb=round(memory_high_water_gb, 3),
        max_concurrent_units=max_concurrent,
        overlapped_phases=tuple(sorted(overlapped_phase_pairs)),
        backpressure_events=sum(unit_backpressure.values()),
        idle_reasons=dict(sorted(global_idle_reasons.items())),
        stage_metrics=stage_metrics,
        outputs=outputs,
        output_digests=output_digests,
        failed_units=tuple(failed_units),
        skipped_units=tuple(skipped_units),
    )
    if raise_on_failure and not report.ok:
        first_err = next((m.error for m in stage_metrics.values() if m.error), "Pipeline execution failed")
        raise RuntimeError(first_err)
    return report


def compare_serial_vs_concurrent_parity(
    serial_report: RunEfficiencyReport,
    concurrent_report: RunEfficiencyReport,
) -> ParityComparisonReport:
    """Compare serial baseline and concurrent overlapping outputs, throughput, cost, and utilization."""
    all_keys = tuple(sorted(set(serial_report.output_digests) | set(concurrent_report.output_digests)))
    mismatched: list[str] = []
    missing: list[str] = []
    for k in all_keys:
        if k not in serial_report.output_digests or k not in concurrent_report.output_digests:
            missing.append(k)
        elif serial_report.output_digests[k] != concurrent_report.output_digests[k]:
            mismatched.append(k)

    speedup = serial_report.wall_seconds / max(1e-6, concurrent_report.wall_seconds)
    tp_ratio = (
        concurrent_report.throughput_units_per_sec / serial_report.throughput_units_per_sec
        if serial_report.throughput_units_per_sec > 0
        else 1.0
    )
    return ParityComparisonReport(
        parity_ok=(serial_report.ok and concurrent_report.ok and not mismatched and not missing),
        checked_keys=all_keys,
        mismatched_outputs=tuple(mismatched),
        missing_outputs=tuple(missing),
        speedup_ratio=round(speedup, 4),
        throughput_ratio=round(tp_ratio, 4),
        cost_delta_usd=round(concurrent_report.total_cost_usd - serial_report.total_cost_usd, 6),
        gpu_busy_seconds_serial=serial_report.gpu_busy_seconds,
        gpu_busy_seconds_concurrent=concurrent_report.gpu_busy_seconds,
        memory_high_water_serial_gb=serial_report.memory_high_water_gb,
        memory_high_water_concurrent_gb=concurrent_report.memory_high_water_gb,
    )
