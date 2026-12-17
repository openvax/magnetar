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

"""Friendly Python NGS workflow DSL for ``magnetar`` compiling to ``runplz``.

Combines Snakemake's readability (``sh(...)`` shell blocks + ``Out(...)`` + ``temp(...)``)
with Nextflow / Prefect / Redun Python dataflow (``@task`` + ``@workflow`` with automatic
dependency inference and ``.map(...)`` scatter/gather over variable patient YAML configs)::

    from magnetar.dsl import sh, task, temp, workflow

    @task(tool="parabricks", cpu=16, ram_gb=32, vram_gb=16, out="{sample}.markdup.bam")
    def align_dna(r1, r2, ref):
        return sh(\"\"\"
            pbrun fq2bam --ref {ref} --in-fq {r1} {r2} --out-bam {out}
        \"\"\")

    @task(tool="mutect2", cpu=4, ram_gb=16, retries=2, out=temp("{sample}.mutect2.{chrom}.vcf.gz"))
    def call_mutect2(tumor, normal, ref, chrom):
        return sh(\"\"\"
            gatk Mutect2 -R {ref} -I {tumor} -I {normal} -L {chrom} -O {out}
        \"\"\")

    @task(tool="bcftools-germline", cpu=4, ram_gb=8, out="{sample}.somatic.vcf.gz")
    def merge_vcfs(vcfs):
        return sh(\"\"\"
            bcftools concat -Oz -o {out} {vcfs}
            tabix -p vcf {out}
        \"\"\")

    @workflow
    def somatic_wgs(patient, chroms=("chr1", "chr17")):
        for pair in patient.dna_pairs():
            t_bam = align_dna(pair.tumor.r1, pair.tumor.r2, patient.ref, sample=pair.tumor.id)
            n_bam = align_dna(pair.normal.r1, pair.normal.r2, patient.ref, sample=pair.normal.id)
            shards = call_mutect2.map(
                chrom=chroms, tumor=t_bam, normal=n_bam, ref=patient.ref, sample=pair.tumor.id,
            )
            merge_vcfs(shards, sample=pair.tumor.id)

    # Bind cluster/GPU/mirror details separately via a reusable runtime profile:
    wf = somatic_wgs.compile("colo829.yaml", runtime="unc-slurm.yaml")
    script = wf.render_runplz()
"""

from __future__ import annotations

import inspect
import os
import re
import textwrap
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, overload

from .manifest import AssayInput, PatientManifest, load_patient_manifest
from .registry import TOOL_CONTAINER_IMAGES
from .workflow import (
    BackendRuntimeConfig,
    ResourceProfile,
    StageSpec,
    WorkflowSpec,
    _coerce_runtime,
    _slug_id,
    render_multicontainer_runplz_script,
)

_PLACEHOLDER_RE = re.compile(r"(?<!\$)\{([A-Za-z_][A-Za-z0-9_]*)\}")

_FILE_EXTENSIONS = (
    ".bam",
    ".bai",
    ".cram",
    ".crai",
    ".sam",
    ".vcf",
    ".vcf.gz",
    ".bcf",
    ".fq",
    ".fq.gz",
    ".fastq",
    ".fastq.gz",
    ".fa",
    ".fa.gz",
    ".fasta",
    ".fasta.gz",
    ".fna",
    ".gtf",
    ".gtf.gz",
    ".gff",
    ".gff3",
    ".bed",
    ".bed.gz",
    ".tsv",
    ".tsv.gz",
    ".csv",
    ".csv.gz",
    ".json",
    ".yaml",
    ".yml",
    ".txt",
    ".h5",
    ".h5ad",
    ".mtx",
    ".sif",
)

_TASK_OVERRIDE_KEYS = frozenset({
    "stage_id",
    "after",
    "cpu",
    "ram_gb",
    "vram_gb",
    "gpu",
    "min_gpus",
    "disk_gb",
    "local_nvme_gb",
    "timeout",
    "image",
    "retries",
    "modality",
    "notes",
})


def _format_partial(template: str, ctx: Mapping[str, Any]) -> str:
    return _PLACEHOLDER_RE.sub(
        lambda m: str(ctx[m.group(1)]) if m.group(1) in ctx else m.group(0),
        str(template),
    )


def _looks_like_file_path(value: Any) -> bool:
    if isinstance(value, Path):
        return True
    if not isinstance(value, str):
        return False
    s = value.strip()
    if not s:
        return False
    if "://" in s or s.startswith(("/", "./", "../")) or "/" in s:
        return True
    low = s.lower()
    return any(low.endswith(ext) for ext in _FILE_EXTENSIONS)


@dataclass(frozen=True)
class Out:
    """Declare a task output file template right in a ``@task`` function signature.

    Example::

        @task(tool="mutect2", cpu=4, ram_gb=16)
        def call_mutect2(tumor, ref, chrom, vcf=Out("{sample}.mutect2.{chrom}.vcf.gz")):
            return sh("gatk Mutect2 -R {ref} -I {tumor} -L {chrom} -O {vcf}")
    """

    pattern: str
    is_temp: bool = False

    def __post_init__(self) -> None:
        cleaned = str(self.pattern or "").strip()
        if not cleaned:
            raise ValueError("Out(pattern) requires a non-empty output path template.")
        object.__setattr__(self, "pattern", cleaned)


def temp(out: Out | str) -> Out:
    """Mark a task output as ephemeral (auto-deleted after downstream consumers complete).

    Mirrors Snakemake's ``temp(...)`` wrapper::

        seg_bam = temp(Out("{sample}.segmented.bam"))
    """
    if isinstance(out, Out):
        return Out(out.pattern, is_temp=True)
    return Out(str(out), is_temp=True)


@dataclass(frozen=True)
class ShellCommand:
    """Dedented shell script block returned by a ``@task`` function via :func:`sh`."""

    script: str

    def __post_init__(self) -> None:
        cleaned = textwrap.dedent(str(self.script or "")).strip()
        if not cleaned:
            raise ValueError("sh(...) requires a non-empty shell command string.")
        object.__setattr__(self, "script", cleaned)


def sh(script: str) -> ShellCommand:
    """Declare a readable multi-line shell command block for a ``@task``.

    Placeholders like ``{ref}``, ``{tumor}``, ``{vcf}``, ``{chrom}``, ``{cpus}``, and
    ``{mem_gb}`` are substituted safely with ``shlex.quote`` while Bash variables
    (``${SLURM_CPUS_PER_TASK}``, ``$1``) and ``awk '{print $1}'`` are left untouched.
    """
    return ShellCommand(script)


@dataclass(frozen=True)
class _BoundOutput:
    """Runtime proxy passed to a ``@task`` body for each declared :class:`Out` parameter."""

    name: str
    path: str
    is_temp: bool = False

    def __str__(self) -> str:
        return f"{{{self.name}}}"

    def __fspath__(self) -> str:
        return self.path


@dataclass(frozen=True)
class ArtifactRef:
    """Typed handle to a single output artifact produced by an upstream ``@task``."""

    stage_id: str
    name: str
    path: str
    is_temp: bool = False

    def __str__(self) -> str:
        return self.path

    def __fspath__(self) -> str:
        return self.path


@dataclass(frozen=True)
class ScatteredArtifact:
    """Handle to all shards of one output from a ``task.map(...)`` scatter stage.

    Pass directly into a downstream gather task (e.g. ``merge_vcfs(shards)``) to wire
    the dependency automatically and expand ``{vcfs}`` into the quoted shard file list.
    """

    stage_id: str
    name: str
    pattern: str
    scatter_by: str
    scatter_items: tuple[str, ...]
    is_temp: bool = False

    @property
    def paths(self) -> tuple[str, ...]:
        return tuple(
            _format_partial(self.pattern, {self.scatter_by: item})
            for item in self.scatter_items
        )

    def __len__(self) -> int:
        return len(self.scatter_items)

    def __iter__(self) -> Iterator[ArtifactRef]:
        for path in self.paths:
            yield ArtifactRef(stage_id=self.stage_id, name=self.name, path=path, is_temp=self.is_temp)

    def __str__(self) -> str:
        return " ".join(self.paths)


@dataclass(frozen=True)
class TaskOutputs:
    """Dot-accessible collection of outputs returned by a multi-output ``@task`` call."""

    stage_id: str
    artifacts: dict[str, ArtifactRef | ScatteredArtifact] = field(default_factory=dict)

    def __getattr__(self, key: str) -> ArtifactRef | ScatteredArtifact:
        arts = object.__getattribute__(self, "artifacts")
        if key in arts:
            return arts[key]
        raise AttributeError(f"Task stage {self.stage_id!r} has no output named {key!r}; available: {sorted(arts)}")

    def __getitem__(self, key: str) -> ArtifactRef | ScatteredArtifact:
        return self.artifacts[key]

    def keys(self) -> tuple[str, ...]:
        return tuple(self.artifacts.keys())


@dataclass(frozen=True)
class AssayView:
    """Ergonomic read-only view of one :class:`AssayInput` inside a ``@workflow``."""

    assay: AssayInput

    @property
    def id(self) -> str:
        return self.assay.assay_id

    @property
    def platform(self) -> str:
        return self.assay.platform

    @property
    def assay_type(self) -> str:
        return self.assay.assay_type

    @property
    def role(self) -> str:
        return self.assay.role

    @property
    def site(self) -> str | None:
        return self.assay.site

    @property
    def timepoint(self) -> str | None:
        return self.assay.timepoint

    @property
    def aliquot_id(self) -> str | None:
        return self.assay.aliquot_id

    @property
    def specimen_type(self) -> str | None:
        return self.assay.specimen_type

    @property
    def cancer_type(self) -> str | None:
        return self.assay.cancer_type

    @property
    def tumor_purity(self) -> float | None:
        return self.assay.tumor_purity

    @property
    def r1(self) -> str | None:
        return self.assay.fastq_1

    @property
    def r2(self) -> str | None:
        return self.assay.fastq_2

    @property
    def r(self) -> str | None:
        return self.assay.fastq_1

    @property
    def r1_files(self) -> tuple[str, ...]:
        return self.assay.all_fastq_1

    @property
    def r2_files(self) -> tuple[str, ...]:
        return self.assay.all_fastq_2

    @property
    def bam(self) -> str | None:
        return self.assay.bam

    @property
    def bam_files(self) -> tuple[str, ...]:
        return self.assay.all_bams

    @property
    def ubam(self) -> str | None:
        return self.assay.ubam

    @property
    def ubam_files(self) -> tuple[str, ...]:
        return self.assay.all_ubams

    @property
    def has_ubam(self) -> bool:
        return self.assay.has_ubam

    @property
    def has_cram(self) -> bool:
        return self.assay.has_cram

    @property
    def realign(self) -> bool:
        return self.assay.realign

    @property
    def reference_build(self) -> str | None:
        return self.assay.reference_build

    @property
    def is_long_read(self) -> bool:
        return self.assay.is_long_read

    @property
    def is_single_cell(self) -> bool:
        return self.assay.is_single_cell

    @property
    def is_multi_file(self) -> bool:
        return self.assay.is_multi_file

    @property
    def minimap2_preset(self) -> str:
        return self.assay.minimap2_preset

    @property
    def vdj_dir(self) -> str | None:
        return self.assay.vdj_dir

    @property
    def gex_dir(self) -> str | None:
        return self.assay.gex_dir

    @property
    def chemistry(self) -> str | None:
        return self.assay.chemistry

    @property
    def barcode_whitelist(self) -> str | None:
        return self.assay.barcode_whitelist


@dataclass(frozen=True)
class DnaPairView:
    """Matched tumor (+ optional normal) DNA pair inside a ``@workflow``."""

    modality: str
    tumor: AssayView
    normal: AssayView | None = None

    @property
    def is_long_read(self) -> bool:
        return self.tumor.is_long_read

    @property
    def has_normal(self) -> bool:
        return self.normal is not None


@dataclass(frozen=True)
class PatientContext:
    """Patient-level data accessor passed into every ``@workflow`` function."""

    manifest: PatientManifest
    runtime: BackendRuntimeConfig

    @property
    def id(self) -> str:
        return self.manifest.patient_id

    @property
    def species(self) -> str:
        return self.manifest.species

    @property
    def genome_build(self) -> str:
        return self.manifest.genome_build

    @property
    def cancer_type(self) -> str | None:
        return self.manifest.cancer_type

    @property
    def sex(self) -> str | None:
        return self.manifest.sex

    @property
    def specimen_type(self) -> str:
        return self.manifest.specimen_type

    @property
    def ref(self) -> str:
        return self.manifest.reference_fasta or f"reference/{self.manifest.genome_build}.fa"

    @property
    def gtf(self) -> str:
        return self.manifest.annotation_gtf or f"reference/{self.manifest.genome_build}.gtf"

    @property
    def dbsnp(self) -> str | None:
        return self.manifest.snp_panel_vcf

    @property
    def mhc_alleles(self) -> tuple[str, ...]:
        return self.manifest.existing_mhc_alleles

    @property
    def use_gpu(self) -> bool:
        return self.runtime.use_gpu

    @property
    def gpu_model(self) -> str | None:
        return self.runtime.gpu_model

    def assays(
        self,
        *,
        platform: str | None = None,
        assay_type: str | None = None,
        role: str | None = None,
    ) -> tuple[AssayView, ...]:
        return tuple(
            AssayView(a)
            for a in self.manifest.assays_by(platform=platform, assay_type=assay_type, role=role)
        )

    def dna_pairs(
        self,
        *,
        platform: str | None = None,
        assay_type: str | None = None,
    ) -> tuple[DnaPairView, ...]:
        pairs: list[DnaPairView] = []
        for mod_key, tum, norm in self.manifest.dna_pairs():
            if platform is not None and tum.platform != platform:
                continue
            if assay_type is not None and tum.assay_type != assay_type:
                continue
            pairs.append(DnaPairView(modality=mod_key, tumor=AssayView(tum), normal=AssayView(norm) if norm else None))
        return tuple(pairs)

    @property
    def bulk_rna(self) -> tuple[AssayView, ...]:
        return tuple(AssayView(a) for a in self.manifest.rna_assays() if not a.is_single_cell)

    @property
    def scrna(self) -> tuple[AssayView, ...]:
        return tuple(AssayView(a) for a in self.manifest.rna_assays() if a.is_single_cell)

    def til_pairs(self) -> tuple[tuple[AssayView, AssayView | None], ...]:
        return tuple(
            (AssayView(vdj), AssayView(gex) if gex else None)
            for vdj, gex in self.manifest.til_vdj_gex_pairs()
        )


class _WorkflowBuilder:
    """Active DAG accumulator during ``@workflow.compile(...)`` tracing."""

    def __init__(self, runtime: BackendRuntimeConfig) -> None:
        self.runtime = runtime
        self.stages: list[StageSpec] = []
        self._used_ids: set[str] = set()

    def allocate_stage_id(self, base_name: str, *, explicit: str | None = None, hint: str | None = None) -> str:
        if explicit:
            sid = _slug_id(explicit)
            if sid in self._used_ids:
                raise ValueError(f"Duplicate explicit stage_id {sid!r} in workflow.")
            self._used_ids.add(sid)
            return sid
        candidate = _slug_id(f"{base_name}_{hint}") if hint else _slug_id(base_name)
        if candidate not in self._used_ids:
            self._used_ids.add(candidate)
            return candidate
        idx = 2
        while f"{candidate}_{idx}" in self._used_ids:
            idx += 1
        sid = f"{candidate}_{idx}"
        self._used_ids.add(sid)
        return sid

    def add_stage(self, stage: StageSpec) -> None:
        self.stages.append(stage)


_ACTIVE_BUILDER: ContextVar[_WorkflowBuilder | None] = ContextVar("_magnetar_dsl_builder", default=None)


def _extract_deps_and_classify(
    name: str,
    val: Any,
    *,
    deps: list[str],
    inputs: dict[str, str],
    params: dict[str, str],
    file_lists: dict[str, tuple[str, ...]],
) -> None:
    if val is None:
        return
    if isinstance(val, ArtifactRef):
        deps.append(val.stage_id)
        inputs[name] = val.path
        return
    if isinstance(val, ScatteredArtifact):
        deps.append(val.stage_id)
        paths = val.paths
        file_lists[name] = paths
        inputs[name] = " ".join(paths)
        return
    if isinstance(val, TaskOutputs):
        deps.append(val.stage_id)
        if len(val.artifacts) == 1:
            only = next(iter(val.artifacts.values()))
            _extract_deps_and_classify(name, only, deps=deps, inputs=inputs, params=params, file_lists=file_lists)
            return
        flat: list[str] = []
        for art in val.artifacts.values():
            if isinstance(art, ScatteredArtifact):
                flat.extend(art.paths)
            else:
                flat.append(art.path)
        file_lists[name] = tuple(flat)
        inputs[name] = " ".join(flat)
        return
    if isinstance(val, Sequence) and not isinstance(val, (str, bytes)):
        flat_items: list[str] = []
        has_files = False
        for elem in val:
            if isinstance(elem, ArtifactRef):
                deps.append(elem.stage_id)
                flat_items.append(elem.path)
                has_files = True
            elif isinstance(elem, ScatteredArtifact):
                deps.append(elem.stage_id)
                flat_items.extend(elem.paths)
                has_files = True
            elif isinstance(elem, TaskOutputs):
                deps.append(elem.stage_id)
                for art in elem.artifacts.values():
                    if isinstance(art, ScatteredArtifact):
                        flat_items.extend(art.paths)
                    else:
                        flat_items.append(art.path)
                has_files = True
            elif isinstance(elem, (Path, os.PathLike)):
                flat_items.append(os.fspath(elem))
                has_files = True
            else:
                s = str(elem)
                if _looks_like_file_path(s):
                    has_files = True
                flat_items.append(s)
        if has_files or flat_items:
            file_lists[name] = tuple(flat_items)
            inputs[name] = " ".join(flat_items)
        return
    if _looks_like_file_path(val):
        inputs[name] = os.fspath(val) if isinstance(val, os.PathLike) else str(val)
        return
    params[name] = str(val)


def _resolve_gpu_requirements(
    *,
    vram_gb: int | None,
    gpu_spec: str | bool | None,
    runtime: BackendRuntimeConfig,
) -> tuple[int | None, str | None]:
    """Resolve ``(min_gpu_memory_gb, pinned_gpu_sku)`` from capability hints + runtime profile.

    Declaring ``vram_gb=16`` or ``gpu=True`` / ``gpu="auto"`` avoids pinning a specific GPU SKU
    so ``runplz`` can schedule the cheapest eligible GPU meeting ``min_gpu_memory``.
    """
    if gpu_spec is False:
        return None, None
    # Explicit GPU SKU pin on the task (rare escape hatch)
    if isinstance(gpu_spec, str) and gpu_spec.strip().lower() != "auto":
        return vram_gb, gpu_spec.strip()
    wants_gpu = bool(vram_gb) or gpu_spec is True or (isinstance(gpu_spec, str) and gpu_spec.strip().lower() == "auto")
    if not wants_gpu or not runtime.use_gpu:
        return None, None
    resolved_vram = int(vram_gb) if vram_gb else 16
    return resolved_vram, runtime.gpu_model


def _coerce_out(val: Out | str) -> Out:
    return val if isinstance(val, Out) else Out(str(val))


class Task:
    """A decorated ``@task`` step usable inside ``@workflow`` functions."""

    def __init__(
        self,
        fn: Callable[..., Any],
        *,
        tool: str | None = None,
        out: Out | str | None = None,
        outputs: Mapping[str, Out | str] | None = None,
        cpu: int = 8,
        ram_gb: int = 16,
        vram_gb: int | None = None,
        gpu: str | bool | None = None,
        min_gpus: int = 1,
        disk_gb: int | None = None,
        local_nvme_gb: int | None = None,
        timeout: int = 7200,
        image: str | None = None,
        retries: int = 0,
        modality: str | None = None,
        notes: str = "",
    ) -> None:
        if out is not None and outputs is not None:
            raise ValueError("@task cannot specify both out= and outputs=.")
        self.fn = fn
        fn_name = str(getattr(fn, "__name__", "task"))
        self.__name__ = fn_name
        self.__doc__ = getattr(fn, "__doc__", None)
        self.tool = tool or fn_name
        self.cpu = cpu
        self.ram_gb = ram_gb
        self.vram_gb = vram_gb
        self.gpu = gpu
        self.min_gpus = min_gpus
        self.disk_gb = disk_gb
        self.local_nvme_gb = local_nvme_gb
        self.timeout = timeout
        self.image = image
        self.retries = retries
        self.modality = modality
        self.notes = notes
        self._signature = inspect.signature(fn)
        declared: dict[str, Out] = {}
        if out is not None:
            declared["out"] = _coerce_out(out)
        elif outputs is not None:
            declared = {str(k): _coerce_out(v) for k, v in outputs.items()}
        self._declared_outputs: dict[str, Out] = declared
        self._out_defaults: dict[str, Out] = {
            pname: param.default
            for pname, param in self._signature.parameters.items()
            if isinstance(param.default, Out)
        }
        self._accepts_var_kw = any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in self._signature.parameters.values()
        )

    def _invoke(
        self,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        *,
        scatter_by: str | None = None,
        scatter_items: tuple[str, ...] = (),
    ) -> ArtifactRef | ScatteredArtifact | TaskOutputs:
        builder = _ACTIVE_BUILDER.get()
        if builder is None:
            raise RuntimeError(
                f"@task {self.__name__!r} can only be invoked inside a @workflow during .compile(...)."
            )

        overrides: dict[str, Any] = {}
        call_kwargs: dict[str, Any] = {}
        extra_template_vars: dict[str, Any] = {}
        sig_params = self._signature.parameters

        for k, v in kwargs.items():
            if k in _TASK_OVERRIDE_KEYS and k not in sig_params:
                overrides[k] = v
            elif k in sig_params or self._accepts_var_kw:
                call_kwargs[k] = v
            else:
                # Extra template variable (e.g. sample=pair.tumor.id for Out("{sample}.bam"))
                extra_template_vars[k] = v

        # Bind positional + formal kwargs, supplying placeholder Out objects for output defaults
        bound = self._signature.bind_partial(*args, **call_kwargs)
        bound.apply_defaults()

        # Check all required parameters (other than Out defaults) are bound
        for pname, pspec in sig_params.items():
            if pname not in bound.arguments and pspec.kind not in (
                inspect.Parameter.VAR_POSITIONAL,
                inspect.Parameter.VAR_KEYWORD,
            ):
                raise TypeError(f"@task {self.__name__!r} missing required argument: {pname!r}")

        deps: list[str] = []
        inputs: dict[str, str] = {}
        params: dict[str, str] = {}
        file_lists: dict[str, tuple[str, ...]] = {}
        # Start with outputs declared on @task(out=..., outputs=...)
        out_specs: dict[str, Out] = dict(self._declared_outputs)

        # Explicit ordering dependencies via after=...
        raw_after = overrides.get("after") or ()
        if isinstance(raw_after, (str, ArtifactRef, ScatteredArtifact, TaskOutputs)):
            raw_after = (raw_after,)
        for dep_item in raw_after:
            if isinstance(dep_item, (ArtifactRef, ScatteredArtifact, TaskOutputs)):
                deps.append(dep_item.stage_id)
            else:
                deps.append(str(dep_item))

        # Separate Out parameters from input/param arguments
        for pname, pval in bound.arguments.items():
            if isinstance(pval, Out):
                out_specs[pname] = pval
            elif pname in self._out_defaults and isinstance(pval, str):
                out_specs[pname] = Out(pval, is_temp=self._out_defaults[pname].is_temp)
            elif pname == scatter_by:
                # Scatter variable stays symbolic until shard execution
                continue
            else:
                _extract_deps_and_classify(
                    pname, pval, deps=deps, inputs=inputs, params=params, file_lists=file_lists,
                )

        # Include extra template variables (like sample=...) in params & output formatting
        for ek, ev in extra_template_vars.items():
            if ek == scatter_by:
                continue
            _extract_deps_and_classify(ek, ev, deps=deps, inputs=inputs, params=params, file_lists=file_lists)

        # Format output patterns with all known scalar params (preserving {scatter_by} when scattered!)
        fmt_ctx: dict[str, Any] = {**params}
        resolved_outputs: dict[str, str] = {}
        temp_outputs: list[str] = []
        fn_call_args = dict(bound.arguments)
        for oname, ospec in out_specs.items():
            resolved_path = _format_partial(ospec.pattern, fmt_ctx)
            resolved_outputs[oname] = resolved_path
            if ospec.is_temp:
                temp_outputs.append(resolved_path)
            if oname in sig_params or self._accepts_var_kw:
                fn_call_args[oname] = _BoundOutput(name=oname, path=resolved_path, is_temp=ospec.is_temp)

        if scatter_by is not None and scatter_by in fn_call_args:
            fn_call_args[scatter_by] = f"{{{scatter_by}}}"

        # Call user's @task body to obtain ShellCommand / str / argv tuple
        result = self.fn(**fn_call_args)
        shell_str: str | None = None
        cmd_tuple: tuple[str, ...] = ()
        if isinstance(result, ShellCommand):
            shell_str = result.script
        elif isinstance(result, str):
            shell_str = ShellCommand(result).script
        elif isinstance(result, Sequence):
            cmd_tuple = tuple(str(tok) for tok in result)
        elif result is not None:
            raise TypeError(
                f"@task {self.__name__!r} must return sh('...'), a shell string, or an argv sequence; got {type(result).__name__}."
            )

        # Pick clean, collision-free stage_id (using sample/label/site hint when available)
        hint_raw = (
            extra_template_vars.get("sample")
            or bound.arguments.get("sample")
            or extra_template_vars.get("label")
            or extra_template_vars.get("site")
            or bound.arguments.get("site")
        )
        hint = str(hint_raw) if isinstance(hint_raw, (str, int)) and str(hint_raw).strip() else None
        stage_id = builder.allocate_stage_id(
            self.__name__,
            explicit=overrides.get("stage_id"),
            hint=hint,
        )

        vram_raw = overrides.get("vram_gb", self.vram_gb)
        gpu_raw = overrides.get("gpu", self.gpu)
        resolved_vram, resolved_gpu = _resolve_gpu_requirements(
            vram_gb=int(vram_raw) if vram_raw is not None else None,
            gpu_spec=gpu_raw,
            runtime=builder.runtime,
        )
        image_ref = overrides.get("image") or self.image or TOOL_CONTAINER_IMAGES.get(self.tool, "ubuntu:22.04")
        notes = overrides.get("notes") if overrides.get("notes") is not None else (
            self.notes or (self.__doc__.strip().splitlines()[0] if self.__doc__ else "")
        )

        stage = StageSpec(
            stage_id=stage_id,
            tool=self.tool,
            modality=overrides.get("modality", self.modality),
            container_image=image_ref,
            resources=ResourceProfile(
                min_cpu=int(overrides.get("cpu", self.cpu)),
                min_memory_gb=int(overrides.get("ram_gb", self.ram_gb)),
                min_gpu_memory_gb=resolved_vram,
                gpu=resolved_gpu,
                min_gpus=int(overrides.get("min_gpus", self.min_gpus)),
                min_disk_gb=overrides.get("disk_gb", self.disk_gb),
                local_nvme_gb=overrides.get("local_nvme_gb", self.local_nvme_gb),
                timeout_seconds=int(overrides.get("timeout", self.timeout)),
            ),
            depends_on=tuple(dict.fromkeys(deps)),
            inputs=inputs,
            outputs=resolved_outputs,
            params=params,
            file_lists=file_lists,
            temp_outputs=tuple(temp_outputs),
            scatter_by=scatter_by,
            scatter_items=scatter_items,
            command_template=cmd_tuple,
            shell=shell_str,
            retries=int(overrides.get("retries", self.retries)),
            notes=str(notes or ""),
        )
        builder.add_stage(stage)

        artifacts: dict[str, ArtifactRef | ScatteredArtifact] = {}
        for oname, opath in resolved_outputs.items():
            is_tmp = out_specs[oname].is_temp
            if scatter_by and scatter_items:
                artifacts[oname] = ScatteredArtifact(
                    stage_id=stage_id,
                    name=oname,
                    pattern=opath,
                    scatter_by=scatter_by,
                    scatter_items=scatter_items,
                    is_temp=is_tmp,
                )
            else:
                artifacts[oname] = ArtifactRef(stage_id=stage_id, name=oname, path=opath, is_temp=is_tmp)

        if len(artifacts) == 1:
            return next(iter(artifacts.values()))
        return TaskOutputs(stage_id=stage_id, artifacts=artifacts)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self._invoke(args, kwargs)

    def map(self, *args: Any, scatter_by: str | None = None, **kwargs: Any) -> Any:
        """Scatter this task across a list/tuple of shards (compiles to ``runplz`` ``.map()``).

        Example::

            chr_vcfs = call_mutect2.map(
                chrom=("chr1", "chr17"), tumor=t_bam, normal=n_bam, ref=patient.ref, sample=pair.tumor.id,
            )
        """
        chosen_key = scatter_by
        if chosen_key is None:
            candidates: list[str] = []
            for k, v in kwargs.items():
                if k in _TASK_OVERRIDE_KEYS:
                    continue
                if isinstance(v, Sequence) and not isinstance(v, (str, bytes)):
                    # Skip sequences of upstream artifacts (those are gather inputs, not scatter axes)
                    if v and all(isinstance(el, (ArtifactRef, ScatteredArtifact, TaskOutputs)) for el in v):
                        continue
                    candidates.append(k)
            if len(candidates) == 1:
                chosen_key = candidates[0]
            elif len(candidates) == 0:
                raise ValueError(
                    f"{self.__name__}.map(...) requires a list/tuple keyword argument to scatter over "
                    "(e.g. chrom=['chr1', 'chr17'])."
                )
            else:
                raise ValueError(
                    f"Ambiguous scatter axis in {self.__name__}.map(...) among {candidates}; "
                    "pass scatter_by='<name>' explicitly."
                )

        if chosen_key not in kwargs:
            raise ValueError(f"{self.__name__}.map(..., scatter_by={chosen_key!r}) missing keyword argument {chosen_key!r}.")
        raw_items = kwargs[chosen_key]
        if not isinstance(raw_items, Sequence) or isinstance(raw_items, (str, bytes)) or not raw_items:
            raise ValueError(f"Scatter argument {chosen_key!r} must be a non-empty list or tuple.")
        items = tuple(str(x) for x in raw_items)
        return self._invoke(args, kwargs, scatter_by=chosen_key, scatter_items=items)


@overload
def task(fn: Callable[..., Any]) -> Task: ...


@overload
def task(
    fn: None = None,
    *,
    tool: str | None = None,
    out: Out | str | None = None,
    outputs: Mapping[str, Out | str] | None = None,
    cpu: int = 8,
    ram_gb: int = 16,
    vram_gb: int | None = None,
    gpu: str | bool | None = None,
    min_gpus: int = 1,
    disk_gb: int | None = None,
    local_nvme_gb: int | None = None,
    timeout: int = 7200,
    image: str | None = None,
    retries: int = 0,
    modality: str | None = None,
    notes: str = "",
) -> Callable[[Callable[..., Any]], Task]: ...


def task(
    fn: Callable[..., Any] | None = None,
    *,
    tool: str | None = None,
    out: Out | str | None = None,
    outputs: Mapping[str, Out | str] | None = None,
    cpu: int = 8,
    ram_gb: int = 16,
    vram_gb: int | None = None,
    gpu: str | bool | None = None,
    min_gpus: int = 1,
    disk_gb: int | None = None,
    local_nvme_gb: int | None = None,
    timeout: int = 7200,
    image: str | None = None,
    retries: int = 0,
    modality: str | None = None,
    notes: str = "",
) -> Task | Callable[[Callable[..., Any]], Task]:
    """Decorate a Python function as a containerized NGS ``@task`` step.

    Declare outputs cleanly via ``out="{sample}.bam"`` (single output -> ``{out}``) or
    ``outputs={"bam": "{sample}.bam", "metrics": "{sample}.txt"}`` (multi-output).
    Wrap ephemeral outputs with ``temp(...)`` for automatic cleanup after downstream waves.
    Declare GPU capability with ``vram_gb=16`` (or ``gpu=True``) rather than hardcoding
    a GPU SKU so ``runplz`` can select the cheapest eligible GPU at runtime.
    """

    def _wrap(func: Callable[..., Any]) -> Task:
        return Task(
            func,
            tool=tool,
            out=out,
            outputs=outputs,
            cpu=cpu,
            ram_gb=ram_gb,
            vram_gb=vram_gb,
            gpu=gpu,
            min_gpus=min_gpus,
            disk_gb=disk_gb,
            local_nvme_gb=local_nvme_gb,
            timeout=timeout,
            image=image,
            retries=retries,
            modality=modality,
            notes=notes,
        )

    if fn is not None:
        return _wrap(fn)
    return _wrap


class Workflow:
    """A patient-agnostic ``@workflow`` that compiles dynamically over any OpenVax YAML manifest."""

    def __init__(self, fn: Callable[..., Any], *, name: str | None = None) -> None:
        self.fn = fn
        self.__name__ = str(getattr(fn, "__name__", "workflow"))
        self.__doc__ = getattr(fn, "__doc__", None)
        self.name = name

    def compile(
        self,
        manifest_or_path: PatientManifest | str | Path,
        *,
        output: str | None = None,
        mirror: str | None = None,
        backend: str = "slurm",
        gpu: bool = False,
        gpu_model: str | None = None,
        runtime: BackendRuntimeConfig | str | Path | None = None,
        **workflow_kwargs: Any,
    ) -> WorkflowSpec:
        """Trace this workflow against any patient YAML/JSON manifest into a validated :class:`WorkflowSpec`."""
        manifest = (
            manifest_or_path
            if isinstance(manifest_or_path, PatientManifest)
            else load_patient_manifest(manifest_or_path)
        )
        rt = (
            _coerce_runtime(runtime)
            if runtime is not None
            else BackendRuntimeConfig(backend=backend, mirror=mirror, use_gpu=bool(gpu), gpu_model=gpu_model)
        )
        eff_mirror = mirror if mirror is not None else rt.mirror
        if eff_mirror:
            manifest = manifest.with_mirror(eff_mirror)
        patient = PatientContext(manifest=manifest, runtime=rt)
        builder = _WorkflowBuilder(runtime=rt)
        token = _ACTIVE_BUILDER.set(builder)
        try:
            self.fn(patient, **workflow_kwargs)
        finally:
            _ACTIVE_BUILDER.reset(token)

        if not builder.stages:
            raise ValueError(f"@workflow {self.__name__!r} produced zero stages for patient {manifest.patient_id!r}.")

        wf_name = self.name or f"{_slug_id(self.__name__)}-{_slug_id(manifest.patient_id)}"
        return WorkflowSpec(
            name=wf_name,
            patient_id=manifest.patient_id,
            genome_build=manifest.genome_build,
            output_uri=output or f"./magnetar_out/{manifest.patient_id}",
            stages=tuple(builder.stages),
            runtime=rt,
            metadata={
                "workflow_fn": self.__name__,
                "modalities": list(manifest.modalities()),
                "cancer_type": manifest.cancer_type,
                "specimen_type": manifest.specimen_type,
                "mirror": eff_mirror,
            },
        )

    def render_runplz(
        self,
        manifest_or_path: PatientManifest | str | Path,
        *,
        output: str | None = None,
        mirror: str | None = None,
        backend: str = "slurm",
        gpu: bool = False,
        gpu_model: str | None = None,
        runtime: BackendRuntimeConfig | str | Path | None = None,
        **workflow_kwargs: Any,
    ) -> str:
        """Compile this workflow for a patient manifest and render the ``runplz`` script directly."""
        spec = self.compile(
            manifest_or_path,
            output=output,
            mirror=mirror,
            backend=backend,
            gpu=gpu,
            gpu_model=gpu_model,
            runtime=runtime,
            **workflow_kwargs,
        )
        return render_multicontainer_runplz_script(spec)

    def compile_cohort(
        self,
        manifests: Sequence[PatientManifest | str | Path],
        *,
        output_root: str = "./magnetar_cohort_out",
        mirror: str | None = None,
        backend: str = "slurm",
        gpu: bool = False,
        gpu_model: str | None = None,
        runtime: BackendRuntimeConfig | str | Path | None = None,
        **workflow_kwargs: Any,
    ) -> list[WorkflowSpec]:
        """Compile this workflow across a cohort of variable patient YAML manifests."""
        root_clean = output_root.rstrip("/")
        specs: list[WorkflowSpec] = []
        for item in manifests:
            m = item if isinstance(item, PatientManifest) else load_patient_manifest(item)
            specs.append(
                self.compile(
                    m,
                    output=f"{root_clean}/{m.patient_id}",
                    mirror=mirror,
                    backend=backend,
                    gpu=gpu,
                    gpu_model=gpu_model,
                    runtime=runtime,
                    **workflow_kwargs,
                )
            )
        return specs


@overload
def workflow(fn: Callable[..., Any]) -> Workflow: ...


@overload
def workflow(fn: None = None, *, name: str | None = None) -> Callable[[Callable[..., Any]], Workflow]: ...


def workflow(
    fn: Callable[..., Any] | None = None,
    *,
    name: str | None = None,
) -> Workflow | Callable[[Callable[..., Any]], Workflow]:
    """Decorate a patient-agnostic Python function as a ``magnetar`` :class:`Workflow`."""

    def _wrap(func: Callable[..., Any]) -> Workflow:
        return Workflow(func, name=name)

    if fn is not None:
        return _wrap(fn)
    return _wrap
