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

"""Readable Python NGS workflow DSL compiling to a single backend: ``runplz``.

Provides two ergonomic entrypoints that produce the same validated :class:`WorkflowSpec`:
1. :class:`Pipeline` — a tiny, tailored Python DSL for declaring multi-container NGS stages,
   scatter dimensions, ``temp_outputs`` cleanup, retries, and CPU/RAM/GPU budgets.
2. :func:`compile_manifest_to_workflow` — compiles a 7-modality :class:`PatientManifest`
   directly into a right-sized multi-container DAG.

Compiles strictly to multi-``@app.function`` **``runplz``** scripts targeting **Slurm HPC**
(Apptainer/Singularity), **Modal**, **GCP**, **Colab**, **Brev**, **AWS**, **SSH**, and **local**
with content-hash stage receipts, atomic output staging, and automatic ``temp_outputs`` cleanup.
"""

from __future__ import annotations

import fnmatch
import hashlib
import inspect
import json
import re
import textwrap
from collections import defaultdict, deque
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path
from typing import Any

from . import contracts, expression, handoff, hla, stage_store, tcrsift_bridge
from .dispatch import (
    GcpQuota,
    PlacementTrace,
    dispatch_ready,
    next_ready,
    observe_run,
    quota_release_confirmed,
    stage_resource_request,
)
from .doctor import default_tool_binaries
from .execution import native_environment, thread_budget
from .hmf import (
    HmfBundleManifest,
    HmfComputeBudget,
    HmfOutputManifest,
    HmfResourceBundle,
    HmfSegmentationConfig,
    HmfSpecimenPair,
    HmfToolVersions,
    build_hmf_workflow_stages,
    build_lilac_command,
    resolve_hmf_specimen_pairs,
    validate_hmf_setup,
)
from .io import DataURI, named_run_metadata
from .manifest import AssayInput, PatientManifest, load_patient_manifest
from .preflight import AlignmentHeaderSummary, resolve_manifest_patterns
from .registry import (
    TOOL_CONTAINER_IMAGES,
    TOOL_IMAGE_LAYERS,
    TOOL_RESOURCE_URLS,
    VALID_BACKENDS,
    tool_target,
)
from .tcrsift_bridge import normalize_tcrsift_context
from .yaml_io import dumps_yaml, loads_yaml

WORKFLOW_SPEC_SCHEMA = "magnetar.workflow_spec.v1"
WORKFLOW_SPEC_SCHEMA_VERSION = 1

DEFAULT_HUMAN_CHROMOSOMES: tuple[str, ...] = (
    *(f"chr{i}" for i in range(1, 23)),
    "chrX",
    "chrY",
)

_SLURM_RUNTIMES = ("apptainer", "singularity", "docker")


_COMPILED_EXTRA_BINARIES: dict[str, tuple[str, ...]] = {
    "amber": ("AMBER",),
    "cobalt": ("COBALT",),
    "purple": ("PURPLE",),
    "lilac": ("LILAC",),
    "samtools": ("samtools",),
    "assemble": ("magnetar",),
}


def stage_required_binaries(stage: StageSpec) -> tuple[str, ...]:
    """Derive required executables for a compiled stage from the shared tool-binary map (#210).

    Only checks binaries that the stage's rendered command or shell actually invokes so
    synthetic test stages (e.g. invoking ``python3`` or ``cat``) are unaffected while every
    compiled bioinformatics stage fails before input transfer when its tool binary is missing.
    """
    shared = default_tool_binaries()
    candidates = list(shared.get(stage.tool, ()))
    for extra in _COMPILED_EXTRA_BINARIES.get(stage.tool, ()):
        if extra not in candidates:
            candidates.append(extra)
    body = stage.shell or " ".join(stage.command_template)
    if not body:
        return ()
    required: list[str] = []
    for bin_name in candidates:
        if re.search(r"(?<![\w/.-])" + re.escape(bin_name) + r"(?![\w.-])", body):
            required.append("longcallR|longcallr" if bin_name == "longcallR" else bin_name)
    if stage.stage_id.startswith("qc_alignment_") and "bcftools" in body and "bcftools" not in required:
        required.append("bcftools")
    return tuple(dict.fromkeys(required))


def _render_stage_image(stage: StageSpec) -> str:
    """Render the runplz ``Image`` expression for a stage, attaching curated install layers (#210)."""
    image = f"Image.from_registry({stage.container_image!r})"
    layer = TOOL_IMAGE_LAYERS.get(stage.tool)
    if layer and stage.container_image == TOOL_CONTAINER_IMAGES.get(stage.tool):
        apt_pkgs = layer.get("apt") or ()
        if apt_pkgs:
            image += ".apt_install(" + ", ".join(repr(p) for p in apt_pkgs) + ")"
        pip_pkgs = layer.get("pip") or ()
        if pip_pkgs:
            image += ".pip_install(" + ", ".join(repr(p) for p in pip_pkgs) + ")"
        for cmd in layer.get("run_commands") or ():
            image += f".run_commands({cmd!r})"
    return image


def _build_alignment_qc_stage(
    *,
    stage_id: str,
    modality: str,
    tumor_bam: str,
    normal_bam: str | None,
    ref_fa: str,
    fingerprint_panel_vcf: str | None,
    output_json: str,
    depends_on: tuple[str, ...],
) -> StageSpec:
    """Build a pre-call alignment, coverage, and optional SNP-fingerprint QC stage (#219)."""
    inputs: dict[str, str] = {"tumor_bam": tumor_bam, "ref": ref_fa}
    if normal_bam:
        inputs["normal_bam"] = normal_bam
    has_panel = bool(fingerprint_panel_vcf and normal_bam)
    if has_panel and fingerprint_panel_vcf:
        inputs["fingerprint_panel"] = fingerprint_panel_vcf

    lines = [
        'mkdir -p "$MAGNETAR_SCRATCH_DIR/qc"',
        "samtools quickcheck -v {tumor_bam}",
        "samtools view -H {tumor_bam} > \"$MAGNETAR_SCRATCH_DIR/qc/tumor.hdr\"",
        "samtools flagstat -@ {extra_threads} {tumor_bam} > \"$MAGNETAR_SCRATCH_DIR/qc/tumor.flagstat\"",
        "tum_mapped=$(awk '/ mapped \\(/ && !/primary mapped/ && !/mate mapped/ {print $1; exit}' \"$MAGNETAR_SCRATCH_DIR/qc/tumor.flagstat\")",
        'test "${tum_mapped:-0}" -gt 0',
    ]
    if normal_bam:
        lines.extend([
            "samtools quickcheck -v {normal_bam}",
            "samtools view -H {normal_bam} > \"$MAGNETAR_SCRATCH_DIR/qc/normal.hdr\"",
            "samtools flagstat -@ {extra_threads} {normal_bam} > \"$MAGNETAR_SCRATCH_DIR/qc/normal.flagstat\"",
            "norm_mapped=$(awk '/ mapped \\(/ && !/primary mapped/ && !/mate mapped/ {print $1; exit}' \"$MAGNETAR_SCRATCH_DIR/qc/normal.flagstat\")",
            'test "${norm_mapped:-0}" -gt 0',
            "grep '^@SQ' \"$MAGNETAR_SCRATCH_DIR/qc/tumor.hdr\" | sort > \"$MAGNETAR_SCRATCH_DIR/qc/tumor.sq\"",
            "grep '^@SQ' \"$MAGNETAR_SCRATCH_DIR/qc/normal.hdr\" | sort > \"$MAGNETAR_SCRATCH_DIR/qc/normal.sq\"",
            "test -s \"$MAGNETAR_SCRATCH_DIR/qc/tumor.sq\" && cmp -s \"$MAGNETAR_SCRATCH_DIR/qc/tumor.sq\" \"$MAGNETAR_SCRATCH_DIR/qc/normal.sq\"",
        ])
    if has_panel:
        lines.extend([
            (
                "bcftools mpileup --ignore-RG -f {ref} -R {fingerprint_panel} -Ou {normal_bam} {tumor_bam} "
                '| bcftools call -mv -Ov -o "$MAGNETAR_SCRATCH_DIR/qc/fingerprint.vcf"'
            ),
            (
                "fp_stats=$(awk '!/^#/ && ($7==\"PASS\" || $7==\".\") && $4~/^[ACGT]$/ && $5~/^[ACGT]$/ {"
                "split($9,f,\":\"); gi=0; for(i=1;i<=length(f);i++) if(f[i]==\"GT\") gi=i; if(!gi) next;"
                "split($10,a,\":\"); split($11,b,\":\"); ga=a[gi]; gb=b[gi]; gsub(/\\|/,\"/\",ga); gsub(/\\|/,\"/\",gb);"
                "if(ga~/^[01]\\/[01]$/ && gb~/^[01]\\/[01]$/) {"
                "if(ga==\"1/0\") ga=\"0/1\"; if(gb==\"1/0\") gb=\"0/1\"; shared++; if(ga==gb) match_n++;}"
                "} END {printf \"%d %d\", shared+0, match_n+0}' \"$MAGNETAR_SCRATCH_DIR/qc/fingerprint.vcf\")"
            ),
            "fp_shared=$(echo \"$fp_stats\" | awk '{print $1}')",
            "fp_match=$(echo \"$fp_stats\" | awk '{print $2}')",
            "fp_status=$(awk -v s=\"$fp_shared\" -v m=\"$fp_match\" 'BEGIN {if(s<5) print \"LOW_OVERLAP\"; else if(m/s<0.75) print \"POSSIBLE_SAMPLE_SWAP\"; else if(m/s<0.90) print \"BORDERLINE\"; else print \"MATCH\"}')",
            (
                'printf \'{"status":"ok","alignments":{"tumor":{"mapped_segments":%s},"normal":{"mapped_segments":%s}},"dna_pair":{"shared_snps":%s,"matching_snps":%s,"status":"%s"}}\\n\' '
                '"${tum_mapped:-0}" "${norm_mapped:-0}" "$fp_shared" "$fp_match" "$fp_status" > {qc_json}'
            ),
            'test "$fp_status" != "LOW_OVERLAP" && test "$fp_status" != "POSSIBLE_SAMPLE_SWAP"',
        ])
    elif normal_bam:
        lines.append(
            'printf \'{"status":"ok","alignments":{"tumor":{"mapped_segments":%s},"normal":{"mapped_segments":%s}},"dna_pair":{"status":"not_assessed"}}\\n\' '
            '"${tum_mapped:-0}" "${norm_mapped:-0}" > {qc_json}'
        )
    else:
        lines.append(
            'printf \'{"status":"ok","alignments":{"tumor":{"mapped_segments":%s}},"dna_pair":{"status":"not_assessed"}}\\n\' '
            '"${tum_mapped:-0}" > {qc_json}'
        )

    return StageSpec(
        stage_id=stage_id,
        tool="samtools",
        modality=modality,
        container_image=_container_for("samtools"),
        resources=ResourceProfile(min_cpu=4, min_memory_gb=8, timeout_seconds=3600),
        depends_on=depends_on,
        inputs=inputs,
        outputs={"qc_json": output_json},
        shell="\n".join(lines),
        notes="Pre-call alignment integrity, coverage/mapped-read check, reference compatibility, and SNP fingerprint QC.",
    )


def _slug_id(raw: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_]+", "_", str(raw or "").strip()).strip("_").lower()
    if not cleaned:
        raise ValueError(f"Invalid empty identifier from {raw!r}")
    if cleaned[0].isdigit():
        cleaned = f"s_{cleaned}"
    return cleaned


_VALID_BOTTLENECKS = ("balanced", "cpu_bound", "gpu_bound", "memory_bound", "io_bound", "empirical")


@dataclass(frozen=True)
class ResourceProfile:
    """Capability-based compute budget for one workflow stage.

    Distinguishes hard hardware floors (``min_*``) from soft targets (``desired_*``)
    and soft accelerator preference (``preferred_gpu``) so the scheduler can reason
    across property-equivalent GPUs and machine shapes instead of rigid SKU allowlists.
    """

    min_cpu: int = 8
    min_memory_gb: int = 16
    min_gpu_memory_gb: int | None = None
    gpu: str | None = None
    min_gpus: int = 1
    min_disk_gb: int | None = None
    local_nvme_gb: int | None = None
    timeout_seconds: int = 7200
    desired_cpu: int | None = None
    desired_memory_gb: int | None = None
    desired_gpu_memory_gb: int | None = None
    desired_gpus: int | None = None
    min_total_vram_gb: int | None = None
    min_tensor_cores: int | None = None
    min_tensor_core_gen: int | None = None
    min_gpu_tflops: float | None = None
    min_vcpu_per_gpu: float | None = None
    max_hourly_usd: float | None = None
    preferred_gpu: str | None = None
    bottleneck: str = "balanced"
    accelerator_kind: str | None = None
    accelerator_runtimes: tuple[str, ...] = ()
    accelerator_features: tuple[str, ...] = ()
    min_cuda_cc: tuple[int, int] | None = None
    workload_key: str | None = None
    workload_units: int = 1
    workload_unit: str = "job"

    def __post_init__(self) -> None:
        non_int_fields = {
            "gpu",
            "preferred_gpu",
            "bottleneck",
            "min_gpu_tflops",
            "min_vcpu_per_gpu",
            "max_hourly_usd",
            "accelerator_kind",
            "accelerator_runtimes",
            "accelerator_features",
            "min_cuda_cc",
            "workload_key",
            "workload_unit",
        }
        for key, value in asdict(self).items():
            if key not in non_int_fields and value is not None and type(value) is not int:
                raise ValueError(f"{key} must be an integer")
        if self.gpu is not None and (not isinstance(self.gpu, str) or not self.gpu.strip()):
            raise ValueError("gpu must be a nonempty model name")
        if self.preferred_gpu is not None:
            if not isinstance(self.preferred_gpu, str) or not self.preferred_gpu.strip():
                raise ValueError("preferred_gpu must be a nonempty model name")
            object.__setattr__(self, "preferred_gpu", self.preferred_gpu.strip())
        if self.bottleneck not in _VALID_BOTTLENECKS:
            raise ValueError(f"bottleneck must be one of {_VALID_BOTTLENECKS}; got {self.bottleneck!r}")
        for float_key in ("min_gpu_tflops", "min_vcpu_per_gpu", "max_hourly_usd"):
            fval = getattr(self, float_key)
            if fval is not None:
                if isinstance(fval, bool) or not isinstance(fval, (int, float)) or float(fval) <= 0:
                    raise ValueError(f"{float_key} must be a positive number; got {fval!r}")
                object.__setattr__(self, float_key, float(fval))
        if self.workload_key is not None:
            if not isinstance(self.workload_key, str) or not re.fullmatch(
                r"[A-Za-z0-9][A-Za-z0-9_.:/-]{0,127}", self.workload_key.strip()
            ):
                raise ValueError("workload_key must be a nonempty runplz workload label")
            object.__setattr__(self, "workload_key", self.workload_key.strip())
        if type(self.workload_units) is not int or self.workload_units < 1:
            raise ValueError(f"workload_units must be >= 1; got {self.workload_units!r}")
        if not isinstance(self.workload_unit, str) or not re.fullmatch(
            r"[A-Za-z0-9][A-Za-z0-9_.:/-]{0,63}", self.workload_unit.strip()
        ):
            raise ValueError("workload_unit must be a nonempty runplz unit label")
        object.__setattr__(self, "workload_unit", self.workload_unit.strip())
        if self.accelerator_kind is not None:
            if not isinstance(self.accelerator_kind, str) or not self.accelerator_kind.strip():
                raise ValueError("accelerator_kind must be a nonempty identifier")
            object.__setattr__(self, "accelerator_kind", self.accelerator_kind.strip().lower())
        if not isinstance(self.accelerator_runtimes, (tuple, list)) or any(
            not isinstance(v, str) or not v.strip() for v in self.accelerator_runtimes
        ):
            raise ValueError("accelerator_runtimes must be a tuple/list of nonempty identifiers")
        object.__setattr__(
            self,
            "accelerator_runtimes",
            tuple(dict.fromkeys(v.strip().lower() for v in self.accelerator_runtimes)),
        )
        if not isinstance(self.accelerator_features, (tuple, list)) or any(
            not isinstance(v, str) or not v.strip() for v in self.accelerator_features
        ):
            raise ValueError("accelerator_features must be a tuple/list of nonempty identifiers")
        object.__setattr__(
            self,
            "accelerator_features",
            tuple(dict.fromkeys(v.strip().lower() for v in self.accelerator_features)),
        )
        if self.min_cuda_cc is not None:
            cc = tuple(self.min_cuda_cc) if isinstance(self.min_cuda_cc, (tuple, list)) else None
            if (
                cc is None
                or len(cc) != 2
                or any(type(n) is not int or n < 0 for n in cc)
                or cc[0] < 1
            ):
                raise ValueError("min_cuda_cc must be a (major, minor) tuple of nonnegative ints with major >= 1")
            object.__setattr__(self, "min_cuda_cc", cc)
            if (self.accelerator_kind not in (None, "gpu")) or (
                self.accelerator_runtimes not in ((), ("cuda",))
            ):
                raise ValueError("min_cuda_cc requires a CUDA-only GPU request")
        if self.gpu is not None and self.uses_accelerator_spec:
            raise ValueError("Use capability accelerator fields instead of a named gpu model")
        if self.min_gpus > 1 and not self.uses_accelerator:
            raise ValueError("min_gpus > 1 requires a GPU model, minimum GPU memory, or accelerator capability")
        if isinstance(self.min_cpu, bool) or self.min_cpu < 1:
            raise ValueError(f"min_cpu must be >= 1; got {self.min_cpu!r}")
        if isinstance(self.min_memory_gb, bool) or self.min_memory_gb < 1:
            raise ValueError(f"min_memory_gb must be >= 1; got {self.min_memory_gb!r}")
        for pos_key in (
            "min_gpu_memory_gb",
            "min_gpus",
            "min_disk_gb",
            "local_nvme_gb",
            "desired_cpu",
            "desired_memory_gb",
            "desired_gpu_memory_gb",
            "desired_gpus",
            "min_total_vram_gb",
            "min_tensor_cores",
            "min_tensor_core_gen",
        ):
            pval = getattr(self, pos_key)
            if pval is not None and (isinstance(pval, bool) or pval < 1):
                raise ValueError(f"{pos_key} must be >= 1; got {pval!r}")
        if self.desired_cpu is not None and self.desired_cpu < self.min_cpu:
            raise ValueError("desired_cpu must be >= min_cpu")
        if self.desired_memory_gb is not None and self.desired_memory_gb < self.min_memory_gb:
            raise ValueError("desired_memory_gb must be >= min_memory_gb")
        if (
            self.desired_gpu_memory_gb is not None
            and self.min_gpu_memory_gb is not None
            and self.desired_gpu_memory_gb < self.min_gpu_memory_gb
        ):
            raise ValueError("desired_gpu_memory_gb must be >= min_gpu_memory_gb")
        if self.desired_gpus is not None and self.desired_gpus < self.min_gpus:
            raise ValueError("desired_gpus must be >= min_gpus")
        if isinstance(self.timeout_seconds, bool) or self.timeout_seconds < 60:
            raise ValueError(f"timeout_seconds must be >= 60; got {self.timeout_seconds!r}")

    @property
    def uses_accelerator_spec(self) -> bool:
        return bool(
            self.accelerator_kind is not None
            or self.accelerator_runtimes
            or self.accelerator_features
            or self.min_cuda_cc is not None
        )

    @property
    def uses_accelerator(self) -> bool:
        return bool(
            self.gpu
            or self.min_gpu_memory_gb
            or self.desired_gpu_memory_gb
            or self.min_total_vram_gb
            or self.min_tensor_cores
            or self.min_tensor_core_gen
            or self.min_gpu_tflops
            or self.preferred_gpu
            or self.uses_accelerator_spec
        )

    @property
    def uses_gpu(self) -> bool:
        return bool(self.uses_accelerator and self.accelerator_kind in (None, "gpu"))

    def accelerator_kwargs(self) -> dict[str, Any] | None:
        """Keyword arguments for ``runplz.Accelerator(...)`` when capability selection is enabled."""
        if not self.uses_accelerator_spec:
            return None
        spec: dict[str, Any] = {"kind": self.accelerator_kind or "gpu"}
        if self.accelerator_runtimes:
            spec["runtimes"] = self.accelerator_runtimes
        if self.min_gpu_memory_gb is not None:
            spec["min_memory_gb"] = self.min_gpu_memory_gb
        if self.min_gpus != 1:
            spec["count"] = self.min_gpus
        if self.accelerator_features:
            spec["features"] = self.accelerator_features
        if self.min_cuda_cc is not None:
            spec["min_cuda_cc"] = self.min_cuda_cc
        return spec

    def workload_kwargs(self) -> dict[str, Any] | None:
        """Keyword arguments for ``runplz.Workload(...)`` when empirical tracking is enabled."""
        if self.workload_key is None:
            return None
        spec: dict[str, Any] = {"key": self.workload_key}
        if self.workload_units != 1:
            spec["units"] = self.workload_units
        if self.workload_unit != "job":
            spec["unit"] = self.workload_unit
        return spec

    def runplz_options(self) -> dict[str, Any]:
        """Share exactly the same placement inputs between estimation and execution."""
        args: dict[str, Any] = {
            "min_cpu": self.min_cpu, "min_memory": self.min_memory_gb, "timeout": self.timeout_seconds,
        }
        if self.min_disk_gb:
            args["min_disk"] = self.min_disk_gb
        if self.local_nvme_gb:
            args["local_nvme_gb"] = self.local_nvme_gb
        wl_kw = self.workload_kwargs()
        if wl_kw is not None:
            from runplz import Workload

            args["workload"] = Workload(**wl_kw)
        accel_kw = self.accelerator_kwargs()
        if accel_kw is not None:
            from runplz import Accelerator

            args["accelerator"] = Accelerator(**accel_kw)
            return args
        if self.gpu or not self.uses_gpu:
            args["gpu"] = self.gpu
        if self.min_gpu_memory_gb:
            args["min_gpu_memory"] = self.min_gpu_memory_gb
        if self.min_gpus > 1:
            args["min_gpus"] = self.min_gpus
        return args

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "min_cpu": self.min_cpu,
            "min_memory_gb": self.min_memory_gb,
            "min_gpu_memory_gb": self.min_gpu_memory_gb,
            "gpu": self.gpu,
            "min_gpus": self.min_gpus,
            "min_disk_gb": self.min_disk_gb,
            "local_nvme_gb": self.local_nvme_gb,
            "timeout_seconds": self.timeout_seconds,
        }
        for opt_key in (
            "desired_cpu",
            "desired_memory_gb",
            "desired_gpu_memory_gb",
            "desired_gpus",
            "min_total_vram_gb",
            "min_tensor_cores",
            "min_tensor_core_gen",
            "min_gpu_tflops",
            "min_vcpu_per_gpu",
            "max_hourly_usd",
            "preferred_gpu",
        ):
            val = getattr(self, opt_key)
            if val is not None:
                out[opt_key] = val
        if self.bottleneck != "balanced":
            out["bottleneck"] = self.bottleneck
        if self.accelerator_kind is not None:
            out["accelerator_kind"] = self.accelerator_kind
        if self.accelerator_runtimes:
            out["accelerator_runtimes"] = list(self.accelerator_runtimes)
        if self.accelerator_features:
            out["accelerator_features"] = list(self.accelerator_features)
        if self.min_cuda_cc is not None:
            out["min_cuda_cc"] = list(self.min_cuda_cc)
        if self.workload_key is not None:
            out["workload_key"] = self.workload_key
            if self.workload_units != 1:
                out["workload_units"] = self.workload_units
            if self.workload_unit != "job":
                out["workload_unit"] = self.workload_unit
        return out

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> ResourceProfile:
        unknown = set(payload) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"Unknown resource fields: {sorted(unknown)}")
        data = dict(payload)
        if "accelerator_runtimes" in data and data["accelerator_runtimes"] is not None:
            data["accelerator_runtimes"] = tuple(data["accelerator_runtimes"])
        if "accelerator_features" in data and data["accelerator_features"] is not None:
            data["accelerator_features"] = tuple(data["accelerator_features"])
        if "min_cuda_cc" in data and data["min_cuda_cc"] is not None:
            data["min_cuda_cc"] = tuple(data["min_cuda_cc"])
        return cls(**data)


VALID_ACCELERATION_POLICIES: tuple[str, ...] = ("auto", "gpu", "cpu")
VALID_ACCELERATOR_MODES: tuple[str, ...] = ("cpu", "gpu")


def resolve_stage_acceleration_policy(
    stage_id: str,
    policies: Mapping[str, str] | None,
    *,
    tool: str | None = None,
) -> str:
    """Resolve explicit ``auto`` / ``gpu`` / ``cpu`` policy for a stage from exact ID, glob, or tool name."""
    if not policies:
        return "auto"
    norm_id = _slug_id(stage_id)
    if norm_id in policies:
        val = str(policies[norm_id]).strip().lower()
        if val not in VALID_ACCELERATION_POLICIES:
            raise ValueError(f"Invalid acceleration policy {val!r} for {stage_id!r}; expected one of {VALID_ACCELERATION_POLICIES}")
        return val
    for pat, raw_val in policies.items():
        val = str(raw_val).strip().lower()
        if val not in VALID_ACCELERATION_POLICIES:
            raise ValueError(f"Invalid acceleration policy {val!r} for pattern {pat!r}; expected one of {VALID_ACCELERATION_POLICIES}")
        if fnmatch.fnmatch(norm_id, str(pat)) or (tool and str(pat).strip().lower() == tool.strip().lower()):
            return val
    return "auto"


@dataclass(frozen=True)
class StageImplementation:
    """One concrete CPU or GPU execution implementation for a logical workflow stage."""

    impl_id: str
    tool: str
    container_image: str
    resources: ResourceProfile = field(default_factory=ResourceProfile)
    accelerator_mode: str = "cpu"
    canonical: bool = True
    output_semantics: str = ""
    postprocess_notes: str = ""
    command_template: tuple[str, ...] = field(default_factory=tuple)
    shell: str | None = None
    inputs: dict[str, str] = field(default_factory=dict)
    outputs: dict[str, str] = field(default_factory=dict)
    params: dict[str, str] = field(default_factory=dict)
    estimated_duration_s: float = 600.0
    throughput_gb_per_min: float | None = None
    max_shards: int = 1
    notes: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "impl_id", _slug_id(self.impl_id))
        if not str(self.tool or "").strip():
            raise ValueError("StageImplementation.tool must be non-empty")
        if not str(self.container_image or "").strip():
            raise ValueError(f"Implementation {self.impl_id!r} requires a non-empty container_image.")
        mode = str(self.accelerator_mode or "cpu").strip().lower()
        if mode not in VALID_ACCELERATOR_MODES:
            raise ValueError(f"accelerator_mode must be one of {VALID_ACCELERATOR_MODES}; got {self.accelerator_mode!r}")
        object.__setattr__(self, "accelerator_mode", mode)
        object.__setattr__(self, "command_template", tuple(str(x) for x in self.command_template))
        if self.shell is not None:
            cleaned = textwrap.dedent(str(self.shell)).strip()
            object.__setattr__(self, "shell", cleaned or None)
        object.__setattr__(self, "inputs", {str(k): str(v) for k, v in (self.inputs or {}).items()})
        object.__setattr__(self, "outputs", {str(k): str(v) for k, v in (self.outputs or {}).items()})
        object.__setattr__(self, "params", {str(k): str(v) for k, v in (self.params or {}).items()})
        if isinstance(self.estimated_duration_s, bool) or float(self.estimated_duration_s) <= 0:
            raise ValueError(f"estimated_duration_s must be positive; got {self.estimated_duration_s!r}")
        object.__setattr__(self, "estimated_duration_s", float(self.estimated_duration_s))
        if self.throughput_gb_per_min is not None:
            if isinstance(self.throughput_gb_per_min, bool) or float(self.throughput_gb_per_min) <= 0:
                raise ValueError("throughput_gb_per_min must be positive when set")
            object.__setattr__(self, "throughput_gb_per_min", float(self.throughput_gb_per_min))
        if type(self.max_shards) is not int or self.max_shards < 1:
            raise ValueError(f"max_shards must be >= 1; got {self.max_shards!r}")

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "impl_id": self.impl_id,
            "tool": self.tool,
            "container_image": self.container_image,
            "resources": self.resources.to_dict(),
            "accelerator_mode": self.accelerator_mode,
            "canonical": self.canonical,
            "output_semantics": self.output_semantics,
            "postprocess_notes": self.postprocess_notes,
            "command_template": list(self.command_template),
            "shell": self.shell,
            "inputs": dict(self.inputs),
            "outputs": dict(self.outputs),
            "params": dict(self.params),
            "estimated_duration_s": self.estimated_duration_s,
            "max_shards": self.max_shards,
            "notes": self.notes,
        }
        if self.throughput_gb_per_min is not None:
            out["throughput_gb_per_min"] = self.throughput_gb_per_min
        return out

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> StageImplementation:
        res_raw = payload.get("resources")
        resources = ResourceProfile.from_dict(res_raw) if isinstance(res_raw, Mapping) else ResourceProfile()
        return cls(
            impl_id=str(payload["impl_id"]),
            tool=str(payload["tool"]),
            container_image=str(payload["container_image"]),
            resources=resources,
            accelerator_mode=str(payload.get("accelerator_mode") or "cpu"),
            canonical=bool(payload.get("canonical", True)),
            output_semantics=str(payload.get("output_semantics") or ""),
            postprocess_notes=str(payload.get("postprocess_notes") or ""),
            command_template=tuple(payload.get("command_template") or ()),
            shell=payload.get("shell"),
            inputs=dict(payload.get("inputs") or {}),
            outputs=dict(payload.get("outputs") or {}),
            params=dict(payload.get("params") or {}),
            estimated_duration_s=float(payload.get("estimated_duration_s") or 600.0),
            throughput_gb_per_min=payload.get("throughput_gb_per_min"),
            max_shards=int(payload.get("max_shards") or 1),
            notes=str(payload.get("notes") or ""),
        )


@dataclass(frozen=True)
class StageSpec:
    """One self-contained containerized stage node in a :class:`WorkflowSpec` DAG."""

    stage_id: str
    tool: str
    container_image: str
    resources: ResourceProfile = field(default_factory=ResourceProfile)
    modality: str | None = None
    depends_on: tuple[str, ...] = field(default_factory=tuple)
    inputs: dict[str, str] = field(default_factory=dict)
    outputs: dict[str, str] = field(default_factory=dict)
    temp_outputs: tuple[str, ...] = field(default_factory=tuple)
    scatter_by: str | None = None
    scatter_items: tuple[str, ...] = field(default_factory=tuple)
    command_template: tuple[str, ...] = field(default_factory=tuple)
    shell: str | None = None
    params: dict[str, str] = field(default_factory=dict)
    file_lists: dict[str, tuple[str, ...]] = field(default_factory=dict)
    retries: int = 0
    notes: str = ""
    implementations: tuple[StageImplementation, ...] = field(default_factory=tuple)
    acceleration_policy: str = "auto"
    selected_implementation: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "stage_id", _slug_id(self.stage_id))
        if not str(self.tool or "").strip():
            raise ValueError("StageSpec.tool must be non-empty")
        if not str(self.container_image or "").strip():
            raise ValueError(f"Stage {self.stage_id!r} requires a non-empty container_image.")
        if type(self.retries) is not int or self.retries < 0:
            raise ValueError(f"Stage {self.stage_id!r} retries must be >= 0; got {self.retries!r}")
        object.__setattr__(self, "depends_on", tuple(_slug_id(d) for d in self.depends_on))
        object.__setattr__(self, "temp_outputs", tuple(str(x) for x in self.temp_outputs if str(x).strip()))
        object.__setattr__(self, "scatter_items", tuple(str(x) for x in self.scatter_items))
        if len(set(self.depends_on)) != len(self.depends_on):
            raise ValueError(f"{self.stage_id}: repeated dependency")
        if bool(self.scatter_by) != bool(self.scatter_items) or len(set(self.scatter_items)) != len(self.scatter_items):
            raise ValueError(f"{self.stage_id}: scatter requires a key and unique nonempty items")
        if self.scatter_by and not re.fullmatch(r"[a-zA-Z_][a-zA-Z0-9_]*", self.scatter_by):
            raise ValueError("Invalid scatter variable")
        if any(not item.strip() or "/" in item or item in {".", ".."} for item in self.scatter_items):
            raise ValueError(f"{self.stage_id}: unsafe or empty shard")
        object.__setattr__(self, "command_template", tuple(str(x) for x in self.command_template))
        if self.shell is not None:
            cleaned_shell = textwrap.dedent(str(self.shell)).strip()
            object.__setattr__(self, "shell", cleaned_shell or None)
        object.__setattr__(self, "params", {str(k): str(v) for k, v in (self.params or {}).items()})
        object.__setattr__(
            self,
            "file_lists",
            {str(k): tuple(str(x) for x in vals) for k, vals in (self.file_lists or {}).items()},
        )
        impls = tuple(self.implementations or ())
        if len({impl.impl_id for impl in impls}) != len(impls):
            raise ValueError(f"{self.stage_id}: duplicate implementation IDs")
        object.__setattr__(self, "implementations", impls)
        acc_pol = str(self.acceleration_policy or "auto").strip().lower()
        if acc_pol not in VALID_ACCELERATION_POLICIES:
            raise ValueError(
                f"{self.stage_id}: acceleration_policy must be one of {VALID_ACCELERATION_POLICIES}; got {self.acceleration_policy!r}"
            )
        object.__setattr__(self, "acceleration_policy", acc_pol)

    def with_implementation(self, impl: StageImplementation) -> StageSpec:
        """Return a new StageSpec materialized to ``impl`` while retaining all declared alternatives."""
        merged_inputs = dict(self.inputs)
        merged_inputs.update(impl.inputs)
        merged_outputs = dict(self.outputs)
        merged_outputs.update(impl.outputs)
        merged_params = dict(self.params)
        merged_params.update(impl.params)
        return replace(
            self,
            tool=impl.tool,
            container_image=impl.container_image,
            resources=impl.resources,
            inputs=merged_inputs,
            outputs=merged_outputs,
            params=merged_params,
            command_template=impl.command_template,
            shell=impl.shell,
            notes=impl.notes or self.notes,
            selected_implementation=impl.impl_id,
        )

    @property
    def active_implementation(self) -> StageImplementation | None:
        if not self.implementations:
            return None
        if self.selected_implementation:
            for impl in self.implementations:
                if impl.impl_id == self.selected_implementation:
                    return impl
        for impl in self.implementations:
            if impl.tool == self.tool and impl.resources.uses_gpu == self.resources.uses_gpu:
                return impl
        return self.implementations[0]

    @property
    def target_version(self) -> str | None:
        """The workflow target, if this exact image is known to the current registry."""
        return tool_target(self.tool, self.container_image).target_version

    @property
    def is_scattered(self) -> bool:
        return bool(self.scatter_by and self.scatter_items)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "stage_id": self.stage_id,
            "tool": self.tool,
            "modality": self.modality,
            "container_image": self.container_image,
            "resources": self.resources.to_dict(),
            "depends_on": list(self.depends_on),
            "inputs": dict(self.inputs),
            "outputs": dict(self.outputs),
            "temp_outputs": list(self.temp_outputs),
            "scatter_by": self.scatter_by,
            "scatter_items": list(self.scatter_items),
            "command_template": list(self.command_template),
            "shell": self.shell,
            "params": dict(self.params),
            "file_lists": {k: list(v) for k, v in self.file_lists.items()},
            "retries": self.retries,
            "notes": self.notes,
        }
        if self.implementations:
            out["implementations"] = [impl.to_dict() for impl in self.implementations]
        if self.acceleration_policy != "auto":
            out["acceleration_policy"] = self.acceleration_policy
        if self.selected_implementation is not None:
            out["selected_implementation"] = self.selected_implementation
        return out

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> StageSpec:
        if "resources" in payload and not isinstance(payload["resources"], Mapping):
            raise TypeError("Stage resources must be a mapping")
        res_raw = payload.get("resources")
        resources = ResourceProfile.from_dict(res_raw) if isinstance(res_raw, Mapping) else ResourceProfile()
        raw_fl = payload.get("file_lists")
        fl_map = {str(k): tuple(v) for k, v in raw_fl.items()} if isinstance(raw_fl, Mapping) else {}
        raw_impls = payload.get("implementations") or ()
        impls = tuple(StageImplementation.from_dict(item) for item in raw_impls)
        return cls(
            stage_id=str(payload["stage_id"]),
            tool=str(payload["tool"]),
            modality=payload.get("modality"),
            container_image=str(payload["container_image"]),
            resources=resources,
            depends_on=tuple(payload.get("depends_on") or ()),
            inputs=dict(payload.get("inputs") or {}),
            outputs=dict(payload.get("outputs") or {}),
            temp_outputs=tuple(payload.get("temp_outputs") or ()),
            scatter_by=payload.get("scatter_by"),
            scatter_items=tuple(payload.get("scatter_items") or ()),
            command_template=tuple(payload.get("command_template") or ()),
            shell=payload.get("shell"),
            params=dict(payload.get("params") or {}),
            file_lists=fl_map,
            retries=payload.get("retries", 0),
            notes=str(payload.get("notes") or ""),
            implementations=impls,
            acceleration_policy=str(payload.get("acceleration_policy") or "auto"),
            selected_implementation=payload.get("selected_implementation"),
        )


@dataclass(frozen=True)
class BackendRuntimeConfig:
    """Cluster / cloud execution target profile kept separate from scientific pipeline definitions.

    With ``gpu_model=None``, GPU stages declare a minimum VRAM requirement.
    Each runplz backend chooses an eligible resource according to its own policy.
    """

    backend: str = "slurm"
    mirror: str | None = None
    slurm_partition: str | None = None
    slurm_gpu_partition: str | None = None
    slurm_host: str | None = None
    slurm_runtime: str = "apptainer"
    gcp_project: str | None = None
    gcp_zone: str | None = None
    modal_volume: str | None = None
    shared_fs_root: str | None = None
    s3_endpoint_url: str | None = None
    use_gpu: bool = False
    gpu_model: str | None = None
    max_workers: int = 8
    max_cpus: int | None = None
    max_gpus: int | None = None
    max_memory_gb: int | None = None
    aws_region: str | None = None
    aws_key_name: str | None = None
    ssh_host: str | None = None
    brev_instance: str | None = None
    tool_checks: dict[str, dict[str, Any]] = field(default_factory=dict)
    stage_resources: dict[str, dict[str, Any]] = field(default_factory=dict)
    stage_acceleration: dict[str, str] = field(default_factory=dict)
    scratch_root: str | None = None
    handoff_root: str | None = None
    shared_cache_stages: tuple[str, ...] = ()
    gcp_boot_disk_type: str | None = None
    gcp_network: str | None = None
    gcp_subnet: str | None = None
    gcp_no_address: bool = False
    gcp_iap_tunnel: bool | None = None
    gcp_service_account: str | None = None
    gcp_scopes: str | None = None
    gcp_spot: bool = False
    gcp_fallback_zones: tuple[str, ...] = ()
    gcp_spot_fallback_to_on_demand: bool = False
    gcp_quota_db: str | None = None
    gcp_quota_wait_seconds: int = 300
    handoff_grace_seconds: int | None = None
    handoff_concurrency: int = 2
    use_gds: bool = False
    use_parabricks_callers: bool = False
    personal_normal_refine: bool = False
    pangenome_gfa: str | None = None

    def __post_init__(self) -> None:
        if type(self.use_gds) is not bool:
            raise ValueError("use_gds must be true or false")
        if type(self.use_parabricks_callers) is not bool:
            raise ValueError("use_parabricks_callers must be true or false")
        if type(self.personal_normal_refine) is not bool:
            raise ValueError("personal_normal_refine must be true or false")
        if self.pangenome_gfa is not None:
            pg = str(self.pangenome_gfa).strip()
            object.__setattr__(self, "pangenome_gfa", pg or None)
        if type(self.handoff_concurrency) is not int or self.handoff_concurrency < 1:
            raise ValueError("handoff_concurrency must be a positive integer")
        if self.handoff_grace_seconds is not None and (
            type(self.handoff_grace_seconds) is not int or self.handoff_grace_seconds < 0 or not self.handoff_root
        ):
            raise ValueError("handoff_grace_seconds requires a nonnegative integer and handoff_root")
        if self.gcp_boot_disk_type is not None and (
            not isinstance(self.gcp_boot_disk_type, str) or not re.fullmatch(r"[a-z][a-z0-9-]*", self.gcp_boot_disk_type)
        ):
            raise ValueError("Invalid gcp_boot_disk_type")
        for flag in ("gcp_no_address", "gcp_spot", "gcp_spot_fallback_to_on_demand"):
            if type(getattr(self, flag)) is not bool:
                raise ValueError(f"{flag} must be true or false")
        if self.gcp_iap_tunnel is not None and type(self.gcp_iap_tunnel) is not bool:
            raise ValueError("gcp_iap_tunnel must be true, false, or null")
        if self.gcp_spot_fallback_to_on_demand and not self.gcp_spot:
            raise ValueError("gcp_spot_fallback_to_on_demand requires gcp_spot=True")
        for attr in ("gcp_network", "gcp_subnet", "gcp_service_account", "gcp_scopes"):
            val = getattr(self, attr)
            if val is not None:
                cleaned = str(val).strip()
                object.__setattr__(self, attr, cleaned or None)
        if not isinstance(self.gcp_fallback_zones, (list, tuple)) or not all(
            isinstance(z, str) and z.strip() for z in self.gcp_fallback_zones
        ):
            raise ValueError("gcp_fallback_zones must be a sequence of non-empty GCP zone names")
        object.__setattr__(self, "gcp_fallback_zones", tuple(z.strip() for z in self.gcp_fallback_zones))
        if type(self.use_gpu) is not bool:
            raise ValueError("use_gpu must be true or false")
        if self.max_cpus is not None and (type(self.max_cpus) is not int or self.max_cpus < 1):
            raise ValueError("max_cpus must be positive")
        if self.max_gpus is not None and (type(self.max_gpus) is not int or self.max_gpus < 0):
            raise ValueError("max_gpus must be nonnegative")
        if self.max_memory_gb is not None and (type(self.max_memory_gb) is not int or self.max_memory_gb < 1):
            raise ValueError("max_memory_gb must be a positive integer")
        if not isinstance(self.tool_checks, dict) or not isinstance(self.stage_resources, dict) or not isinstance(self.stage_acceleration, dict):
            raise TypeError("tool_checks, stage_resources, and stage_acceleration must be mappings")
        for tool, contract in self.tool_checks.items():
            contracts.validate_contract(tool, contract)
        for key, overrides in self.stage_resources.items():
            if not isinstance(overrides, dict) or set(overrides) - {f.name for f in fields(ResourceProfile)}:
                raise ValueError(f"{key}: invalid stage resource fields")
        cleaned_accel: dict[str, str] = {}
        for key, raw_mode in self.stage_acceleration.items():
            mode = str(raw_mode).strip().lower()
            if mode not in VALID_ACCELERATION_POLICIES:
                raise ValueError(f"{key}: invalid stage_acceleration {raw_mode!r}; expected one of {VALID_ACCELERATION_POLICIES}")
            cleaned_accel[str(key)] = mode
        object.__setattr__(self, "stage_acceleration", cleaned_accel)
        if self.scratch_root is not None and not Path(self.scratch_root).is_absolute():
            raise ValueError("scratch_root must be an absolute worker filesystem path")
        stages = self.shared_cache_stages
        if not isinstance(stages, (list, tuple)) or not all(isinstance(s, str) and s for s in stages):
            raise ValueError("shared_cache_stages must be a list of stage IDs")
        if stages and not self.scratch_root:
            raise ValueError("Shared cache requires an explicit scratch_root")
        object.__setattr__(self, "shared_cache_stages", tuple(stages))
        if type(self.max_workers) is not int or self.max_workers < 1:
            raise ValueError("max_workers must be a positive integer")
        b = str(self.backend or "slurm").strip().lower()
        if b not in VALID_BACKENDS:
            raise ValueError(f"Unknown backend {self.backend!r}; choose from: {', '.join(VALID_BACKENDS)}")
        if type(self.gcp_quota_wait_seconds) is not int or self.gcp_quota_wait_seconds < 0:
            raise ValueError("gcp_quota_wait_seconds must be a nonnegative integer")
        if self.gcp_quota_db is not None and (
            b != "gcp" or not self.gcp_project or not self.gcp_zone or not self.gcp_boot_disk_type
            or not isinstance(self.gcp_quota_db, str) or not Path(self.gcp_quota_db).is_absolute()
        ):
            raise ValueError("gcp_quota_db requires an absolute local path, GCP project, zone and boot disk type")
        object.__setattr__(self, "backend", b)
        rt = str(self.slurm_runtime or "apptainer").strip().lower()
        if rt not in _SLURM_RUNTIMES:
            raise ValueError(f"Unknown slurm_runtime {self.slurm_runtime!r}; choose from: {', '.join(_SLURM_RUNTIMES)}")
        object.__setattr__(self, "slurm_runtime", rt)
        gm = str(self.gpu_model).strip() if self.gpu_model else None
        object.__setattr__(self, "gpu_model", gm or None)
        mr = str(self.mirror).strip() if self.mirror else None
        object.__setattr__(self, "mirror", mr or None)
        ep = str(self.s3_endpoint_url).strip() if self.s3_endpoint_url else None
        object.__setattr__(self, "s3_endpoint_url", ep or None)

    def gcp_options(self) -> dict[str, Any]:
        raw: dict[str, Any] = {
            "project": self.gcp_project,
            "zone": self.gcp_zone,
            "boot_disk_type": self.gcp_boot_disk_type,
            "network": self.gcp_network,
            "subnet": self.gcp_subnet,
            "service_account": self.gcp_service_account,
            "scopes": self.gcp_scopes,
        }
        out: dict[str, Any] = {name: value for name, value in raw.items() if value}
        if self.gcp_no_address:
            out["no_address"] = True
        if self.gcp_iap_tunnel is not None:
            out["iap_tunnel"] = self.gcp_iap_tunnel
        if self.gcp_spot:
            out["spot"] = True
        if self.gcp_spot_fallback_to_on_demand:
            out["spot_fallback_to_on_demand"] = True
        if self.gcp_fallback_zones:
            out["fallback_zones"] = self.gcp_fallback_zones
        return out

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> BackendRuntimeConfig:
        options = dict(payload)
        endpoint = options.pop("r2_endpoint_url", None)
        if endpoint:
            if options.get("s3_endpoint_url") and options["s3_endpoint_url"] != endpoint:
                raise ValueError("Conflicting S3 and R2 endpoints")
            options["s3_endpoint_url"] = endpoint
        unknown = set(options) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"Unknown runtime profile fields: {sorted(unknown)}")
        return cls(**options)


RuntimeProfile = BackendRuntimeConfig


def load_runtime_profile(path: str | Path) -> BackendRuntimeConfig:
    """Load a reusable cluster/cloud :class:`RuntimeProfile` from a YAML or JSON file."""
    p = Path(path).expanduser().resolve()
    text = p.read_text(encoding="utf-8")
    payload = loads_yaml(text) if p.suffix.lower() in (".yaml", ".yml") else json.loads(text)
    if not isinstance(payload, Mapping):
        raise TypeError(f"Expected YAML/JSON object in runtime profile {p}")
    return BackendRuntimeConfig.from_dict(payload)


def _coerce_runtime(runtime: BackendRuntimeConfig | str | Path | None) -> BackendRuntimeConfig:
    if runtime is None:
        return BackendRuntimeConfig()
    if isinstance(runtime, BackendRuntimeConfig):
        return runtime
    return load_runtime_profile(runtime)


@dataclass(frozen=True)
class WorkflowSpec:
    """Validated multi-stage, multi-container workflow DAG."""

    name: str
    patient_id: str
    genome_build: str = "GRCh38"
    output_uri: str = "./magnetar_out"
    stages: tuple[StageSpec, ...] = field(default_factory=tuple)
    runtime: BackendRuntimeConfig = field(default_factory=BackendRuntimeConfig)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        configured = []
        for stage in self.stages:
            resources = replace(stage.resources, **self.runtime.stage_resources.get(stage.stage_id, {}))
            contract = self.runtime.tool_checks.get(stage.tool, {})
            image = contract.get("image", stage.container_image)
            if self.runtime.max_cpus is not None and resources.min_cpu > self.runtime.max_cpus:
                raise ValueError(f"{stage.stage_id} exceeds max_cpus")
            if resources.uses_gpu and self.runtime.max_gpus is not None and resources.min_gpus > self.runtime.max_gpus:
                raise ValueError(f"{stage.stage_id} exceeds max_gpus")
            limit = self.runtime.max_memory_gb
            if limit is not None and resources.min_memory_gb > (limit >> stage.retries):
                raise ValueError(f"{stage.stage_id} exceeds max_memory_gb including retry escalation")
            configured.append(replace(stage, resources=resources, container_image=image))
        stages_tuple = tuple(configured)
        if not stages_tuple:
            raise ValueError("WorkflowSpec requires at least one StageSpec.")
        object.__setattr__(self, "stages", stages_tuple)

        by_id: dict[str, StageSpec] = {}
        for st in stages_tuple:
            if st.stage_id in by_id:
                raise ValueError(f"Duplicate stage_id {st.stage_id!r} in WorkflowSpec.")
            by_id[st.stage_id] = st
        for st in stages_tuple:
            for dep in st.depends_on:
                if dep not in by_id:
                    raise ValueError(f"Stage {st.stage_id!r} depends on unknown stage {dep!r}.")
        # Validate acyclicity immediately
        _ = self.execution_waves()

    def stage_map(self) -> dict[str, StageSpec]:
        return {st.stage_id: st for st in self.stages}

    def execution_waves(self) -> list[tuple[StageSpec, ...]]:
        """Group DAG stages into parallel topological waves (raises on cycle)."""
        by_id = {st.stage_id: st for st in self.stages}
        in_degree: dict[str, int] = {st.stage_id: len(st.depends_on) for st in self.stages}
        children: dict[str, list[str]] = defaultdict(list)
        for st in self.stages:
            for dep in st.depends_on:
                children[dep].append(st.stage_id)

        ready: deque[str] = deque(st.stage_id for st in self.stages if in_degree[st.stage_id] == 0)
        waves: list[tuple[StageSpec, ...]] = []
        visited = 0
        while ready:
            wave_ids = list(ready)
            ready.clear()
            waves.append(tuple(by_id[sid] for sid in wave_ids))
            visited += len(wave_ids)
            next_wave: list[str] = []
            for sid in wave_ids:
                for child in children[sid]:
                    in_degree[child] -= 1
                    if in_degree[child] == 0:
                        next_wave.append(child)
            ready.extend(next_wave)

        if visited != len(self.stages):
            raise ValueError("WorkflowSpec contains a dependency cycle.")
        return waves

    def tool_report(self) -> list[dict[str, Any]]:
        """Show the exact planned images and unexpanded options without running the workflow."""
        return [
            {
                "stage_id": st.stage_id,
                "tool": st.tool,
                "target_version": self.runtime.tool_checks.get(st.tool, {}).get("version", st.target_version),
                "worker_check": self.runtime.tool_checks.get(st.tool),
                "container_image": st.container_image,
                "command_template": list(st.command_template),
                "shell": st.shell,
                "params": dict(st.params),
                "scatter_by": st.scatter_by,
                "scatter_items": list(st.scatter_items),
            }
            for st in self.stages
        ]

    def render_summary(self) -> str:
        """Render a concise, readable ASCII overview of all waves, containers, and resources."""
        lines = [
            (
                f"Workflow {self.name} (patient={self.patient_id}, build={self.genome_build}, "
                f"backend={self.runtime.backend}, gpu={'on' if self.runtime.use_gpu else 'off'}) -> {self.output_uri}"
            ),
        ]
        if self.metadata.get("run_id"):
            lines.append(f"  Run ID: {self.metadata['run_id']}")
        for idx, wave in enumerate(self.execution_waves(), start=1):
            lines.append(f"  Wave {idx} ({len(wave)} parallel stage{'s' if len(wave) != 1 else ''}):")
            for st in wave:
                if st.resources.uses_accelerator_spec:
                    kind = st.resources.accelerator_kind or "gpu"
                    rt_s = f"[{'|'.join(st.resources.accelerator_runtimes)}]" if st.resources.accelerator_runtimes else ""
                    mem_s = f">={st.resources.min_gpu_memory_gb}G" if st.resources.min_gpu_memory_gb else ""
                    feat_s = f"[{','.join(st.resources.accelerator_features)}]" if st.resources.accelerator_features else ""
                    gpu_s = f", accel={kind}{rt_s}{mem_s}x{st.resources.min_gpus}{feat_s}"
                elif st.resources.gpu:
                    gpu_s = f", gpu={st.resources.gpu}x{st.resources.min_gpus}"
                elif st.resources.min_gpu_memory_gb:
                    gpu_s = f", vram>={st.resources.min_gpu_memory_gb}Gx{st.resources.min_gpus}"
                else:
                    gpu_s = ""
                scat_s = f" [scatter={st.scatter_by}:{len(st.scatter_items)}]" if st.is_scattered else ""
                dep_s = f" <- {', '.join(st.depends_on)}" if st.depends_on else ""
                lines.append(
                    f"    - {st.stage_id:<28s} {st.container_image:<36s} "
                    f"({st.resources.min_cpu}c/{st.resources.min_memory_gb}G{gpu_s}){scat_s}{dep_s}"
                )
        return "\n".join(lines)

    def render_runplz(self) -> str:
        """Compile this workflow DAG into a multi-container ``runplz`` Python script."""
        return render_multicontainer_runplz_script(self)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": WORKFLOW_SPEC_SCHEMA,
            "schema_version": WORKFLOW_SPEC_SCHEMA_VERSION,
            "name": self.name,
            "patient_id": self.patient_id,
            "genome_build": self.genome_build,
            "output_uri": self.output_uri,
            "runtime": self.runtime.to_dict(),
            "stages": [st.to_dict() for st in self.stages],
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> WorkflowSpec:
        if payload.get("schema", WORKFLOW_SPEC_SCHEMA) != WORKFLOW_SPEC_SCHEMA or (
            payload.get("schema_version", WORKFLOW_SPEC_SCHEMA_VERSION) != WORKFLOW_SPEC_SCHEMA_VERSION
        ):
            raise ValueError("Unsupported workflow schema or version")
        if "runtime" in payload and not isinstance(payload["runtime"], Mapping):
            raise TypeError("Workflow runtime must be a mapping")
        raw_stages = payload.get("stages")
        if not isinstance(raw_stages, Sequence) or isinstance(raw_stages, (str, bytes)):
            raise TypeError("WorkflowSpec 'stages' must be a list of stage mappings.")
        rt_raw = payload.get("runtime")
        runtime = BackendRuntimeConfig.from_dict(rt_raw) if isinstance(rt_raw, Mapping) else BackendRuntimeConfig()
        return cls(
            name=str(payload.get("name") or "magnetar-workflow"),
            patient_id=str(payload.get("patient_id") or "patient"),
            genome_build=str(payload.get("genome_build") or "GRCh38"),
            output_uri=str(payload.get("output_uri") or "./magnetar_out"),
            stages=tuple(StageSpec.from_dict(s) for s in raw_stages),
            runtime=runtime,
            metadata=dict(payload.get("metadata") or {}),
        )


def _container_for(tool: str) -> str:
    return TOOL_CONTAINER_IMAGES.get(tool, "ubuntu:22.04")


class Pipeline:
    """Simple, tailored Python DSL for composing multi-container NGS pipelines on ``runplz``.

    Example::

        wf = (
            Pipeline("PT01", output_uri="gs://igi/PT01", backend="slurm", gpu=True)
            .stage("align", tool="parabricks", gpu="L4", ram_gb=32, outputs={"bam": "t.bam"})
            .stage("snv", tool="deepsomatic", after=["align"], gpu="L4", ram_gb=32, outputs={"vcf": "t.vcf.gz"})
            .stage("sv", tool="severus", after=["align"], ram_gb=24, outputs={"sv_vcf": "t.sv.vcf.gz"})
            .build()
        )
    """

    def __init__(
        self,
        patient_id: str,
        *,
        name: str | None = None,
        genome_build: str = "GRCh38",
        output_uri: str = "./magnetar_out",
        backend: str = "slurm",
        gpu: bool = False,
        gpu_model: str | None = None,
        runtime: BackendRuntimeConfig | str | Path | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> None:
        self.patient_id = str(patient_id or "patient").strip()
        self.name = name or f"magnetar-{_slug_id(self.patient_id)}"
        self.genome_build = genome_build
        self.output_uri = output_uri
        self.runtime = _coerce_runtime(runtime) if runtime is not None else BackendRuntimeConfig(
            backend=backend,
            use_gpu=bool(gpu),
            gpu_model=gpu_model,
        )
        self.metadata = dict(metadata or {})
        self._stages: list[StageSpec] = []

    def stage(
        self,
        stage_id: str,
        *,
        tool: str,
        command: Sequence[str] = (),
        shell: str | None = None,
        image: str | None = None,
        after: Sequence[str] = (),
        inputs: Mapping[str, str] | None = None,
        outputs: Mapping[str, str] | None = None,
        params: Mapping[str, str] | None = None,
        file_lists: Mapping[str, Sequence[str]] | None = None,
        temp_outputs: Sequence[str] = (),
        cpu: int = 8,
        ram_gb: int = 16,
        vram_gb: int | None = None,
        gpu: str | None = None,
        min_gpus: int = 1,
        desired_cpu: int | None = None,
        desired_ram_gb: int | None = None,
        desired_vram_gb: int | None = None,
        desired_gpus: int | None = None,
        min_total_vram_gb: int | None = None,
        min_tensor_cores: int | None = None,
        min_tensor_core_gen: int | None = None,
        min_gpu_tflops: float | None = None,
        min_vcpu_per_gpu: float | None = None,
        max_hourly_usd: float | None = None,
        preferred_gpu: str | None = None,
        bottleneck: str = "balanced",
        accelerator_kind: str | None = None,
        accelerator_runtimes: Sequence[str] = (),
        accelerator_features: Sequence[str] = (),
        min_cuda_cc: tuple[int, int] | None = None,
        workload_key: str | None = None,
        workload_units: int = 1,
        workload_unit: str = "job",
        disk_gb: int | None = None,
        local_nvme_gb: int | None = None,
        timeout: int = 7200,
        scatter_by: str | None = None,
        scatter_items: Sequence[str] = (),
        retries: int = 0,
        modality: str | None = None,
        notes: str = "",
    ) -> Pipeline:
        """Append one containerized stage to the pipeline DAG (fluent builder)."""
        if command and shell:
            raise ValueError(f"Stage {stage_id!r} cannot specify both command and shell.")
        self._stages.append(
            StageSpec(
                stage_id=stage_id,
                tool=tool,
                modality=modality,
                container_image=image or _container_for(tool),
                resources=ResourceProfile(
                    min_cpu=cpu,
                    min_memory_gb=ram_gb,
                    min_gpu_memory_gb=vram_gb,
                    gpu=gpu,
                    min_gpus=min_gpus,
                    desired_cpu=desired_cpu,
                    desired_memory_gb=desired_ram_gb,
                    desired_gpu_memory_gb=desired_vram_gb,
                    desired_gpus=desired_gpus,
                    min_total_vram_gb=min_total_vram_gb,
                    min_tensor_cores=min_tensor_cores,
                    min_tensor_core_gen=min_tensor_core_gen,
                    min_gpu_tflops=min_gpu_tflops,
                    min_vcpu_per_gpu=min_vcpu_per_gpu,
                    max_hourly_usd=max_hourly_usd,
                    preferred_gpu=preferred_gpu,
                    bottleneck=bottleneck,
                    accelerator_kind=accelerator_kind,
                    accelerator_runtimes=tuple(accelerator_runtimes),
                    accelerator_features=tuple(accelerator_features),
                    min_cuda_cc=min_cuda_cc,
                    workload_key=workload_key,
                    workload_units=workload_units,
                    workload_unit=workload_unit,
                    min_disk_gb=disk_gb,
                    local_nvme_gb=local_nvme_gb,
                    timeout_seconds=timeout,
                ),
                depends_on=tuple(after),
                inputs=dict(inputs or {}),
                outputs=dict(outputs or {}),
                params=dict(params or {}),
                file_lists={k: tuple(v) for k, v in (file_lists or {}).items()},
                temp_outputs=tuple(temp_outputs),
                scatter_by=scatter_by,
                scatter_items=tuple(scatter_items),
                command_template=tuple(command),
                shell=shell,
                retries=retries,
                notes=notes,
            )
        )
        return self

    def build(self) -> WorkflowSpec:
        """Validate acyclicity/dependencies and return the immutable :class:`WorkflowSpec`."""
        return WorkflowSpec(
            name=self.name,
            patient_id=self.patient_id,
            genome_build=self.genome_build,
            output_uri=self.output_uri,
            stages=tuple(self._stages),
            runtime=self.runtime,
            metadata=self.metadata,
        )

    def render_runplz(self) -> str:
        """Build and render directly to a multi-container ``runplz`` Python script."""
        return render_multicontainer_runplz_script(self.build())


@dataclass(frozen=True)
class PipelineTemplate:
    """Reusable, patient-agnostic scientific pipeline compiled dynamically over variable manifests.

    Keep scientific choices here (e.g. ``include_hifiasm_minisv``, ``scrna_quantifier``, ``vdj_caller``)
    and bind cluster/GPU/mirror details at compile time via ``runtime="hpc-slurm.yaml"`` or a
    :class:`RuntimeProfile`::

        pipeline = PipelineTemplate(include_hifiasm_minisv=True)
        wf = pipeline.compile("patient.yaml", runtime="hpc-slurm.yaml")
    """

    include_hifiasm_minisv: bool = False
    scrna_quantifier: str = "simpleaf"
    vdj_caller: str = "cellranger-vdj"
    include_cellsnp_lite: bool = False
    stage_acceleration: dict[str, str] = field(default_factory=dict)
    # Optional convenience defaults if a caller doesn't pass runtime=... at compile time
    backend: str = "slurm"
    use_gpu: bool = False
    gpu_model: str | None = None
    mirror: str | None = None
    slurm_partition: str | None = None
    slurm_gpu_partition: str | None = None
    slurm_host: str | None = None
    slurm_runtime: str = "apptainer"
    gcp_project: str | None = None
    gcp_zone: str | None = None
    modal_volume: str | None = None
    shared_fs_root: str | None = None

    def runtime_config(self) -> BackendRuntimeConfig:
        return BackendRuntimeConfig(
            backend=self.backend,
            mirror=self.mirror,
            slurm_partition=self.slurm_partition,
            slurm_gpu_partition=self.slurm_gpu_partition,
            slurm_host=self.slurm_host,
            slurm_runtime=self.slurm_runtime,
            gcp_project=self.gcp_project,
            gcp_zone=self.gcp_zone,
            modal_volume=self.modal_volume,
            shared_fs_root=self.shared_fs_root,
            use_gpu=self.use_gpu,
            gpu_model=self.gpu_model,
            stage_acceleration=dict(self.stage_acceleration),
        )

    def compile(
        self,
        manifest_or_path: PatientManifest | str | Path,
        *,
        output: str | None = None,
        mirror: str | None = None,
        runtime: BackendRuntimeConfig | str | Path | None = None,
        allow_realign: bool = False,
    ) -> WorkflowSpec:
        """Compile this reusable pipeline dynamically against any patient YAML/JSON manifest."""
        manifest = (
            manifest_or_path
            if isinstance(manifest_or_path, PatientManifest)
            else load_patient_manifest(manifest_or_path)
        )
        rt = _coerce_runtime(runtime) if runtime is not None else self.runtime_config()
        out_uri = output or f"./magnetar_out/{manifest.patient_id}"
        return compile_manifest_to_workflow(
            manifest,
            output=out_uri,
            runtime=rt,
            include_hifiasm_minisv=self.include_hifiasm_minisv,
            scrna_quantifier=self.scrna_quantifier,
            vdj_caller=self.vdj_caller,
            include_cellsnp_lite=self.include_cellsnp_lite,
            mirror=mirror if mirror is not None else rt.mirror,
            stage_acceleration=self.stage_acceleration or None,
            allow_realign=allow_realign,
        )

    def compile_cohort(
        self,
        manifests: Sequence[PatientManifest | str | Path],
        *,
        output_root: str = "./magnetar_cohort_out",
        mirror: str | None = None,
        runtime: BackendRuntimeConfig | str | Path | None = None,
        allow_realign: bool = False,
    ) -> list[WorkflowSpec]:
        """Compile a variable cohort of patient manifests into one WorkflowSpec per patient."""
        root_clean = output_root.rstrip("/")
        specs: list[WorkflowSpec] = []
        for item in manifests:
            m = item if isinstance(item, PatientManifest) else load_patient_manifest(item)
            specs.append(
                self.compile(
                    m,
                    output=f"{root_clean}/{m.patient_id}",
                    mirror=mirror,
                    runtime=runtime,
                    allow_realign=allow_realign,
                )
            )
        return specs


def _long_read_alignment(assay: AssayInput, stage_id: str, prefix: str, output: str, ref: str, *, rna: bool = False) -> StageSpec:
    """Bind exactly one input sample to one sorted, indexed BAM."""
    key = f"{prefix}_ubam"
    sources = assay.all_bams if assay.realign else assay.all_ubams
    if sources:
        source = "samtools cat {" + key + "} | " if len(sources) > 1 else ""
        tail = "-" if source else "{" + key + "}"
        if assay.realign:
            source += f"samtools reset -O bam,level=0 --no-PG {tail} | "
            tail = "-"
        # Assign the read group explicitly so minimap2 also writes its header.
        source += f"samtools fastq -T MM,ML,Mm,Ml {tail} | "
        reads = "-"
    else:
        key = f"{prefix}_fq"
        sources = assay.all_fastq_1
        if not sources:
            raise ValueError(f"No reads available for {stage_id}")
        source, reads = "", "{" + key + "}"
    flags = (
        "-ax splice:hq -uf -G 500k --secondary=no -K 500M"
        if rna and assay.platform == "pacbio_hifi"
        else "-ax splice --secondary=no -K 500M" if rna
        else f"--secondary=no -r 500,500 -z 400,50 -K 1G -ax {assay.minimap2_preset}"
    )
    name = re.sub(r"[^A-Za-z0-9_.-]", "-", assay.assay_id)
    group = rf"@RG\tID:{name}\tSM:{name}\tPL:{'PACBIO' if assay.platform == 'pacbio_hifi' else 'ONT'}"
    bam_key = f"{prefix}_bam"
    bam = "{" + bam_key + "}"
    index = "{" + bam_key + "_index}"
    return StageSpec(
        stage_id=stage_id,
        tool="minimap2",
        modality=assay.modality_key,
        container_image=_container_for("minimap2"),
        resources=ResourceProfile(min_cpu=16, min_memory_gb=24, timeout_seconds=14400),
        inputs={key: " ".join(sources), "ref": ref},
        file_lists={key: sources},
        outputs={bam_key: output, bam_key + "_index": output + ".bai"},
        shell=(
            f"{source}minimap2 -y -Y --MD --eqx {flags} -R '{group}' -t {{map_threads}} {{ref}} {reads} "
            f"| samtools sort -l 1 -@ {{sort_extra}} -o {bam} -\nsamtools index -@ {{extra_threads}} {bam} {index}"
        ),
        notes="Long-read alignment with sample read group, MM/ML forwarding and explicit BAM index.",
    )


def _build_dual_stage(
    *,
    stage_id: str,
    modality: str | None,
    gpu_impl: StageImplementation,
    cpu_impl: StageImplementation,
    prefer_gpu: bool,
    policy: str = "auto",
    depends_on: tuple[str, ...] = (),
    inputs: Mapping[str, str] | None = None,
    outputs: Mapping[str, str] | None = None,
    file_lists: Mapping[str, tuple[str, ...]] | None = None,
) -> StageSpec:
    """Build a StageSpec carrying both GPU and CPU implementations with explicit override support."""
    use_gpu_now = policy == "gpu" or (policy == "auto" and prefer_gpu)
    chosen = gpu_impl if use_gpu_now else cpu_impl
    merged_inputs = dict(inputs or {})
    merged_inputs.update(chosen.inputs)
    merged_outputs = dict(outputs or {})
    merged_outputs.update(chosen.outputs)
    return StageSpec(
        stage_id=stage_id,
        tool=chosen.tool,
        modality=modality,
        container_image=chosen.container_image,
        resources=chosen.resources,
        depends_on=depends_on,
        inputs=merged_inputs,
        outputs=merged_outputs,
        command_template=chosen.command_template,
        shell=chosen.shell,
        params=dict(chosen.params),
        file_lists=dict(file_lists or {}),
        notes=chosen.notes,
        implementations=(gpu_impl, cpu_impl),
        acceleration_policy=policy,
        selected_implementation=chosen.impl_id,
    )


def dna_alignment_stage(
    assay: AssayInput, stage_id: str, role: str, output: str, ref: str,
    runtime: BackendRuntimeConfig, policy: str = "auto",
) -> StageSpec:
    """Build an independently schedulable alignment for one DNA library.

    Parameters
    ----------
    assay, stage_id, role
        Selected assay, unique stage identifier and tumor or normal role.
    output, ref
        Coordinate-sorted BAM destination and reference genome.
    runtime, policy
        Backend capabilities and acceleration preference.

    Returns
    -------
    StageSpec
        One BAM and its index with all contributing lanes bound.
    """
    long_read = assay.is_long_read
    if long_read and (assay.realign or assay.ubam or len(assay.all_fastq_1) > 1):
        if policy == "gpu":
            raise ValueError(f"{stage_id} requires CPU minimap2 for tag-preserving or multi-file input")
        return _long_read_alignment(assay, stage_id, role, output, ref)
    inputs = {"ref": ref}
    bam_key = f"{role}_bam"
    bam = "{" + bam_key + "}"
    outputs = {bam_key: output, bam_key + "_index": output + ".bai"}
    index = "samtools index -@ {extra_threads} " + bam + " {" + bam_key + "_index}"
    gds = ("--use-gds",) if runtime.use_gds else ()
    prep = ""
    group = re.sub(r"[^A-Za-z0-9_.-]", "-", assay.assay_id)
    rg = rf"@RG\tID:{group}\tSM:{group}\tPL:ILLUMINA"
    file_lists: dict[str, tuple[str, ...]] = {}
    if long_read:
        cpu_stage = _long_read_alignment(assay, stage_id, role, output, ref)
        inputs.update(cpu_stage.inputs)
        file_lists = cpu_stage.file_lists
        cpu_shell = cpu_stage.shell
        tool = "minimap2"
        gpu_command = (
            "pbrun", "minimap2", "--ref", "{ref}", "--in-fq", "{" + role + "_fq}",
            "--preset", assay.minimap2_preset, "--eqx", "--md", "--seeding-chaining-on-gpu", "auto",
            "--num-threads", "{cpus}", "--max-queue-reads", "100000", "--gpusort", *gds, "--out-bam", bam,
        )
    else:
        tool = "bwa-mem2"
        reads = []
        if assay.ubam or assay.realign:
            key = role + "_in"
            sources = assay.all_bams if assay.realign else assay.all_ubams
            file_lists[key] = sources
            inputs[key] = " ".join(sources)
            source = "{" + key + "}"
            if len(sources) > 1:
                prep = f"samtools cat {source} | "
                source = "-"
            if assay.realign:
                prep += f"samtools collate -u -O {source} | "
                source = "-"
            interleaved = prep + f"samtools fastq -F 0x900 -T RG -n {source} | "
            reads = ['"$MAGNETAR_SCRATCH_DIR/r1.fq.gz"', '"$MAGNETAR_SCRATCH_DIR/r2.fq.gz"']
            prep += (
                f"samtools fastq -F 0x900 -T RG -n -1 {reads[0]} -2 {reads[1]} "
                '-s "$MAGNETAR_SCRATCH_DIR/singleton.fq" -0 "$MAGNETAR_SCRATCH_DIR/unpaired.fq" '
                + source
                + '\ntest ! -s "$MAGNETAR_SCRATCH_DIR/singleton.fq" && test ! -s "$MAGNETAR_SCRATCH_DIR/unpaired.fq"\n'
            )
        else:
            if not assay.all_fastq_1 or (assay.all_fastq_2 and len(assay.all_fastq_1) != len(assay.all_fastq_2)):
                raise ValueError(f"Missing or mismatched FASTQ mates for {assay.assay_id}")
            for mate, paths in enumerate((assay.all_fastq_1, assay.all_fastq_2), 1):
                if not paths:
                    continue
                key = f"{role}_r{mate}"
                inputs[key] = " ".join(paths)
                token = "{" + key + "}"
                if len(paths) > 1:
                    file_lists[key] = paths
                    merged = f'"$MAGNETAR_SCRATCH_DIR/r{mate}.fq"'
                    prep += f"gzip -cdf {token} > {merged}\n"
                    token = merged
                reads.append(token)
        cpu_shell = (
            prep + f"bwa-mem2 mem -Y -K 100000000 -R '{rg}' -t {{map_threads}} {{ref}} " + " ".join(reads)
            + " | samtools sort -l 1 -@ {sort_extra} -o " + bam + " -\n" + index
        )
        if assay.ubam or assay.realign:
            cpu_shell = (
                interleaved + "bwa-mem2 mem -Y -K 100000000 -p -C -t {map_threads} {ref} - "
                + "| samtools sort -l 1 -@ {sort_extra} -o " + bam + " -\n" + index
            )
        gpu_command = (
            "pbrun", "fq2bam", "--ref", "{ref}", "--in-fq", *reads,
            "--read-group-sm", group, "--read-group-id-prefix", group,
            "--bwa-options", "-Y -K 100000000", "--fix-mate", *gds, "--out-bam", bam,
        )
    gpu_shell = prep + " ".join("'-Y -K 100000000'" if arg == "-Y -K 100000000" else arg for arg in gpu_command)
    gpu_shell += "\n" + index
    cpu = StageImplementation(
        impl_id="minimap2_cpu" if long_read else "bwa_mem2_cpu", tool=tool, container_image=_container_for(tool),
        resources=ResourceProfile(min_cpu=16, min_memory_gb=32, timeout_seconds=28800),
        accelerator_mode="cpu", canonical=True, shell=cpu_shell,
        output_semantics="Sorted indexed BAM. Short-read CPU alignment does not mark duplicates.",
        estimated_duration_s=1200 if long_read else 2400, throughput_gb_per_min=6.5 if long_read else 3.5,
    )
    gpu = StageImplementation(
        impl_id="parabricks_minimap2" if long_read else "parabricks_fq2bam",
        tool="parabricks", container_image=_container_for("parabricks"),
        resources=ResourceProfile(min_cpu=24 if long_read else 16, min_memory_gb=48 if long_read else 32,
                                  min_gpu_memory_gb=16, gpu=runtime.gpu_model, local_nvme_gb=400, timeout_seconds=14400),
        accelerator_mode="gpu", canonical=True, command_template=gpu_command, shell=gpu_shell,
        output_semantics="Sorted indexed BAM. Parabricks marks duplicates on short reads.",
        estimated_duration_s=480 if long_read else 360, throughput_gb_per_min=16 if long_read else 20,
    )
    return _build_dual_stage(
        stage_id=stage_id, modality=assay.modality_key, cpu_impl=cpu, gpu_impl=gpu,
        prefer_gpu=runtime.use_gpu, policy=policy, inputs=inputs, outputs=outputs, file_lists=file_lists,
    )


def normal_typing_stage(
    normal: AssayInput, alignment: str, reference: str, build: str, dependencies: tuple[str, ...],
) -> StageSpec:
    """Bind normal DNA once for T1K and, on supported HiFi WGS, pb-StarPhase."""
    slug = _slug_id(normal.assay_id)
    directory = f"hla/{slug}"
    outputs = {
        "genotype": f"{directory}/{slug}_normal_dna_genotype.tsv",
        "evidence": f"{directory}/normal.hla_evidence.json",
    }
    independent = normal.platform == "pacbio_hifi" and normal.assay_type == "wgs" and build == "GRCh38"
    if independent:
        outputs["independent"] = f"{directory}/normal.pbstarphase.json"
    return StageSpec(
        stage_id=f"hla_normal_{slug}",
        tool="t1k-dna",
        modality=normal.modality_key,
        container_image=_container_for("t1k-dna"),
        resources=ResourceProfile(min_cpu=8, min_memory_gb=16, timeout_seconds=3600),
        depends_on=dependencies,
        inputs={"normal_bam": alignment, "reference": reference},
        params={"build": build},
        outputs=outputs,
        shell=(
            'python3 "$MAGNETAR_SCRATCH_DIR/hla.py" {normal_bam} {reference} {build} {cpus} '
            '"$MAGNETAR_SCRATCH_DIR" {genotype} {evidence}' + (" {independent}" if independent else "")
        ),
        notes="T1K and pb-StarPhase on the same normal." if independent else "Matched-normal T1K genotyping.",
    )


def single_cell_stages(
    manifest: PatientManifest,
    rna: AssayInput,
    sc_quant: str,
    callers: Sequence[StageSpec],
    *,
    require_cell_genotypes: bool,
) -> tuple[StageSpec, ...]:
    """Plan one Illumina GEX library with only its compatible DNA callers.

    Parameters
    ----------
    manifest, rna
        Reference resources and one paired 10x expression library.
    sc_quant
        Either simpleaf or starsolo.
    callers
        Somatic SNV stages from this specimen only.
    require_cell_genotypes
        Reject missing genotyping inputs when per-cell calls were requested.

    Returns
    -------
    tuple of StageSpec
        Expression stage followed by optional cellsnp-lite genotyping.
    """
    if sc_quant not in ("simpleaf", "starsolo"):
        raise ValueError(f"Unknown GEX quantifier {sc_quant!r}")
    if require_cell_genotypes and sc_quant != "starsolo":
        raise ValueError("Per-cell genotyping requires STARsolo alignment")
    stages: list[StageSpec] = []
    mod_slug = _slug_id(rna.assay_id)
    pairs = zip(rna.all_fastq_1, rna.all_fastq_2, strict=True)
    reads = {f"lane_{idx}_r{n}": mate for idx, pair in enumerate(pairs, 1)
             for n, mate in enumerate(pair, 1)}
    if not reads:
        raise ValueError(f"Missing paired GEX reads for {rna.assay_id}")
    sc_id = f"{sc_quant}_{mod_slug}"
    if sc_quant == "starsolo":
        if not manifest.star_index:
            raise ValueError(f"STARsolo requires manifest.star_index for {rna.assay_id}")
        if not rna.barcode_whitelist:
            raise ValueError(f"STARsolo requires barcode_whitelist for {rna.assay_id}")
        solo_bam = f"{mod_slug}/Aligned.sortedByCoord.out.bam"
        solo_mex = f"{mod_slug}/Solo.out/Gene/filtered"
        stages.append(
            StageSpec(
                stage_id=sc_id, tool="starsolo", modality=rna.modality_key,
                container_image=_container_for("starsolo"),
                resources=ResourceProfile(min_cpu=16, min_memory_gb=36, local_nvme_gb=250, timeout_seconds=10800),
                inputs={**reads, "index": manifest.star_index, "whitelist": rna.barcode_whitelist},
                params={"chemistry": rna.chemistry or "10xv3"},
                outputs={
                    "scrna_bam": solo_bam, "bai": solo_bam + ".bai", "matrix": f"{solo_mex}/matrix.mtx",
                    "barcodes": f"{solo_mex}/barcodes.tsv", "genes": f"{solo_mex}/features.tsv",
                },
                shell=(
                    'python3 "$MAGNETAR_SCRATCH_DIR/single_cell.py" starsolo "$MAGNETAR_SCRATCH_DIR" '
                    '{scrna_bam} {bai} {matrix} {barcodes} {genes} {index} {chemistry} {cpus} {whitelist} '
                    + " ".join("{" + key + "}" for key in reads)
                ),
                notes="Generate a barcoded alignment and filtered 10x count matrix.",
            )
        )
        vcf_in = manifest.existing_vcf
        deps = [sc_id]
        if vcf_in and len(manifest.specimens()) > 1:
            raise ValueError("A patient-wide VCF cannot label cells across multiple specimens")
        if not vcf_in and callers:
            if len(callers) != 1:
                raise ValueError(f"Ambiguous DNA support for {rna.assay_id}. Select one matched VCF.")
            caller = callers[0]
            if caller.is_scattered:
                raise ValueError("Gather the matched somatic VCF before running cellsnp-lite")
            vcf_in = caller.outputs["somatic_vcf"]
            deps.append(caller.stage_id)
        if require_cell_genotypes and not vcf_in:
            raise ValueError(f"cellsnp-lite requires a matched somatic VCF for {rna.assay_id}")
        if vcf_in:
            csnp_id = f"cellsnp_lite_{mod_slug}"
            stages.append(
                StageSpec(
                    stage_id=csnp_id, tool="cellsnp-lite", modality=rna.modality_key,
                    container_image=_container_for("cellsnp-lite"),
                    resources=ResourceProfile(min_cpu=8, min_memory_gb=8, timeout_seconds=7200),
                    depends_on=tuple(deps),
                    inputs={"scrna_bam": solo_bam, "bai": solo_bam + ".bai",
                            "barcodes": f"{solo_mex}/barcodes.tsv", "somatic_vcf": vcf_in},
                    outputs={"cell_vcf": f"{mod_slug}/cellsnp_lite/cellSNP.cells.vcf.gz"},
                    shell=(
                        'python3 "$MAGNETAR_SCRATCH_DIR/single_cell.py" cellsnp-lite "$MAGNETAR_SCRATCH_DIR" '
                        '{scrna_bam} {barcodes} {somatic_vcf} {cpus} {cell_vcf}'
                    ),
                    notes="Genotype filtered cells at loci from the same specimen.",
                )
            )
        return tuple(stages)
    sc_out_dir = f"{mod_slug}/simpleaf_quant"
    stages.append(
        StageSpec(
            stage_id=sc_id,
            tool="simpleaf",
            modality=rna.modality_key,
            container_image=_container_for("simpleaf"),
            resources=ResourceProfile(min_cpu=8, min_memory_gb=8, timeout_seconds=3600),
            inputs={
                **reads, "index": manifest.simpleaf_index or "",
                **({"whitelist": rna.barcode_whitelist} if rna.barcode_whitelist else {}),
            },
            outputs={
                "matrix": f"{sc_out_dir}/matrix.mtx.gz", "genes": f"{sc_out_dir}/features.tsv.gz",
                "barcodes": f"{sc_out_dir}/barcodes.tsv.gz",
            },
            params={"chemistry": rna.chemistry or "10xv3"},
            shell=(
                'python3 "$MAGNETAR_SCRATCH_DIR/single_cell.py" simpleaf "$MAGNETAR_SCRATCH_DIR" '
                '{matrix} {barcodes} {genes} {index} {chemistry} {cpus} '
                + ("{whitelist} " if rna.barcode_whitelist else "'' ")
                + " ".join("{" + key + "}" for key in reads)
            ),
            notes="Rust piscem + alevin-fry 10x scRNA quantification (~4-8 GB RAM).",
        )
    )

    return tuple(stages)


def compile_manifest_to_workflow(
    manifest: PatientManifest | str | Path,
    *,
    output: str = "./magnetar_out",
    run_name: str | None = None,
    runtime: BackendRuntimeConfig | str | Path | None = None,
    scatter_chromosomes: Sequence[str] = DEFAULT_HUMAN_CHROMOSOMES,
    include_hifiasm_minisv: bool = False,
    scrna_quantifier: str = "simpleaf",
    vdj_caller: str = "cellranger-vdj",
    include_cellsnp_lite: bool = False,
    mirror: str | None = None,
    stage_acceleration: Mapping[str, str] | None = None,
    allow_realign: bool = False,
    resolve_patterns: bool = True,
    lister: Any = None,
    hmf_bundle: HmfBundleManifest | HmfResourceBundle | None = None,
    validate_hmf: bool = False,
    hmf_somatic_mode: str = "auto",
    hmf_compute_budget: HmfComputeBudget | None = None,
    hmf_alignment_headers: Mapping[str, AlignmentHeaderSummary] | None = None,
    hmf_sample_identities: Mapping[str, Mapping[str, str]] | None = None,
    use_mutect2_cpu: bool = False,
    pipeline_profile: str = "standard",
    shard_count: int = 6,
) -> WorkflowSpec:
    """Compile a multi-modality :class:`PatientManifest` into a multi-container :class:`WorkflowSpec` DAG.

    Dynamically adapts to variable numbers of sites, timepoints, aliquots, and sequencing
    modalities without hardcoding patient IDs or GPU SKUs:
    - Expands deterministic brace ranges (``L{001..024}``) & globs with R1<->R2 lockstep validation
    - Supports CRAM natively end-to-end across all WGS DNA tools, first-class ``ubam`` with
      ``MM``/``ML`` + ``@RG`` tag preservation, and gated ``realign: true`` (requires ``allow_realign=True``)
    - GPU stages declare minimum VRAM (``min_gpu_memory_gb``) for backend-specific
      selection unless ``runtime.gpu_model`` explicitly pins a card SKU
    - Multicore C++ ``strelka2`` (paired) / ``deepsomatic`` (GPU or tumor-only) on Illumina DNA,
      with chromosome-scattered ``mutect2`` available via ``use_mutect2_cpu=True``
    - Lightweight Rust ``simpleaf`` (~8 GB) or opt-in ``STARsolo`` + ``cellsnp-lite`` for 10x scRNA
    - PacBio Kinnex ``skera`` -> isolated 80 GB ``isoseq`` -> parallel ``pbfusion`` + ``oarfish`` + ``longcallR``
    - Paired 10x V(D)J + GEX TIL / T-cell repertoire pipeline converging into ``tcrsift`` when present
    - Optional truth-set benchmarking when ``truth_somatic_vcf`` / ``truth_sv_vcf`` are provided
    """
    if not isinstance(manifest, PatientManifest):
        manifest = load_patient_manifest(manifest)
    rt = _coerce_runtime(runtime)
    profile_norm = str(pipeline_profile or "standard").strip().lower()
    if profile_norm not in ("standard", "ultra"):
        raise ValueError(f"Unknown pipeline_profile {pipeline_profile!r}; choose 'standard' or 'ultra'.")
    if profile_norm == "ultra":
        from .ultra_dag import UltraDagConfig, build_fused_ultra_workflow

        eff_manifest = manifest.with_mirror(mirror) if mirror else manifest
        return build_fused_ultra_workflow(
            eff_manifest,
            output=output,
            run_name=run_name,
            runtime=rt,
            config=UltraDagConfig(shard_count=int(shard_count)),
            allow_realign=allow_realign,
        )
    merged_stage_accel: dict[str, str] = dict(rt.stage_acceleration)
    if stage_acceleration:
        for k, v in stage_acceleration.items():
            mode = str(v).strip().lower()
            if mode not in VALID_ACCELERATION_POLICIES:
                raise ValueError(f"Invalid stage_acceleration {v!r} for {k!r}; expected one of {VALID_ACCELERATION_POLICIES}")
            merged_stage_accel[str(k)] = mode
    run = named_run_metadata(run_name, sample=manifest.patient_id)
    if run:
        output = f"{str(output).rstrip('/')}/{run['run_id']}"
    eff_mirror = mirror if mirror is not None else rt.mirror
    if eff_mirror:
        manifest = manifest.with_mirror(eff_mirror)
    expanded_counts: dict[str, int] = {}
    if resolve_patterns:
        resolved = resolve_manifest_patterns(manifest, lister=lister)
        manifest = resolved.manifest
        expanded_counts = dict(resolved.expanded_fields)
    for assay in manifest.assays:
        if assay.realign and not allow_realign:
            raise ValueError(
                f"Assay {assay.assay_id!r} requests realignment of existing aligned BAM/CRAM (`realign: true`). "
                "Pass `allow_realign=True` (or `--allow-realign` on the CLI) to explicitly authorize realignment."
            )
        if assay.bam and assay.reference_build and assay.reference_build != manifest.genome_build and not (
            assay.realign and allow_realign
        ):
            raise ValueError(
                f"Assay {assay.assay_id!r} is aligned to {assay.reference_build}, incompatible with manifest build "
                f"{manifest.genome_build}. Set `realign: true` and pass `--allow-realign` to realign."
            )
    sc_quant = str(scrna_quantifier or "simpleaf").strip().lower()
    if sc_quant not in ("simpleaf", "starsolo"):
        raise ValueError(f"Unknown scrna_quantifier {scrna_quantifier!r}; choose 'simpleaf' or 'starsolo'.")
    vdj_tool = str(vdj_caller or "cellranger-vdj").strip().lower()
    if vdj_tool not in ("cellranger-vdj", "trust4"):
        raise ValueError(f"Unknown vdj_caller {vdj_caller!r}; choose 'cellranger-vdj' or 'trust4'.")
    hmf_mode_norm = str(hmf_somatic_mode or "auto").strip().lower()
    if hmf_mode_norm not in ("auto", "with_somatic_vcf", "validated_count_source", "no_small_variant"):
        raise ValueError(
            f"Unknown hmf_somatic_mode {hmf_somatic_mode!r}; "
            "choose 'auto', 'with_somatic_vcf', 'validated_count_source', or 'no_small_variant'."
        )

    stages: list[StageSpec] = []
    leaf_stage_ids: list[str] = []
    snv_sources: dict[str, AssayInput] = {}
    sv_sources: dict[str, AssayInput] = {}
    gex_stage_by_assay_id: dict[str, tuple[str | None, str]] = {}
    chroms = tuple(str(c) for c in scatter_chromosomes if str(c).strip())
    ref_fa = manifest.reference_fasta or f"reference/{manifest.genome_build}.fa"
    gtf = manifest.annotation_gtf or f"reference/{manifest.genome_build}.gtf"
    germline_added_normals: set[str] = set()
    lilac_added_any = False

    # Resolve all eligible matched tumor-normal WGS pairs up front (rejects ambiguous pairs,
    # reference build mismatches, and sample-identity swaps before provisioning).
    hmf_pairs = resolve_hmf_specimen_pairs(
        manifest,
        alignment_headers=hmf_alignment_headers,
        sample_identities=hmf_sample_identities,
        allow_realign=allow_realign,
    )
    hmf_pair_by_tumor_id: dict[str, HmfSpecimenPair] = {p.tumor_assay_id: p for p in hmf_pairs}
    resolved_hmf_bundle: HmfBundleManifest | None = None
    if hmf_bundle is not None:
        resolved_hmf_bundle = (
            hmf_bundle
            if isinstance(hmf_bundle, HmfBundleManifest)
            else HmfBundleManifest(
                tools=HmfToolVersions(resource_bundle_version=hmf_bundle.resource_bundle_version),
                resources=hmf_bundle,
            )
        )
    elif hmf_pairs:
        resolved_hmf_bundle = HmfBundleManifest.default_for_build(
            manifest.genome_build,
            reference_fasta=ref_fa,
        )
    if resolved_hmf_bundle is not None and (validate_hmf or hmf_bundle is not None):
        validate_hmf_setup(
            resolved_hmf_bundle,
            check_files_exist=validate_hmf,
            require_lilac_resources=any(not p.is_long_read for p in hmf_pairs),
            expected_genome_build=manifest.genome_build,
            raise_on_error=True,
        )
    hmf_output_manifests: list[HmfOutputManifest] = []

    # Process WGS before WES so germline/HMF/LILAC attach to whole-genome pairs first
    ordered_dna_pairs = sorted(
        manifest.dna_pairs(),
        key=lambda item: (0 if item[1].assay_type == "wgs" and not item[1].is_long_read else (1 if not item[1].is_long_read else 2)),
    )
    mod_key_counts: dict[str, int] = defaultdict(int)
    for mod_key, _, _ in ordered_dna_pairs:
        mod_key_counts[mod_key] += 1

    typed_normals: set[str] = set()
    for mod_key, tum, norm in ordered_dna_pairs:
        # Disambiguate multi-site / multi-timepoint / multi-replicate tumor assays of the same modality
        mod_slug = _slug_id(f"{mod_key}_{tum.assay_id}") if mod_key_counts[mod_key] > 1 else _slug_id(mod_key)
        alignments = []
        paths = {}
        for role, assay in (("tumor", tum), ("normal", norm)):
            if assay is None:
                continue
            if assay.bam and not assay.realign:
                if len(assay.all_bams) != 1:
                    raise ValueError(f"Merge aligned lanes for {assay.assay_id} or request realignment")
                paths[role] = assay.bam
                continue
            sid = f"align_{mod_slug}" if role == "tumor" else f"align_normal_{mod_slug}"
            kind = "longread" if assay.is_long_read else "markdup"
            paths[role] = f"{mod_slug}/{role}.{kind}.bam"
            policy = resolve_stage_acceleration_policy(
                sid, merged_stage_accel, tool="minimap2" if assay.is_long_read else "parabricks"
            )
            alignments.append(dna_alignment_stage(assay, sid, role, paths[role], ref_fa, rt, policy))
        stages.extend(alignments)
        aln_deps = tuple(stage.stage_id for stage in alignments)
        tum_bam_ref, norm_bam_ref = paths["tumor"], paths.get("normal", "")
        qc_aln_id = f"qc_alignment_{mod_slug}"
        stages.append(
            _build_alignment_qc_stage(
                stage_id=qc_aln_id,
                modality=mod_key,
                tumor_bam=tum_bam_ref,
                normal_bam=norm_bam_ref or None,
                ref_fa=ref_fa,
                fingerprint_panel_vcf=manifest.fingerprint_panel_vcf,
                output_json=f"{mod_slug}/alignment_qc.json",
                depends_on=aln_deps,
            )
        )
        call_deps = (*aln_deps, qc_aln_id)
        if manifest.species == "human" and norm and norm.assay_id not in typed_normals:
            dependencies = tuple(s.stage_id for s in alignments if norm_bam_ref in s.outputs.values())
            typing = normal_typing_stage(norm, norm_bam_ref, ref_fa, manifest.genome_build, dependencies)
            stages.append(typing)
            leaf_stage_ids.append(typing.stage_id)
            typed_normals.add(norm.assay_id)

        if not tum.is_long_read:
            # Somatic SNVs/indels: GPU DeepSomatic vs multicore C++ Strelka2 (or CPU DeepSomatic tumor-only;
            # opt-in chrom-scattered Mutect2 via use_mutect2_cpu=True) with explicit per-stage GPU/CPU override.
            snv_id = f"snv_{mod_slug}"
            snv_pol = resolve_stage_acceleration_policy(snv_id, merged_stage_accel, tool="deepsomatic")
            ds_base = "WES" if tum.assay_type == "wes" else "WGS"
            ds_model = ds_base if norm else f"{ds_base}_TUMOR_ONLY"
            ds_cmd: tuple[str, ...] = (
                "run_deepsomatic",
                f"--model_type={ds_model}",
                "--ref={ref}",
                "--reads_tumor={tumor_bam}",
                *(("--reads_normal={normal_bam}",) if norm else ()),
                "--output_vcf={somatic_vcf}",
                "--num_shards={cpus}",
            )
            if use_mutect2_cpu and norm and snv_pol != "gpu" and not rt.use_gpu:
                stages.append(
                    StageSpec(
                        stage_id=snv_id,
                        tool="mutect2",
                        modality=mod_key,
                        container_image=_container_for("mutect2"),
                        resources=ResourceProfile(min_cpu=4, min_memory_gb=16, timeout_seconds=14400),
                        depends_on=call_deps,
                        inputs={"tumor_bam": tum_bam_ref, "normal_bam": norm_bam_ref, "ref": ref_fa},
                        outputs={"somatic_vcf": f"{mod_slug}/mutect2.{{chromosome}}.vcf.gz"},
                        scatter_by="chromosome",
                        scatter_items=chroms,
                        command_template=(
                            "gatk", "Mutect2", "-R", "{ref}", "-I", "{tumor_bam}", "-L", "{chromosome}",
                            "-O", "{somatic_vcf}",
                        ),
                        acceleration_policy=snv_pol,
                        notes="Opt-in chromosome-scattered GATK Mutect2 avoiding single-threaded WGS CPU bottlenecks.",
                    )
                )
            else:
                pb_ds_mode = "wes" if tum.assay_type == "wes" else "shortread"
                if rt.use_parabricks_callers:
                    pb_ds_illumina_cmd: tuple[str, ...] = (
                        "pbrun",
                        "deepsomatic",
                        "--mode",
                        pb_ds_mode,
                        "--ref",
                        "{ref}",
                        "--in-tumor-bam",
                        "{tumor_bam}",
                        *(("--in-normal-bam", "{normal_bam}") if norm else ()),
                        "--num-threads",
                        "{cpus}",
                        "--out-variants",
                        "{somatic_vcf}",
                    )
                    gpu_snv_impl = StageImplementation(
                        impl_id="parabricks_deepsomatic_gpu",
                        tool="parabricks",
                        container_image=_container_for("parabricks"),
                        resources=ResourceProfile(
                            min_cpu=12,
                            min_memory_gb=32,
                            min_gpu_memory_gb=16,
                            gpu=rt.gpu_model,
                            timeout_seconds=7200,
                        ),
                        accelerator_mode="gpu",
                        canonical=True,
                        output_semantics="Parabricks 4.8 TensorRT 11.3 DeepSomatic calls (identical model & semantics to GPU DeepSomatic).",
                        postprocess_notes=(
                            "If compared or merged with CPU Strelka2 calls, normalize QUAL/GQ/SomaticEVS and tier counts via "
                            "magnetar.consensus; recount paired normal depth before feeding PURPLE."
                        ),
                        outputs={"somatic_vcf": f"{mod_slug}/deepsomatic.somatic.vcf.gz"},
                        command_template=pb_ds_illumina_cmd,
                        estimated_duration_s=360.0 if tum.assay_type == "wgs" else 120.0,
                        max_shards=6 if tum.assay_type == "wgs" else 2,
                        notes=f"NVIDIA Clara Parabricks 4.8 TensorRT DeepSomatic ({ds_model}) somatic SNV/indel calling.",
                    )
                else:
                    gpu_snv_impl = StageImplementation(
                        impl_id="deepsomatic_gpu",
                        tool="deepsomatic",
                        container_image=_container_for("deepsomatic"),
                        resources=ResourceProfile(
                            min_cpu=12,
                            min_memory_gb=32,
                            min_gpu_memory_gb=16,
                            gpu=rt.gpu_model,
                            timeout_seconds=7200,
                        ),
                        accelerator_mode="gpu",
                        canonical=True,
                        output_semantics="DeepSomatic probabilistic QUAL/GQ/VAF somatic calls (single-sample FORMAT without normal AD).",
                        postprocess_notes=(
                            "If compared or merged with CPU Strelka2 calls, normalize QUAL/GQ/SomaticEVS and tier counts via "
                            "magnetar.consensus; recount paired normal depth before feeding PURPLE."
                        ),
                        outputs={"somatic_vcf": f"{mod_slug}/deepsomatic.somatic.vcf.gz"},
                        command_template=ds_cmd,
                        estimated_duration_s=600.0 if tum.assay_type == "wgs" else 180.0,
                        max_shards=6 if tum.assay_type == "wgs" else 2,
                        notes=f"GPU DeepSomatic ({ds_model}) somatic SNV/indel calling.",
                    )
                if not norm:
                    cpu_snv_impl = StageImplementation(
                        impl_id="deepsomatic_cpu",
                        tool="deepsomatic",
                        container_image=_container_for("deepsomatic"),
                        resources=ResourceProfile(min_cpu=12, min_memory_gb=32, timeout_seconds=28800),
                        accelerator_mode="cpu",
                        canonical=True,
                        output_semantics="Canonical DeepSomatic tumor-only somatic calls (identical model & scores to GPU DeepSomatic).",
                        outputs={"somatic_vcf": f"{mod_slug}/deepsomatic.somatic.vcf.gz"},
                        command_template=ds_cmd,
                        estimated_duration_s=3600.0 if tum.assay_type == "wgs" else 900.0,
                        max_shards=6 if tum.assay_type == "wgs" else 2,
                        notes=f"CPU DeepSomatic ({ds_model}) somatic SNV/indel calling.",
                    )
                else:
                    exome_flag = " --exome" if tum.assay_type == "wes" else ""
                    cpu_snv_impl = StageImplementation(
                        impl_id="strelka2_cpu",
                        tool="strelka2",
                        container_image=_container_for("strelka2"),
                        resources=ResourceProfile(min_cpu=16, min_memory_gb=16, timeout_seconds=10800),
                        accelerator_mode="cpu",
                        canonical=False,
                        output_semantics=(
                            "Strelka2 paired tumor/normal QSS/TQSS/SomaticEVS scores (distinct scoring model from DeepSomatic GPU)."
                        ),
                        postprocess_notes=(
                            "Normalize SomaticEVS/QSS/tier-1/2 allele depths via magnetar.consensus when reconciling against "
                            "DeepSomatic GPU outputs; do not treat raw Strelka2 SomaticEVS as equivalent to DeepSomatic QUAL."
                        ),
                        outputs={"somatic_vcf": f"{mod_slug}/strelka2.somatic.vcf.gz"},
                        shell=(
                            f"configureStrelkaSomaticWorkflow.py --tumorBam {{tumor_bam}} --normalBam {{normal_bam}} "
                            f"--referenceFasta {{ref}}{exome_flag} --runDir \"$MAGNETAR_SCRATCH_DIR/strelka2\"\n"
                            "\"$MAGNETAR_SCRATCH_DIR/strelka2/runWorkflow.py\" -m local -j {cpus}\n"
                            "bcftools concat -a -Oz -o {somatic_vcf} "
                            "\"$MAGNETAR_SCRATCH_DIR/strelka2/results/variants/somatic.snvs.vcf.gz\" "
                            "\"$MAGNETAR_SCRATCH_DIR/strelka2/results/variants/somatic.indels.vcf.gz\"\n"
                            "tabix -p vcf {somatic_vcf}"
                        ),
                        estimated_duration_s=1500.0 if tum.assay_type == "wgs" else 360.0,
                        max_shards=1,
                        notes="Multicore C++ Illumina Strelka2 paired somatic SNV/indel calling (zero-Java CPU default).",
                    )
                stages.append(
                    _build_dual_stage(
                        stage_id=snv_id,
                        modality=mod_key,
                        gpu_impl=gpu_snv_impl,
                        cpu_impl=cpu_snv_impl,
                        prefer_gpu=rt.use_gpu,
                        policy=snv_pol,
                        depends_on=call_deps,
                        inputs={"tumor_bam": tum_bam_ref, **({"normal_bam": norm_bam_ref} if norm else {}), "ref": ref_fa},
                    )
                )
            snv_sources[snv_id] = tum
            leaf_stage_ids.append(snv_id)

            # Somatic SVs (Manta)
            sv_id = f"sv_manta_{mod_slug}"
            stages.append(
                StageSpec(
                    stage_id=sv_id,
                    tool="manta",
                    modality=mod_key,
                    container_image=_container_for("manta"),
                    resources=ResourceProfile(min_cpu=16, min_memory_gb=16, timeout_seconds=10800),
                    depends_on=call_deps,
                    inputs={"tumor_bam": tum_bam_ref, **({"normal_bam": norm_bam_ref} if norm else {}), "ref": ref_fa},
                    outputs={"sv_vcf": f"{mod_slug}/manta.somaticSV.vcf.gz"},
                    command_template=("configManta.py", "--tumorBam", "{tumor_bam}", "--referenceFasta", "{ref}"),
                    shell=(
                        'configManta.py --tumorBam {tumor_bam} --referenceFasta {ref} '
                        + ("--normalBam {normal_bam} " if norm else "")
                        + ("--exome " if tum.assay_type == "wes" else "")
                        + '--runDir "$MAGNETAR_SCRATCH_DIR/manta"\n'
                        '"$MAGNETAR_SCRATCH_DIR/manta/runWorkflow.py" -m local -j {cpus}\n'
                        'cp "$MAGNETAR_SCRATCH_DIR/manta/results/variants/'
                        + ("somaticSV" if norm else "tumorSV") + '.vcf.gz" {sv_vcf}\n'
                        'tabix -f -p vcf {sv_vcf}'
                    ),
                    notes="Short-read Manta somatic SV calling (feeds Arriba -d and cross-modality SV merge).",
                )
            )
            sv_sources[sv_id] = tum
            leaf_stage_ids.append(sv_id)

            # Matched germline (once per distinct normal alignment for WGS, or WES if no WGS germline exists)
            if norm and norm.assay_id not in germline_added_normals and (
                tum.assay_type == "wgs" or not germline_added_normals
            ):
                germline_added_normals.add(norm.assay_id)
                germ_id = f"germline_{mod_slug}"
                if rt.use_parabricks_callers:
                    germ_pol = resolve_stage_acceleration_policy(germ_id, merged_stage_accel, tool="deepvariant")
                    gpu_germ_impl = StageImplementation(
                        impl_id="parabricks_deepvariant_gpu",
                        tool="parabricks",
                        container_image=_container_for("parabricks"),
                        resources=ResourceProfile(
                            min_cpu=12,
                            min_memory_gb=32,
                            min_gpu_memory_gb=16,
                            gpu=rt.gpu_model,
                            timeout_seconds=7200,
                        ),
                        accelerator_mode="gpu",
                        canonical=True,
                        output_semantics="Parabricks 4.8 TensorRT 11.3 DeepVariant germline VCF.",
                        command_template=(
                            "pbrun",
                            "deepvariant",
                            "--mode",
                            "shortread",
                            "--ref",
                            "{ref}",
                            "--in-bam",
                            "{normal_bam}",
                            "--out-variants",
                            "{germline_vcf}",
                        ),
                        estimated_duration_s=240.0 if tum.assay_type == "wgs" else 90.0,
                        notes="NVIDIA Clara Parabricks 4.8 TensorRT DeepVariant matched-normal germline calling.",
                    )
                    cpu_germ_impl = StageImplementation(
                        impl_id="bcftools_germline_cpu",
                        tool="bcftools-germline",
                        container_image=_container_for("bcftools-germline"),
                        resources=ResourceProfile(min_cpu=8, min_memory_gb=16, timeout_seconds=10800),
                        accelerator_mode="cpu",
                        canonical=False,
                        output_semantics="bcftools mpileup/call matched-normal germline VCF.",
                        shell="bcftools mpileup -Ou -f {ref} {normal_bam} | bcftools call -mv -Oz -o {germline_vcf}",
                        estimated_duration_s=1800.0,
                        notes="Matched-normal germline calling for Isovar cis-phasing.",
                    )
                    stages.append(
                        _build_dual_stage(
                            stage_id=germ_id,
                            modality=mod_key,
                            gpu_impl=gpu_germ_impl,
                            cpu_impl=cpu_germ_impl,
                            prefer_gpu=rt.use_gpu,
                            policy=germ_pol,
                            depends_on=aln_deps,
                            inputs={"normal_bam": norm_bam_ref, "ref": ref_fa},
                            outputs={"germline_vcf": f"{mod_slug}/germline.vcf.gz"},
                        )
                    )
                else:
                    stages.append(
                        StageSpec(
                            stage_id=germ_id,
                            tool="bcftools-germline",
                            modality=mod_key,
                            container_image=_container_for("bcftools-germline"),
                            resources=ResourceProfile(min_cpu=8, min_memory_gb=16, timeout_seconds=10800),
                            depends_on=aln_deps,
                            inputs={"normal_bam": norm_bam_ref, "ref": ref_fa},
                            outputs={"germline_vcf": f"{mod_slug}/germline.vcf.gz"},
                            shell="bcftools mpileup -Ou -f {ref} {normal_bam} | bcftools call -mv -Oz -o {germline_vcf}",
                            notes="Matched-normal germline calling for Isovar cis-phasing.",
                        )
                    )
                leaf_stage_ids.append(germ_id)

            # Specimen-scoped concurrent AMBER + COBALT -> barrier PURPLE -> LILAC
            if tum.assay_id in hmf_pair_by_tumor_id and resolved_hmf_bundle is not None:
                hmf_pair = replace(
                    hmf_pair_by_tumor_id[tum.assay_id],
                    stage_slug=mod_slug,
                    tumor_alignment=tum_bam_ref,
                    normal_alignment=norm_bam_ref,
                )
                if hmf_mode_norm == "auto":
                    # Mutect2 emits paired tumor+normal AD/DP; GPU DeepSomatic single-sample VCF lacks normal depth.
                    eff_somatic_mode = "no_small_variant" if rt.use_gpu else "with_somatic_vcf"
                else:
                    eff_somatic_mode = hmf_mode_norm
                somatic_vcf_ref = (
                    None
                    if eff_somatic_mode == "no_small_variant"
                    else (
                        f"{mod_slug}/deepsomatic.somatic.vcf.gz"
                        if rt.use_gpu
                        else (
                            f"{mod_slug}/mutect2.somatic.vcf.gz"
                            if use_mutect2_cpu
                            else f"{mod_slug}/strelka2.somatic.vcf.gz"
                        )
                    )
                )
                hmf_stages, hmf_out = build_hmf_workflow_stages(
                    hmf_pair,
                    bundle=resolved_hmf_bundle,
                    aln_deps=aln_deps,
                    snv_stage_id=snv_id,
                    sv_stage_id=sv_id,
                    somatic_vcf_path=somatic_vcf_ref,
                    sv_vcf_path=f"{mod_slug}/manta.somaticSV.vcf.gz",
                    include_lilac=(manifest.species == "human"),
                    somatic_mode=eff_somatic_mode,
                    compute_budget=hmf_compute_budget,
                    segmentation=HmfSegmentationConfig.default_for_platform(tum.platform),
                )
                stages.extend(hmf_stages)
                hmf_output_manifests.append(hmf_out)
                purple_stage_id = f"purple_{mod_slug}"
                leaf_stage_ids.append(purple_stage_id)
                if manifest.species == "human":
                    lilac_added_any = True
                    leaf_stage_ids.append(f"lilac_{mod_slug}")
            elif not lilac_added_any and manifest.species == "human" and tum.assay_type == "wes":
                # WES-only fallback: run pinned LILAC directly without WGS PURPLE copy numbers
                lilac_added_any = True
                lilac_id = f"lilac_{mod_slug}"
                lilac_bundle = HmfBundleManifest.default_for_build(manifest.genome_build, reference_fasta=ref_fa)
                lilac_res_dir = lilac_bundle.resources.lilac_resource_dir or f"hmf_resources/{lilac_bundle.resources.ref_genome_version}/lilac"
                lilac_sample = tum.aliquot_id or tum.assay_id
                lilac_dir = f"{mod_slug}/lilac"
                stages.append(
                    StageSpec(
                        stage_id=lilac_id,
                        tool="lilac",
                        modality=mod_key,
                        container_image=lilac_bundle.tools.lilac_image,
                        resources=ResourceProfile(min_cpu=8, min_memory_gb=12, timeout_seconds=3600),
                        depends_on=aln_deps,
                        inputs={
                            "tumor_bam": tum_bam_ref,
                            **({"normal_bam": norm_bam_ref} if norm_bam_ref else {}),
                            "ref": ref_fa,
                            "lilac_resource_dir": lilac_res_dir,
                        },
                        outputs={
                            "lilac_tsv": f"{lilac_dir}/{lilac_sample}.lilac.tsv",
                            "lilac_qc_tsv": f"{lilac_dir}/{lilac_sample}.lilac.qc.tsv",
                        },
                        params={
                            "tumor_sample": lilac_sample,
                            "lilac_output_dir": lilac_dir,
                        },
                        command_template=build_lilac_command(
                            sample_name="{tumor_sample}",
                            ref_genome="{ref}",
                            ref_genome_version=lilac_bundle.resources.lilac_ref_genome_version,
                            resource_dir="{lilac_resource_dir}",
                            output_dir="{lilac_output_dir}",
                            threads="{cpus}",
                            reference_bam="{normal_bam}" if norm_bam_ref else None,
                            tumor_bam="{tumor_bam}",
                            write_types="SUMMARY",
                            java_xmx_gb=8,
                        ),
                        notes=f"Hartwig LILAC {lilac_bundle.tools.lilac} WES HLA typing & LOH (CRAM-native via -ref_genome).",
                    )
                )
                leaf_stage_ids.append(lilac_id)
        else:
            # --- Long-read DNA (ONT WGS or PacBio HiFi WGS) ---
            # Instant Rust BAM/CRAM QC (cramino)
            qc_id = f"qc_cramino_{mod_slug}"
            stages.append(
                StageSpec(
                    stage_id=qc_id,
                    tool="cramino",
                    modality=mod_key,
                    container_image=_container_for("cramino"),
                    resources=ResourceProfile(min_cpu=4, min_memory_gb=4, timeout_seconds=1800),
                    depends_on=aln_deps,
                    inputs={"tumor_bam": tum_bam_ref},
                    outputs={"qc_txt": f"{mod_slug}/cramino.txt"},
                    command_template=("cramino", "--threads", "{cpus}", "{tumor_bam}"),
                    shell="cramino --threads {cpus} {tumor_bam} > {qc_txt}",
                    notes="Instant Rust NanoPack2 long-read alignment QC.",
                )
            )
            leaf_stage_ids.append(qc_id)

            # Long-read somatic SNVs: ClairS for ONT, DeepSomatic (PACBIO) for PacBio HiFi
            snv_id = f"snv_{mod_slug}"
            lr_snv_pol = resolve_stage_acceleration_policy(snv_id, merged_stage_accel, tool="clairs" if tum.platform == "ont" else "deepsomatic")
            if norm is None:
                model = "ONT_TUMOR_ONLY" if tum.platform == "ont" else "PACBIO_TUMOR_ONLY"
                stages.append(StageSpec(
                    stage_id=snv_id, tool="deepsomatic", modality=mod_key,
                    container_image=_container_for("deepsomatic"),
                    resources=ResourceProfile(min_cpu=16, min_memory_gb=32, timeout_seconds=43200),
                    depends_on=call_deps, inputs={"tumor_bam": tum_bam_ref, "ref": ref_fa},
                    outputs={"somatic_vcf": f"{mod_slug}/deepsomatic.somatic.vcf.gz"},
                    command_template=("run_deepsomatic", f"--model_type={model}", "--ref={ref}",
                                      "--reads_tumor={tumor_bam}", "--output_vcf={somatic_vcf}", "--num_shards={cpus}"),
                    notes="Tumor-only SNV/indel inference. Somatic Severus requires a matched normal.",
                ))
                snv_sources[snv_id] = tum
                leaf_stage_ids.append(snv_id)
                continue
            if tum.platform == "ont":
                clairs_cmd = (
                    "run_clairs",
                    "--tumor_bam_fn", "{tumor_bam}",
                    "--normal_bam_fn", "{normal_bam}",
                    "--ref_fn", "{ref}",
                    "--threads", "{cpus}",
                    "--platform", "ont_r10_dorado_sup_5khz",
                    "--enable_indel_calling",
                )
                clairs_shell = (
                    'mkdir -p "$MAGNETAR_SCRATCH_DIR/clairs"\n'
                    'run_clairs --tumor_bam_fn {tumor_bam} --normal_bam_fn {normal_bam} --ref_fn {ref} '
                    '--threads {cpus} --platform ont_r10_dorado_sup_5khz --enable_indel_calling '
                    '--output_dir "$MAGNETAR_SCRATCH_DIR/clairs"\n'
                    'if [ -f "$MAGNETAR_SCRATCH_DIR/clairs/output.vcf.gz" ]; then\n'
                    '  cp "$MAGNETAR_SCRATCH_DIR/clairs/output.vcf.gz" {somatic_vcf}\n'
                    'elif [ -f "$MAGNETAR_SCRATCH_DIR/clairs/snv.vcf.gz" ] && [ -f "$MAGNETAR_SCRATCH_DIR/clairs/indel.vcf.gz" ]; then\n'
                    '  bcftools concat -a -Oz -o {somatic_vcf} "$MAGNETAR_SCRATCH_DIR/clairs/snv.vcf.gz" "$MAGNETAR_SCRATCH_DIR/clairs/indel.vcf.gz"\n'
                    'else\n'
                    '  cp "$MAGNETAR_SCRATCH_DIR/clairs/snv.vcf.gz" {somatic_vcf}\n'
                    'fi\n'
                    'tabix -f -p vcf {somatic_vcf}'
                )
                stages.append(
                    _build_dual_stage(
                        stage_id=snv_id,
                        modality=mod_key,
                        gpu_impl=StageImplementation(
                            impl_id="clairs_ont_gpu",
                            tool="clairs",
                            container_image=_container_for("clairs"),
                            resources=ResourceProfile(
                                min_cpu=16, min_memory_gb=32, min_gpu_memory_gb=16, gpu=rt.gpu_model, timeout_seconds=14400,
                            ),
                            accelerator_mode="gpu",
                            canonical=True,
                            output_semantics="Canonical ClairS ONT somatic model; identical call semantics to CPU ClairS.",
                            command_template=clairs_cmd,
                            shell=clairs_shell,
                            estimated_duration_s=900.0,
                            max_shards=4,
                            notes="ONT somatic SNV/indel calling (EPI2ME production standard, GPU).",
                        ),
                        cpu_impl=StageImplementation(
                            impl_id="clairs_ont_cpu",
                            tool="clairs",
                            container_image=_container_for("clairs"),
                            resources=ResourceProfile(min_cpu=16, min_memory_gb=32, timeout_seconds=43200),
                            accelerator_mode="cpu",
                            canonical=True,
                            output_semantics="Canonical ClairS ONT somatic model on CPU (identical output semantics, higher latency).",
                            command_template=clairs_cmd,
                            shell=clairs_shell,
                            estimated_duration_s=4800.0,
                            max_shards=4,
                            notes="ONT somatic SNV/indel calling (EPI2ME production standard, CPU).",
                        ),
                        prefer_gpu=rt.use_gpu,
                        policy=lr_snv_pol,
                        depends_on=call_deps,
                        inputs={"tumor_bam": tum_bam_ref, "normal_bam": norm_bam_ref, "ref": ref_fa},
                        outputs={"somatic_vcf": f"{mod_slug}/clairs.somatic.vcf.gz"},
                    )
                )
            else:
                pb_ds_cmd = (
                    "run_deepsomatic", "--model_type=PACBIO", "--ref={ref}",
                    "--reads_tumor={tumor_bam}", "--reads_normal={normal_bam}", "--output_vcf={somatic_vcf}",
                )
                if rt.use_parabricks_callers:
                    pb_lr_gpu_impl = StageImplementation(
                        impl_id="parabricks_deepsomatic_pacbio_gpu",
                        tool="parabricks",
                        container_image=_container_for("parabricks"),
                        resources=ResourceProfile(
                            min_cpu=16, min_memory_gb=32, min_gpu_memory_gb=16, gpu=rt.gpu_model, timeout_seconds=7200,
                        ),
                        accelerator_mode="gpu",
                        canonical=True,
                        output_semantics="Parabricks 4.8 TensorRT 11.3 DeepSomatic PACBIO model; identical call semantics to CPU DeepSomatic.",
                        command_template=(
                            "pbrun",
                            "deepsomatic",
                            "--mode",
                            "pacbio",
                            "--ref",
                            "{ref}",
                            "--in-tumor-bam",
                            "{tumor_bam}",
                            *(("--in-normal-bam", "{normal_bam}") if norm else ()),
                            "--out-variants",
                            "{somatic_vcf}",
                        ),
                        estimated_duration_s=480.0,
                        max_shards=6,
                        notes="PacBio HiFi Parabricks 4.8 TensorRT DeepSomatic somatic SNV/indel calling (GPU).",
                    )
                else:
                    pb_lr_gpu_impl = StageImplementation(
                        impl_id="deepsomatic_pacbio_gpu",
                        tool="deepsomatic",
                        container_image=_container_for("deepsomatic"),
                        resources=ResourceProfile(
                            min_cpu=16, min_memory_gb=32, min_gpu_memory_gb=16, gpu=rt.gpu_model, timeout_seconds=7200,
                        ),
                        accelerator_mode="gpu",
                        canonical=True,
                        output_semantics="Canonical DeepSomatic PACBIO model; identical call semantics to CPU DeepSomatic.",
                        command_template=pb_ds_cmd,
                        estimated_duration_s=720.0,
                        max_shards=6,
                        notes="PacBio HiFi DeepSomatic somatic SNV/indel calling (GPU).",
                    )
                stages.append(
                    _build_dual_stage(
                        stage_id=snv_id,
                        modality=mod_key,
                        gpu_impl=pb_lr_gpu_impl,
                        cpu_impl=StageImplementation(
                            impl_id="deepsomatic_pacbio_cpu",
                            tool="deepsomatic",
                            container_image=_container_for("deepsomatic"),
                            resources=ResourceProfile(min_cpu=16, min_memory_gb=32, timeout_seconds=43200),
                            accelerator_mode="cpu",
                            canonical=True,
                            output_semantics="Canonical DeepSomatic PACBIO model on CPU (identical call semantics, higher latency).",
                            command_template=pb_ds_cmd,
                            estimated_duration_s=7200.0,
                            max_shards=6,
                            notes="PacBio HiFi DeepSomatic somatic SNV/indel calling (CPU).",
                        ),
                        prefer_gpu=rt.use_gpu,
                        policy=lr_snv_pol,
                        depends_on=call_deps,
                        inputs={"tumor_bam": tum_bam_ref, "normal_bam": norm_bam_ref, "ref": ref_fa},
                        outputs={"somatic_vcf": f"{mod_slug}/deepsomatic.somatic.vcf.gz"},
                    )
                )
            snv_sources[snv_id] = tum
            leaf_stage_ids.append(snv_id)

            # Long-read somatic SVs: Severus (~20-36 min, ~23 GB RAM on COLO829)
            sv_id = f"sv_severus_{mod_slug}"
            sev_shell = (
                "mkdir -p \"$MAGNETAR_SCRATCH_DIR/severus\"\n"
                "severus --target-bam {tumor_bam} --control-bam {normal_bam} -t {cpus} --out-dir \"$MAGNETAR_SCRATCH_DIR/severus\"\n"
                "bcftools view -f PASS -Oz -o {sv_vcf} \"$MAGNETAR_SCRATCH_DIR/severus/somatic_SVs/severus_somatic.vcf\"\n"
                "tabix -p vcf {sv_vcf}"
            )
            stages.append(
                StageSpec(
                    stage_id=sv_id,
                    tool="severus",
                    modality=mod_key,
                    container_image=_container_for("severus"),
                    resources=ResourceProfile(min_cpu=16, min_memory_gb=32, timeout_seconds=7200),
                    depends_on=call_deps,
                    inputs={"tumor_bam": tum_bam_ref, "normal_bam": norm_bam_ref},
                    outputs={"sv_vcf": f"{mod_slug}/severus.somatic_sv.vcf.gz"},
                    command_template=("severus", "--target-bam", "{tumor_bam}", "--control-bam", "{normal_bam}"),
                    shell=sev_shell,
                    notes="Severus breakpoint-graph long-read somatic SV calling (ONT & PacBio production standard).",
                )
            )
            sv_sources[sv_id] = tum
            leaf_stage_ids.append(sv_id)

            # Specimen-scoped concurrent AMBER + COBALT -> barrier PURPLE for eligible long-read WGS
            # (PacBio HiFi DeepSomatic / ONT ClairS default to documented no_small_variant mode unless
            # a validated paired count source is explicitly configured; HiFi segmentation profile tracked).
            if tum.assay_id in hmf_pair_by_tumor_id and resolved_hmf_bundle is not None:
                hmf_pair = replace(
                    hmf_pair_by_tumor_id[tum.assay_id],
                    stage_slug=mod_slug,
                    tumor_alignment=tum_bam_ref,
                    normal_alignment=norm_bam_ref,
                )
                eff_lr_mode = "no_small_variant" if hmf_mode_norm == "auto" else hmf_mode_norm
                lr_somatic_vcf = (
                    None
                    if eff_lr_mode == "no_small_variant"
                    else (
                        f"{mod_slug}/clairs.somatic.vcf.gz"
                        if tum.platform == "ont"
                        else f"{mod_slug}/deepsomatic.somatic.vcf.gz"
                    )
                )
                hmf_stages, hmf_out = build_hmf_workflow_stages(
                    hmf_pair,
                    bundle=resolved_hmf_bundle,
                    aln_deps=aln_deps,
                    snv_stage_id=snv_id,
                    sv_stage_id=sv_id,
                    somatic_vcf_path=lr_somatic_vcf,
                    sv_vcf_path=f"{mod_slug}/severus.somatic_sv.vcf.gz",
                    include_lilac=False,
                    somatic_mode=eff_lr_mode,
                    compute_budget=hmf_compute_budget,
                    segmentation=HmfSegmentationConfig.default_for_platform(tum.platform),
                )
                stages.extend(hmf_stages)
                hmf_output_manifests.append(hmf_out)
                leaf_stage_ids.append(f"purple_{mod_slug}")

            # Optional Heng Li personal normal hifiasm + minisv filter (vg-free!)
            hifiasm_stage_id: str | None = None
            norm_raw_ubams = norm.all_ubams if norm else ()
            norm_raw_fqs = norm.all_fastq_1 if norm else ()
            if (include_hifiasm_minisv or rt.personal_normal_refine) and norm and (norm_raw_ubams or norm_raw_fqs):
                asm_id = f"hifiasm_normal_{mod_slug}"
                hifiasm_stage_id = asm_id
                ont_flag = " --ont" if norm.platform == "ont" else ""
                if norm_raw_ubams:
                    hf_inputs = {"normal_ubams": " ".join(norm_raw_ubams)}
                    hf_lists = {"normal_ubams": norm_raw_ubams}
                    hf_prep = (
                        'samtools cat {normal_ubams} | samtools fastq -@ {extra_threads} - > "$MAGNETAR_SCRATCH_DIR/normal.fq"\n'
                        if len(norm_raw_ubams) > 1
                        else 'samtools fastq -@ {extra_threads} {normal_ubams} > "$MAGNETAR_SCRATCH_DIR/normal.fq"\n'
                    )
                    hf_read_arg = '"$MAGNETAR_SCRATCH_DIR/normal.fq"'
                else:
                    hf_inputs = {"normal_fq": " ".join(norm_raw_fqs)}
                    hf_lists = {"normal_fq": norm_raw_fqs} if len(norm_raw_fqs) > 1 else {}
                    hf_prep = ""
                    hf_read_arg = "{normal_fq}"
                hf_shell = (
                    hf_prep
                    + f'hifiasm{ont_flag} -t {{cpus}} -o "$MAGNETAR_SCRATCH_DIR/normal.asm" {hf_read_arg}\n'
                    'awk \'/^S/{print ">"$2; print $3}\' "$MAGNETAR_SCRATCH_DIR/normal.asm.bp.hap1.p_ctg.gfa" > {hap1_fa}\n'
                    'awk \'/^S/{print ">"$2; print $3}\' "$MAGNETAR_SCRATCH_DIR/normal.asm.bp.hap2.p_ctg.gfa" > {hap2_fa}\n'
                    'test -s {hap1_fa} && test -s {hap2_fa}'
                )
                stages.append(
                    StageSpec(
                        stage_id=asm_id,
                        tool="hifiasm",
                        modality=mod_key,
                        container_image=_container_for("hifiasm"),
                        resources=ResourceProfile(min_cpu=24, min_memory_gb=64, local_nvme_gb=250, timeout_seconds=28800),
                        inputs=hf_inputs,
                        file_lists=hf_lists,
                        outputs={"hap1_fa": f"{mod_slug}/normal.hap1.fa", "hap2_fa": f"{mod_slug}/normal.hap2.fa"},
                        command_template=("hifiasm", "-t", "{cpus}", "-o", "normal.asm", "{normal_ubams}" if norm_raw_ubams else "{normal_fq}"),
                        shell=hf_shell,
                        notes="Heng Li hifiasm diploid personal matched-normal assembly on 100% of normal reads (vg-free).",
                    )
                )
            if include_hifiasm_minisv and hifiasm_stage_id is not None:
                msv_id = f"minisv_{mod_slug}"
                msv_inputs: dict[str, str] = {
                    "ref": ref_fa,
                    "normal_hap1": f"{mod_slug}/normal.hap1.fa",
                    "normal_hap2": f"{mod_slug}/normal.hap2.fa",
                }
                msv_lists: dict[str, tuple[str, ...]] = {}
                msv_prep_lines: list[str] = [
                    'mkdir -p "$MAGNETAR_SCRATCH_DIR/minisv"',
                    'cat {normal_hap1} {normal_hap2} > "$MAGNETAR_SCRATCH_DIR/minisv/normal.diploid.fa"',
                ]
                if tum.all_ubams:
                    msv_inputs["tumor_ubams"] = " ".join(tum.all_ubams)
                    msv_lists["tumor_ubams"] = tum.all_ubams
                    cat_cmd = "samtools cat {tumor_ubams} | samtools fastq -@ {extra_threads} -" if len(tum.all_ubams) > 1 else "samtools fastq -@ {extra_threads} {tumor_ubams}"
                    msv_prep_lines.append(f'{cat_cmd} | gzip -c > "$MAGNETAR_SCRATCH_DIR/minisv/tumor.fq.gz"')
                    tum_fq_ref = '"$MAGNETAR_SCRATCH_DIR/minisv/tumor.fq.gz"'
                elif tum.all_fastq_1:
                    msv_inputs["tumor_fq"] = " ".join(tum.all_fastq_1)
                    if len(tum.all_fastq_1) > 1:
                        msv_lists["tumor_fq"] = tum.all_fastq_1
                        msv_prep_lines.append('gzip -cdf {tumor_fq} | gzip -c > "$MAGNETAR_SCRATCH_DIR/minisv/tumor.fq.gz"')
                        tum_fq_ref = '"$MAGNETAR_SCRATCH_DIR/minisv/tumor.fq.gz"'
                    else:
                        tum_fq_ref = "{tumor_fq}"
                else:
                    msv_inputs["tumor_bam"] = tum_bam_ref
                    msv_prep_lines.append('samtools fastq -F 0x900 -@ {extra_threads} {tumor_bam} | gzip -c > "$MAGNETAR_SCRATCH_DIR/minisv/tumor.fq.gz"')
                    tum_fq_ref = '"$MAGNETAR_SCRATCH_DIR/minisv/tumor.fq.gz"'

                if norm and norm.all_ubams:
                    msv_inputs["normal_ubams"] = " ".join(norm.all_ubams)
                    msv_lists["normal_ubams"] = norm.all_ubams
                    ncat_cmd = "samtools cat {normal_ubams} | samtools fastq -@ {extra_threads} -" if len(norm.all_ubams) > 1 else "samtools fastq -@ {extra_threads} {normal_ubams}"
                    msv_prep_lines.append(f'{ncat_cmd} | gzip -c > "$MAGNETAR_SCRATCH_DIR/minisv/normal.fq.gz"')
                    norm_fq_ref = '"$MAGNETAR_SCRATCH_DIR/minisv/normal.fq.gz"'
                elif norm and norm.all_fastq_1:
                    msv_inputs["normal_fq"] = " ".join(norm.all_fastq_1)
                    if len(norm.all_fastq_1) > 1:
                        msv_lists["normal_fq"] = norm.all_fastq_1
                        msv_prep_lines.append('gzip -cdf {normal_fq} | gzip -c > "$MAGNETAR_SCRATCH_DIR/minisv/normal.fq.gz"')
                        norm_fq_ref = '"$MAGNETAR_SCRATCH_DIR/minisv/normal.fq.gz"'
                    else:
                        norm_fq_ref = "{normal_fq}"
                else:
                    msv_inputs["normal_bam"] = norm_bam_ref
                    msv_prep_lines.append('samtools fastq -F 0x900 -@ {extra_threads} {normal_bam} | gzip -c > "$MAGNETAR_SCRATCH_DIR/minisv/normal.fq.gz"')
                    norm_fq_ref = '"$MAGNETAR_SCRATCH_DIR/minisv/normal.fq.gz"'

                mm_p = tum.minimap2_preset
                msv_shell = "\n".join([
                    *msv_prep_lines,
                    f'minimap2 -cx {mm_p} --ds -t {{extra_threads}} {{ref}} {tum_fq_ref} | gzip -c > "$MAGNETAR_SCRATCH_DIR/minisv/tum.ref.paf.gz"',
                    f'minimap2 -cx {mm_p} --ds -t {{extra_threads}} {{ref}} {norm_fq_ref} | gzip -c > "$MAGNETAR_SCRATCH_DIR/minisv/norm.ref.paf.gz"',
                    f'minimap2 -cx {mm_p} --ds -t {{extra_threads}} "$MAGNETAR_SCRATCH_DIR/minisv/normal.diploid.fa" {tum_fq_ref} | gzip -c > "$MAGNETAR_SCRATCH_DIR/minisv/tum.self.paf.gz"',
                    'k8 "$(command -v minisv.js)" e -c "k8 $(command -v minisv.js)" -n tumor "$MAGNETAR_SCRATCH_DIR/minisv/tum.ref.paf.gz" "$MAGNETAR_SCRATCH_DIR/minisv/tum.self.paf.gz" | bash > "$MAGNETAR_SCRATCH_DIR/minisv/tum.rsv"',
                    'k8 "$(command -v minisv.js)" extract -n normal "$MAGNETAR_SCRATCH_DIR/minisv/norm.ref.paf.gz" > "$MAGNETAR_SCRATCH_DIR/minisv/norm.rsv"',
                    'sort -k1,1 -k2,2n -S2G "$MAGNETAR_SCRATCH_DIR/minisv/tum.rsv" "$MAGNETAR_SCRATCH_DIR/minisv/norm.rsv" | k8 "$(command -v minisv.js)" merge - | grep tumor | grep -v normal > "$MAGNETAR_SCRATCH_DIR/minisv/paired.msv" || true',
                    'k8 "$(command -v minisv.js)" genvcf "$MAGNETAR_SCRATCH_DIR/minisv/paired.msv" > "$MAGNETAR_SCRATCH_DIR/minisv/somatic.vcf"',
                    'bcftools view -Oz -o {sv_vcf} "$MAGNETAR_SCRATCH_DIR/minisv/somatic.vcf"',
                    'tabix -f -p vcf {sv_vcf}',
                ])
                stages.append(
                    StageSpec(
                        stage_id=msv_id,
                        tool="minisv",
                        modality=mod_key,
                        container_image=_container_for("minisv"),
                        resources=ResourceProfile(min_cpu=8, min_memory_gb=12, timeout_seconds=7200),
                        depends_on=(*call_deps, hifiasm_stage_id),
                        inputs=msv_inputs,
                        file_lists=msv_lists,
                        outputs={"sv_vcf": f"{mod_slug}/minisv.somatic_sv.vcf.gz"},
                        command_template=("k8", "minisv.js", "merge"),
                        shell=msv_shell,
                        notes="Heng Li lh3/minisv multi-reference + personal normal somatic SV filter.",
                    )
                )
                sv_sources[msv_id] = tum
                leaf_stage_ids.append(msv_id)

            # Opt-in #104 personal diploid normal + HPRC minigraph pangenome Q3/Q4 locus refinement
            if rt.personal_normal_refine or rt.pangenome_gfa:
                refine_deps: list[str] = [snv_id, sv_id]
                refine_inputs: dict[str, str] = {
                    "tumor_bam": tum_bam_ref,
                    "normal_bam": norm_bam_ref,
                    "somatic_vcf": f"{mod_slug}/{'clairs' if tum.platform == 'ont' else 'deepsomatic'}.somatic.vcf.gz",
                    "sv_vcf": f"{mod_slug}/severus.somatic_sv.vcf.gz",
                }
                if hifiasm_stage_id is not None:
                    refine_deps.append(hifiasm_stage_id)
                    refine_inputs["normal_hap1"] = f"{mod_slug}/normal.hap1.fa"
                    refine_inputs["normal_hap2"] = f"{mod_slug}/normal.hap2.fa"
                if rt.pangenome_gfa:
                    mg_id = f"minigraph_pangenome_{mod_slug}"
                    stages.append(
                        StageSpec(
                            stage_id=mg_id,
                            tool="minimap2",
                            modality=mod_key,
                            container_image=_container_for("minisv"),
                            resources=ResourceProfile(min_cpu=32, min_memory_gb=64, timeout_seconds=7200),
                            depends_on=aln_deps,
                            inputs={"pangenome_gfa": rt.pangenome_gfa, "tumor_bam": tum_bam_ref},
                            outputs={"pangenome_gaf": f"{mod_slug}/tumor.hprc.gaf"},
                            command_template=("minigraph", "-cx", "lr", "--ds", "-t", "{cpus}", "{pangenome_gfa}", "{tumor_bam}"),
                            notes="Opt-in (#104) HPRC minigraph pangenome alignment for Q3/Q4 locus & SV refinement.",
                        )
                    )
                    refine_deps.append(mg_id)
                    refine_inputs["pangenome_gaf"] = f"{mod_slug}/tumor.hprc.gaf"
                ref_id = f"personal_ref_refine_{mod_slug}"
                stages.append(
                    StageSpec(
                        stage_id=ref_id,
                        tool="minisv",
                        modality=mod_key,
                        container_image=_container_for("minisv"),
                        resources=ResourceProfile(min_cpu=16, min_memory_gb=32, timeout_seconds=7200),
                        depends_on=tuple(dict.fromkeys(refine_deps)),
                        inputs=refine_inputs,
                        outputs={
                            "refinement_json": f"{mod_slug}/personal_ref_refinement.json",
                            "personal_mhc_fa": f"{mod_slug}/personal_mhc_diploid.fa",
                        },
                        command_template=("magnetar", "route-check", "--consumer", "personal_ref_confirm", "--input-kind", "hard_locus_full_pileup", "--pad-bp", "500"),
                        notes="Opt-in (#104) Q3/Q4 + ±500 bp high-MAPQ paralog guard competitive realignment & diploid chr6p MHC extraction.",
                    )
                )
                leaf_stage_ids.append(ref_id)

    # --- RNA Modalities (Illumina bulk, Illumina 10x scRNA, PacBio Kinnex scRNA / bulk) ---
    for rna in manifest.rna_assays():
        mod_slug = _slug_id(rna.assay_id)
        transcriptome = manifest.transcriptome_fasta or (
            TOOL_RESOURCE_URLS["gencode_human_transcripts_grch38"].replace("http://", "https://")
            if manifest.species == "human" and manifest.genome_build == "GRCh38" else "reference/transcripts.fa"
        )
        if not rna.is_long_read and not rna.is_single_cell:
            # Short-read bulk RNA has separate alignment and quantification branches.
            star_id: str | None = None
            rna_bam_ref = rna.bam or f"{mod_slug}/star.Aligned.sortedByCoord.out.bam"
            if rna.fastq_1 and not rna.bam:
                star_id = f"star_{mod_slug}"
                rna_r1_in = ",".join(rna.all_fastq_1)
                rna_r2_in = ",".join(rna.all_fastq_2)
                rna_pol = resolve_stage_acceleration_policy(star_id, merged_stage_accel, tool="star")
                star_idx_ref = manifest.star_index or f"reference/{manifest.genome_build}_star_index"
                rna_fq_args = (
                    ("--in-fq", "{rna_r1}", "{rna_r2}")
                    if rna_r2_in
                    else ("--in-se-fq", "{rna_r1}")
                )
                gpu_rna_cmd = (
                    "pbrun", "rna_fq2bam",
                    *rna_fq_args,
                    "--ref", "{ref}",
                    "--genome-lib-dir", "{star_index}",
                    "--output-dir", "{rna_out_dir}",
                    "--out-bam", "{rna_bam}",
                    "--two-pass-mode", "Basic",
                    "--min-chim-segment", "12",
                    "--min-chim-overhang", "10",
                    "--max-chim-multimap", "50",
                    "--out-chim-type", "WithinBAM_SoftClip",
                    "--gpusort",
                    "--gpuwrite",
                    *(("--use-gds",) if rt.use_gds else ()),
                )
                gds_opt = " --use-gds" if rt.use_gds else ""
                if len(rna.all_fastq_1) > 1:
                    if rna_r2_in:
                        gpu_lane_prep = (
                            "IFS=',' read -r -a _r1s <<< {rna_r1}\n"
                            "IFS=',' read -r -a _r2s <<< {rna_r2}\n"
                            "_fq_args=()\n"
                            'for _i in "${!_r1s[@]}"; do _fq_args+=(--in-fq "${_r1s[$_i]}" "${_r2s[$_i]}"); done\n'
                        )
                    else:
                        gpu_lane_prep = (
                            "IFS=',' read -r -a _r1s <<< {rna_r1}\n"
                            "_fq_args=()\n"
                            'for _i in "${!_r1s[@]}"; do _fq_args+=(--in-se-fq "${_r1s[$_i]}"); done\n'
                        )
                    gpu_fq_expr = '"${_fq_args[@]}"'
                else:
                    gpu_lane_prep = ""
                    gpu_fq_expr = "--in-fq {rna_r1} {rna_r2}" if rna_r2_in else "--in-se-fq {rna_r1}"
                gpu_rna_shell = (
                    gpu_lane_prep
                    + f'pbrun rna_fq2bam {gpu_fq_expr} --ref {{ref}} --genome-lib-dir {{star_index}} '
                    '--output-dir "$MAGNETAR_SCRATCH_DIR/rna_fq2bam" --out-bam {rna_bam} '
                    '--two-pass-mode Basic --min-chim-segment 12 --min-chim-overhang 10 --max-chim-multimap 50 '
                    f'--out-chim-type WithinBAM_SoftClip --gpusort --gpuwrite{gds_opt}\n'
                    'samtools index -@ {extra_threads} {rna_bam} {rna_bam_index}'
                )
                gpu_rna_impl = StageImplementation(
                    impl_id="parabricks_rna_fq2bam",
                    tool="parabricks",
                    container_image=_container_for("parabricks"),
                    resources=ResourceProfile(
                        min_cpu=16,
                        min_memory_gb=36,
                        min_gpu_memory_gb=24,
                        gpu=rt.gpu_model,
                        local_nvme_gb=250,
                        timeout_seconds=3600,
                    ),
                    accelerator_mode="gpu",
                    canonical=True,
                    output_semantics="Canonical 2-pass STAR spliced + WithinBAM_SoftClip chimeric BAM parity for Arriba.",
                    inputs={
                        "rna_r1": rna_r1_in,
                        **({"rna_r2": rna_r2_in} if rna_r2_in else {}),
                        "ref": ref_fa,
                        "gtf": gtf,
                        "star_index": star_idx_ref,
                    },
                    params={"rna_out_dir": f"{mod_slug}/rna_fq2bam"},
                    command_template=gpu_rna_cmd,
                    shell=gpu_rna_shell,
                    estimated_duration_s=300.0,
                    throughput_gb_per_min=15.0,
                    notes="GPU-accelerated Parabricks rna_fq2bam (2-pass CUDA STAR + Arriba-compatible chimeric reads + GPU sort/write).",
                )
                cpu_rna_impl = StageImplementation(
                    impl_id="star_2pass_cpu",
                    tool="star",
                    container_image=_container_for("star"),
                    resources=ResourceProfile(min_cpu=16, min_memory_gb=36, local_nvme_gb=250, timeout_seconds=7200),
                    accelerator_mode="cpu",
                    canonical=True,
                    output_semantics="Canonical 2-pass STAR spliced + WithinBAM SoftClip chimeric BAM for Arriba.",
                    inputs={"rna_r1": rna_r1_in, **({"rna_r2": rna_r2_in} if rna_r2_in else {}),
                            "gtf": gtf, "star_index": star_idx_ref},
                    command_template=(
                        "STAR", "--runThreadN", "{cpus}", "--twopassMode", "Basic",
                        "--genomeDir", "{star_index}", "--readFilesIn", "{rna_r1}",
                        *(("{rna_r2}",) if rna_r2_in else ()),
                        *(("--readFilesCommand", "zcat") if rna_r1_in.endswith(".gz") else ()),
                        "--outSAMtype", "BAM", "SortedByCoordinate",
                        "--chimSegmentMin", "12",
                        "--chimOutType", "WithinBAM", "SoftClip",
                        "--chimJunctionOverhangMin", "10",
                        "--chimScoreDropMax", "30",
                        "--chimScoreJunctionNonGTAG", "0",
                        "--chimScoreSeparation", "1",
                        "--chimSegmentReadGapMax", "3",
                        "--chimMultimapNmax", "50",
                        "--peOverlapNbasesMin", "10",
                        "--alignSplicedMateMapLminOverLmate", "0.5",
                        "--alignSJstitchMismatchNmax", "5", "-1", "5", "5",
                        "--alignIntronMax", "1000000",
                        "--alignMatesGapMax", "1000000",
                        "--outFilterMismatchNmax", "999",
                        "--outFilterMismatchNoverLmax", "0.1",
                        "--outFilterMultimapNmax", "50",
                        "--outSAMattributes", "NH", "HI", "AS", "nM", "NM", "MD", "jM", "jI", "ch",
                    ),
                    estimated_duration_s=1500.0,
                    throughput_gb_per_min=3.0,
                    notes="2-pass chimeric STAR alignment tuned for Arriba fusions, cryptic/mutant splicing, hypermutated melanoma, HERVs, and viral isoforms.",
                )
                cpu_rna_impl = replace(
                    cpu_rna_impl,
                    shell=" ".join(cpu_rna_impl.command_template)
                    + ' --outFileNamePrefix "$MAGNETAR_SCRATCH_DIR/star."\n'
                      'mv "$MAGNETAR_SCRATCH_DIR/star.Aligned.sortedByCoord.out.bam" {rna_bam}\n'
                      'samtools index -@ {extra_threads} {rna_bam} {rna_bam_index}',
                )
                stages.append(
                    _build_dual_stage(
                        stage_id=star_id,
                        modality=rna.modality_key,
                        gpu_impl=gpu_rna_impl,
                        cpu_impl=cpu_rna_impl,
                        prefer_gpu=rt.use_gpu,
                        policy=rna_pol,
                        outputs={"rna_bam": rna_bam_ref, "rna_bam_index": f"{rna_bam_ref}.bai"},
                    )
                )
            # DNA support must come from the same specimen and visit.
            eligible = [sid for sid, dna in sv_sources.items() if dna.compatible_with(rna)]
            if len({(sv_sources[s].specimen_id, sv_sources[s].site, sv_sources[s].timepoint) for s in eligible}) > 1:
                raise ValueError(f"Ambiguous DNA support for RNA {rna.assay_id}. Specify specimen, site and timepoint.")
            preferred_sv = next((sid for sid in eligible if "severus" in sid), eligible[0] if eligible else None)
            sv_path = next((s.outputs.get("sv_vcf") for s in stages if s.stage_id == preferred_sv), None)
            wes_support = bool(preferred_sv and sv_sources[preferred_sv].assay_type == "wes")
            arriba_deps = tuple(d for d in (star_id, preferred_sv) if d)
            arriba_id = f"arriba_{mod_slug}"
            stages.append(
                StageSpec(
                    stage_id=arriba_id,
                    tool="arriba",
                    modality=rna.modality_key,
                    container_image=_container_for("arriba"),
                    resources=ResourceProfile(min_cpu=8, min_memory_gb=16, timeout_seconds=3600),
                    depends_on=arriba_deps,
                    inputs={"rna_bam": rna_bam_ref, "ref": ref_fa, "gtf": gtf, **({"sv_vcf": sv_path} if sv_path else {})},
                    outputs={"fusions_tsv": f"{mod_slug}/arriba.fusions.tsv"},
                    command_template=("arriba", "-x", "{rna_bam}", "-a", "{ref}", "-g", "{gtf}", "-o", "{fusions_tsv}",
                                      *(("-d", "{sv_vcf}") if sv_path else ()),
                                      "-f", "blacklist,no_genomic_support" if wes_support else "blacklist"),
                    notes="Arriba fusion calling wired to DNA SV VCF (-d) when upstream SVs exist.",
                )
            )
            leaf_stage_ids.append(arriba_id)

            piscem_id = f"piscem_{mod_slug}"
            quant_inputs = {"transcripts": transcriptome}
            prep = ""
            if rna.fastq_1:
                quant_inputs["rna_r1"] = ",".join(rna.all_fastq_1)
                if rna.fastq_2:
                    quant_inputs["rna_r2"] = ",".join(rna.all_fastq_2)
                reads = "-1 {rna_r1} -2 {rna_r2}" if rna.fastq_2 else "-r {rna_r1}"
            else:
                quant_inputs["rna_bam"] = rna_bam_ref
                prep = 'samtools collate -u -O {rna_bam} | samtools fastq -n - > "$MAGNETAR_SCRATCH_DIR/rna.fq"\n'
                reads = '-r "$MAGNETAR_SCRATCH_DIR/rna.fq"'
            infer_opts = "" if rna.fastq_2 else " --fld-mean 200 --fld-sd 30"

            stages.append(
                StageSpec(
                    stage_id=piscem_id,
                    tool="piscem",
                    modality=rna.modality_key,
                    container_image=_container_for("piscem"),
                    resources=ResourceProfile(min_cpu=8, min_memory_gb=6, timeout_seconds=3600),
                    inputs=quant_inputs,
                    outputs={"gene_expression": f"{mod_slug}/gene_expression.tsv"},
                    shell=(
                        prep + 'cd "$MAGNETAR_SCRATCH_DIR"\n'
                        'piscem build -s {transcripts} -k 31 -m 19 -t {cpus} -o index\n'
                        f'piscem map-bulk -i index -t {{cpus}} -o mapped {reads}\n'
                        f'piscem-infer quant -i mapped -l auto -t {{cpus}} -o expression{infer_opts}\n'
                        'python3 expression.py piscem expression.quant {transcripts} {gene_expression}'
                    ),
                    notes="Fast tiny-RAM Rust bulk gene TPM quantification.",
                )
            )
            quantifier = stages[-1]

        elif not rna.is_long_read and rna.is_single_cell:
            # Illumina 10x scRNA: lightweight Rust simpleaf (~8 GB) or STARsolo + cellsnp-lite
            if rna.gex_dir and not rna.fastq_1:
                gex_stage_by_assay_id[rna.assay_id] = (None, rna.gex_dir)
            else:
                calls = [s for s in stages if s.stage_id in snv_sources and snv_sources[s.stage_id].compatible_with(rna)]
                library = single_cell_stages(
                    manifest, rna, sc_quant, calls, require_cell_genotypes=include_cellsnp_lite,
                )
                stages.extend(library)
                leaf_stage_ids.extend(stage.stage_id for stage in library)
                gex_stage_by_assay_id[rna.assay_id] = (library[0].stage_id, str(Path(library[0].outputs["matrix"]).parent))

        else:
            # Long-read RNA (PacBio Kinnex scRNA or ONT/PacBio bulk RNA)
            lr_deps: tuple[str, ...] = ()
            lr_aligned_bam = rna.bam or f"{mod_slug}/isoseq.aligned.bam"
            lr_quant_reads = rna.fastq_1 or rna.ubam or rna.bam or ""
            if rna.is_single_cell and rna.platform == "pacbio_hifi":
                adapters = rna.kinnex_adapters or manifest.kinnex_adapters
                primers = rna.isoseq_primers or manifest.isoseq_primers
                whitelist = rna.barcode_whitelist
                if not adapters:
                    raise ValueError(f"PacBio Kinnex scRNA {rna.assay_id!r} requires kinnex_adapters")
                if not primers:
                    raise ValueError(f"PacBio Kinnex scRNA {rna.assay_id!r} requires isoseq_primers")
                if not whitelist:
                    raise ValueError(f"PacBio Kinnex scRNA {rna.assay_id!r} requires barcode_whitelist")
                skera_id = f"skera_{mod_slug}"
                skera_bam = f"{mod_slug}/skera.segmented.bam"
                stages.append(
                    StageSpec(
                        stage_id=skera_id,
                        tool="skera",
                        modality=rna.modality_key,
                        container_image=_container_for("skera"),
                        resources=ResourceProfile(min_cpu=8, min_memory_gb=16, timeout_seconds=7200),
                        inputs={"input_reads": rna.ubam or rna.bam or rna.fastq_1 or "", "adapters": adapters},
                        outputs={"segmented_bam": skera_bam},
                        temp_outputs=(skera_bam,),
                        command_template=("skera", "split", "{input_reads}", "{adapters}", "{segmented_bam}"),
                        notes="PacBio Kinnex S-read splitting ahead of lima/isoseq (auto-cleaned intermediate).",
                    )
                )
                iso_id = f"isoseq_{mod_slug}"
                iso_shell = (
                    'lima --isoseq --per-read -j {cpus} {segmented_bam} {primers} "$MAGNETAR_SCRATCH_DIR/fl.bam"\n'
                    'isoseq tag --design T-12U-16B -j {cpus} "$MAGNETAR_SCRATCH_DIR/fl.bam" "$MAGNETAR_SCRATCH_DIR/flt.bam"\n'
                    'isoseq refine --require-polya -j {cpus} "$MAGNETAR_SCRATCH_DIR/flt.bam" {primers} "$MAGNETAR_SCRATCH_DIR/fltnc.bam"\n'
                    'isoseq correct --barcodes {whitelist} -j {cpus} "$MAGNETAR_SCRATCH_DIR/fltnc.bam" "$MAGNETAR_SCRATCH_DIR/corrected.bam"\n'
                    'samtools sort -t CB -@ {sort_extra} -o "$MAGNETAR_SCRATCH_DIR/corrected.sorted.bam" "$MAGNETAR_SCRATCH_DIR/corrected.bam"\n'
                    'isoseq groupdedup -j {cpus} "$MAGNETAR_SCRATCH_DIR/corrected.sorted.bam" {dedup_bam}\n'
                    'samtools fastq -T CB,XM,UB,XU {dedup_bam} | minimap2 -y -Y --MD --eqx -ax splice:hq -uf --secondary=no -t {map_threads} {ref} - '
                    '| samtools sort -l 1 -@ {sort_extra} -o {aligned_bam} -\n'
                    'samtools index -@ {extra_threads} {aligned_bam} {aligned_bam_index}'
                )
                stages.append(
                    StageSpec(
                        stage_id=iso_id,
                        tool="isoseq",
                        modality=rna.modality_key,
                        container_image=_container_for("isoseq"),
                        resources=ResourceProfile(min_cpu=16, min_memory_gb=80, local_nvme_gb=200, timeout_seconds=28800),
                        depends_on=(skera_id,),
                        inputs={"segmented_bam": skera_bam, "primers": primers, "whitelist": whitelist, "ref": ref_fa},
                        outputs={
                            "dedup_bam": f"{mod_slug}/isoseq.dedup.bam",
                            "aligned_bam": lr_aligned_bam,
                            "aligned_bam_index": f"{lr_aligned_bam}.bai",
                        },
                        shell=iso_shell,
                        notes="Isolated high-RAM PacBio Kinnex scRNA lima -> tag -> refine -> correct -> groupdedup + splice:hq align.",
                    )
                )
                lr_deps = (iso_id,)
                lr_quant_reads = f"{mod_slug}/isoseq.dedup.bam"
            elif rna.ubam or rna.fastq_1 or rna.realign:
                splice_id = f"align_rna_{mod_slug}"
                lr_aligned_bam = f"{mod_slug}/rna.splice.bam"
                stages.append(_long_read_alignment(rna, splice_id, "rna", lr_aligned_bam, ref_fa, rna=True))
                lr_deps = (splice_id,)
                lr_quant_reads = lr_aligned_bam
            elif rna.bam and DataURI.parse(rna.bam).is_cram:
                # pbfusion and longcallR are BAM-only; insert a lightweight temp CRAM->BAM shim only when needed
                c2b_id = f"cram_to_bam_{mod_slug}"
                lr_aligned_bam = f"{mod_slug}/rna.from_cram.bam"
                stages.append(
                    StageSpec(
                        stage_id=c2b_id,
                        tool="samtools",
                        modality=rna.modality_key,
                        container_image=_container_for("samtools"),
                        resources=ResourceProfile(min_cpu=8, min_memory_gb=8, timeout_seconds=3600),
                        inputs={"in_cram": rna.bam, "ref": ref_fa},
                        outputs={"out_bam": lr_aligned_bam},
                        temp_outputs=(lr_aligned_bam,),
                        shell="samtools view -@ {extra_threads} -1 -b -T {ref} -o {out_bam} {in_cram}\nsamtools index -@ {extra_threads} {out_bam}",
                        notes="Auto-inserted temporary CRAM->BAM conversion for BAM-only long-read RNA callers (pbfusion/longcallR).",
                    )
                )
                lr_deps = (c2b_id,)
                lr_quant_reads = lr_aligned_bam

            oar_id = f"oarfish_{mod_slug}"
            if rna.is_single_cell:
                oar_inputs = {"reads": lr_quant_reads, "transcripts": transcriptome}
                oar_outputs = {
                    "matrix": f"{mod_slug}/oarfish.count.mtx",
                    "features": f"{mod_slug}/oarfish.features.txt",
                    "barcodes": f"{mod_slug}/oarfish.barcodes.txt",
                }
                oar_shell = (
                    'samtools fastq -T CB,XM,UB,XU {reads} | minimap2 -y -ax map-hifi -N 100 -t {map_threads} '
                    '{transcripts} - | samtools sort -n -t CB -@ {sort_extra} -o "$MAGNETAR_SCRATCH_DIR/cells.bam" -\n'
                    'oarfish --alignments "$MAGNETAR_SCRATCH_DIR/cells.bam" --single-cell '
                    '--model-coverage --threads {cpus} --output "$MAGNETAR_SCRATCH_DIR/cells"\n'
                    'mv "$MAGNETAR_SCRATCH_DIR/cells.count.mtx" {matrix}\n'
                    'mv "$MAGNETAR_SCRATCH_DIR/cells.features.txt" {features}\n'
                    'mv "$MAGNETAR_SCRATCH_DIR/cells.barcodes.txt" {barcodes}'
                )
            else:
                oar_inputs = {"reads": lr_quant_reads, "gtf": gtf, "ref": ref_fa}
                oar_outputs = {"quant": f"{mod_slug}/oarfish.quant", "gene_expression": f"{mod_slug}/gene_expression.tsv"}
                oar_shell = (
                    'samtools collate -@ {extra_threads} -o "$MAGNETAR_SCRATCH_DIR/collated.bam" {reads}\n'
                    'oarfish --genome-alignments "$MAGNETAR_SCRATCH_DIR/collated.bam" --annotation {gtf} '
                    '--genome-fasta {ref} --output "$MAGNETAR_SCRATCH_DIR/abundance" --model-coverage --threads {cpus}\n'
                    'mv "$MAGNETAR_SCRATCH_DIR/abundance.quant" {quant}\n'
                    'python3 "$MAGNETAR_SCRATCH_DIR/expression.py" oarfish {quant} {gtf} {gene_expression}'
                )
            stages.append(
                StageSpec(
                    stage_id=oar_id,
                    tool="oarfish",
                    modality=rna.modality_key,
                    container_image=_container_for("oarfish"),
                    resources=ResourceProfile(min_cpu=8, min_memory_gb=12, timeout_seconds=7200),
                    depends_on=lr_deps,
                    inputs=oar_inputs,
                    outputs=oar_outputs,
                    shell=oar_shell,
                    notes="Rust coverage-aware long-read RNA transcript quantification.",
                )
            )
            quantifier = stages[-1]
            if rna.is_single_cell:
                leaf_stage_ids.append(oar_id)

            if rna.platform == "pacbio_hifi":
                pbf_id = f"pbfusion_{mod_slug}"
                pbf_shell = (
                    "pbfusion discover --threads {cpus} --gtf {gtf} --output-prefix \"$(dirname {fusions})/pbfusion\" {reads}\n"
                    "test -f {fusions}"
                )
                stages.append(
                    StageSpec(
                        stage_id=pbf_id,
                        tool="pbfusion",
                        modality=rna.modality_key,
                        container_image=_container_for("pbfusion"),
                        resources=ResourceProfile(min_cpu=16, min_memory_gb=16, timeout_seconds=3600),
                        depends_on=lr_deps,
                        inputs={"reads": lr_aligned_bam if lr_deps else (rna.bam or rna.fastq_1 or ""), "gtf": gtf},
                        outputs={"fusions": f"{mod_slug}/pbfusion.breakpoints.groups.bed"},
                        command_template=("pbfusion", "discover", "--gtf", "{gtf}", "{reads}"),
                        shell=pbf_shell,
                        notes="Rust PacBio long-read full-length gene fusion discovery.",
                    )
                )
                leaf_stage_ids.append(pbf_id)

            lcr_id = f"longcallr_{mod_slug}"
            lcr_preset = "hifi-isoseq" if rna.platform == "pacbio_hifi" else "ont-cdna"
            lcr_shell = (
                f"longcallR -b {{aligned_bam}} -f {{ref}} -p {lcr_preset} -t {{cpus}} "
                "-o \"$(dirname {ase_vcf})/longcallr\"\n"
                "test -f {ase_vcf} && test -f {ase_tsv}"
            )
            stages.append(
                StageSpec(
                    stage_id=lcr_id,
                    tool="longcallr",
                    modality=rna.modality_key,
                    container_image=_container_for("longcallr"),
                    resources=ResourceProfile(min_cpu=8, min_memory_gb=16, timeout_seconds=7200),
                    depends_on=lr_deps,
                    inputs={"aligned_bam": lr_aligned_bam if lr_deps else (rna.bam or rna.fastq_1 or ""), "ref": ref_fa},
                    outputs={"ase_vcf": f"{mod_slug}/longcallr.phased.vcf.gz", "ase_tsv": f"{mod_slug}/longcallr.ase.tsv"},
                    command_template=("longcallR", "-b", "{aligned_bam}", "-f", "{ref}", "-p", lcr_preset, "-t", "{cpus}"),
                    shell=lcr_shell,
                    notes="Rust long-read RNA variant calling, cis-phasing & mutant allele-specific expression (ASE).",
                )
            )
            leaf_stage_ids.append(lcr_id)

        if not rna.is_single_cell:
            if manifest.species == "human":
                tp_id = f"trufflepig_{mod_slug}"
                stages.append(
                    StageSpec(
                        stage_id=tp_id,
                        tool="trufflepig",
                        modality=rna.modality_key,
                        container_image=_container_for("trufflepig"),
                        resources=ResourceProfile(min_cpu=4, min_memory_gb=8, timeout_seconds=1800),
                        depends_on=(quantifier.stage_id,),
                        inputs={"gene_expression": quantifier.outputs["gene_expression"]},
                        outputs={
                            "report": f"{mod_slug}/trufflepig-report.json",
                            "purity": f"{mod_slug}/trufflepig-purity-evidence.json",
                        },
                        params={"context": json.dumps({
                            "schema_version": 1, "specimen_id": rna.specimen_id or manifest.patient_id,
                        })},
                        shell=(
                            'printf %s {context} > "$MAGNETAR_SCRATCH_DIR/context.json"\n'
                            'trufflepig run --sample {gene_expression} --workspace "$MAGNETAR_SCRATCH_DIR/context" '
                            '--clinical-context "$MAGNETAR_SCRATCH_DIR/context.json" --no-figures\n'
                            'cp "$MAGNETAR_SCRATCH_DIR/context/analyze/"*-report.json {report}\n'
                            'cp "$MAGNETAR_SCRATCH_DIR/context/analyze/"*-purity-evidence.json {purity}'
                        ),
                        notes="Trufflepig bulk RNA sample context. Keep inferred RNA composition separate from DNA purity.",
                    )
                )
                leaf_stage_ids.append(tp_id)
            else:
                leaf_stage_ids.append(quantifier.stage_id)

    # --- 10x V(D)J + GEX TIL / T-Cell Repertoire Pipeline -> tcrsift ---
    til_pairs = manifest.til_vdj_gex_pairs()
    if til_pairs:
        tcrsift_deps: list[str] = []
        tcrsift_inputs: dict[str, str] = {}
        records = []
        identifiers = {}
        tcrsift_ctx: str | None = None
        for idx, (vdj_assay, matched_gex) in enumerate(til_pairs, start=1):
            vdj_slug = _slug_id(vdj_assay.assay_id)
            context = normalize_tcrsift_context(vdj_assay.tcr_context or (
                "blood" if vdj_assay.role == "pbmc" else "solid-tumor"
            ))
            if tcrsift_ctx and context != tcrsift_ctx:
                raise ValueError("Separate V(D)J samples with different TCRsift contexts before analysis")
            tcrsift_ctx = context
            identifiers[f"sample_{idx}"] = vdj_assay.assay_id

            if vdj_assay.vdj_dir:
                vdj_out_dir = vdj_assay.vdj_dir
            else:
                vdj_stage_id = f"{_slug_id(vdj_tool)}_{vdj_slug}"
                vdj_out_dir = f"{vdj_slug}/vdj_out"
                if vdj_tool == "cellranger-vdj":
                    pairs = zip(vdj_assay.all_fastq_1, vdj_assay.all_fastq_2, strict=True)
                    mates = {f"lane_{lane}_r{mate}": source for lane, pair in enumerate(pairs)
                             for mate, source in enumerate(pair, 1)}
                    if not mates:
                        raise ValueError(f"Missing paired V(D)J reads for {vdj_assay.assay_id}")
                    stages.append(
                        StageSpec(
                            stage_id=vdj_stage_id,
                            tool="cellranger-vdj",
                            modality=vdj_assay.modality_key,
                            container_image=_container_for("cellranger-vdj"),
                            resources=ResourceProfile(min_cpu=16, min_memory_gb=32, timeout_seconds=10800),
                            inputs={"vdj_reference": manifest.vdj_reference or "", **mates},
                            outputs={
                                "contigs_csv": f"{vdj_out_dir}/filtered_contig_annotations.csv",
                                "contigs_fasta": f"{vdj_out_dir}/filtered_contig.fasta",
                            },
                            shell=(
                                'python3 "$MAGNETAR_SCRATCH_DIR/single_cell.py" cellranger-vdj "$MAGNETAR_SCRATCH_DIR" '
                                '{vdj_reference} {cpus} {contigs_csv} {contigs_fasta} '
                                + " ".join("{" + k + "}" for k in mates)
                            ),
                            notes="10x 5' V(D)J TCR repertoire assembly feeding tcrsift.",
                        )
                    )
                else:
                    if not vdj_assay.all_fastq_1:
                        raise ValueError(f"Missing V(D)J reads for {vdj_assay.assay_id}")
                    if vdj_assay.all_fastq_2 and len(vdj_assay.all_fastq_1) != len(vdj_assay.all_fastq_2):
                        raise ValueError(f"Mismatched V(D)J R1/R2 lane counts for {vdj_assay.assay_id}")
                    t4_inputs: dict[str, str] = {"vdj_r1": " ".join(vdj_assay.all_fastq_1)}
                    t4_lists: dict[str, tuple[str, ...]] = {}
                    t4_prep = ""
                    if len(vdj_assay.all_fastq_1) > 1:
                        t4_lists["vdj_r1"] = vdj_assay.all_fastq_1
                        t4_prep += 'gzip -cdf {vdj_r1} | gzip -c > "$MAGNETAR_SCRATCH_DIR/vdj_r1.fq.gz"\n'
                        t4_r1_tok = '"$MAGNETAR_SCRATCH_DIR/vdj_r1.fq.gz"'
                    else:
                        t4_r1_tok = "{vdj_r1}"
                    if vdj_assay.all_fastq_2:
                        t4_inputs["vdj_r2"] = " ".join(vdj_assay.all_fastq_2)
                        if len(vdj_assay.all_fastq_2) > 1:
                            t4_lists["vdj_r2"] = vdj_assay.all_fastq_2
                            t4_prep += 'gzip -cdf {vdj_r2} | gzip -c > "$MAGNETAR_SCRATCH_DIR/vdj_r2.fq.gz"\n'
                            t4_r2_tok = '"$MAGNETAR_SCRATCH_DIR/vdj_r2.fq.gz"'
                        else:
                            t4_r2_tok = "{vdj_r2}"
                        t4_read_flags = f"-1 {t4_r1_tok} -2 {t4_r2_tok}"
                    else:
                        t4_read_flags = f"-u {t4_r1_tok}"
                    t4_ref_flag = ""
                    if manifest.vdj_reference:
                        t4_inputs["vdj_reference"] = manifest.vdj_reference
                        t4_ref_flag = " -f {vdj_reference}"
                    t4_shell = (
                        t4_prep
                        + 'mkdir -p "$MAGNETAR_SCRATCH_DIR/trust4"\n'
                        + f'run-trust4 -t {{cpus}}{t4_ref_flag} {t4_read_flags} -o "$MAGNETAR_SCRATCH_DIR/trust4/trust4"\n'
                        'if [ -f "$MAGNETAR_SCRATCH_DIR/trust4/filtered_contig_annotations.csv" ]; then\n'
                        '  cp "$MAGNETAR_SCRATCH_DIR/trust4/filtered_contig_annotations.csv" {contigs_csv}\n'
                        'elif [ -f "$MAGNETAR_SCRATCH_DIR/trust4/trust4_barcode_report.tsv" ]; then\n'
                        '  cp "$MAGNETAR_SCRATCH_DIR/trust4/trust4_barcode_report.tsv" {contigs_csv}\n'
                        'else\n'
                        '  cp "$MAGNETAR_SCRATCH_DIR/trust4/trust4_report.tsv" {contigs_csv}\n'
                        'fi\n'
                        'test -s {contigs_csv}'
                    )
                    stages.append(
                        StageSpec(
                            stage_id=vdj_stage_id,
                            tool="trust4",
                            modality=vdj_assay.modality_key,
                            container_image=_container_for("trust4"),
                            resources=ResourceProfile(min_cpu=8, min_memory_gb=16, timeout_seconds=7200),
                            inputs=t4_inputs,
                            file_lists=t4_lists,
                            outputs={"contigs_csv": f"{vdj_out_dir}/filtered_contig_annotations.csv"},
                            command_template=("run-trust4", "-t", "{cpus}", "-1", "{vdj_r1}", *(("-2", "{vdj_r2}") if vdj_assay.all_fastq_2 else ()), "-o", vdj_out_dir),
                            shell=t4_shell,
                            notes="Open-source TRUST4 10x barcode-aware TCR V(D)J assembly feeding tcrsift.",
                        )
                    )
                tcrsift_deps.append(vdj_stage_id)

            if not vdj_assay.vdj_dir and vdj_tool == "cellranger-vdj":
                tcrsift_inputs[f"vdj_dir_{idx}"] = f"{vdj_out_dir}/filtered_contig_annotations.csv"
                tcrsift_inputs[f"vdj_seq_{idx}"] = f"{vdj_out_dir}/filtered_contig.fasta"
            elif not vdj_assay.vdj_dir and vdj_tool == "trust4":
                tcrsift_inputs[f"vdj_dir_{idx}"] = f"{vdj_out_dir}/filtered_contig_annotations.csv"
            else:
                tcrsift_inputs[f"vdj_dir_{idx}"] = vdj_out_dir
            if vdj_assay.gex_dir:
                tcrsift_inputs[f"gex_dir_{idx}"] = vdj_assay.gex_dir
            elif matched_gex is not None:
                if matched_gex.assay_id in gex_stage_by_assay_id:
                    gex_stage_id, gex_out_dir = gex_stage_by_assay_id[matched_gex.assay_id]
                    if gex_stage_id:
                        tcrsift_deps.append(gex_stage_id)
                        counts = next(s.outputs for s in stages if s.stage_id == gex_stage_id)
                        tcrsift_inputs[f"gex_dir_{idx}"] = counts["matrix"]
                        tcrsift_inputs[f"gex_genes_{idx}"] = counts["genes"]
                        tcrsift_inputs[f"gex_barcodes_{idx}"] = counts["barcodes"]
                    else:
                        tcrsift_inputs[f"gex_dir_{idx}"] = gex_out_dir
                elif matched_gex.gex_dir:
                    tcrsift_inputs[f"gex_dir_{idx}"] = matched_gex.gex_dir

            if context != "stimulated" and f"gex_dir_{idx}" not in tcrsift_inputs:
                raise ValueError(f"TCRsift prioritize requires paired GEX for {vdj_assay.assay_id}")
            gex = f"{{gex_dir_{idx}}}" if f"gex_dir_{idx}" in tcrsift_inputs else "''"
            records.append(f"{{sample_{idx}}} {{vdj_dir_{idx}}} {gex}")

        resolved_ctx = tcrsift_ctx or "solid-tumor"
        sp_flag = "mouse" if manifest.species in ("mouse", "mus_musculus", "mm10", "mm39") else "human"
        tcr_id = "tcrsift_til_repertoire"
        stages.append(
            StageSpec(
                stage_id=tcr_id,
                tool="tcrsift",
                modality="illumina_scrna_vdj",
                container_image=_container_for("tcrsift"),
                resources=ResourceProfile(min_cpu=4, min_memory_gb=8, timeout_seconds=3600),
                depends_on=tuple(dict.fromkeys(tcrsift_deps)),
                inputs=tcrsift_inputs,
                outputs={
                    "candidates": "tcrsift/data/clonotypes.csv" if resolved_ctx == "stimulated"
                    else "tcrsift/candidate_clones.csv",
                    "full_sequences": "tcrsift/data/full_sequences.csv" if resolved_ctx == "stimulated"
                    else "tcrsift/candidate_constructs.csv",
                },
                params={"context": resolved_ctx, "species": sp_flag, **identifiers},
                shell=(
                    'python3 "$MAGNETAR_SCRATCH_DIR/single_cell.py" tcrsift "$MAGNETAR_SCRATCH_DIR" '
                    '{context} {species} {candidates} {full_sequences} ' + " ".join(records)
                ),
                notes=f"pirl-unc/tcrsift TIL/T-cell candidate TCR prioritization & full-length assembly (context={resolved_ctx}).",
            )
        )
        leaf_stage_ids.append(tcr_id)

    # Final convergence stage: assemble multi-modality outputs for Vaxrank
    stages.append(
        StageSpec(
            stage_id="assemble_vaxrank",
            tool="assemble",
            modality="consensus",
            container_image=_container_for("assemble"),
            resources=ResourceProfile(min_cpu=2, min_memory_gb=8, timeout_seconds=1800),
            depends_on=tuple(dict.fromkeys(leaf_stage_ids)),
            inputs={"output_root": output},
            outputs={"manifest": "vaxrank_inputs.json", "purity_evidence": "purity_evidence.json"},
            command_template=("magnetar", "assemble", "{output_root}", "--sample", manifest.patient_id),
            notes="Converge multi-modality VCFs, SVs, RNA expression, HLA, and purity into Vaxrank flags.",
        )
    )

    # Optional truth-set benchmark convergence stage (e.g. COLO829 NYGC / Valle-Inclan truth set)
    if manifest.truth_somatic_vcf or manifest.truth_sv_vcf:
        bench_inputs: dict[str, str] = {"output_root": output}
        if manifest.truth_somatic_vcf:
            bench_inputs["truth_somatic_vcf"] = manifest.truth_somatic_vcf
        if manifest.truth_sv_vcf:
            bench_inputs["truth_sv_vcf"] = manifest.truth_sv_vcf
        if manifest.truth_regions_bed:
            bench_inputs["truth_regions_bed"] = manifest.truth_regions_bed
        primary_truth = manifest.truth_somatic_vcf or manifest.truth_sv_vcf or ""
        bench_cmd: list[str] = [
            "magnetar", "benchmark", "{output_root}/consensus/" + f"{manifest.patient_id}.consensus.somatic_snv_indel.vcf",
            primary_truth,
            "--label", manifest.patient_id,
        ]
        if manifest.truth_regions_bed:
            bench_cmd.extend(["--regions-bed", "{truth_regions_bed}"])
        stages.append(
            StageSpec(
                stage_id="benchmark_truth",
                tool="assemble",
                modality="benchmark",
                container_image=_container_for("assemble"),
                resources=ResourceProfile(min_cpu=2, min_memory_gb=4, timeout_seconds=1800),
                depends_on=("assemble_vaxrank",),
                inputs=bench_inputs,
                outputs={"benchmark_json": f"{manifest.patient_id}.truth_benchmark.json"},
                command_template=tuple(bench_cmd),
                notes="Score somatic SNV/indel & SV calls against patient benchmark truth set (e.g. COLO829).",
            )
        )

    for i, stage in enumerate(stages):
        if stage.tool == "lilac":
            # HMF and standalone LILAC both derive these filenames from the sample.
            command = " ".join(stage.command_template).replace(
                "{lilac_output_dir}", '"$(dirname {lilac_tsv})"'
            )
            stages[i] = replace(stage, shell=command + "\ntest -s {lilac_tsv}\ntest -s {lilac_qc_tsv}")

    assay_tumor_purities = tuple(
        dict.fromkeys(a.tumor_purity for a in manifest.assays if a.role == "tumor" and a.tumor_purity is not None)
    )
    assay_suspected_purities = tuple(
        dict.fromkeys(
            a.suspected_purity for a in manifest.assays if a.role == "tumor" and a.suspected_purity is not None
        )
    )
    assay_suspected_cancers = tuple(
        dict.fromkeys(
            a.suspected_cancer_type
            for a in manifest.assays
            if a.role == "tumor" and a.suspected_cancer_type
        )
    )
    eff_wf_tumor_purity = (
        manifest.tumor_purity
        if manifest.tumor_purity is not None
        else (assay_tumor_purities[0] if len(assay_tumor_purities) == 1 else None)
    )
    eff_wf_suspected_purity = (
        manifest.suspected_purity
        if manifest.suspected_purity is not None
        else (assay_suspected_purities[0] if len(assay_suspected_purities) == 1 else None)
    )
    eff_wf_suspected_cancer = (
        manifest.suspected_cancer_type
        if manifest.suspected_cancer_type
        else (assay_suspected_cancers[0] if len(assay_suspected_cancers) == 1 else None)
    )

    return WorkflowSpec(
        name=f"magnetar-{_slug_id(manifest.patient_id)}",
        patient_id=manifest.patient_id,
        genome_build=manifest.genome_build,
        output_uri=output,
        stages=tuple(stages),
        runtime=rt,
        metadata={
            **run,
            "modalities": list(manifest.modalities()),
            "cancer_type": manifest.cancer_type,
            "tumor_purity": eff_wf_tumor_purity,
            "suspected_purity": eff_wf_suspected_purity,
            "suspected_cancer_type": eff_wf_suspected_cancer,
            "allow_rna_purity_proxy": manifest.allow_rna_purity_proxy,
            "specimen_type": manifest.effective_tumor_specimen_type,
            "normal_specimen_types": list(manifest.normal_specimen_types),
            "mirror": eff_mirror,
            "expanded_patterns": expanded_counts,
            "has_truth_set": bool(manifest.truth_somatic_vcf or manifest.truth_sv_vcf),
            **(
                {
                    "hmf_bundle": resolved_hmf_bundle.to_dict(),
                    "hmf_manifests": [m.to_dict() for m in hmf_output_manifests],
                }
                if resolved_hmf_bundle is not None and hmf_output_manifests
                else {}
            ),
        },
    )


def render_multicontainer_runplz_script(spec: WorkflowSpec) -> str:
    """Render a multi-``@app.function`` ``runplz`` script with per-stage containers,
    content-hash stage caching, atomic output staging, ``temp_outputs`` cleanup,
    peak RSS telemetry, and bounded ready-stage dispatch."""
    rt = spec.runtime
    links = handoff.plan_handoff(
        {s.stage_id: s.to_dict() for s in spec.stages}, rt.handoff_root, spec.metadata.get("run_id")
    )
    if links and spec.output_uri.startswith(("gs://", "r2://", "s3://")):
        raise ValueError("Use a local plan directory when handoff_root is configured")
    worker_code = "\n".join(inspect.getsource(part) for part in (stage_store, contracts, thread_budget, native_environment))
    sc_source = inspect.getsource(tcrsift_bridge) + "\nimport sys\nsingle_cell_worker(*sys.argv[1:])\n"
    worker_code += f"\nSINGLE_CELL_SOURCE = {sc_source!r}\n"
    hla_source = inspect.getsource(hla) + "\nimport sys\ntype_matched_normal(*sys.argv[1:])\n"
    worker_code += f"\nHLA_SOURCE = {hla_source!r}\n"
    expression_source = inspect.getsource(expression) + "\nimport sys\nquantified_expression(*sys.argv[1:])\n"
    worker_code += f"\nEXPRESSION_SOURCE = {expression_source!r}\n"
    external = bool(spec.metadata.get("external_inputs"))
    if links or external:
        worker_code += "\n" + inspect.getsource(handoff)
    code_hash = hashlib.sha256((worker_code + inspect.getsource(render_multicontainer_runplz_script)).encode()).hexdigest()
    app_slug = re.sub(r"[^a-z0-9-]+", "-", spec.name.lower()).strip("-") or "magnetar-workflow"
    spec_json = json.dumps(spec.to_dict(), indent=2, sort_keys=True)
    target_versions = {st.stage_id: rt.tool_checks.get(st.tool, {}).get("version", st.target_version) for st in spec.stages}
    stage_binaries = {st.stage_id: list(stage_required_binaries(st)) for st in spec.stages}

    config_imports = ["App", "Image"]
    config_kwargs: list[str] = []
    if rt.backend == "slurm":
        config_imports.append("SlurmConfig")
        sl_args = [f"runtime={rt.slurm_runtime!r}"]
        if rt.slurm_partition:
            sl_args.append(f"partition={rt.slurm_partition!r}")
        if rt.slurm_host:
            sl_args.append(f"host={rt.slurm_host!r}")
        config_kwargs.append(f"slurm_config=SlurmConfig({', '.join(sl_args)})")
    elif rt.backend == "gcp":
        config_imports.append("GcpConfig")
        gcp_args = [f"{key}={value!r}" for key, value in rt.gcp_options().items()]
        config_kwargs.append(f"gcp_config=GcpConfig({', '.join(gcp_args)})")
    elif rt.backend == "aws":
        config_imports.append("AwsConfig")
        config_kwargs.append(f"aws_config=AwsConfig(region={rt.aws_region!r}, key_name={rt.aws_key_name!r})")
    elif rt.backend == "modal":
        config_imports.append("ModalConfig")
        config_kwargs.append("modal_config=ModalConfig()")
    elif rt.backend == "colab":
        config_imports.append("ColabConfig")
        peak_mem = max(st.resources.min_memory_gb for st in spec.stages)
        config_kwargs.append(f"colab_config=ColabConfig(high_mem={peak_mem > 12!r}, fallback_to_standard_mem=True)")

    app_cfg_str = (", " + ", ".join(config_kwargs)) if config_kwargs else ""

    fn_blocks: list[str] = []
    uses_retries_obj = any(st.retries > 0 for st in spec.stages)
    if uses_retries_obj:
        config_imports.append("Retries")
    if any(st.resources.uses_accelerator_spec for st in spec.stages):
        config_imports.append("Accelerator")
    if any(st.resources.workload_key is not None for st in spec.stages):
        config_imports.append("Workload")
    out_uri_clean = str(spec.output_uri or "").strip().rstrip("/")
    is_remote_output = out_uri_clean.startswith(("gs://", "s3://", "r2://"))
    is_s3_or_r2_output = out_uri_clean.startswith(("s3://", "r2://"))
    storage_import_line = "from runplz import storage as runplz_storage\n" if is_remote_output or links else ""
    if is_s3_or_r2_output:
        ep_expr = (
            f"{rt.s3_endpoint_url!r}"
            if rt.s3_endpoint_url
            else '(os.environ.get("MAGNETAR_S3_ENDPOINT_URL") or os.environ.get("R2_ENDPOINT_URL") or os.environ.get("AWS_ENDPOINT_URL") or None)'
        )
        output_endpoint_line = f"_OUTPUT_ENDPOINT_URL = {ep_expr}\n"
    else:
        output_endpoint_line = ""

    for st in spec.stages:
        accel_kw = st.resources.accelerator_kwargs()
        wl_kw = st.resources.workload_kwargs()
        if accel_kw is not None or wl_kw is not None:
            rendered_opts: list[str] = [
                f"min_cpu={st.resources.min_cpu!r}",
                f"min_memory={st.resources.min_memory_gb!r}",
                f"timeout={st.resources.timeout_seconds!r}",
            ]
            if st.resources.min_disk_gb:
                rendered_opts.append(f"min_disk={st.resources.min_disk_gb!r}")
            if st.resources.local_nvme_gb:
                rendered_opts.append(f"local_nvme_gb={st.resources.local_nvme_gb!r}")
            if accel_kw is not None:
                accel_parts = ", ".join(f"{k}={v!r}" for k, v in accel_kw.items())
                rendered_opts.append(f"accelerator=Accelerator({accel_parts})")
            else:
                if st.resources.gpu or not st.resources.uses_gpu:
                    rendered_opts.append(f"gpu={st.resources.gpu!r}")
                if st.resources.min_gpu_memory_gb:
                    rendered_opts.append(f"min_gpu_memory={st.resources.min_gpu_memory_gb!r}")
                if st.resources.min_gpus > 1:
                    rendered_opts.append(f"min_gpus={st.resources.min_gpus!r}")
            if wl_kw is not None:
                wl_parts = ", ".join(f"{k}={v!r}" for k, v in wl_kw.items())
                rendered_opts.append(f"workload=Workload({wl_parts})")
        else:
            rendered_opts = [f"{key}={value!r}" for key, value in st.resources.runplz_options().items()]
        image = _render_stage_image(st)
        dec_args = [f"image={image}", *rendered_opts]
        if st.retries > 0:
            dec_args.append(f"retries=Retries({st.retries!r}, memory_multiplier=2.0, timeout_multiplier=1.5)")
        if rt.backend == "slurm" and st.resources.uses_accelerator and rt.slurm_gpu_partition:
            dec_args.append(f'backend_config={{"slurm": {{"partition": {rt.slurm_gpu_partition!r}}}}}')
        if rt.backend == "modal" and rt.modal_volume:
            dec_args.append(f'volumes={{"/out": {rt.modal_volume!r}}}')
        elif rt.backend == "slurm" and rt.shared_fs_root:
            dec_args.append(f'volumes={{"/shared": {rt.shared_fs_root!r}}}')
        if st.stage_id in links:
            link = links[st.stage_id]
            include = sorted(link["publish"])
            if rt.handoff_grace_seconds is not None and handoff.temporary_only(st.to_dict()):
                rule = {"default": (link["prefix"], rt.handoff_grace_seconds)}
                dec_args.append(
                    f"outputs=runplz_storage.RetentionProfile('magnetar', {rule!r}).output('default', include={include!r})"
                )
            else:
                dec_args.append(f"outputs=runplz_storage.output({link['prefix']!r}, include={include!r})")
        elif is_remote_output:
            stage_out_uri = f"{out_uri_clean}/{st.stage_id}"
            if is_s3_or_r2_output:
                dec_args.append(f"outputs=runplz_storage.output({stage_out_uri!r}, endpoint_url=_OUTPUT_ENDPOINT_URL)")
            else:
                dec_args.append(f"outputs=runplz_storage.output({stage_out_uri!r})")

        parameters = ["shard: str"] if st.is_scattered else []
        if links:
            parameters.append("handoff_files=None")
        sig = f"def stage_{st.stage_id}({', '.join(parameters)}) -> dict:"
        shard_line = f'    base_ctx["{st.scatter_by}"] = shard' if st.is_scattered else '    shard = "all"'
        dec_block = ",\n    ".join(dec_args)
        execution = f'''    ctx = {{**base_ctx, **stage_inputs, **stage_outputs}}
    expected_outputs = list(stage_outputs.values())
    shell_tpl = stage_meta.get("shell")
    cmd = [] if shell_tpl else [_format_path_template(tok, ctx) for tok in stage_meta.get("command_template") or ()]
    return execute_stage_command(
        {st.stage_id!r},
        cmd,
        out_dir=out_dir,
        shard=shard,
        expected_outputs=expected_outputs,
        shell_template=shell_tpl,
        logical_ctx=ctx,
        stage_inputs=stage_inputs,
        stage_outputs=stage_outputs,
        stage_file_lists=stage_lists,
        handoff_paths={"fetched" if links or external else "None"},
        handoff_metrics={"transfer" if links else "None"},
        verified_version=prechecked_version,
    )'''
        precheck_block = f'''    dry_run = os.environ.get("MAGNETAR_DRY_RUN", "").strip().lower() in ("1", "true", "yes")
    stage_contract = WORKFLOW_SPEC["runtime"]["tool_checks"].get(stage_meta["tool"])
    prechecked_version = None if dry_run else check_binary(
        stage_meta["tool"], stage_contract, STAGE_REQUIRED_BINARIES.get({st.stage_id!r}, ())
    )
'''
        if links or external:
            setup = precheck_block + """    with tempfile.TemporaryDirectory(dir=os.environ.get("RUNPLZ_SCRATCH")) as tmp:
        fetched = {}
        transfer = {}
        slots = min(int(base_ctx["cpus"]), WORKFLOW_SPEC["runtime"]["handoff_concurrency"])
"""
            if links:
                setup += """        if handoff_files:
            fetched = fetch_handoff(handoff_files, Path(tmp), slots, metrics=transfer)
"""
            if external:
                setup += """        if not dry_run:
            fetched.update(fetch_external(
                stage_meta, WORKFLOW_SPEC["metadata"]["external_inputs"], Path(tmp) / "external",
                slots, WORKFLOW_SPEC["runtime"].get("s3_endpoint_url"),
            ))
"""
            execution = setup + textwrap.indent(execution, "    ")
        else:
            execution = precheck_block + execution
        fn_blocks.append(f'''
@app.function(
    {dec_block},
)
{sig}
    """Stage {st.stage_id} ({st.tool}) — {st.notes or st.container_image}."""
    stage_meta = STAGE_BY_ID[{st.stage_id!r}]
    out_dir = Path(os.environ.get("RUNPLZ_OUT", "./magnetar_out"))
    out_dir.mkdir(parents=True, exist_ok=True)
    available = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    budget = thread_budget(stage_meta["resources"], available, stage_meta.get("shell") or "")
    base_ctx = {{**(stage_meta.get("params") or {{}}), **budget}}
{shard_line}
    stage_inputs = {{k: _format_path_template(v, base_ctx) for k, v in (stage_meta.get("inputs") or {{}}).items()}}
    stage_outputs = {{k: _format_path_template(v, base_ctx) for k, v in (stage_meta.get("outputs") or {{}}).items()}}
    stage_lists = {{
        k: [_format_path_template(p, base_ctx) for p in vals]
        for k, vals in (stage_meta.get("file_lists") or {{}}).items()
    }}
{execution}
''')

    function_map = ", ".join(f"{st.stage_id!r}: stage_{st.stage_id}" for st in spec.stages)

    return f'''#!/usr/bin/env python3
"""Auto-generated multi-container magnetar runplz workflow.

Workflow: {spec.name}
Patient:  {spec.patient_id}
Backend:  {rt.backend} (gpu={'on' if rt.use_gpu else 'off'})
Output:   {spec.output_uri}

Launch with runplz:
    runplz {rt.backend} {spec.name}.py
"""

from __future__ import annotations

import fnmatch
import hashlib
import json
import os
from pathlib import Path
import re
import resource
import shlex
import shutil
import subprocess
import sys
import time

from runplz import {", ".join(sorted(set(config_imports)))}
{storage_import_line}{output_endpoint_line}
WORKFLOW_SPEC = json.loads({spec_json!r})
TARGET_VERSIONS = {target_versions!r}
STAGE_REQUIRED_BINARIES = {stage_binaries!r}
STAGE_BY_ID = {{st["stage_id"]: st for st in WORKFLOW_SPEC["stages"]}}
_PLACEHOLDER_RE = re.compile(r"(?<!\\$)\\{{([A-Za-z_][A-Za-z0-9_]*)\\}}")

app = App({app_slug!r}{app_cfg_str})


def _collect_all_stage_outputs() -> set[str]:
    known: set[str] = set()
    for st in WORKFLOW_SPEC["stages"]:
        scat_by = st.get("scatter_by")
        scat_items = st.get("scatter_items") or ()
        for val in (st.get("outputs") or {{}}).values():
            if scat_by and scat_items and ("{{" + str(scat_by) + "}}") in val:
                for item in scat_items:
                    known.add(_format_path_template(val, {{scat_by: str(item)}}))
            else:
                known.add(str(val))
    return known


def _format_path_template(template: str, ctx: dict[str, str]) -> str:
    return _PLACEHOLDER_RE.sub(lambda m: str(ctx[m.group(1)]) if m.group(1) in ctx else m.group(0), str(template))


def _render_shell_script(
    template: str,
    ctx: dict[str, str],
    *,
    raw_tokens: dict[str, str] | None = None,
) -> str:
    """Substitute ``{{var}}`` placeholders safely while leaving Bash ``${{VAR}}`` and awk intact."""
    raw = raw_tokens or {{}}

    def _repl(match: re.Match[str]) -> str:
        key = match.group(1)
        if key in raw:
            return raw[key]
        if key in ctx:
            return shlex.quote(str(ctx[key]))
        return match.group(0)

    return _PLACEHOLDER_RE.sub(_repl, template)


def _is_uri_or_abs(val: str) -> bool:
    return val.startswith("/") or "://" in val


ALL_STAGE_OUTPUTS = _collect_all_stage_outputs()
WORKER_CODE_HASH = {code_hash!r}

{worker_code}


def compute_stage_fingerprint(stage_id: str, cmd: list[str], shard: str, inputs=None, expected=None) -> str:
    """Deterministic SHA-256 fingerprint over container image, command, inputs, and shard."""
    meta = STAGE_BY_ID[stage_id]
    payload = {{
        "stage_id": stage_id,
        "container_image": meta["container_image"],
        "inputs": meta["inputs"],
        "content": inputs,
        "expected": expected,
        "tool": meta["tool"],
        "genome_build": WORKFLOW_SPEC["genome_build"],
        "code": WORKER_CODE_HASH,
        "contract": WORKFLOW_SPEC["runtime"]["tool_checks"].get(meta["tool"]),
        "resources": meta["resources"],
        "outputs": meta["outputs"],
        "params": meta.get("params") or {{}},
        "file_lists": meta.get("file_lists") or {{}},
        "shard": shard,
        "command": cmd,
    }}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def _peak_rss_mb() -> float:
    raw = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    # macOS reports ru_maxrss in bytes; Linux reports KiB
    divisor = (1024.0 * 1024.0) if sys.platform == "darwin" else 1024.0
    return round(raw / divisor, 2)


def cleanup_temp_outputs(stage_id: str, *, out_dir: Path | None = None) -> list[str]:
    """Delete declared temp_outputs for a completed stage after downstream consumers finish."""
    base = out_dir or Path(os.environ.get("RUNPLZ_OUT", "./magnetar_out"))
    meta = STAGE_BY_ID[stage_id]
    scat_by = meta.get("scatter_by")
    scat_items = meta.get("scatter_items") or ()
    candidates: list[str] = []
    for rel in meta.get("temp_outputs") or ():
        if scat_by and scat_items and ("{{" + str(scat_by) + "}}") in rel:
            for item in scat_items:
                candidates.append(_format_path_template(rel, {{scat_by: str(item)}}))
        else:
            candidates.append(rel)
    if os.environ.get("MAGNETAR_DRY_RUN", "").strip().lower() in ("1", "true", "yes"):
        return []
    removed: list[str] = []
    root = base.resolve()
    for rel in candidates:
        target = base / rel
        if Path(rel).is_absolute() or ".." in Path(rel).parts or root not in target.resolve().parents or target.is_symlink():
            raise ValueError(f"Unsafe temporary output path: {{rel!r}}")
        if target.is_dir():
            shutil.rmtree(target, ignore_errors=True)
            removed.append(rel)
        elif target.is_file():
            target.unlink(missing_ok=True)
            removed.append(rel)
    if removed:
        print(f"[magnetar:{{stage_id}}] cleaned temp_outputs: {{', '.join(removed)}}", flush=True)
    return removed


def execute_stage_command(
    stage_id: str,
    cmd: list[str],
    *,
    out_dir: Path,
    shard: str = "all",
    expected_outputs: list[str] | None = None,
    shell_template: str | None = None,
    logical_ctx: dict[str, str] | None = None,
    stage_inputs: dict[str, str] | None = None,
    stage_outputs: dict[str, str] | None = None,
    stage_file_lists: dict[str, list[str]] | None = None,
    handoff_paths: dict[str, str] | None = None,
    handoff_metrics: dict | None = None,
    verified_version: str | None = None,
) -> dict:
    """Run one stage with content-hash caching, atomic staging, and peak RSS telemetry."""
    t0 = time.time()
    receipt_dir = out_dir / "_receipts"
    receipt_dir.mkdir(parents=True, exist_ok=True)
    receipt_path = receipt_dir / f"{{stage_id}}__{{_label(shard)}}.json"
    force = os.environ.get("MAGNETAR_FORCE", "").strip().lower() in ("1", "true", "yes")
    dry_run = os.environ.get("MAGNETAR_DRY_RUN", "").strip().lower() in ("1", "true", "yes")
    exp = expected_outputs or []

    logical_cmd = list(cmd)
    if shell_template:
        logical_raw = {{
            k: " ".join(shlex.quote(p) for p in vals)
            for k, vals in (stage_file_lists or {{}}).items()
        }}
        logical_script = _render_shell_script(shell_template, logical_ctx or {{}}, raw_tokens=logical_raw)
        logical_cmd = ["bash", "-euo", "pipefail", "-c", logical_script]

    meta = STAGE_BY_ID[stage_id]
    available = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    budget = thread_budget(meta["resources"], available, meta.get("shell") or "")
    contract = WORKFLOW_SPEC["runtime"]["tool_checks"].get(meta["tool"])
    if verified_version is None and not dry_run:
        verified_version = check_binary(meta["tool"], contract, STAGE_REQUIRED_BINARIES.get(stage_id, ()))
    store = StageStore(out_dir, WORKFLOW_SPEC["runtime"], WORKFLOW_SPEC["metadata"].get("run_id"), meta, shard, exp)
    def resolve_input(value):
        if handoff_paths and value in handoff_paths:
            return handoff_paths[value]
        if handoff_paths and "," in value and all(part in handoff_paths for part in value.split(",")):
            return ",".join(handoff_paths[part] for part in value.split(","))
        if _is_uri_or_abs(value):
            return value
        if (out_dir / value).exists() or value in ALL_STAGE_OUTPUTS:
            return str(out_dir / value)
        return value

    declared = stage_inputs if stage_inputs is not None else meta["inputs"]
    lists = stage_file_lists if stage_file_lists is not None else meta.get("file_lists", {{}})
    # A DSL list also has a space-joined placeholder. Only its members are files.
    paths = []
    for k, p in declared.items():
        if k in lists:
            continue
        if k in ("rna_r1", "rna_r2") and "," in p:
            paths.extend(p.split(","))
        else:
            paths.append(p)
    paths.extend(p for group in lists.values() for p in group)
    # Hash implicit indexes too. Neither a receipt nor a cache key should
    # depend on the randomly allocated worker staging directory.
    paths.extend(handoff_paths or {{}})
    files = {{p: Path(resolve_input(p)) for p in paths}}
    inputs = None if dry_run or any("://" in str(p) for p in files.values()) else input_hashes(files)
    fingerprint = compute_stage_fingerprint(stage_id, logical_cmd, shard, inputs, exp)
    reusable = inputs is not None and bool(exp)
    store.share = store.share and bool((declared.get("reference") or declared.get("ref")) and inputs)
    if not force and reusable and receipt_path.is_file():
        try:
            prev = json.loads(receipt_path.read_text(encoding="utf-8"))
            if (isinstance(prev, dict) and prev.get("run_id") == store.run_id
                    and prev.get("returncode") == 0 and prev.get("dry_run") is False
                    and prev.get("fingerprint") == fingerprint and prev.get("output_hashes")
                    and prev["output_hashes"] == store.hashes(out_dir)):
                store.record("resumed")
                return {{**prev, "cached": True}}
        except (OSError, ValueError):
            pass

    source = store.restore(fingerprint) if reusable and not force else None
    stage_tmp = out_dir / "_staging" / store.attempt
    stage_tmp.mkdir(parents=True, exist_ok=False)
    stage_scratch = store.work
    stage_scratch.mkdir(parents=True, exist_ok=False)

    run_cmd = list(logical_cmd)
    staged_expected: set[str] = set()
    if not source and (shell_template or (logical_ctx is not None and meta.get("command_template"))):
        exec_ctx = {{**dict(logical_ctx or {{}}), "scratch": str(stage_scratch)}}

        for k, v in (stage_inputs or {{}}).items():
            exec_ctx[k] = resolve_input(v)
        for k, v in (stage_outputs or {{}}).items():
            if v and not _is_uri_or_abs(v):
                staged_dest = _local_file(stage_tmp, v)
                staged_dest.parent.mkdir(parents=True, exist_ok=True)
                exec_ctx[k] = str(staged_dest)
                staged_expected.add(Path(v).as_posix())
            else:
                exec_ctx[k] = v
        exec_raw = {{
            k: " ".join(shlex.quote(resolve_input(p)) for p in vals)
            for k, vals in (stage_file_lists or {{}}).items()
        }}
        if shell_template:
            exec_script = _render_shell_script(shell_template, exec_ctx, raw_tokens=exec_raw)
            run_cmd = ["bash", "-euo", "pipefail", "-c", exec_script]
        else:
            run_cmd = []
            for token in meta["command_template"]:
                if token.startswith("{{") and token.endswith("}}") and token[1:-1] in (stage_file_lists or {{}}):
                    run_cmd.extend(resolve_input(p) for p in stage_file_lists[token[1:-1]])
                else:
                    run_cmd.append(_format_path_template(token, exec_ctx))

    print(f"[magnetar:{{stage_id}}:{{shard}}] {{'restoring' if source else 'executing'}}", flush=True)
    rc = 0
    try:
        if not dry_run and not source and run_cmd:
            env = {{
                **native_environment(os.environ, budget),
                "MAGNETAR_STAGE_TMP": str(stage_tmp),
                "MAGNETAR_SCRATCH_DIR": str(stage_scratch),
                "MAGNETAR_OUT_DIR": str(out_dir),
                "TMPDIR": str(stage_scratch),
            }}
            if meta["tool"] in ("simpleaf", "starsolo", "cellsnp-lite", "cellranger-vdj", "tcrsift"):
                (stage_scratch / "single_cell.py").write_text(SINGLE_CELL_SOURCE)
            if meta["tool"] == "t1k-dna":
                (stage_scratch / "hla.py").write_text(HLA_SOURCE)
            if meta["tool"] in ("piscem", "oarfish"):
                (stage_scratch / "expression.py").write_text(EXPRESSION_SOURCE)
            proc = subprocess.run(run_cmd, env=env, check=False)
            rc = proc.returncode
            if rc != 0:
                raise RuntimeError(f"Stage {{stage_id}} (shard={{shard}}) exited with code {{rc}}")
            # Validate the FULL staged output set BEFORE promoting any file into out_dir (#127, #214).
            staged_pairs: list[tuple[Path, Path]] = []
            staged_rels: set[str] = set()
            for staged in sorted(stage_tmp.rglob("*")):
                if not staged.is_file() and not staged.is_symlink():
                    continue
                if staged.is_symlink():
                    raise ValueError("Cannot commit staged symlinks")
                rel_p = staged.relative_to(stage_tmp)
                dest_p = _local_file(out_dir, str(rel_p))
                staged_pairs.append((staged, dest_p))
                staged_rels.add(rel_p.as_posix())
            uses_staging_dir = bool(staged_pairs) or (
                bool(staged_expected) and any(str(stage_tmp) in tok for tok in run_cmd)
            )
            if uses_staging_dir:
                for rel in exp:
                    if "://" in rel:
                        continue
                    rel_norm = Path(rel).as_posix()
                    staged_dir = stage_tmp / rel_norm
                    has_staged_file = rel_norm in staged_rels
                    has_staged_dir = staged_dir.is_dir() and any(
                        r.startswith(rel_norm + "/") for r in staged_rels
                    )
                    if not (has_staged_file or has_staged_dir):
                        raise RuntimeError(
                            f"Stage {{stage_id}} did not stage declared output {{rel}} in the current attempt"
                        )
                # Never replace an alignment or VCF without also staging its companion index when an older index exists at dest.
                for staged, dest_p in staged_pairs:
                    for ext, idx_ext in ((".bam", ".bai"), (".cram", ".crai"), (".vcf.gz", ".tbi")):
                        if staged.name.endswith(ext):
                            rel_idx = (staged.relative_to(stage_tmp).as_posix() + idx_ext)
                            old_idx = Path(str(dest_p) + idx_ext)
                            if old_idx.exists() and rel_idx not in staged_rels:
                                raise RuntimeError(
                                    f"Stage {{stage_id}} staged new {{staged.name}} without companion {{idx_ext}} "
                                    f"while an older index exists at destination"
                                )
            # Promote atomically with rollback so a partial promotion never leaves a mixed generation (#214).
            backup_dir = out_dir / "_staging" / (store.attempt + "_backup")
            backed_up: list[tuple[Path, Path]] = []
            promoted: list[Path] = []
            try:
                for staged, dest_p in staged_pairs:
                    dest_p.parent.mkdir(parents=True, exist_ok=True)
                    if dest_p.exists() or dest_p.is_symlink():
                        bkp = backup_dir / dest_p.relative_to(out_dir)
                        bkp.parent.mkdir(parents=True, exist_ok=True)
                        os.replace(dest_p, bkp)
                        backed_up.append((dest_p, bkp))
                    os.replace(staged, dest_p)
                    promoted.append(dest_p)
            except BaseException:
                for dest_p in reversed(promoted):
                    if dest_p.exists() or dest_p.is_symlink():
                        dest_p.unlink(missing_ok=True)
                for dest_p, bkp in reversed(backed_up):
                    if bkp.exists() or bkp.is_symlink():
                        dest_p.parent.mkdir(parents=True, exist_ok=True)
                        os.replace(bkp, dest_p)
                raise
            finally:
                shutil.rmtree(backup_dir, ignore_errors=True)
            for rel in exp:
                if "://" not in rel and not (out_dir / rel).exists():
                    raise RuntimeError(f"Stage {{stage_id}} did not create a declared output")
        hashes = store.hashes(out_dir) if reusable else None
        if store.share and reusable and not source:
            if inputs != input_hashes(files):
                raise RuntimeError("A declared input changed during execution")
            store.publish(fingerprint, hashes)
        store.record("dry-run" if dry_run else "cached" if source else "completed")
    except BaseException:
        # Preserve failed attempts for recovery and diagnostics.
        store.record("failed")
        raise
    else:
        shutil.rmtree(stage_tmp, ignore_errors=True)
        shutil.rmtree(stage_scratch, ignore_errors=True)

    receipt = {{
        "stage_id": stage_id,
        "run_id": WORKFLOW_SPEC["metadata"].get("run_id"),
        "tool": STAGE_BY_ID[stage_id]["tool"],
        "container_image": STAGE_BY_ID[stage_id]["container_image"],
        "target_version": TARGET_VERSIONS[stage_id],
        "verified_version": verified_version,
        "resource_budget": budget,
        "shard": shard,
        "fingerprint": fingerprint,
        "command": logical_cmd,
        "dry_run": dry_run,
        "cached": bool(source),
        "source_run_id": source,
        "output_hashes": hashes,
        "returncode": rc,
        "elapsed_s": round(time.time() - t0, 2),
        "peak_rss_mb": _peak_rss_mb(),
    }}
    if handoff_metrics:
        receipt["handoff_metrics"] = handoff_metrics
    if dry_run:
        return receipt
    tmp_receipt = receipt_path.with_suffix("." + store.attempt + ".tmp")
    tmp_receipt.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    os.replace(tmp_receipt, receipt_path)
    return receipt
{"".join(fn_blocks)}

{inspect.getsource(GcpQuota)}
{inspect.getsource(quota_release_confirmed)}
{inspect.getsource(stage_resource_request)}
{inspect.getsource(next_ready)}
{inspect.getsource(PlacementTrace)}
{inspect.getsource(dispatch_ready)}
{inspect.getsource(observe_run)}

@app.local_entrypoint()
def main() -> None:
    functions = {{{function_map}}}
    # Validate every placement before the first spawn when runplz exposes its offline planner.
    for key, fn in functions.items():
        planner = getattr(fn, "worker_plan", None)
        if callable(planner):
            plan = planner({rt.backend!r})
            if plan.get("error"):
                raise ValueError(f"{{key}}: {{plan['error']}}")
    root = Path(os.environ.get("MAGNETAR_RUN_DIR", Path(__file__).resolve().parent))
    bindings = {f"ReceiptHandoff({links!r}, STAGE_BY_ID)" if links else "None"}
    observe_run(dispatch_ready, STAGE_BY_ID, functions, cleanup_temp_outputs, {rt.max_workers!r}, root, WORKFLOW_SPEC["metadata"].get("run_id"), bindings, {(rt.max_cpus, rt.max_gpus, rt.max_memory_gb)!r}, {rt.gcp_quota_db!r}, {rt.gcp_quota_wait_seconds!r})
    if bindings and WORKFLOW_SPEC["runtime"].get("handoff_grace_seconds") is not None:
        bindings.save(root, os.environ.get("MAGNETAR_INVOCATION"))
'''


def save_workflow_spec(spec: WorkflowSpec, path: str | Path, *, fmt: str | None = None) -> Path:
    out = Path(path).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    use_yaml = (fmt or "").lower() in ("yaml", "yml") or (fmt is None and out.suffix.lower() in (".yaml", ".yml"))
    if use_yaml:
        out.write_text(dumps_yaml(spec.to_dict()), encoding="utf-8")
    else:
        out.write_text(json.dumps(spec.to_dict(), indent=2) + "\n", encoding="utf-8")
    return out


def load_workflow_spec(path: str | Path) -> WorkflowSpec:
    p = Path(path).expanduser().resolve()
    text = p.read_text(encoding="utf-8")
    payload = loads_yaml(text) if p.suffix.lower() in (".yaml", ".yml") else json.loads(text)
    if not isinstance(payload, Mapping):
        raise TypeError(f"Expected JSON/YAML object in workflow spec {p}")
    return WorkflowSpec.from_dict(payload)
