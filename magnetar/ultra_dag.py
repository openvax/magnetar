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

"""Backend-agnostic fused whole-chromosome sharded ultra DAG builder (#306).

Extracts the proven sub-60-minute multi-wave topology (sharded Wave 1 WGS alignment
+ concurrent bulk RNA -> fused Wave 2 ``call_phase_shard_*`` running DeepVariant,
DeepSomatic, LongPhase/HiPhase, Severus, CN binning, and cross-shard translocation
sidecars -> Wave 3 ``rank_unified``) as pure :class:`WorkflowSpec` construction
free of GCE-specific placement or SKU tables.

Shared as the single source of truth by both :func:`magnetar.workflow.compile_manifest_to_workflow`
(for Slurm, GCP, AWS, Modal, SSH, Brev, and local ``runplz`` backends) and
``magnetar.cloud_pipeline.runner``.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from .cloud_pipeline import pins, sharding
from .io import named_run_metadata
from .manifest import AssayInput, PatientManifest, load_patient_manifest
from .workflow import (
    BackendRuntimeConfig,
    ResourceProfile,
    StageSpec,
    WorkflowSpec,
    load_runtime_profile,
)

ULTRA_DAG_SCHEMA = "magnetar.ultra_dag.v1"

FUSED_ALIGN_ROLES: tuple[str, ...] = ("normal", "tumor", "rna")
FUSED_TEMP_ROLES: tuple[str, ...] = (*FUSED_ALIGN_ROLES, "evidence")
FUSED_READS_OUTPUTS: dict[str, list[str]] = {
    role: [f"{role}.bam", f"{role}.bam.bai"] for role in FUSED_ALIGN_ROLES
}
FUSED_PHASE_INPUTS: tuple[str, ...] = ("phased.vcf.gz", "phased.vcf.gz.tbi")

FUSED_LEGACY_DEPS: dict[str, tuple[str, ...]] = {
    "normal": (),
    "tumor": (),
    "rna": (),
    "germline": ("normal",),
    "somatic": ("normal", "tumor"),
    "phase": ("normal", "tumor", "germline"),
    "evidence": ("somatic", "phase", "rna"),
    "rank": ("evidence", "rna"),
    "verify": FUSED_ALIGN_ROLES,
    "probe": (),
}

FUSED_STAGE_FILES: dict[str, list[str]] = {
    **FUSED_READS_OUTPUTS,
    "rna": FUSED_READS_OUTPUTS["rna"] + ["expression.tsv", "pbfusion.breakpoints.groups.bed"],
    "germline": ["germline.vcf.gz", "germline.vcf.gz.tbi"],
    "somatic": ["somatic.vcf.gz", "somatic.vcf.gz.tbi"],
    "somatic_gather": ["somatic.vcf.gz", "somatic.vcf.gz.tbi"],
    "phase": ["phased.vcf.gz", "phased.vcf.gz.tbi", "sv.vcf.gz", "sv.vcf.gz.tbi", "phase.tsv"],
    "evidence": ["rna-evidence.bin", "coding.vcf.gz", "coding.vcf.gz.tbi", "germline-context.vcf"],
    "rank": [
        "vaxrank/ranked.csv",
        "vaxrank/epitopes.tsv.gz",
        "vaxrank/isovar.csv",
        "vaxrank/dossier.json",
        "vaxrank/antigens.json",
        "vaxrank/neoepitopes.csv",
        "vaxrank/passing.csv",
        "vaxrank/report.txt",
        "vaxrank/report.json",
        "audit.yaml",
    ],
    "rank_unified": [
        "vaxrank/ranked.csv",
        pins.rank_unified_epitopes_relpath(),
        "vaxrank/isovar.csv",
        "vaxrank/tumor_board_report.yaml",
        "vaxrank/antigens.json",
        "vaxrank/neoepitopes.csv.gz",
        "vaxrank/passing.csv",
        "vaxrank/report.txt",
        "vaxrank/report.json",
        "vaxrank/peptide/manifest.json",
        "vaxrank/peptide/vaccine.fasta",
        "vaxrank/peptide/order_form.csv",
        "vaxrank/mrna/manifest.json",
        "vaxrank/mrna/full.fasta",
        "vaxrank/mrna/cds.fasta",
        "vaxrank/mrna/no_polyA.fasta",
        "vaxrank/mrna/mrna-sequence-parts.csv",
        "audit.yaml",
    ],
    "verify": ["verified.txt"],
    "probe": ["devices.txt", "image.json"],
}


def is_somatic_shard_role(role: str) -> bool:
    """Return True when ``role`` names a sub-genome somatic calling shard stage."""
    return role.startswith("somatic_shard_")


def is_call_phase_shard_role(role: str) -> bool:
    """Return True when ``role`` names a fused whole-chromosome call+phase+SV shard stage."""
    return role.startswith("call_phase_shard_")


_ALIGN_CHUNK_RE = re.compile(r"^(normal|tumor)_chunk_(\d+)$")


def is_align_chunk_role(role: str) -> bool:
    """Return True when ``role`` names a Wave 1 multi-VM DNA alignment chunk stage.

    Parameters
    ----------
    role : str
        Workflow stage identifier.

    Returns
    -------
    bool
        Whether the stage is a numbered normal or tumor alignment worker.
    """
    return _ALIGN_CHUNK_RE.match(role) is not None


def align_chunk_assay_and_index(role: str) -> tuple[str, int]:
    """Parse ``('normal' | 'tumor', chunk_index)`` from a Wave 1 chunk stage ID.

    Parameters
    ----------
    role : str
        Workflow stage identifier.

    Returns
    -------
    tuple[str, int]
        DNA assay role and zero-based worker index.
    """
    match = _ALIGN_CHUNK_RE.match(role)
    if match is None:
        raise ValueError(f"Not a Wave 1 alignment chunk role: {role!r}")
    return match.group(1), int(match.group(2))


def wave1_dna_roles(wave1_chunks: int = 1) -> tuple[str, ...]:
    """Return Wave 1 DNA stage IDs for ``wave1_chunks`` parallel VMs per assay (1..4).

    Parameters
    ----------
    wave1_chunks : int, default=1
        CPU workers per DNA assay.

    Returns
    -------
    tuple[str, ...]
        All normal workers followed by all tumor workers.
    """
    n = wave1_chunks
    if type(n) is not int or not 1 <= n <= 4:
        raise ValueError(f"wave1_chunks must be between 1 and 4 (got {wave1_chunks!r})")
    if n == 1:
        return ("normal", "tumor")
    return (
        *(f"normal_chunk_{k}" for k in range(n)),
        *(f"tumor_chunk_{k}" for k in range(n)),
    )


def is_temp_stage_role(role: str) -> bool:
    """Return True when all outputs of ``role`` are ephemeral scratch handoffs."""
    return (
        role in FUSED_TEMP_ROLES
        or is_align_chunk_role(role)
        or is_somatic_shard_role(role)
        or is_call_phase_shard_role(role)
    )


def fused_role_key(role: str) -> str:
    """Normalize a concrete shard or Wave 1 chunk stage ID to its profile key."""
    if is_call_phase_shard_role(role):
        return "call_phase_shard"
    if is_somatic_shard_role(role):
        return "somatic_shard"
    if is_align_chunk_role(role):
        return align_chunk_assay_and_index(role)[0]
    return role


def fused_fast_roles(somatic_shards: int = 6) -> tuple[str, ...]:
    """Return the ordered stage roles for the ``fast`` sharded-DeepSomatic DAG.

    Parameters
    ----------
    somatic_shards : int, default=6
        Number of genomic DeepSomatic calling shards (>= 1).

    Returns
    -------
    tuple[str, ...]
        Ordered stage IDs from alignment through ``rank_unified``.
    """
    if somatic_shards < 1:
        raise ValueError("somatic_shards must be >= 1")
    if somatic_shards == 1:
        return (*FUSED_ALIGN_ROLES, "germline", "somatic", "phase", "rank_unified")
    shard_roles = tuple(f"somatic_shard_{i:02d}" for i in range(somatic_shards))
    return (*FUSED_ALIGN_ROLES, "germline", *shard_roles, "somatic_gather", "phase", "rank_unified")


def fused_ultra_roles(
    num_shards: int = 6,
    *,
    include_rna: bool = True,
    wave1_chunks: int = 1,
) -> tuple[str, ...]:
    """Return the ordered stage roles for the fused whole-chromosome ``ultra`` DAG.

    Parameters
    ----------
    num_shards : int, default=6
        Number of balanced whole-chromosome ``call_phase_shard_*`` workers (>= 1).
    include_rna : bool, default=True
        Whether to include the concurrent bulk ``rna`` alignment/quant/fusion stage.
    wave1_chunks : int, default=1
        Number of parallel Wave 1 alignment VMs per long-read DNA assay (1..4).

    Returns
    -------
    tuple[str, ...]
        Ordered stage IDs from Wave 1 alignment through Wave 3 ``rank_unified``.
    """
    if num_shards < 1:
        raise ValueError("num_shards must be >= 1")
    dna_roles = wave1_dna_roles(wave1_chunks)
    wave1 = (*dna_roles, "rna") if include_rna else dna_roles
    shard_roles = tuple(f"call_phase_shard_{i:02d}" for i in range(num_shards))
    return (*wave1, *shard_roles, "rank_unified")


def fused_stage_resource_profile(
    role: str,
    *,
    preferred_gpu: str | None = "G4",
    pinned_gpu: str | None = None,
    gpu_align: bool = False,
    pipeline_profile: str = "ultra",
) -> ResourceProfile:
    """Return the backend-agnostic capability :class:`ResourceProfile` for a fused DAG stage.

    Declares minimum and desired vCPUs, host RAM, disk/NVMe, GPU count, VRAM, Tensor Core
    generation, and timeout without coupling to cloud-specific SKU names or zone lists.

    Parameters
    ----------
    role : str
        Concrete stage ID (e.g., ``"normal"``, ``"rna"``, ``"call_phase_shard_00"``, ``"rank_unified"``).
    preferred_gpu : str or None, default="G4"
        Optional soft accelerator family preference when no GPU is explicitly pinned.
    pinned_gpu : str or None, default=None
        Optional hard accelerator requirement (e.g., ``"H100"``, ``"L4"``, ``"T4"``).
    gpu_align : bool, default=False
        When True, request 1 GPU for Wave 1 alignment stages instead of high-core CPU nodes.
    pipeline_profile : str, default="ultra"
        Execution profile (``"ultra"`` or ``"fast"``).

    Returns
    -------
    ResourceProfile
        Declarative resource requirements suitable for any ``runplz`` backend.
    """
    pkey = fused_role_key(role)
    wl_key = f"magnetar.{pkey}.v2"
    if gpu_align and pkey in ("normal", "tumor", "rna"):
        return ResourceProfile(
            min_cpu=24,
            desired_cpu=48,
            min_memory_gb=96,
            desired_memory_gb=180,
            min_gpus=1,
            desired_gpus=1,
            min_gpu_memory_gb=24,
            desired_gpu_memory_gb=96,
            local_nvme_gb=None,
            max_hourly_usd=10.0,
            min_disk_gb=1000,
            timeout_seconds=45 * 60,
            preferred_gpu=None if pinned_gpu else preferred_gpu,
            gpu=pinned_gpu,
            bottleneck="gpu_bound",
            workload_key=wl_key,
        )
    if pkey in ("normal", "tumor", "phase"):
        if pipeline_profile == "ultra" and pkey in ("normal", "tumor"):
            return ResourceProfile(
                min_cpu=128,
                desired_cpu=224,
                min_memory_gb=512,
                desired_memory_gb=896,
                local_nvme_gb=None,
                max_hourly_usd=11.0,
                min_disk_gb=1000,
                timeout_seconds=45 * 60,
                bottleneck="cpu_bound",
                workload_key=wl_key,
            )
        return ResourceProfile(
            min_cpu=128,
            desired_cpu=176,
            min_memory_gb=512,
            desired_memory_gb=704,
            local_nvme_gb=3000,
            min_disk_gb=1000,
            timeout_seconds=45 * 60,
            bottleneck="cpu_bound",
            workload_key=wl_key,
        )
    if pkey == "rna":
        if pipeline_profile == "ultra":
            return ResourceProfile(
                min_cpu=112,
                desired_cpu=224,
                min_memory_gb=448,
                desired_memory_gb=896,
                local_nvme_gb=None,
                max_hourly_usd=11.0,
                min_disk_gb=1000,
                timeout_seconds=75 * 60,
                bottleneck="cpu_bound",
                workload_key=wl_key,
            )
        return ResourceProfile(
            min_cpu=64,
            desired_cpu=88,
            min_memory_gb=256,
            desired_memory_gb=352,
            local_nvme_gb=3000,
            min_disk_gb=1000,
            timeout_seconds=75 * 60,
            bottleneck="cpu_bound",
            workload_key=wl_key,
        )
    if pkey == "somatic_gather":
        return ResourceProfile(
            min_cpu=16,
            desired_cpu=16,
            min_memory_gb=64,
            desired_memory_gb=64,
            max_hourly_usd=1.5,
            min_disk_gb=1000,
            timeout_seconds=15 * 60,
            bottleneck="balanced",
            workload_key=wl_key,
        )
    if pkey == "germline":
        germ_pin = None if pinned_gpu == "H100" else pinned_gpu
        germ_pref = preferred_gpu if pinned_gpu == "H100" else (None if pinned_gpu else preferred_gpu)
        return ResourceProfile(
            min_cpu=48,
            desired_cpu=192,
            min_memory_gb=384,
            desired_memory_gb=720,
            min_gpus=2,
            desired_gpus=4,
            min_gpu_memory_gb=16,
            desired_gpu_memory_gb=96,
            min_total_vram_gb=64,
            min_tensor_cores=640,
            min_tensor_core_gen=2,
            min_gpu_tflops=250.0,
            min_vcpu_per_gpu=12.0,
            max_hourly_usd=20.0,
            gpu=germ_pin,
            preferred_gpu=germ_pref,
            bottleneck="cpu_bound",
            min_disk_gb=1000,
            timeout_seconds=60 * 60,
            workload_key=wl_key,
        )
    if pkey in ("somatic", "somatic_shard", "call_phase_shard", "probe"):
        is_shard = pkey in ("somatic_shard", "call_phase_shard")
        is_ultra_shard = pkey == "call_phase_shard" and pipeline_profile == "ultra"
        timeout_min = (
            25
            if pkey == "probe"
            else (45 if is_ultra_shard else (60 if pkey == "call_phase_shard" else (45 if is_shard else 210)))
        )
        min_tc_gen = 3 if (is_ultra_shard and pinned_gpu != "T4") else 2
        return ResourceProfile(
            min_cpu=24 if is_ultra_shard else 48,
            desired_cpu=52 if is_ultra_shard else (96 if is_shard else 192),
            min_memory_gb=180 if is_ultra_shard else 340,
            desired_memory_gb=360 if is_ultra_shard else (360 if is_shard else 720),
            min_gpus=1 if is_ultra_shard else 2,
            desired_gpus=2 if is_shard else 4,
            min_gpu_memory_gb=16,
            desired_gpu_memory_gb=80,
            min_total_vram_gb=64,
            min_tensor_cores=320 if is_ultra_shard else 640,
            min_tensor_core_gen=min_tc_gen,
            min_gpu_tflops=200.0 if is_ultra_shard else 250.0,
            min_vcpu_per_gpu=12.0,
            max_hourly_usd=15.0 if is_ultra_shard else (18.0 if is_shard else 20.0),
            gpu=pinned_gpu,
            preferred_gpu=None if pinned_gpu else preferred_gpu,
            bottleneck="gpu_bound" if is_ultra_shard else "cpu_bound",
            min_disk_gb=1000,
            timeout_seconds=timeout_min * 60,
            workload_key=wl_key,
        )
    if pkey == "rank_unified":
        is_ultra = pipeline_profile == "ultra"
        rank_pin = pinned_gpu
        if pinned_gpu and pinned_gpu != "T4" and not (is_ultra and pinned_gpu == "G4"):
            rank_pin = "L4"
        rank_pref = preferred_gpu if (is_ultra and preferred_gpu) else "L4"
        return ResourceProfile(
            min_cpu=24 if is_ultra else 16,
            desired_cpu=32 if is_ultra else 24,
            min_memory_gb=96 if is_ultra else 64,
            desired_memory_gb=128 if is_ultra else 96,
            min_gpus=1,
            desired_gpus=1,
            min_gpu_memory_gb=16,
            desired_gpu_memory_gb=24,
            min_tensor_core_gen=3 if (is_ultra and pinned_gpu != "T4") else 2,
            max_hourly_usd=10.0 if is_ultra else 5.0,
            gpu=rank_pin,
            preferred_gpu=None if rank_pin else rank_pref,
            bottleneck="balanced",
            min_disk_gb=1000,
            timeout_seconds=75 * 60,
            workload_key=wl_key,
        )
    raise ValueError(f"Unknown fast stage role: {role!r}")


def fused_stage_outputs_map(
    roles: Sequence[str],
    *,
    ultra: bool,
    local: bool,
    wgs_format: str,
    chr_shards: Sequence[Any] = (),
    shard_map: Mapping[str, Any] | None = None,
    call_phase_map: Mapping[str, Any] | None = None,
    recover_translocations: bool = False,
    emit_per_chrom_cram: bool = False,
) -> dict[str, list[str]]:
    """Compute declared output filenames for every stage in a fused or legacy DAG.

    Parameters
    ----------
    roles : sequence of str
        Ordered stage IDs in the workflow.
    ultra : bool
        True for whole-chromosome sharded ``ultra`` topology.
    local : bool
        True for local fixture execution.
    wgs_format : str
        Wave 1->2 alignment format (``"cram"`` or ``"bam"``).
    chr_shards : sequence of GenomicShard, optional
        Balanced whole-chromosome shards for ``ultra`` mode.
    shard_map : mapping, optional
        Mapping from ``somatic_shard_*`` role to genomic shard spec.
    call_phase_map : mapping, optional
        Mapping from ``call_phase_shard_*`` role to genomic shard spec.
    recover_translocations : bool, default=False
        When True, emit per-shard translocation sidecar BAMs and ``translocation-recovery.yaml``.

    Returns
    -------
    dict[str, list[str]]
        Mapping from stage role to ordered declared output filenames.
    """
    shard_map_eff = shard_map or {}
    call_phase_map_eff = call_phase_map or {}
    wgs_idx = "bai" if wgs_format == "bam" else "crai"
    outputs_by_role: dict[str, list[str]] = {}
    for role in roles:
        if role in shard_map_eff:
            sid = shard_map_eff[role].shard_id
            outputs_by_role[role] = [f"{sid}.vcf.gz", f"{sid}.vcf.gz.tbi"]
        elif role in call_phase_map_eff:
            sid = call_phase_map_eff[role].shard_id
            shard_outs = [
                f"germline_{sid}.vcf.gz",
                f"germline_{sid}.vcf.gz.tbi",
                f"somatic_{sid}.vcf.gz",
                f"somatic_{sid}.vcf.gz.tbi",
                f"phased_{sid}.vcf.gz",
                f"phased_{sid}.vcf.gz.tbi",
                f"sv_{sid}.vcf.gz",
                f"sv_{sid}.vcf.gz.tbi",
                f"phase_{sid}.tsv",
                f"cn_bins_{sid}.json",
            ]
            if recover_translocations:
                shard_outs.extend(
                    [
                        f"tumor_transloc_{sid}.bam",
                        f"tumor_transloc_{sid}.bam.bai",
                        f"normal_transloc_{sid}.bam",
                        f"normal_transloc_{sid}.bam.bai",
                        f"tumor_global_stats_{sid}.json",
                        f"normal_global_stats_{sid}.json",
                    ]
                )
            outputs_by_role[role] = shard_outs
        elif ultra and (role in ("normal", "tumor") or is_align_chunk_role(role)):
            if emit_per_chrom_cram:
                chrom_ids = list(dict.fromkeys(r[0] for s in chr_shards for r in s.regions))
                aln_outs = [
                    f"{role}_{chrom}.{ext}" for chrom in chrom_ids for ext in (wgs_format, f"{wgs_format}.{wgs_idx}")
                ]
            else:
                aln_outs = [
                    f"{role}_{s.shard_id}.{ext}" for s in chr_shards for ext in (wgs_format, f"{wgs_format}.{wgs_idx}")
                ]
            if is_align_chunk_role(role):
                aln_outs.append(f"{role}.shard-counts.json")
            outputs_by_role[role] = aln_outs
        elif not local and role in ("normal", "tumor") and wgs_format == "cram":
            outputs_by_role[role] = [f"{role}.cram", f"{role}.cram.crai"]
        elif ultra and role == "rank_unified":
            rank_outs = [
                *FUSED_STAGE_FILES["rank_unified"],
                "germline.vcf.gz",
                "germline.vcf.gz.tbi",
                "somatic.vcf.gz",
                "somatic.vcf.gz.tbi",
                "phased.vcf.gz",
                "phased.vcf.gz.tbi",
                "sv.vcf.gz",
                "sv.vcf.gz.tbi",
            ]
            if recover_translocations:
                rank_outs.append("translocation-recovery.yaml")
            outputs_by_role[role] = rank_outs
        else:
            outputs_by_role[role] = list(
                FUSED_READS_OUTPUTS[role] if local and role in FUSED_ALIGN_ROLES else FUSED_STAGE_FILES[role]
            )
    return outputs_by_role


def fused_stage_dependencies_and_inputs(
    role: str,
    *,
    roles: Sequence[str],
    outputs_by_role: Mapping[str, Sequence[str]],
    call_phase_map: Mapping[str, Any] | None = None,
    shard_roles: Sequence[str] = (),
    call_phase_roles: Sequence[str] = (),
    wgs_format: str = "cram",
    local: bool = False,
    include_sv_fusion: bool = True,
    phase_inputs: Sequence[str] = FUSED_PHASE_INPUTS,
    emit_per_chrom_cram: bool = False,
) -> tuple[tuple[str, ...], list[str]]:
    """Compute upstream stage dependencies and input filenames for one fused DAG stage.

    Parameters
    ----------
    role : str
        Stage role to wire.
    roles : sequence of str
        All roles present in the workflow.
    outputs_by_role : mapping
        Output filenames keyed by stage role from :func:`fused_stage_outputs_map`.
    call_phase_map : mapping, optional
        Mapping from ``call_phase_shard_*`` role to genomic shard spec.
    shard_roles : sequence of str, optional
        All ``somatic_shard_*`` roles in ``fast`` mode.
    call_phase_roles : sequence of str, optional
        All ``call_phase_shard_*`` roles in ``ultra`` mode.
    wgs_format : str, default="cram"
        Wave 1->2 alignment format (``"cram"`` or ``"bam"``).
    local : bool, default=False
        True for local fixture execution.
    include_sv_fusion : bool, default=True
        When True, wire ``sv.vcf.gz(.tbi)`` from ``phase`` into ``rank_unified``.
    phase_inputs : sequence of str, default=("phased.vcf.gz", "phased.vcf.gz.tbi")
        Base phased VCF artifacts wired from ``phase``.

    Returns
    -------
    tuple[tuple[str, ...], list[str]]
        ``(depends_on, inputs)`` for the stage.
    """
    wgs_idx = "bai" if wgs_format == "bam" else "crai"
    has_rna = "rna" in roles
    if is_align_chunk_role(role):
        deps: tuple[str, ...] = ()
    elif is_somatic_shard_role(role) or is_call_phase_shard_role(role):
        chunks = tuple(r for r in roles if is_align_chunk_role(r))
        deps = chunks or ("normal", "tumor")
    elif role == "somatic_gather":
        deps = tuple(shard_roles)
    elif role == "rank_unified":
        if call_phase_roles:
            deps = (*call_phase_roles, "rna") if has_rna else tuple(call_phase_roles)
        else:
            somatic_parent = "somatic_gather" if "somatic_gather" in roles else "somatic"
            deps = (somatic_parent, "phase", "rna") if has_rna else (somatic_parent, "phase")
    else:
        deps = FUSED_LEGACY_DEPS[role]

    call_phase_map_eff = call_phase_map or {}
    inputs: list[str] = []
    if role in call_phase_map_eff:
        shard_obj = call_phase_map_eff[role]
        prefixes = deps
        if emit_per_chrom_cram:
            chroms = list(dict.fromkeys(r[0] for r in shard_obj.regions))
            inputs = [
                f"{prefix}_{chrom}.{ext}"
                for prefix in prefixes
                for chrom in chroms
                for ext in (wgs_format, f"{wgs_format}.{wgs_idx}")
            ]
        else:
            sid = shard_obj.shard_id
            inputs = [
                f"{prefix}_{sid}.{ext}"
                for prefix in prefixes
                for ext in (wgs_format, f"{wgs_format}.{wgs_idx}")
            ]
        if any(is_align_chunk_role(parent) for parent in deps):
            inputs.extend(f"{prefix}.shard-counts.json" for prefix in prefixes)
    else:
        for parent in deps:
            if role == "evidence" and parent == "phase":
                inputs.extend(phase_inputs)
            elif role == "rank_unified" and parent == "phase":
                inputs.extend(phase_inputs)
                if include_sv_fusion:
                    inputs.extend(("sv.vcf.gz", "sv.vcf.gz.tbi"))
            else:
                inputs.extend(outputs_by_role[parent])
    return deps, inputs


@dataclass(frozen=True, slots=True)
class UltraDagConfig:
    """Configuration for building a backend-agnostic fused whole-chromosome ``ultra`` DAG.

    Parameters
    ----------
    shard_count : int, default=6
        Target number of balanced whole-chromosome ``call_phase_shard_*`` workers.
    wgs_format : str, default="cram"
        Wave 1->2 alignment handoff format (``"cram"`` or ``"bam"``).
    subset_contigs : tuple[str, ...], default=()
        Optional contig subset (e.g., ``("chr20",)``) for full-depth smoke validation.
    preferred_gpu : str or None, default=None
        Optional soft GPU family preference passed to :class:`ResourceProfile`.
    pinned_gpu : str or None, default=None
        Optional hard GPU model pin passed to :class:`ResourceProfile`.
    gpu_align : bool, default=False
        When True, request GPU alignment workers instead of high-core CPU nodes.
    recover_translocations : bool, default=True
        When True (and ``shard_count > 1``), emit cross-shard translocation sidecars.
    container_image : str, default="ubuntu:24.04"
        Default stage container image for containerized runplz backends.
    wave1_chunks : int, default=1
        Number of independent CPU workers per long-read DNA assay (1 to 4).
    """

    shard_count: int = 6
    wgs_format: str = "cram"
    subset_contigs: tuple[str, ...] = ()
    preferred_gpu: str | None = None
    pinned_gpu: str | None = None
    gpu_align: bool = False
    recover_translocations: bool = True
    emit_per_chrom_cram: bool = False
    container_image: str = "ubuntu:24.04"
    wave1_chunks: int = 1

    def __post_init__(self) -> None:
        if self.shard_count < 1:
            raise ValueError(f"UltraDagConfig.shard_count must be >= 1, got {self.shard_count}")
        wave1_dna_roles(self.wave1_chunks)
        if self.wave1_chunks > 1 and (self.gpu_align or self.subset_contigs):
            raise ValueError("Wave 1 chunks require full-genome CPU alignment")
        fmt = str(self.wgs_format or "cram").strip().lower()
        if fmt not in ("cram", "bam"):
            raise ValueError(f"UltraDagConfig.wgs_format must be 'cram' or 'bam', got {self.wgs_format!r}")
        object.__setattr__(self, "wgs_format", fmt)


def select_fused_ultra_assays(
    manifest: PatientManifest,
    *,
    allow_realign: bool = False,
) -> tuple[AssayInput, AssayInput, AssayInput | None]:
    """Select the matched tumor DNA, normal DNA, and optional bulk RNA assays for the ultra DAG.

    Parameters
    ----------
    manifest : PatientManifest
        Parsed patient manifest.
    allow_realign : bool, default=False
        Whether assays declaring ``realign: true`` are authorized.

    Returns
    -------
    tuple[AssayInput, AssayInput, AssayInput | None]
        ``(tumor_dna, normal_dna, tumor_rna)`` assays.
    """
    dna_assays = [a for a in manifest.assays if a.assay_type in ("wgs", "wes")]
    tumor_dna = next((a for a in dna_assays if a.role == "tumor" and a.assay_type == "wgs"), None) or next(
        (a for a in dna_assays if a.role == "tumor"), None
    )
    normal_dna = next((a for a in dna_assays if a.role == "normal" and a.assay_type == "wgs"), None) or next(
        (a for a in dna_assays if a.role == "normal"), None
    )
    if tumor_dna is None or normal_dna is None:
        raise ValueError(
            "Fused ultra DAG requires both a tumor DNA and matched-normal DNA assay "
            f"(patient={manifest.patient_id!r}, assays={[a.assay_id for a in manifest.assays]})"
        )
    tumor_rna = next((a for a in manifest.assays if a.role == "tumor" and a.assay_type == "bulk_rna"), None)
    for assay in (tumor_dna, normal_dna, *([tumor_rna] if tumor_rna is not None else [])):
        if assay.realign and not allow_realign:
            raise ValueError(
                f"Assay {assay.assay_id!r} requests realignment (`realign: true`). "
                "Pass `allow_realign=True` (or `--allow-realign`) to explicitly authorize realignment."
            )
    return tumor_dna, normal_dna, tumor_rna


def build_fused_ultra_workflow(
    manifest: PatientManifest | str | Path,
    *,
    output: str = "./magnetar_out",
    run_name: str | None = None,
    runtime: BackendRuntimeConfig | str | Path | None = None,
    config: UltraDagConfig | None = None,
    allow_realign: bool = False,
) -> WorkflowSpec:
    """Compile a :class:`PatientManifest` into a backend-agnostic fused ``ultra`` :class:`WorkflowSpec`.

    Produces the exact multi-wave whole-chromosome sharded DAG topology (Wave 1 sharded
    alignment + concurrent RNA -> Wave 2 fused ``call_phase_shard_*`` -> Wave 3
    ``rank_unified``) using pure capability-based :class:`ResourceProfile` demands with
    zero cloud-provider SKU or zone coupling, ready for Slurm, GCP, AWS, Modal, SSH,
    Brev, or local ``runplz`` execution.

    Parameters
    ----------
    manifest : PatientManifest or str or Path
        Patient manifest object or path to YAML/JSON manifest.
    output : str, default="./magnetar_out"
        Base output directory or object-storage URI.
    run_name : str, optional
        Optional human-readable run name appended via :func:`named_run_metadata`.
    runtime : BackendRuntimeConfig or str or Path, optional
        Target ``runplz`` runtime configuration or site profile path.
    config : UltraDagConfig, optional
        Fused DAG topology parameters (shard count, CRAM/BAM format, contig subset).
    allow_realign : bool, default=False
        Authorize assays that request realignment of pre-aligned BAM/CRAM files.

    Returns
    -------
    WorkflowSpec
        Validated, backend-agnostic fused ultra workflow specification.
    """
    if not isinstance(manifest, PatientManifest):
        manifest = load_patient_manifest(manifest)
    if runtime is None:
        rt = BackendRuntimeConfig()
    elif isinstance(runtime, (str, Path)):
        rt = load_runtime_profile(runtime)
    else:
        rt = runtime

    cfg = config or UltraDagConfig()
    if rt.mirror:
        manifest = manifest.with_mirror(rt.mirror)
    tumor_dna, normal_dna, tumor_rna = select_fused_ultra_assays(manifest, allow_realign=allow_realign)
    if tumor_dna.platform != normal_dna.platform:
        raise ValueError("The fused caller requires matched DNA platforms")
    if tumor_dna.platform == "ont" and cfg.gpu_align:
        raise ValueError("ONT WGS requires CPU minimap2 alignment")
    for dna_assay in (normal_dna, tumor_dna):
        if (dna_assay.assay_type != "wgs" or dna_assay.platform not in ("pacbio_hifi", "ont")
                or dna_assay.all_fastq_2):
            raise ValueError(
                "The fused caller is only supported for independent single-end long-read WGS "
                f"(pacbio_hifi or ont), got {dna_assay.assay_id!r}"
            )
    if tumor_rna is not None and tumor_rna.platform != "pacbio_hifi":
        raise ValueError("The cloud RNA worker requires PacBio Kinnex RNA")

    run = named_run_metadata(run_name, sample=manifest.patient_id)
    out_uri = f"{str(output).rstrip('/')}/{run['run_id']}" if run else str(output).rstrip("/")

    subset_contigs = sharding.parse_subset_contigs(cfg.subset_contigs)
    subset_lengths = (
        {c: sharding.GRCH38_CONTIG_LENGTHS[c] for c in subset_contigs} if subset_contigs else None
    )
    eff_shards = min(cfg.shard_count, len(subset_contigs)) if subset_contigs else cfg.shard_count
    chr_shards = sharding.whole_chromosome_shards(
        eff_shards,
        contig_lengths=subset_lengths,
        contig_weights=sharding.CALIBRATED_FUSED_SHARD_WEIGHTS,
    )

    roles = fused_ultra_roles(
        len(chr_shards),
        include_rna=(tumor_rna is not None),
        wave1_chunks=cfg.wave1_chunks,
    )
    call_phase_roles = tuple(r for r in roles if is_call_phase_shard_role(r))
    call_phase_map = dict(zip(call_phase_roles, chr_shards, strict=True))
    recover_transloc = bool(cfg.recover_translocations and len(chr_shards) > 1)
    is_local = rt.backend == "local"
    wgs_fmt = "bam" if is_local else cfg.wgs_format

    outputs_by_role = fused_stage_outputs_map(
        roles,
        ultra=True,
        local=False,
        wgs_format=wgs_fmt,
        chr_shards=chr_shards,
        call_phase_map=call_phase_map,
        recover_translocations=recover_transloc,
        emit_per_chrom_cram=cfg.emit_per_chrom_cram,
    )

    pinned_gpu = cfg.pinned_gpu or rt.gpu_model
    preferred_gpu = None if pinned_gpu else cfg.preferred_gpu
    stages: list[StageSpec] = []
    for role in roles:
        deps, stage_inputs = fused_stage_dependencies_and_inputs(
            role,
            roles=roles,
            outputs_by_role=outputs_by_role,
            call_phase_map=call_phase_map,
            call_phase_roles=call_phase_roles,
            wgs_format=wgs_fmt,
            local=False,
            include_sv_fusion=True,
            emit_per_chrom_cram=cfg.emit_per_chrom_cram,
        )
        required = outputs_by_role[role]
        resources = fused_stage_resource_profile(
            role,
            preferred_gpu=preferred_gpu,
            pinned_gpu=pinned_gpu,
            gpu_align=cfg.gpu_align,
            pipeline_profile="ultra",
        )
        if is_local:
            resources = replace(
                resources,
                min_cpu=min(resources.min_cpu, 4),
                desired_cpu=min(resources.desired_cpu or 4, 8),
                min_memory_gb=min(resources.min_memory_gb, 8),
                desired_memory_gb=min(resources.desired_memory_gb or 8, 16),
                min_disk_gb=min(resources.min_disk_gb or 100, 100),
            )
        params: dict[str, str] = {
            "pipeline_profile": "ultra",
            "wgs_format": wgs_fmt,
        }
        assay = normal_dna if fused_role_key(role) == "normal" else tumor_dna
        if role != "rna":
            params["dna_platform"] = assay.platform
        if role in call_phase_map:
            params["shard_id"] = call_phase_map[role].shard_id
            params["shard_regions_json"] = json.dumps(call_phase_map[role].regions)
            if cfg.wave1_chunks > 1:
                params["wave1_chunks"] = str(cfg.wave1_chunks)
        elif role in ("normal", "tumor") or is_align_chunk_role(role):
            if cfg.emit_per_chrom_cram:
                emit_specs = sharding.per_chromosome_emit_specs(subset_lengths)
                params["emit_chr_shards_json"] = json.dumps(
                    [[sid, [list(r) for r in regs]] for sid, regs in emit_specs]
                )
            else:
                params["emit_chr_shards_json"] = json.dumps(
                    [[s.shard_id, [list(r) for r in s.regions]] for s in chr_shards]
                )
            if is_align_chunk_role(role):
                assay_name, chunk_idx = align_chunk_assay_and_index(role)
                params["wave1_chunk_assay"] = assay_name
                params["wave1_chunk_stride"] = str(cfg.wave1_chunks)
                params["wave1_chunk_offset"] = str(chunk_idx)
        elif role == "rank_unified":
            params["shard_chrom_map_json"] = json.dumps(
                {r[0]: s.shard_id for s in chr_shards for r in s.regions}
            )
        if subset_contigs:
            params["subset_contigs_json"] = json.dumps(list(subset_contigs))

        stages.append(
            StageSpec(
                stage_id=role,
                tool=fused_role_key(role),
                modality=tumor_rna.platform if role == "rna" and tumor_rna is not None else assay.platform,
                container_image=cfg.container_image,
                resources=resources,
                depends_on=deps,
                inputs={p: p for p in stage_inputs},
                outputs={p: p for p in required},
                temp_outputs=tuple(required) if is_temp_stage_role(role) else (),
                params=params,
                command_template=("python", "-m", "magnetar.cloud_pipeline.worker", role),
            )
        )

    eff_rt = replace(
        rt,
        max_workers=max(rt.max_workers, len(chr_shards) + 2 * cfg.wave1_chunks + 1),
        max_gpus=max(rt.max_gpus or 0, 64 if not is_local else (rt.max_gpus or 1)),
    )
    patient_slug = re.sub(r"[^a-z0-9_-]+", "-", manifest.patient_id.lower()).strip("-_") or "patient"
    metadata: dict[str, Any] = {
        "schema": ULTRA_DAG_SCHEMA,
        "pipeline_profile": "ultra",
        "shard_count": len(chr_shards),
        "wave1_chunks": cfg.wave1_chunks,
        "wgs_format": wgs_fmt,
        "recover_translocations": recover_transloc,
        "emit_per_chrom_cram": cfg.emit_per_chrom_cram,
        "patient": {
            "patient_id": manifest.patient_id,
            "cancer_type": manifest.cancer_type,
            "hla_alleles": list(manifest.existing_mhc_alleles),
            "genome_build": manifest.genome_build,
            "tumor_purity": tumor_dna.tumor_purity if tumor_dna.tumor_purity is not None else manifest.tumor_purity,
        },
        "selected_assays": {
            "tumor_dna": tumor_dna.assay_id,
            "normal_dna": normal_dna.assay_id,
            **({"tumor_rna": tumor_rna.assay_id} if tumor_rna is not None else {}),
        },
    }
    if subset_contigs:
        metadata["subset_contigs"] = list(subset_contigs)
    if run:
        metadata["run"] = run

    return WorkflowSpec(
        name=f"magnetar-{patient_slug}-ultra",
        patient_id=manifest.patient_id,
        stages=tuple(stages),
        runtime=eff_rt,
        metadata=metadata,
        output_uri=out_uri,
    )
