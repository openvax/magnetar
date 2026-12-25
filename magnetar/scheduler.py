"""Autonomous hardware-aware scheduler, host auto-probe, and decision logger for Magnetar.

Given a complete workflow specification (stages with CPU/GPU implementations, data sizes,
input/output locations), available backends/sites/machines, a target wall-clock latency
(default ``<1hr`` / 3600s), machine-count limits, and budget cap, the scheduler:

1. Determines how many machines of which hardware specs to provision per DAG wave
   (including dynamic sharding when a single worker would breach the ``<1hr`` target).
2. Chooses the right implementation on each machine (preferring GPU tools on GPU machines
   and canonical single tools per step, while honoring per-stage ``gpu`` / ``cpu`` overrides).
3. Explicitly flags any output-semantics differences and required post-processing
   normalization whenever CPU/GPU tool splits diverge.
4. Logs every placement, tool choice, override, and rejected alternative to
   ``schedule_plan.json`` and ``decisions.jsonl`` for live console + end-of-run reporting.
"""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .cloud import (
    _GCP_HOURLY_USD,
    GcpSite,
    MachineOfferingSpec,
    resolve_gcp_candidates,
)
from .handoff import plan_handoff
from .matching import (
    canonical_gpu_name,
    capability_rank_key,
    evaluate_property_equivalence,
    gpu_capabilities,
)
from .workflow import (
    VALID_ACCELERATION_POLICIES,
    ResourceProfile,
    StageImplementation,
    StageSpec,
    WorkflowSpec,
    render_multicontainer_runplz_script,
    resolve_stage_acceleration_policy,
    save_workflow_spec,
)

SCHEDULE_PLAN_SCHEMA = "magnetar.schedule_plan.v1"

VERIFIED_SHARDABLE_TOOLS: frozenset[str] = frozenset({"deepsomatic", "deepvariant"})

_GRCH38_CHROM_LENGTHS: dict[str, int] = {
    "chr1": 248956422, "chr2": 242193529, "chr3": 198295559, "chr4": 190214555,
    "chr5": 181538259, "chr6": 170805979, "chr7": 159345973, "chr8": 145138636,
    "chr9": 138394717, "chr10": 133797422, "chr11": 135086622, "chr12": 133275309,
    "chr13": 114364328, "chr14": 107043718, "chr15": 101991189, "chr16": 90338345,
    "chr17": 83257441, "chr18": 80373285, "chr19": 58617616, "chr20": 64444167,
    "chr21": 46709983, "chr22": 50818468, "chrX": 156040895, "chrY": 57227415,
}

_GRCH37_CHROM_LENGTHS: dict[str, int] = {
    "1": 249250621, "2": 243199373, "3": 198022430, "4": 191154276,
    "5": 180915260, "6": 171115067, "7": 159138663, "8": 146364022,
    "9": 141213431, "10": 135534747, "11": 135006516, "12": 133851895,
    "13": 115169878, "14": 107349540, "15": 102531392, "16": 90354753,
    "17": 81195210, "18": 78077248, "19": 59128983, "20": 63025520,
    "21": 48129895, "22": 51304566, "X": 155270560, "Y": 59373566,
}


def balance_chromosomes_into_shards(
    num_shards: int,
    *,
    chrom_lengths: Mapping[str, int] | None = None,
    genome_build: str = "GRCh38",
) -> tuple[tuple[str, ...], ...]:
    """Partition chromosomes into ``num_shards`` strictly disjoint length-balanced groups."""
    if type(num_shards) is not int or num_shards < 2:
        raise ValueError(f"num_shards must be an integer >= 2; got {num_shards!r}")
    lengths = dict(chrom_lengths) if chrom_lengths else (
        dict(_GRCH37_CHROM_LENGTHS) if "37" in str(genome_build) else dict(_GRCH38_CHROM_LENGTHS)
    )
    if len(lengths) < num_shards:
        raise ValueError(f"Cannot build {num_shards} disjoint chromosome shards from {len(lengths)} contigs")
    bins: list[list[str]] = [[] for _ in range(num_shards)]
    totals: list[int] = [0] * num_shards
    for chrom, length in sorted(lengths.items(), key=lambda item: (-int(item[1]), item[0])):
        target_idx = min(range(num_shards), key=lambda idx: (totals[idx], idx))
        bins[target_idx].append(chrom)
        totals[target_idx] += int(length)
    return tuple(tuple(b) for b in bins)


def _bind_regions_to_command(
    command_template: tuple[str, ...],
    shell: str | None,
    regions_flag: str,
) -> tuple[tuple[str, ...], str | None]:
    new_cmd = tuple(command_template)
    if new_cmd and not any(tok.startswith("--regions") for tok in new_cmd):
        new_cmd = (*new_cmd, regions_flag)
    new_shell = shell
    if new_shell and "--regions" not in new_shell and ("run_deepsomatic" in new_shell or "run_deepvariant" in new_shell):
            new_shell = new_shell.replace("run_deepsomatic ", f"run_deepsomatic {regions_flag} ", 1).replace(
                "run_deepvariant ", f"run_deepvariant {regions_flag} ", 1
            )
    return new_cmd, new_shell


def apply_verified_genomic_sharding(
    workflow: WorkflowSpec,
    stage_id: str,
    *,
    num_shards: int,
    chrom_lengths: Mapping[str, int] | None = None,
) -> WorkflowSpec:
    """Replace a supported variant-calling stage with disjoint region shards and a real gather (#225).

    Each shard receives strictly disjoint ``--regions`` chromosomes and a unique
    output VCF path under ``shards/``. A deterministic ``bcftools_gather`` stage
    keeps the original ``stage_id`` and output path so every downstream dependency
    remains intact and ``plan_handoff()`` observes unique producers.

    Parameters
    ----------
    workflow : WorkflowSpec
        Workflow containing ``stage_id``.
    stage_id : str
        Identifier of a supported stage (``deepsomatic`` or ``deepvariant``).
    num_shards : int
        Number of disjoint genomic shards (must be >= 2).
    chrom_lengths : Mapping[str, int], optional
        Optional explicit contig lengths; defaults to GRCh38/GRCh37 canonical contigs.

    Returns
    -------
    WorkflowSpec
        New workflow verified to have unique producer outputs via ``plan_handoff()``.
    """
    by_id = workflow.stage_map()
    if stage_id not in by_id:
        raise ValueError(f"Unknown stage_id {stage_id!r} in workflow {workflow.name!r}")
    orig = by_id[stage_id]
    if orig.tool not in VERIFIED_SHARDABLE_TOOLS:
        raise ValueError(
            f"Refusing to shard stage {stage_id!r} (tool={orig.tool!r}): verified disjoint "
            f"sharding and gather is only implemented for {sorted(VERIFIED_SHARDABLE_TOOLS)}."
        )
    if orig.is_scattered:
        raise ValueError(f"Stage {stage_id!r} is already scattered; refusing nested sharding.")
    vcf_out_keys = [k for k, v in orig.outputs.items() if str(v).lower().endswith((".vcf", ".vcf.gz"))]
    if len(vcf_out_keys) != 1 or len(orig.outputs) != 1:
        raise ValueError(
            f"Verified genomic sharding requires exactly one VCF output on stage {stage_id!r}; got {orig.outputs!r}"
        )
    out_key = vcf_out_keys[0]
    orig_out_rel = orig.outputs[out_key]
    orig_out_path = Path(orig_out_rel)
    base_stem = orig_out_path.name
    for ext in (".vcf.gz", ".vcf"):
        if base_stem.lower().endswith(ext):
            base_stem = base_stem[: -len(ext)]
            break
    shard_dir = orig_out_path.parent / "shards"

    partitions = balance_chromosomes_into_shards(
        num_shards,
        chrom_lengths=chrom_lengths,
        genome_build=workflow.genome_build,
    )

    shard_stages: list[StageSpec] = []
    gather_inputs: dict[str, str] = {}
    shard_ids: list[str] = []
    for idx, chroms in enumerate(partitions, start=1):
        sid = f"{stage_id}_shard_{idx:02d}"
        shard_ids.append(sid)
        regions_str = " ".join(chroms)
        regions_flag = f"--regions={','.join(chroms)}"
        shard_rel = str(shard_dir / f"{base_stem}.shard_{idx:02d}.vcf.gz")
        gather_inputs[f"shard_{idx:02d}"] = shard_rel

        sh_cmd, sh_shell = _bind_regions_to_command(orig.command_template, orig.shell, regions_flag)
        new_impls: list[StageImplementation] = []
        for impl in orig.implementations:
            icmd, ishell = _bind_regions_to_command(impl.command_template, impl.shell, regions_flag)
            new_impls.append(
                replace(
                    impl,
                    command_template=icmd,
                    shell=ishell,
                    outputs={out_key: shard_rel},
                    estimated_duration_s=max(30.0, impl.estimated_duration_s / num_shards),
                    max_shards=1,
                )
            )
        shard_stages.append(
            replace(
                orig,
                stage_id=sid,
                outputs={out_key: shard_rel},
                command_template=sh_cmd,
                shell=sh_shell,
                implementations=tuple(new_impls),
                params={
                    **orig.params,
                    "shard_index": str(idx),
                    "num_shards": str(num_shards),
                    "regions": regions_str,
                },
                notes=f"Disjoint shard {idx}/{num_shards} of {stage_id} ({len(chroms)} contigs).",
            )
        )

    shard_placeholders = " ".join("{" + k + "}" for k in sorted(gather_inputs))
    gather_shell = (
        f"bcftools concat -a -D -Oz -o {{{out_key}}} {shard_placeholders}\n"
        f"tabix -p vcf {{{out_key}}}"
    )
    gather_stage = StageSpec(
        stage_id=stage_id,
        tool="bcftools_gather",
        modality=orig.modality,
        container_image=orig.container_image,
        resources=ResourceProfile(min_cpu=4, min_memory_gb=8, timeout_seconds=1800),
        depends_on=tuple(shard_ids),
        inputs=gather_inputs,
        outputs={out_key: orig_out_rel},
        shell=gather_shell,
        implementations=(
            StageImplementation(
                impl_id="bcftools_gather_cpu",
                tool="bcftools_gather",
                container_image=orig.container_image,
                resources=ResourceProfile(min_cpu=4, min_memory_gb=8, timeout_seconds=1800),
                accelerator_mode="cpu",
                canonical=True,
                output_semantics="Deterministic sorted gather of disjoint shard VCFs via bcftools concat.",
                shell=gather_shell,
                inputs=dict(gather_inputs),
                outputs={out_key: orig_out_rel},
                estimated_duration_s=45.0,
                max_shards=1,
            ),
        ),
        params={"gathered_shards": str(num_shards), "source_tool": orig.tool},
        notes=f"Deterministic gather of {num_shards} disjoint {orig.tool} shards for {stage_id}.",
    )

    new_stages: list[StageSpec] = []
    for st in workflow.stages:
        if st.stage_id == stage_id:
            new_stages.extend(shard_stages)
            new_stages.append(gather_stage)
        else:
            new_stages.append(st)

    sharded_wf = replace(
        workflow,
        stages=tuple(new_stages),
        metadata={
            **workflow.metadata,
            "verified_sharded_stages": {
                **dict(workflow.metadata.get("verified_sharded_stages") or {}),
                stage_id: {"num_shards": num_shards, "shards": shard_ids},
            },
        },
    )
    # Verify unique output ownership across the entire resolved graph before returning.
    plan_handoff({s.stage_id: s.to_dict() for s in sharded_wf.stages}, "/check", "check")
    return sharded_wf

_DEFAULT_PROBED_BINARIES: tuple[str, ...] = (
    "pbrun",
    "STAR",
    "minimap2",
    "bwa-mem2",
    "minibwa",
    "run_deepsomatic",
    "strelka2",
    "configureStrelkaSomaticWorkflow.py",
    "run_clairs",
    "severus",
    "manta",
    "configManta.py",
    "piscem",
    "oarfish",
    "samtools",
    "bcftools",
)

_TOOL_REQUIRED_BINARIES: dict[str, tuple[str, ...]] = {
    "parabricks": ("pbrun",),
    "star": ("STAR",),
    "minimap2": ("minimap2",),
    "bwa-mem2": ("bwa-mem2",),
    "minibwa": ("minibwa",),
    "deepsomatic": ("run_deepsomatic",),
    "strelka2": ("configureStrelkaSomaticWorkflow.py", "strelka2"),
    "clairs": ("run_clairs",),
}


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


def _detect_ram_gb() -> int:
    """Return host RAM in GiB using stdlib / OS interfaces."""
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        try:
            for line in meminfo.read_text(encoding="utf-8").splitlines():
                if line.startswith("MemTotal:"):
                    kb = int(line.split()[1])
                    return max(1, round(kb / (1024 * 1024)))
        except (OSError, ValueError, IndexError):
            pass
    if platform.system() == "Darwin":
        try:
            raw = subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True, timeout=5).strip()
            return max(1, round(int(raw) / (1024**3)))
        except (OSError, ValueError, subprocess.SubprocessError):
            pass
    return 16


def _detect_nvidia_gpus() -> tuple[str | None, int, int]:
    """Probe local NVIDIA GPUs via ``nvidia-smi``; returns ``(canonical_gpu, count, per_gpu_vram_gb)``."""
    if shutil.which("nvidia-smi") is None:
        return None, 0, 0
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return None, 0, 0
    gpus: list[tuple[str, int]] = []
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 2:
            continue
        raw_name = parts[0]
        try:
            vram_mib = float(parts[1])
        except ValueError:
            vram_mib = 0.0
        vram_gb = max(1, round(vram_mib / 1024.0)) if vram_mib > 0 else 0
        # Map marketing strings to canonical capability names when recognized.
        canon = _canonicalize_nvidia_smi_name(raw_name, vram_gb)
        gpus.append((canon, vram_gb))
    if not gpus:
        return None, 0, 0
    first_name = gpus[0][0]
    min_vram = min(v for _, v in gpus)
    return first_name, len(gpus), min_vram


def _canonicalize_nvidia_smi_name(raw_name: str, vram_gb: int) -> str:
    upper = raw_name.upper()
    for needle, label in (
        ("RTX PRO 6000", "G4"),
        ("B200", "B200"),
        ("H200", "H200"),
        ("H100", "H100"),
        ("A100", "A100-80GB" if vram_gb >= 70 else "A100-40GB"),
        ("L40S", "L40S"),
        ("L4", "L4"),
        ("A10G", "A10G"),
        ("A10", "A10"),
        ("T4", "T4"),
        ("V100", "V100"),
    ):
        if needle in upper:
            return label
    return canonical_gpu_name(raw_name) or raw_name


def _detect_local_nvme_gb(paths: Sequence[str] = ("/mnt/runplz-scratch", "/mnt/disks/ssd", "/tmp")) -> int:
    best = 0
    for p in paths:
        target = Path(p)
        if not target.exists():
            continue
        try:
            usage = shutil.disk_usage(target)
            gb = int(usage.total // (1024**3))
            best = max(best, gb)
        except OSError:
            continue
    return best


@dataclass(frozen=True)
class HostHardware:
    """Actual compute, accelerator, storage, and binary capabilities observed on one host."""

    hostname: str
    vcpus: int
    memory_gb: int
    gpu: str | None = None
    gpu_count: int = 0
    gpu_memory_gb: int = 0
    local_nvme_gb: int = 0
    available_binaries: tuple[str, ...] = field(default_factory=tuple)
    backend: str = "local"
    zone: str = "local"
    hourly_usd: float = 0.0

    @property
    def has_gpu(self) -> bool:
        return bool(self.gpu and self.gpu_count > 0)

    def has_tool_binary(self, tool: str) -> bool:
        """Return True when the host has an executable for ``tool`` (or no specific binary check applies)."""
        required = _TOOL_REQUIRED_BINARIES.get(tool)
        if not required:
            return True
        if not self.available_binaries:
            # When available_binaries wasn't populated (e.g. remote cloud container scheduling),
            # container images supply the tool binary.
            return True
        avail = set(self.available_binaries)
        return any(bin_name in avail for bin_name in required)

    def to_machine_offering(self) -> MachineOfferingSpec:
        return MachineOfferingSpec(
            name=self.hostname,
            vcpus=self.vcpus,
            memory_gb=self.memory_gb,
            gpu=self.gpu,
            gpu_count=self.gpu_count,
            gpu_memory_gb=self.gpu_memory_gb,
            bundled_nvme_gb=self.local_nvme_gb,
            hourly_usd=self.hourly_usd,
            family="gpu" if self.has_gpu else "cpu",
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "hostname": self.hostname,
            "vcpus": self.vcpus,
            "memory_gb": self.memory_gb,
            "gpu": self.gpu,
            "gpu_count": self.gpu_count,
            "gpu_memory_gb": self.gpu_memory_gb,
            "local_nvme_gb": self.local_nvme_gb,
            "available_binaries": list(self.available_binaries),
            "backend": self.backend,
            "zone": self.zone,
            "hourly_usd": self.hourly_usd,
        }


def detect_host_hardware(
    *,
    probe_nvidia_smi: bool = True,
    tools_to_check: Sequence[str] = _DEFAULT_PROBED_BINARIES,
) -> HostHardware:
    """Auto-probe CPU, RAM, NVIDIA GPUs, scratch disk, and installed binaries on the current machine."""
    vcpus = max(1, os.cpu_count() or 1)
    memory_gb = _detect_ram_gb()
    gpu, gpu_count, gpu_vram = _detect_nvidia_gpus() if probe_nvidia_smi else (None, 0, 0)
    nvme_gb = _detect_local_nvme_gb()
    found_bins = tuple(sorted(name for name in set(tools_to_check) if shutil.which(name) is not None))
    return HostHardware(
        hostname=platform.node() or "localhost",
        vcpus=vcpus,
        memory_gb=memory_gb,
        gpu=gpu,
        gpu_count=gpu_count,
        gpu_memory_gb=gpu_vram,
        local_nvme_gb=nvme_gb,
        available_binaries=found_bins,
        backend="local",
        zone="local",
        hourly_usd=0.0,
    )


def _synthetic_implementation(stage: StageSpec) -> StageImplementation:
    """Wrap a single-implementation StageSpec into a canonical StageImplementation."""
    uses_gpu = stage.resources.uses_gpu
    return StageImplementation(
        impl_id=f"{stage.tool}_{'gpu' if uses_gpu else 'cpu'}",
        tool=stage.tool,
        container_image=stage.container_image,
        resources=stage.resources,
        accelerator_mode="gpu" if uses_gpu else "cpu",
        canonical=True,
        output_semantics=f"Single canonical {stage.tool} implementation.",
        command_template=stage.command_template,
        shell=stage.shell,
        inputs=dict(stage.inputs),
        outputs=dict(stage.outputs),
        params=dict(stage.params),
        estimated_duration_s=min(float(stage.resources.timeout_seconds) * 0.3, 900.0),
        notes=stage.notes,
    )


def stage_implementations(stage: StageSpec) -> tuple[StageImplementation, ...]:
    """Return declared implementations for ``stage`` (or a single canonical wrapper)."""
    if stage.implementations:
        return stage.implementations
    return (_synthetic_implementation(stage),)


@dataclass(frozen=True)
class NormalizationAction:
    """Explicit post-processing or comparability note when CPU/GPU implementations diverge."""

    stage_id: str
    selected_tool: str
    impl_id: str
    canonical: bool
    output_semantics: str
    postprocess_notes: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage_id": self.stage_id,
            "selected_tool": self.selected_tool,
            "impl_id": self.impl_id,
            "canonical": self.canonical,
            "output_semantics": self.output_semantics,
            "postprocess_notes": self.postprocess_notes,
        }


@dataclass(frozen=True)
class MachineAllocation:
    """One provisioned (or local) machine allocation planned for a stage or shard group."""

    allocation_id: str
    stage_id: str
    wave_index: int
    backend: str
    machine_type: str
    count: int
    vcpus: int
    memory_gb: int
    gpu: str | None = None
    gpu_count: int = 0
    gpu_memory_gb: int = 0
    bundled_nvme_gb: int = 0
    region: str = ""
    zone: str = ""
    provisioning: str = "on_demand"
    hourly_usd_per_machine: float = 0.0
    estimated_duration_s: float = 0.0
    estimated_total_usd: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "allocation_id": self.allocation_id,
            "stage_id": self.stage_id,
            "wave_index": self.wave_index,
            "backend": self.backend,
            "machine_type": self.machine_type,
            "count": self.count,
            "vcpus": self.vcpus,
            "memory_gb": self.memory_gb,
            "gpu": self.gpu,
            "gpu_count": self.gpu_count,
            "gpu_memory_gb": self.gpu_memory_gb,
            "bundled_nvme_gb": self.bundled_nvme_gb,
            "region": self.region,
            "zone": self.zone,
            "provisioning": self.provisioning,
            "hourly_usd_per_machine": round(self.hourly_usd_per_machine, 4),
            "estimated_duration_s": round(self.estimated_duration_s, 1),
            "estimated_total_usd": round(self.estimated_total_usd, 4),
        }


@dataclass(frozen=True)
class StageScheduleDecision:
    """Full auditable decision record for one stage's machine, sharding, and tool choice."""

    stage_id: str
    wave_index: int
    acceleration_policy: str
    selected_impl_id: str
    selected_tool: str
    accelerator_mode: str
    canonical: bool
    machine_type: str
    machine_count: int
    backend: str
    zone: str
    provisioning: str
    gpu: str | None
    gpu_count: int
    estimated_duration_s: float
    estimated_cost_usd: float
    data_size_gb: float | None
    reason: str
    output_semantics: str = ""
    postprocess_notes: str = ""
    rejected_alternatives: tuple[dict[str, Any], ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage_id": self.stage_id,
            "wave_index": self.wave_index,
            "acceleration_policy": self.acceleration_policy,
            "selected_impl_id": self.selected_impl_id,
            "selected_tool": self.selected_tool,
            "accelerator_mode": self.accelerator_mode,
            "canonical": self.canonical,
            "machine_type": self.machine_type,
            "machine_count": self.machine_count,
            "backend": self.backend,
            "zone": self.zone,
            "provisioning": self.provisioning,
            "gpu": self.gpu,
            "gpu_count": self.gpu_count,
            "estimated_duration_s": round(self.estimated_duration_s, 1),
            "estimated_cost_usd": round(self.estimated_cost_usd, 4),
            "data_size_gb": self.data_size_gb,
            "reason": self.reason,
            "output_semantics": self.output_semantics,
            "postprocess_notes": self.postprocess_notes,
            "rejected_alternatives": list(self.rejected_alternatives),
        }

    def to_decision_event(self, run_id: str, *, at: str | None = None) -> dict[str, Any]:
        """Project this scheduling decision into Magnetar's standard ``decisions.jsonl`` event schema."""
        event: dict[str, Any] = {
            "run_id": run_id,
            "at": at or _utc_now_iso(),
            "stage": self.stage_id,
            "decision": "scheduled",
            "reason": (
                f"{self.selected_tool} ({self.accelerator_mode}, {'canonical' if self.canonical else 'non-canonical'}, "
                f"policy={self.acceleration_policy}, x{self.machine_count} {self.machine_type}): {self.reason}"
            ),
            "machine": self.machine_type,
            "backend": self.backend,
            "zone": self.zone,
            "provisioning": self.provisioning,
            "elapsed_s": round(self.estimated_duration_s, 1),
            "alternatives": len(self.rejected_alternatives),
        }
        if self.gpu:
            event["gpu"] = self.gpu
            event["gpus"] = self.gpu_count
        return event


def select_implementation_for_host(
    stage: StageSpec,
    host: HostHardware,
    *,
    override: str | None = None,
    prefer_canonical: bool = True,
    prefer_gpu_on_gpu_machines: bool = True,
    wave_index: int = 1,
) -> tuple[StageImplementation, StageScheduleDecision]:
    """Select the best CPU/GPU implementation for ``stage`` on an already-provisioned ``host``.

    Automatically prefers GPU tools on GPU machines (when VRAM and tool binaries satisfy the
    implementation), honors explicit ``gpu``/``cpu`` overrides, prefers canonical tools, and
    returns an auditable :class:`StageScheduleDecision` with rejected alternatives and
    post-processing notes.
    """
    policy = str(override or stage.acceleration_policy or "auto").strip().lower()
    if policy not in VALID_ACCELERATION_POLICIES:
        raise ValueError(f"Invalid override {policy!r}; expected one of {VALID_ACCELERATION_POLICIES}")

    impls = stage_implementations(stage)
    host_dict = host.to_machine_offering().to_candidate_dict(region=host.zone, zone=host.zone)
    eligible: list[tuple[tuple[Any, ...], StageImplementation, str]] = []
    rejected: list[dict[str, Any]] = []

    for impl in impls:
        if policy == "gpu" and impl.accelerator_mode != "gpu":
            rejected.append({"impl_id": impl.impl_id, "tool": impl.tool, "reason": "excluded by explicit gpu override"})
            continue
        if policy == "cpu" and impl.accelerator_mode != "cpu":
            rejected.append({"impl_id": impl.impl_id, "tool": impl.tool, "reason": "excluded by explicit cpu override"})
            continue
        if impl.accelerator_mode == "gpu" and not host.has_gpu:
            rejected.append({"impl_id": impl.impl_id, "tool": impl.tool, "reason": "host has no GPU"})
            continue
        if not host.has_tool_binary(impl.tool):
            rejected.append({"impl_id": impl.impl_id, "tool": impl.tool, "reason": f"{impl.tool} binary not installed on host"})
            continue
        if impl.accelerator_mode == "gpu":
            min_vram = impl.resources.min_gpu_memory_gb or 0
            if min_vram and host.gpu_memory_gb < min_vram:
                rejected.append({
                    "impl_id": impl.impl_id,
                    "tool": impl.tool,
                    "reason": f"host GPU VRAM {host.gpu_memory_gb} GiB < required {min_vram} GiB",
                })
                continue
            if impl.resources.min_gpus > host.gpu_count:
                rejected.append({
                    "impl_id": impl.impl_id,
                    "tool": impl.tool,
                    "reason": f"host GPU count {host.gpu_count} < required {impl.resources.min_gpus}",
                })
                continue
        equiv = evaluate_property_equivalence(impl.resources, host_dict)
        # On a fixed local/already-allocated workstation, warn on soft CPU/RAM gaps rather than failing CPU fallback
        # unless a hard GPU requirement failed.
        if not equiv["eligible"] and impl.accelerator_mode == "gpu":
            # Only reject GPU if VRAM/GPU capability failed (not minor host CPU count difference on a dev box)
            gpu_reasons = [r for r in equiv["reasons"] if any(tok in r.lower() for tok in ("gpu", "vram", "tensor", "tflops", "cuda"))]
            if gpu_reasons:
                rejected.append({"impl_id": impl.impl_id, "tool": impl.tool, "reason": "; ".join(gpu_reasons)})
                continue

        gpu_pref_rank = (
            (0 if impl.accelerator_mode == "gpu" else 1)
            if (host.has_gpu and prefer_gpu_on_gpu_machines)
            else (0 if impl.accelerator_mode == "cpu" else 1)
        )
        canonical_rank = (0 if impl.canonical else 1) if prefer_canonical else 0
        rank_key = (gpu_pref_rank, canonical_rank, impl.estimated_duration_s)
        why = (
            f"selected GPU {impl.tool} on {host.gpu_count}x {host.gpu} ({host.gpu_memory_gb} GiB VRAM)"
            if impl.accelerator_mode == "gpu"
            else f"selected CPU {impl.tool} on {host.vcpus} vCPU / {host.memory_gb} GiB host"
        )
        eligible.append((rank_key, impl, why))

    if not eligible:
        reasons_txt = "; ".join(f"{r['impl_id']}: {r['reason']}" for r in rejected) or "no implementations available"
        raise ValueError(
            f"Stage {stage.stage_id!r} has no eligible implementation on host {host.hostname!r} "
            f"(policy={policy}): {reasons_txt}"
        )

    eligible.sort(key=lambda item: item[0])
    _, chosen, why = eligible[0]
    for _, alt, _ in eligible[1:]:
        rejected.append({
            "impl_id": alt.impl_id,
            "tool": alt.tool,
            "reason": f"outperformed by {chosen.impl_id} ({chosen.accelerator_mode}, canonical={chosen.canonical})",
        })

    est_cost = (host.hourly_usd * chosen.estimated_duration_s / 3600.0) if host.hourly_usd > 0 else 0.0
    decision = StageScheduleDecision(
        stage_id=stage.stage_id,
        wave_index=wave_index,
        acceleration_policy=policy,
        selected_impl_id=chosen.impl_id,
        selected_tool=chosen.tool,
        accelerator_mode=chosen.accelerator_mode,
        canonical=chosen.canonical,
        machine_type=host.hostname,
        machine_count=1,
        backend=host.backend,
        zone=host.zone,
        provisioning="host_existing",
        gpu=host.gpu if chosen.accelerator_mode == "gpu" else None,
        gpu_count=host.gpu_count if chosen.accelerator_mode == "gpu" else 0,
        estimated_duration_s=chosen.estimated_duration_s,
        estimated_cost_usd=est_cost,
        data_size_gb=None,
        reason=why,
        output_semantics=chosen.output_semantics,
        postprocess_notes=chosen.postprocess_notes,
        rejected_alternatives=tuple(rejected),
    )
    return chosen, decision


@dataclass(frozen=True)
class SchedulerPolicy:
    """Complete operational constraints and targets given to the controller's autonomous scheduler."""

    target_wall_clock_s: float = 3600.0
    max_concurrent_machines: int = 12
    budget_limit_usd: float = 200.0
    preferred_backends: tuple[str, ...] = ("gcp", "slurm", "local")
    sites: tuple[GcpSite, ...] = field(default_factory=tuple)
    available_machines: tuple[MachineOfferingSpec, ...] = field(default_factory=tuple)
    host_hardware: HostHardware | None = None
    stage_acceleration: Mapping[str, str] = field(default_factory=dict)
    data_sizes_gb: Mapping[str, float] = field(default_factory=dict)
    prefer_canonical: bool = True
    prefer_gpu_on_gpu_machines: bool = True
    allow_non_canonical_split: bool = True
    unavailable_gpus: frozenset[str] = field(default_factory=frozenset)
    boot_and_staging_overhead_s: float = 45.0
    auto_shard_verified_stages: bool = False
    max_shards_per_stage: int = 6

    def __post_init__(self) -> None:
        if isinstance(self.target_wall_clock_s, bool) or float(self.target_wall_clock_s) < 60.0:
            raise ValueError(f"target_wall_clock_s must be >= 60s; got {self.target_wall_clock_s!r}")
        object.__setattr__(self, "target_wall_clock_s", float(self.target_wall_clock_s))
        if type(self.max_concurrent_machines) is not int or self.max_concurrent_machines < 1:
            raise ValueError(f"max_concurrent_machines must be >= 1; got {self.max_concurrent_machines!r}")
        if type(self.max_shards_per_stage) is not int or self.max_shards_per_stage < 1:
            raise ValueError(f"max_shards_per_stage must be >= 1; got {self.max_shards_per_stage!r}")
        if isinstance(self.budget_limit_usd, bool) or float(self.budget_limit_usd) <= 0.0:
            raise ValueError(f"budget_limit_usd must be positive; got {self.budget_limit_usd!r}")
        object.__setattr__(self, "budget_limit_usd", float(self.budget_limit_usd))
        for k, v in self.stage_acceleration.items():
            if str(v).strip().lower() not in VALID_ACCELERATION_POLICIES:
                raise ValueError(f"Invalid stage_acceleration[{k!r}]={v!r}; expected {VALID_ACCELERATION_POLICIES}")
        object.__setattr__(
            self,
            "unavailable_gpus",
            frozenset(canonical_gpu_name(g) or str(g).upper() for g in self.unavailable_gpus),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_wall_clock_s": self.target_wall_clock_s,
            "max_concurrent_machines": self.max_concurrent_machines,
            "budget_limit_usd": self.budget_limit_usd,
            "preferred_backends": list(self.preferred_backends),
            "stage_acceleration": dict(self.stage_acceleration),
            "data_sizes_gb": dict(self.data_sizes_gb),
            "prefer_canonical": self.prefer_canonical,
            "prefer_gpu_on_gpu_machines": self.prefer_gpu_on_gpu_machines,
            "allow_non_canonical_split": self.allow_non_canonical_split,
            "unavailable_gpus": sorted(self.unavailable_gpus),
            "boot_and_staging_overhead_s": self.boot_and_staging_overhead_s,
            "auto_shard_verified_stages": self.auto_shard_verified_stages,
            "max_shards_per_stage": self.max_shards_per_stage,
        }


@dataclass(frozen=True)
class SchedulePlan:
    """Complete auditable output of the autonomous scheduler."""

    run_id: str
    created_at: str
    policy: SchedulerPolicy
    resolved_workflow: WorkflowSpec
    stage_decisions: tuple[StageScheduleDecision, ...]
    machine_allocations: tuple[MachineAllocation, ...]
    normalization_actions: tuple[NormalizationAction, ...]
    waves: tuple[dict[str, Any], ...]
    estimated_wall_clock_s: float
    estimated_total_compute_s: float
    estimated_total_usd: float
    peak_concurrent_machines: int
    meets_target_wall_clock: bool
    meets_budget: bool
    warnings: tuple[str, ...] = field(default_factory=tuple)
    scope_complete: bool = True
    scope_gaps: tuple[str, ...] = field(default_factory=tuple)
    feasible: bool = True
    verdict: str = "MET"
    stage_timelines: dict[str, dict[str, float]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": SCHEDULE_PLAN_SCHEMA,
            "run_id": self.run_id,
            "created_at": self.created_at,
            "policy": self.policy.to_dict(),
            "summary": {
                "total_stages": len(self.stage_decisions),
                "total_waves": len(self.waves),
                "total_machine_allocations": sum(m.count for m in self.machine_allocations),
                "peak_concurrent_machines": self.peak_concurrent_machines,
                "estimated_wall_clock_s": round(self.estimated_wall_clock_s, 1),
                "estimated_total_compute_s": round(self.estimated_total_compute_s, 1),
                "overlap_speedup": round(
                    self.estimated_total_compute_s / max(self.estimated_wall_clock_s, 1.0), 2
                ),
                "estimated_total_usd": round(self.estimated_total_usd, 4),
                "target_wall_clock_s": self.policy.target_wall_clock_s,
                "budget_limit_usd": self.policy.budget_limit_usd,
                "meets_target_wall_clock": self.meets_target_wall_clock,
                "meets_budget": self.meets_budget,
                "scope_complete": self.scope_complete,
                "scope_gaps": list(self.scope_gaps),
                "feasible": self.feasible,
                "verdict": self.verdict,
                "gpu_stages": sum(1 for d in self.stage_decisions if d.accelerator_mode == "gpu"),
                "cpu_stages": sum(1 for d in self.stage_decisions if d.accelerator_mode == "cpu"),
                "non_canonical_stages": sum(1 for d in self.stage_decisions if not d.canonical),
                "normalization_action_count": len(self.normalization_actions),
            },
            "waves": list(self.waves),
            "stage_timelines": dict(self.stage_timelines),
            "machine_allocations": [m.to_dict() for m in self.machine_allocations],
            "stage_decisions": [d.to_dict() for d in self.stage_decisions],
            "normalization_actions": [n.to_dict() for n in self.normalization_actions],
            "warnings": list(self.warnings),
        }

    def write_artifacts(self, run_dir: str | Path) -> tuple[Path, Path]:
        """Write ``schedule_plan.json`` and append decision events to ``decisions.jsonl``."""
        target = Path(run_dir)
        target.mkdir(parents=True, exist_ok=True)
        plan_path = target / "schedule_plan.json"
        tmp = plan_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp, plan_path)

        decisions_path = target / "decisions.jsonl"
        with decisions_path.open("a", encoding="utf-8") as fh:
            for dec in self.stage_decisions:
                fh.write(json.dumps(dec.to_decision_event(self.run_id, at=self.created_at), sort_keys=True) + "\n")
        return plan_path, decisions_path


def _estimate_impl_duration_s(
    impl: StageImplementation,
    offering: MachineOfferingSpec,
    data_size_gb: float | None,
) -> float:
    """Estimate single-machine execution duration for ``impl`` on ``offering`` given data size."""
    if data_size_gb is not None and data_size_gb > 0 and impl.throughput_gb_per_min:
        base_s = (data_size_gb / impl.throughput_gb_per_min) * 60.0
    else:
        base_s = impl.estimated_duration_s
    # Scale speed with hardware compute capability relative to the implementation's minimum spec.
    if impl.accelerator_mode == "gpu" and offering.gpu and offering.gpu_count > 0:
        caps = gpu_capabilities(offering.gpu)
        tflops = (caps.tflops_fp16 if caps else 120.0) * offering.gpu_count
        ref_tflops = 121.0 * max(1, impl.resources.min_gpus)  # ~1x L4 reference
        speedup = max(0.5, min(4.0, (tflops / ref_tflops) ** 0.55))
        return max(30.0, base_s / speedup)
    cpu_ratio = max(0.5, min(3.5, offering.vcpus / max(1, impl.resources.min_cpu)))
    return max(30.0, base_s / (cpu_ratio ** 0.65))


def _resolve_offerings_for_impl(
    impl: StageImplementation,
    policy: SchedulerPolicy,
    backend_label: str,
) -> tuple[list[tuple[MachineOfferingSpec, str, str, str]], list[dict[str, Any]]]:
    """Return eligible ``(offering, region, zone, provisioning)`` tuples and exclusion reasons."""
    excluded: list[dict[str, Any]] = []
    if policy.sites:
        resolved, exc = resolve_gcp_candidates(impl.resources, policy.sites, max_per_family=2)
        out: list[tuple[MachineOfferingSpec, str, str, str]] = []
        for cand in resolved:
            gpu_canon = canonical_gpu_name(cand.offering.gpu)
            if gpu_canon and gpu_canon in policy.unavailable_gpus:
                excluded.append({
                    "machine": cand.offering.name,
                    "gpu": cand.offering.gpu,
                    "reason": f"GPU family {gpu_canon} currently unavailable/stocked out",
                })
                continue
            out.append((cand.offering, cand.site.region, cand.zones[0], cand.provisioning))
        excluded.extend(exc)
        return out, excluded

    pool = list(policy.available_machines)
    if not pool and policy.host_hardware is not None:
        pool = [policy.host_hardware.to_machine_offering()]
    if not pool:
        # Synthesize a right-sized offering for abstract/dry-run planning when no explicit pool was given.
        if impl.accelerator_mode == "gpu":
            vram = impl.resources.min_gpu_memory_gb or 24
            if vram >= 80:
                pool = [MachineOfferingSpec("g4-standard-48", 48, 180, gpu="G4", gpu_count=max(1, impl.resources.min_gpus), gpu_memory_gb=96, hourly_usd=4.50)]
            else:
                pool = [MachineOfferingSpec("g2-standard-24", 24, 96, gpu="L4", gpu_count=max(1, impl.resources.min_gpus), gpu_memory_gb=24, hourly_usd=2.01)]
        else:
            cpus = max(impl.resources.min_cpu, 16)
            ram = max(impl.resources.min_memory_gb, cpus * 4)
            pool = [MachineOfferingSpec(f"{backend_label}-cpu-{cpus}", cpus, ram, bundled_nvme_gb=impl.resources.local_nvme_gb or 0, hourly_usd=round(cpus * 0.05, 2))]

    out = []
    zone = policy.host_hardware.zone if policy.host_hardware else backend_label
    for offering in pool:
        gpu_canon = canonical_gpu_name(offering.gpu)
        if gpu_canon and gpu_canon in policy.unavailable_gpus:
            excluded.append({"machine": offering.name, "gpu": offering.gpu, "reason": f"GPU {gpu_canon} unavailable"})
            continue
        if impl.accelerator_mode == "gpu" and not offering.gpu:
            excluded.append({"machine": offering.name, "reason": "CPU-only machine cannot run GPU implementation"})
            continue
        if impl.accelerator_mode == "cpu" and offering.gpu and len(pool) > 1:
            # Don't waste an expensive GPU box on a CPU-only implementation when CPU boxes exist.
            excluded.append({"machine": offering.name, "gpu": offering.gpu, "reason": "avoid wasting GPU machine on CPU implementation"})
            continue
        cand_dict = offering.to_candidate_dict(region=zone, zone=zone)
        equiv = evaluate_property_equivalence(impl.resources, cand_dict)
        if not equiv["eligible"] and not (policy.host_hardware is not None and impl.accelerator_mode == "cpu"):
            excluded.append({"machine": offering.name, "reason": equiv["summary"]})
            continue
        out.append((offering, zone, zone, "on_demand"))
    out.sort(key=lambda item: capability_rank_key(item[0].to_candidate_dict(region=item[1], zone=item[2]), profile=impl.resources))
    return out, excluded


def _compute_wave_budgets(
    workflow: WorkflowSpec,
    waves: Sequence[Sequence[str]],
    policy: SchedulerPolicy,
) -> list[float]:
    """Allocate target wall-clock seconds per DAG wave proportional to wave baseline weight."""
    by_id = workflow.stage_map()
    weights: list[float] = []
    for wave in waves:
        best_s = 60.0
        for sid in wave:
            stage = by_id[sid]
            impls = stage_implementations(stage)
            fastest = min(impl.estimated_duration_s / max(1, impl.max_shards) for impl in impls)
            best_s = max(best_s, fastest)
        weights.append(best_s)
    total_w = sum(weights) or 1.0
    usable_s = max(60.0, policy.target_wall_clock_s - len(waves) * policy.boot_and_staging_overhead_s)
    return [max(120.0, usable_s * (w / total_w)) for w in weights]


def plan_autonomous_schedule(
    workflow: WorkflowSpec,
    policy: SchedulerPolicy | None = None,
    *,
    run_id: str | None = None,
) -> SchedulePlan:
    """Compute an end-to-end machine, sharding, and CPU/GPU tool schedule for ``workflow``.

    Starts from the full task/data/resource/budget/latency specification and determines:
    - How many machines of which specs to provision per wave to meet ``target_wall_clock_s``
      without exceeding ``max_concurrent_machines`` or ``budget_limit_usd``.
    - Which implementation (GPU vs CPU) to run on each machine, preferring GPU on GPU
      machines and canonical single tools per step while honoring per-stage overrides.
    - Explicit normalization actions whenever tool output semantics differ.
    """
    eff_policy = policy or SchedulerPolicy()
    resolved_run_id = run_id or str(workflow.metadata.get("run_id") or f"sched-{workflow.patient_id}")
    created_at = _utc_now_iso()
    backend_label = (
        "gcp"
        if eff_policy.sites
        else (eff_policy.host_hardware.backend if eff_policy.host_hardware else (eff_policy.preferred_backends[0] if eff_policy.preferred_backends else workflow.runtime.backend))
    )

    # Single-host mode when host_hardware is supplied and no multi-machine sites/pool exist.
    single_host_mode = eff_policy.host_hardware is not None and not eff_policy.sites and not eff_policy.available_machines

    # Opt-in verified genomic sharding (#225): only expand stages with a real disjoint
    # partition + deterministic gather contract, and validate unique outputs via plan_handoff().
    working_wf = workflow
    if (
        eff_policy.auto_shard_verified_stages
        and not single_host_mode
        and eff_policy.max_concurrent_machines >= 2
        and eff_policy.max_shards_per_stage >= 2
    ):
        for st in list(working_wf.stages):
            if st.tool in VERIFIED_SHARDABLE_TOOLS and not st.is_scattered:
                vcf_outs = [k for k, v in st.outputs.items() if str(v).lower().endswith((".vcf", ".vcf.gz"))]
                if len(vcf_outs) == 1 and len(st.outputs) == 1:
                    n_shards = min(eff_policy.max_concurrent_machines, eff_policy.max_shards_per_stage)
                    if n_shards >= 2:
                        working_wf = apply_verified_genomic_sharding(working_wf, st.stage_id, num_shards=n_shards)

    # Pack logical waves for display while computing exact event-driven release-time
    # scheduling under the finite machine limit below (#224).
    waves: list[list[str]] = []
    cap = 1 if single_host_mode else eff_policy.max_concurrent_machines
    for ready in working_wf.execution_waves():
        ordered = sorted(ready, key=lambda st: -max(i.estimated_duration_s for i in stage_implementations(st)))
        batch: list[str] = []
        used = 0
        for stage in ordered:
            width = len(stage.scatter_items) if stage.is_scattered else 1
            if width > cap:
                raise ValueError(f"{stage.stage_id} needs {width} explicit partitions but machine limit is {cap}")
            if used + width > cap:
                waves.append(batch)
                batch, used = [], 0
            batch.append(stage.stage_id)
            used += width
        if batch:
            waves.append(batch)
    wave_budgets = _compute_wave_budgets(working_wf, waves, eff_policy)
    by_id = working_wf.stage_map()

    stage_decisions: list[StageScheduleDecision] = []
    machine_allocations: list[MachineAllocation] = []
    normalization_actions: list[NormalizationAction] = []
    wave_summaries: list[dict[str, Any]] = []
    resolved_stages: dict[str, StageSpec] = {}
    warnings: list[str] = []

    cumulative_wall_s = 0.0
    total_compute_s = 0.0
    total_usd = 0.0
    peak_machines = 0

    for wave_idx, (wave_stage_ids, wave_budget_s) in enumerate(zip(waves, wave_budgets, strict=True), start=1):
        wave_machines = 0
        wave_max_s = 0.0
        wave_cost_usd = 0.0

        for sid in wave_stage_ids:
            stage = by_id[sid]
            override = resolve_stage_acceleration_policy(sid, eff_policy.stage_acceleration, tool=stage.tool)
            effective_policy = override if override != "auto" else stage.acceleration_policy
            data_gb = eff_policy.data_sizes_gb.get(sid, eff_policy.data_sizes_gb.get(stage.modality or "", eff_policy.data_sizes_gb.get("default")))

            if single_host_mode:
                assert eff_policy.host_hardware is not None
                chosen_impl, decision = select_implementation_for_host(
                    stage,
                    eff_policy.host_hardware,
                    override=effective_policy,
                    prefer_canonical=eff_policy.prefer_canonical,
                    prefer_gpu_on_gpu_machines=eff_policy.prefer_gpu_on_gpu_machines,
                    wave_index=wave_idx,
                )
                resolved_stages[sid] = replace(stage.with_implementation(chosen_impl), acceleration_policy=effective_policy)
                stage_decisions.append(decision)
                alloc = MachineAllocation(
                    allocation_id=f"w{wave_idx}-{sid}",
                    stage_id=sid,
                    wave_index=wave_idx,
                    backend=eff_policy.host_hardware.backend,
                    machine_type=eff_policy.host_hardware.hostname,
                    count=1,
                    vcpus=eff_policy.host_hardware.vcpus,
                    memory_gb=eff_policy.host_hardware.memory_gb,
                    gpu=decision.gpu,
                    gpu_count=decision.gpu_count,
                    gpu_memory_gb=eff_policy.host_hardware.gpu_memory_gb if decision.gpu else 0,
                    bundled_nvme_gb=eff_policy.host_hardware.local_nvme_gb,
                    region=eff_policy.host_hardware.zone,
                    zone=eff_policy.host_hardware.zone,
                    provisioning="host_existing",
                    hourly_usd_per_machine=eff_policy.host_hardware.hourly_usd,
                    estimated_duration_s=decision.estimated_duration_s,
                    estimated_total_usd=decision.estimated_cost_usd,
                )
                machine_allocations.append(alloc)
                if not chosen_impl.canonical or chosen_impl.postprocess_notes:
                    normalization_actions.append(
                        NormalizationAction(
                            stage_id=sid,
                            selected_tool=chosen_impl.tool,
                            impl_id=chosen_impl.impl_id,
                            canonical=chosen_impl.canonical,
                            output_semantics=chosen_impl.output_semantics,
                            postprocess_notes=chosen_impl.postprocess_notes or "Verify output score/tag comparability.",
                        )
                    )
                wave_machines = 1
                wave_max_s += decision.estimated_duration_s
                total_compute_s += decision.estimated_duration_s
                wave_cost_usd += decision.estimated_cost_usd
                total_usd += decision.estimated_cost_usd
                continue

            impls = stage_implementations(stage)
            candidates: list[tuple[tuple[Any, ...], StageImplementation, MachineOfferingSpec, str, str, str, int, float, float, str]] = []
            rejected: list[dict[str, Any]] = []

            for impl in impls:
                if effective_policy == "gpu" and impl.accelerator_mode != "gpu":
                    rejected.append({"impl_id": impl.impl_id, "tool": impl.tool, "reason": "excluded by force_gpu policy"})
                    continue
                if effective_policy == "cpu" and impl.accelerator_mode != "cpu":
                    rejected.append({"impl_id": impl.impl_id, "tool": impl.tool, "reason": "excluded by force_cpu policy"})
                    continue
                if not impl.canonical and not eff_policy.allow_non_canonical_split and effective_policy == "auto":
                    rejected.append({"impl_id": impl.impl_id, "tool": impl.tool, "reason": "non-canonical split disallowed by policy"})
                    continue

                offerings, exc_list = _resolve_offerings_for_impl(impl, eff_policy, backend_label)
                if not offerings:
                    reason_detail = exc_list[0]["reason"] if exc_list else "no qualifying machines available"
                    rejected.append({"impl_id": impl.impl_id, "tool": impl.tool, "reason": reason_detail})
                    continue

                for offering, region, zone, prov in offerings:
                    single_s = _estimate_impl_duration_s(impl, offering, data_gb)
                    # Only the workflow knows how to bind partitions, own outputs and gather results.
                    shards = len(stage.scatter_items) if stage.is_scattered else 1
                    eff_wall_s = (single_s / shards) + eff_policy.boot_and_staging_overhead_s
                    hourly = offering.hourly_usd if offering.hourly_usd is not None else _GCP_HOURLY_USD.get(offering.name, 4.0)
                    est_usd = shards * hourly * (eff_wall_s / 3600.0)
                    fits_wave_sla = eff_wall_s <= (wave_budget_s + eff_policy.boot_and_staging_overhead_s * 1.5)
                    fits_budget = (total_usd + est_usd) <= eff_policy.budget_limit_usd

                    # Scoring: prefer fits_budget -> canonical -> fits <1hr SLA -> GPU when GPU machine available ->
                    # minimize latency weighted with compute-density (cost * latency product).
                    gpu_bonus = 0 if (eff_policy.prefer_gpu_on_gpu_machines and impl.accelerator_mode == "gpu") else 1
                    canon_rank = (0 if impl.canonical else 1) if eff_policy.prefer_canonical else 0
                    score = (
                        0 if fits_budget else 1,
                        canon_rank,
                        0 if fits_wave_sla else 1,
                        gpu_bonus,
                        round(eff_wall_s * (1.0 + 0.05 * est_usd), 2),
                        round(est_usd, 4),
                    )
                    reason = (
                        f"meets wave SLA ({eff_wall_s:.0f}s <= {wave_budget_s:.0f}s) with {shards}x {offering.name} "
                        f"({'GPU' if impl.accelerator_mode == 'gpu' else 'CPU'}, ${est_usd:.2f} est.)"
                        if fits_wave_sla
                        else f"fastest feasible placement ({eff_wall_s:.0f}s on {shards}x {offering.name}, ${est_usd:.2f} est.)"
                    )
                    candidates.append((score, impl, offering, region, zone, prov, shards, eff_wall_s, est_usd, reason))

            if not candidates:
                detail = "; ".join(f"{r['impl_id']}: {r['reason']}" for r in rejected) or "no candidates"
                raise ValueError(
                    f"Autonomous scheduler could not place stage {sid!r} (policy={effective_policy}): {detail}"
                )

            candidates.sort(key=lambda c: c[0])
            _, chosen_impl, chosen_off, region, zone, prov, shards, wall_s, cost_usd, reason = candidates[0]

            seen_alt: set[tuple[str, str]] = {(chosen_impl.impl_id, chosen_off.name)}
            for _, alt_impl, alt_off, _, _, _, alt_shards, alt_wall_s, alt_cost, _ in candidates[1:]:
                key = (alt_impl.impl_id, alt_off.name)
                if key in seen_alt:
                    continue
                seen_alt.add(key)
                rejected.append({
                    "impl_id": alt_impl.impl_id,
                    "tool": alt_impl.tool,
                    "machine": alt_off.name,
                    "shards": alt_shards,
                    "estimated_duration_s": round(alt_wall_s, 1),
                    "estimated_cost_usd": round(alt_cost, 3),
                    "reason": f"ranked behind {chosen_impl.impl_id} on {shards}x {chosen_off.name}",
                })

            mat_stage = replace(stage.with_implementation(chosen_impl), acceleration_policy=effective_policy)
            resolved_stages[sid] = mat_stage

            wave_machines += shards
            wave_max_s = max(wave_max_s, wall_s)
            total_compute_s += wall_s * shards
            wave_cost_usd += cost_usd
            total_usd += cost_usd

            hourly_eff = chosen_off.hourly_usd if chosen_off.hourly_usd is not None else _GCP_HOURLY_USD.get(chosen_off.name, 4.0)
            machine_allocations.append(
                MachineAllocation(
                    allocation_id=f"w{wave_idx}-{sid}",
                    stage_id=sid,
                    wave_index=wave_idx,
                    backend=backend_label,
                    machine_type=chosen_off.name,
                    count=shards,
                    vcpus=chosen_off.vcpus,
                    memory_gb=chosen_off.memory_gb,
                    gpu=chosen_off.gpu if chosen_impl.accelerator_mode == "gpu" else None,
                    gpu_count=chosen_off.gpu_count if chosen_impl.accelerator_mode == "gpu" else 0,
                    gpu_memory_gb=chosen_off.gpu_memory_gb if chosen_impl.accelerator_mode == "gpu" else 0,
                    bundled_nvme_gb=chosen_off.bundled_nvme_gb,
                    region=region,
                    zone=zone,
                    provisioning=prov,
                    hourly_usd_per_machine=hourly_eff,
                    estimated_duration_s=wall_s,
                    estimated_total_usd=cost_usd,
                )
            )
            stage_decisions.append(
                StageScheduleDecision(
                    stage_id=sid,
                    wave_index=wave_idx,
                    acceleration_policy=effective_policy,
                    selected_impl_id=chosen_impl.impl_id,
                    selected_tool=chosen_impl.tool,
                    accelerator_mode=chosen_impl.accelerator_mode,
                    canonical=chosen_impl.canonical,
                    machine_type=chosen_off.name,
                    machine_count=shards,
                    backend=backend_label,
                    zone=zone,
                    provisioning=prov,
                    gpu=chosen_off.gpu if chosen_impl.accelerator_mode == "gpu" else None,
                    gpu_count=chosen_off.gpu_count if chosen_impl.accelerator_mode == "gpu" else 0,
                    estimated_duration_s=wall_s,
                    estimated_cost_usd=cost_usd,
                    data_size_gb=data_gb,
                    reason=reason,
                    output_semantics=chosen_impl.output_semantics,
                    postprocess_notes=chosen_impl.postprocess_notes,
                    rejected_alternatives=tuple(rejected[:8]),
                )
            )
            if not chosen_impl.canonical or chosen_impl.postprocess_notes:
                normalization_actions.append(
                    NormalizationAction(
                        stage_id=sid,
                        selected_tool=chosen_impl.tool,
                        impl_id=chosen_impl.impl_id,
                        canonical=chosen_impl.canonical,
                        output_semantics=chosen_impl.output_semantics,
                        postprocess_notes=chosen_impl.postprocess_notes or "Verify output score/tag comparability.",
                    )
                )

        cumulative_wall_s += wave_max_s
        peak_machines = max(peak_machines, wave_machines)
        wave_summaries.append({
            "wave": wave_idx,
            "stages": list(wave_stage_ids),
            "machine_count": wave_machines,
            "wave_budget_s": round(wave_budget_s, 1),
            "estimated_wave_s": round(wave_max_s, 1),
            "cumulative_wall_s": round(cumulative_wall_s, 1),
            "estimated_wave_usd": round(wave_cost_usd, 4),
        })

    # Event-driven finite-machine release-time schedule (#224): removes artificial wave
    # barrier inflation while strictly enforcing max_concurrent_machines at every instant t.
    dec_by_id = {d.stage_id: d for d in stage_decisions}
    pending = set(by_id)
    finished: dict[str, float] = {}
    running: list[tuple[float, str, int]] = []  # (end_s, stage_id, machines)
    stage_timelines: dict[str, dict[str, float]] = {}
    now_s = 0.0
    active_machines = 0
    event_peak_machines = 0

    while pending or running:
        # Advance clock to earliest completion when no ready stage fits.
        while True:
            ready_ids = [
                sid
                for sid in pending
                if all(dep in finished and finished[dep] <= now_s for dep in by_id[sid].depends_on)
                and active_machines + dec_by_id[sid].machine_count <= cap
            ]
            if not ready_ids:
                break
            # Longest-processing-time first among currently runnable stages.
            ready_ids.sort(key=lambda sid: (-dec_by_id[sid].estimated_duration_s, sid))
            chosen_sid = ready_ids[0]
            dec = dec_by_id[chosen_sid]
            pending.remove(chosen_sid)
            end_s = now_s + dec.estimated_duration_s
            running.append((end_s, chosen_sid, dec.machine_count))
            active_machines += dec.machine_count
            event_peak_machines = max(event_peak_machines, active_machines)
            stage_timelines[chosen_sid] = {
                "start_s": round(now_s, 1),
                "end_s": round(end_s, 1),
                "duration_s": round(dec.estimated_duration_s, 1),
                "machines": float(dec.machine_count),
            }
        if not running:
            break
        next_t = min(item[0] for item in running)
        now_s = next_t
        still_running: list[tuple[float, str, int]] = []
        for end_t, sid, mcount in running:
            if end_t <= now_s + 1e-9:
                finished[sid] = end_t
                active_machines -= mcount
            else:
                still_running.append((end_t, sid, mcount))
        running = still_running

    effective_wall_s = max(finished.values(), default=cumulative_wall_s)
    peak_machines = min(cap, max(1 if stage_decisions else 0, event_peak_machines))

    # Assess scope completeness honestly (#224): an assembly-only plan omits Vaxrank ranking & delivery.
    scope_gaps_list: list[str] = []
    has_ranking_stage = any(
        s.tool in ("vaxrank", "rank_unified") or "vaxrank" in s.stage_id and s.stage_id != "assemble_vaxrank"
        for s in working_wf.stages
    )
    if "assemble_vaxrank" in by_id or not has_ranking_stage:
        scope_gaps_list.append("excludes_vaxrank_ranking_and_verified_design_delivery")
        warnings.append("Estimate covers planned stages only. Assembly excludes vaccine design and verified delivery.")
    scope_complete = len(scope_gaps_list) == 0

    meets_sla = effective_wall_s <= eff_policy.target_wall_clock_s
    meets_budget = total_usd <= eff_policy.budget_limit_usd
    feasible = meets_sla and meets_budget and scope_complete
    if feasible:
        verdict = "MET"
    elif not meets_sla and not meets_budget:
        verdict = "INFEASIBLE"
    elif not meets_budget:
        verdict = "EXCEEDED_BUDGET"
    elif not meets_sla:
        verdict = "EXCEEDED_TIME"
    else:
        verdict = "PARTIAL_SCOPE"

    if not meets_sla:
        warnings.append(
            f"Estimated makespan {effective_wall_s / 60.0:.1f} min exceeds target "
            f"{eff_policy.target_wall_clock_s / 60.0:.1f} min; consider raising max_concurrent_machines "
            "or enabling verified sharding / GPU offerings."
        )
    if not meets_budget:
        warnings.append(
            f"Estimated spend ${total_usd:.2f} exceeds budget_limit_usd ${eff_policy.budget_limit_usd:.2f}."
        )
    if any(not d.canonical for d in stage_decisions):
        non_canon = [d.stage_id for d in stage_decisions if not d.canonical]
        warnings.append(
            f"Non-canonical CPU/GPU tool split active on {non_canon}; review normalization_actions before comparing scores."
        )

    ordered_resolved_stages = tuple(resolved_stages[s.stage_id] for s in working_wf.stages)
    resolved_rt = replace(working_wf.runtime, max_workers=cap)
    resolved_wf = replace(
        working_wf,
        runtime=resolved_rt,
        stages=ordered_resolved_stages,
        metadata={
            **working_wf.metadata,
            "run_id": resolved_run_id,
            "schedule_schema": SCHEDULE_PLAN_SCHEMA,
            "scheduled_estimated_wall_clock_s": round(effective_wall_s, 1),
            "scheduled_estimated_usd": round(total_usd, 4),
            "scheduled_peak_machines": peak_machines,
            "scheduled_scope_complete": scope_complete,
            "scheduled_verdict": verdict,
        },
    )
    return SchedulePlan(
        run_id=resolved_run_id,
        created_at=created_at,
        policy=eff_policy,
        resolved_workflow=resolved_wf,
        stage_decisions=tuple(stage_decisions),
        machine_allocations=tuple(machine_allocations),
        normalization_actions=tuple(normalization_actions),
        waves=tuple(wave_summaries),
        estimated_wall_clock_s=effective_wall_s,
        estimated_total_compute_s=total_compute_s,
        estimated_total_usd=total_usd,
        peak_concurrent_machines=peak_machines,
        meets_target_wall_clock=meets_sla,
        meets_budget=meets_budget,
        warnings=tuple(warnings),
        scope_complete=scope_complete,
        scope_gaps=tuple(scope_gaps_list),
        feasible=feasible,
        verdict=verdict,
        stage_timelines=stage_timelines,
    )


def emit_scheduled_workflow(
    plan: SchedulePlan,
    out_dir: str | Path,
) -> dict[str, Path]:
    """Write schedule artifacts, resolved ``workflow_spec.json``, and runnable ``runplz`` driver (#230).

    Ensures the inspected ``SchedulePlan.resolved_workflow`` (including verified
    shards and ``max_workers == policy.max_concurrent_machines``) is the exact
    workflow saved and rendered for execution.

    Parameters
    ----------
    plan : SchedulePlan
        Reviewed schedule returned by :func:`plan_autonomous_schedule`.
    out_dir : str or pathlib.Path
        Output directory for schedule artifacts and executable driver script.

    Returns
    -------
    dict of str to Path
        Keys: ``schedule_plan``, ``decisions``, ``workflow_spec``, ``driver_script``.
    """
    target = Path(out_dir).expanduser().resolve()
    target.mkdir(parents=True, exist_ok=True)
    plan_path, decisions_path = plan.write_artifacts(target)
    wf = plan.resolved_workflow
    spec_path = save_workflow_spec(wf, target / "workflow_spec.json")
    script_path = target / f"{wf.name}.py"
    script_path.write_text(render_multicontainer_runplz_script(wf), encoding="utf-8")
    script_path.chmod(0o755)
    return {
        "schedule_plan": plan_path,
        "decisions": decisions_path,
        "workflow_spec": spec_path,
        "driver_script": script_path,
    }
