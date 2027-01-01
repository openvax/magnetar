"""General-purpose multi-wave PacBio/WGS/RNA cloud runner using the Magnetar scheduler and runplz."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import random
import re
import runpy
import shutil
import subprocess
import time
import uuid
from collections.abc import Callable, Collection, Mapping, Sequence
from contextlib import suppress
from dataclasses import replace
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import Any

from runplz import FlexStart, storage
from runplz.storage import publication

import magnetar
from magnetar.cloud import (
    DEFAULT_FLEX_START_WAIT_SECONDS,
    GCP_BOOT_DISK_HOURLY_USD,
    GCP_HOURLY_USD,
    GcpSite,
    MachineOfferingSpec,
    bake_native_image,
    check_gcs_soft_delete,
    default_worker_image_name,
    default_zones_for_region,
    gpu_vram_gb,
    load_baked_environment,
    normalize_gcp_subnet,
    parse_gcp_remote_subnets,
    preflight_gcp_placements,
    region_from_subnet,
    region_from_zone,
    resolve_gcp_candidates,
    validate_gcp_subnet,
)
from magnetar.cloud_pipeline import pins, sharding, worker
from magnetar.dispatch import dispatch_ready, observe_run
from magnetar.expiry import expire as expire_handoffs
from magnetar.handoff import ReceiptHandoff, checkpoint_prefix, plan_handoff
from magnetar.io import named_run_metadata
from magnetar.locality import (
    DEFAULT_CROSS_REGION_RATE_USD_PER_GIB,
    MAX_CROSS_REGION_STAGE_BYTES,
    CloudExecutionPolicy,
    CrossRegionEgressBudget,
    Flow,
    Locality,
    Route,
    Site,
)
from magnetar.manifest import PatientManifest, load_patient_manifest
from magnetar.matching import capability_rank_key, gpu_capabilities, plan_dag_locality
from magnetar.operations import worker_decision
from magnetar.placement import PlacementPool, PrewarmController, StockoutLedger, build_prewarm_triggers
from magnetar.preflight import run_preflight_checks
from magnetar.topology import (
    DEFAULT_INPUT_GIB,
    AssayKind,
    TopologyObjective,
    capacity_snapshot_from_preflight,
    estimate_calibrated_stage_minutes,
    estimate_wave1_assay_minutes,
    replan_wave2_from_chrom_crams,
)
from magnetar.tumor_profiler import IMGTHLA_NUC_FASTA_SHA256, IMGTHLA_NUC_FASTA_URL, IMGTHLA_RELEASE
from magnetar.ultra_dag import (
    FUSED_ALIGN_ROLES,
    FUSED_LEGACY_DEPS,
    FUSED_READS_OUTPUTS,
    FUSED_STAGE_FILES,
    FUSED_TEMP_ROLES,
    align_chunk_assay_and_index,
    fused_fast_roles,
    fused_role_key,
    fused_stage_dependencies_and_inputs,
    fused_stage_outputs_map,
    fused_stage_resource_profile,
    fused_ultra_roles,
    is_align_chunk_role,
    is_call_phase_shard_role,
    is_somatic_shard_role,
    is_temp_stage_role,
    wave1_dna_roles,
)
from magnetar.workflow import BackendRuntimeConfig, ResourceProfile, StageSpec, WorkflowSpec, save_workflow_spec

ALIGN = FUSED_ALIGN_ROLES
TEMP = FUSED_TEMP_ROLES
READS = FUSED_READS_OUTPUTS
DEPS = FUSED_LEGACY_DEPS
FILES = FUSED_STAGE_FILES
is_somatic_shard = is_somatic_shard_role
is_call_phase_shard = is_call_phase_shard_role
is_align_chunk = is_align_chunk_role
is_temp_role = is_temp_stage_role
_profile_key = fused_role_key
fast_roles = fused_fast_roles
ultra_roles = fused_ultra_roles
fast_stage_profile = fused_stage_resource_profile

HERE = Path(__file__).resolve().parent
LOGGER = logging.getLogger(__name__)
SCRATCH_STORAGE_ENV_VAR = "MAGNETAR_SCRATCH_STORAGE"
# CPU, host memory, GPU model, GPU count, hourly USD before disk (single source of truth in GCP_HOURLY_USD).
SHAPES = {
    "c3-standard-176": (176, 704, None, 0, GCP_HOURLY_USD["c3-standard-176"]),
    "c3-standard-176-lssd": (176, 704, None, 0, GCP_HOURLY_USD["c3-standard-176-lssd"]),
    "c3-standard-88-lssd": (88, 352, None, 0, GCP_HOURLY_USD["c3-standard-88-lssd"]),
    "n1-highmem-32": (32, 208, "T4", 2, GCP_HOURLY_USD["n1-highmem-32"]),
    "n1-highmem-64": (64, 416, "T4", 4, GCP_HOURLY_USD["n1-highmem-64"]),
    "n1-highmem-96": (96, 624, "T4", 4, GCP_HOURLY_USD["n1-highmem-96"]),
    "n2-standard-16": (16, 64, None, 0, GCP_HOURLY_USD["n2-standard-16"]),
    "n2-standard-64": (64, 256, None, 0, GCP_HOURLY_USD["n2-standard-64"]),
    "n2d-standard-224": (224, 896, None, 0, GCP_HOURLY_USD["n2d-standard-224"]),
    "a3-highgpu-2g": (52, 468, "H100", 2, GCP_HOURLY_USD["a3-highgpu-2g"]),
    "a2-highgpu-4g": (48, 340, "A100", 4, GCP_HOURLY_USD["a2-highgpu-4g"]),
    "g2-standard-96": (96, 384, "L4", 8, GCP_HOURLY_USD["g2-standard-96"]),
    "g2-standard-24": (24, 96, "L4", 2, GCP_HOURLY_USD["g2-standard-24"]),
    "g4-standard-96": (96, 360, "G4", 2, GCP_HOURLY_USD["g4-standard-96"]),
    "g4-standard-192": (192, 720, "G4", 4, GCP_HOURLY_USD["g4-standard-192"]),
}


DEFAULT_GCS_COMPOSITE_PARTS = 16


def choose_wgs_handoff_format(
    *,
    local: bool,
    pipeline_profile: str = "ultra",
    override: str | None = None,
) -> str:
    """Choose the internal Wave 1->2 WGS alignment handoff format automatically.

    Active cloud profiles (``auto``/``ultra``/``fast``) default to CRAM v3.1 (72.5% smaller
    over GCS and faster to decode onto Wave 2 NVMe scratch than level-1 BAM), while local
    fixtures and the historical ``legacy`` parity baseline stay BAM.
    """
    if local:
        return "bam"
    if override:
        fmt = str(override).strip().lower()
    else:
        fmt = "bam" if str(pipeline_profile or "").strip().lower() == "legacy" else "cram"
    if fmt not in ("bam", "cram"):
        raise ValueError(f"Unsupported wgs_format {fmt!r}; expected 'bam' or 'cram'")
    return fmt


def choose_gcs_composite_parts(*, local: bool, scratch_soft_delete_seconds: int | None) -> int:
    """Enable parallel GCS composite uploads automatically when scratch soft-delete is 0s."""
    if local or scratch_soft_delete_seconds is None:
        return 0
    return DEFAULT_GCS_COMPOSITE_PARTS if int(scratch_soft_delete_seconds) == 0 else 0


def should_stream_reads(
    *,
    local: bool,
    subset_contigs: Sequence[str] = (),
    sources: Mapping[str, Mapping[str, Any]] | None = None,
) -> bool:
    """Decide automatically whether Wave 1 should stream generation-pinned reads directly.

    Whole-genome runs stream reads whenever every alignment source carries a GCS CRC32C
    checksum (or in local fixture mode to verify the streaming path). Contig-subset smoke
    runs automatically use BAI-guided range slicing instead of sequential streaming.
    """
    if subset_contigs:
        return False
    if local or sources is None:
        return True
    return all(bool((sources.get(role) or {}).get("crc32c")) for role in ALIGN)


def should_use_gcs_composite_parts(
    role: str,
    *,
    composite_parts: int,
    local: bool,
    scratch_storage: str | None = None,
) -> bool:
    """Enable GCS composite uploads only on workers targeting the validated 0-day soft-delete bucket (#204)."""
    if not composite_parts or local:
        return False
    return is_temp_role(role) or not bool(scratch_storage)


def resolve_scratch_storage_uri(
    storage_uri: str,
    scratch_storage: str | None = None,
    *,
    env: Mapping[str, str] | None = None,
) -> tuple[str, str]:
    """Resolve the ephemeral GCS scratch URI and its provenance (``cli``, ``env``, or ``storage_fallback``).

    Parameters
    ----------
    storage_uri : str
        Destination curated results ``gs://`` URI (``--storage``).
    scratch_storage : str | None, optional
        Explicit ``--scratch-storage`` URI if provided on the CLI.
    env : Mapping[str, str] | None, optional
        Environment mapping consulted for ``MAGNETAR_SCRATCH_STORAGE`` (defaults to ``os.environ``).

    Returns
    -------
    tuple[str, str]
        ``(resolved_uri, source)`` where ``source`` is ``"cli"``, ``"env"``, or ``"storage_fallback"``.
    """
    explicit = str(scratch_storage or "").strip()
    if explicit:
        if not explicit.startswith("gs://"):
            raise ValueError(f"--scratch-storage must be a gs:// URI (got {explicit!r})")
        return explicit, "cli"
    env_map = os.environ if env is None else env
    from_env = str(env_map.get(SCRATCH_STORAGE_ENV_VAR, "") or "").strip()
    if from_env:
        if not from_env.startswith("gs://"):
            raise ValueError(f"{SCRATCH_STORAGE_ENV_VAR} must be a gs:// URI (got {from_env!r})")
        return from_env, "env"
    return str(storage_uri or "").strip(), "storage_fallback"


def format_scratch_soft_delete_warning(
    storage_uri: str,
    scratch_uri: str,
    retention_seconds: int | None,
    *,
    source: str,
) -> str | None:
    """Return an actionable warning when ephemeral cloud scratch targets a soft-delete GCS bucket (#316).

    Parameters
    ----------
    storage_uri : str
        Destination results ``gs://`` URI.
    scratch_uri : str
        Resolved scratch ``gs://`` URI.
    retention_seconds : int | None
        Bucket soft-delete retention in seconds (``0`` disables soft-delete; ``None`` means unreadable).
    source : str
        Resolution source returned by :func:`resolve_scratch_storage_uri`.

    Returns
    -------
    str | None
        Human-readable warning text when ``retention_seconds > 0``, else ``None``.
    """
    if retention_seconds is None or int(retention_seconds) <= 0:
        return None
    sec = int(retention_seconds)
    bucket_parts = str(scratch_uri or storage_uri).split("/")
    bucket_label = f"gs://{bucket_parts[2]}" if len(bucket_parts) > 2 and bucket_parts[2] else str(scratch_uri)
    dur_label = f"{sec // 86400}-day ({sec}s)" if sec >= 86400 and sec % 86400 == 0 else f"{sec}s"
    if source == "storage_fallback":
        return (
            f"--scratch-storage was omitted, so ephemeral Wave 1/2 scratch will write into --storage "
            f"({bucket_label}) which has {dur_label} soft-delete retention; parallel GCS composite uploads "
            f"are disabled and deleted scratch stays billable for {dur_label}. Pass --scratch-storage "
            f"gs://<zero-soft-delete-bucket>/<prefix> (or set {SCRATCH_STORAGE_ENV_VAR}) pointing to a "
            f"0-day soft-delete bucket."
        )
    return (
        f"Scratch bucket {bucket_label} (via {source}) has {dur_label} soft-delete retention; "
        f"parallel GCS composite uploads are disabled and deleted ephemeral handoffs stay billable for "
        f"{dur_label}. Configure --soft-delete-duration=0d on {bucket_label} for optimal scratch I/O."
    )


def reap_completed_run_scratch(
    root: Path,
    run_id: str,
    *,
    handoff_grace_seconds: int | None,
    local: bool = False,
    expire_fn: Callable[..., list[dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Automatically delete verified ephemeral scratch handoffs after a completed cloud run (#316).

    Uses :func:`magnetar.expiry.expire` (backed by ``runplz.storage.RetentionProfile``) so only
    cryptographically verified ephemeral publications from this exact invocation are removed.
    Never raises on transient storage/permission errors so a completed clinical delivery is never
    retroactively failed; records a machine-readable ``scratch-cleanup.json`` summary under ``root``.

    Parameters
    ----------
    root : Path
        Run directory containing ``workflow_spec.json``, ``submission.json``, ``events.jsonl``, and ``handoffs.json``.
    run_id : str
        Workflow ``run_id`` used as explicit confirmation for :func:`magnetar.expiry.expire`.
    handoff_grace_seconds : int | None
        Configured handoff grace period; automatic post-delivery reaping only runs when ``0``.
    local : bool, default False
        Skip reaping for local fixture/smoke runs.
    expire_fn : Callable[..., list[dict[str, Any]]] | None, optional
        Override cleanup callable (defaults to :func:`magnetar.expiry.expire`).

    Returns
    -------
    dict[str, Any]
        Cleanup summary containing ``status``, ``deleted_bytes``, ``eligible_bytes``, and per-stage ``stages``.
    """
    summary_path = root / "scratch-cleanup.json"

    def _finish(payload: dict[str, Any]) -> dict[str, Any]:
        with suppress(OSError):
            summary_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        return payload

    if local:
        return {"status": "skipped", "reason": "local_mode", "deleted_bytes": 0, "eligible_bytes": 0, "stages": []}
    if handoff_grace_seconds is None or int(handoff_grace_seconds) != 0:
        return _finish(
            {
                "status": "skipped",
                "reason": "nonzero_grace_period",
                "deleted_bytes": 0,
                "eligible_bytes": 0,
                "stages": [],
            }
        )
    handoffs_path = root / "handoffs.json"
    if not handoffs_path.is_file():
        return _finish(
            {
                "status": "skipped",
                "reason": "no_ephemeral_handoffs",
                "deleted_bytes": 0,
                "eligible_bytes": 0,
                "stages": [],
            }
        )
    submission_path = root / "submission.json"
    try:
        submission = json.loads(submission_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return _finish(
            {
                "status": "skipped",
                "reason": f"unreadable_submission: {exc}",
                "deleted_bytes": 0,
                "eligible_bytes": 0,
                "stages": [],
            }
        )
    if submission.get("state") != "completed":
        return _finish(
            {
                "status": "skipped",
                "reason": "run_not_completed",
                "deleted_bytes": 0,
                "eligible_bytes": 0,
                "stages": [],
            }
        )
    runner_expire = expire_handoffs if expire_fn is None else expire_fn
    try:
        rows = list(runner_expire(root, confirm=run_id))
    except Exception as exc:  # noqa: BLE001
        LOGGER.warning("Automatic ephemeral scratch cleanup failed for %s: %s", run_id, exc)
        return _finish(
            {
                "status": "error",
                "reason": f"{type(exc).__name__}: {exc}",
                "deleted_bytes": 0,
                "eligible_bytes": 0,
                "stages": [],
            }
        )
    deleted_bytes = sum(int(r.get("deleted_bytes") or 0) for r in rows)
    eligible_bytes = sum(int(r.get("eligible_bytes") or 0) for r in rows)
    if not rows:
        status = "skipped"
    elif all(r.get("status") in ("deleted", "absent") for r in rows):
        status = "cleaned"
    elif all(r.get("reason") == "held" for r in rows):
        status = "held"
    else:
        status = "partial"
    return _finish(
        {
            "status": status,
            "deleted_bytes": deleted_bytes,
            "eligible_bytes": eligible_bytes,
            "stages": rows,
        }
    )


def resolve_execution_profile(
    pipeline_profile: str | None = "auto",
    *,
    mode: str = "full",
    somatic_shards: int | None = None,
    subset_contigs: tuple[str, ...] | list[str] | str | None = None,
    optimize: str | None = None,
    input_sizes_bytes: Mapping[str, int | float] | None = None,
    capacity: Any | None = None,
    limit_usd: float | None = None,
    prior_usd: float = 0.0,
    allow_remote: bool = True,
    accelerator: str = "auto",
    max_cross_region_gib: float = 512.0,
    wgs_format: str = "cram",
) -> tuple[str, int]:
    """Resolve scheduler-chosen execution topology and shard count (#272).

    When ``somatic_shards`` is omitted and dataset/capacity/optimization inputs are
    provided, delegates to :func:`magnetar.topology.plan_optimal_topology` so small
    inputs (WES, ``chr20`` smoke) stay single-shard, partial GPU stockouts adapt
    cleanly (e.g. ``4x g4-standard-96`` instead of spilling to H100s), and deep WGS
    scales up within budget and quota guardrails. When called with no dataset or
    capacity metadata (e.g. static pre-verification CLI parsing), defaults to the
    balanced 6-shard ``ultra`` DAG bounded by ``len(subset_contigs)``.
    """
    if mode == "fixture":
        return "legacy", 1
    parsed_subset = sharding.parse_subset_contigs(subset_contigs)
    raw = (pipeline_profile or "auto").strip().lower()
    resolved = "ultra" if raw == "auto" else raw
    if resolved not in ("ultra", "fast", "legacy"):
        raise ValueError(f"Unsupported pipeline_profile: {pipeline_profile!r}")
    if somatic_shards is not None:
        shards = int(somatic_shards)
    elif resolved in ("fast", "ultra") and (
        input_sizes_bytes is not None or capacity is not None or optimize is not None
    ):
        plan = plan_cloud_topology(
            input_sizes_bytes=input_sizes_bytes,
            subset_contigs=parsed_subset,
            optimize=optimize or "balanced",
            allow_wave1_chunking=resolved == "ultra",
            capacity=capacity,
            limit_usd=limit_usd,
            prior_usd=prior_usd,
            allow_remote=allow_remote,
            accelerator=accelerator,
            max_cross_region_gib=max_cross_region_gib,
            wgs_format=wgs_format,
        )
        shards = plan.wave2_shards
    else:
        shards = 6 if resolved in ("fast", "ultra") else 1
    if resolved == "legacy" and shards != 1:
        raise ValueError("--somatic-shards > 1 requires an auto/fast/ultra execution plan")
    if shards < 1:
        raise ValueError("somatic_shards must be >= 1")
    if parsed_subset and resolved == "ultra":
        shards = min(shards, len(parsed_subset))
    return resolved, shards


def plan_cloud_topology(
    *,
    input_sizes_bytes: Mapping[str, int | float] | None = None,
    subset_contigs: Sequence[str] | None = None,
    optimize: str = "balanced",
    capacity: Any | None = None,
    limit_usd: float | None = None,
    prior_usd: float = 0.0,
    allow_remote: bool = True,
    home_region: str = "us-east1",
    remote_regions: Sequence[str] = ("us-central1",),
    accelerator: str = "auto",
    max_cross_region_gib: float = 512.0,
    wgs_format: str = "cram",
    assay_kind: AssayKind = "hifi_wgs",
    fixed_wave1_chunks: int | None = None,
    fixed_wave2_shards: int | None = None,
    allow_wave1_chunking: bool = True,
) -> Any:
    """Build a :class:`~magnetar.topology.TopologyPlan` for cloud pipeline execution."""
    from magnetar.topology import (
        DatasetProfile,
        OptimizeMode,
        TopologyObjective,
        default_gcp_capacity_snapshot,
        plan_optimal_topology,
    )

    parsed_subset = sharding.parse_subset_contigs(subset_contigs)
    gfrac = subset_genome_fraction(parsed_subset)
    contig_lengths = (
        {c: sharding.GRCH38_CONTIG_LENGTHS[c] for c in parsed_subset}
        if parsed_subset
        else dict(sharding.GRCH38_CONTIG_LENGTHS)
    )
    contig_weights = {
        c: sharding.CALIBRATED_FUSED_SHARD_WEIGHTS.get(c, round(length / 1e7, 2))
        for c, length in contig_lengths.items()
    }
    measured = input_sizes_bytes or {}
    for name, size in measured.items():
        if type(size) not in (float, int) or not math.isfinite(size) or size < 0:
            raise ValueError(f"Invalid input size for {name}")
    has_measured = all(measured.get(role, 0) > 0 for role in ALIGN)
    sizes_gib = {
        **DEFAULT_INPUT_GIB,
        **{
            k: round(float(v) / float(1 << 30), 3)
            for k, v in (input_sizes_bytes or {}).items()
            if isinstance(v, (int, float)) and v > 0
        },
    }
    dataset = DatasetProfile(
        normal_dna_gib=sizes_gib["normal"],
        tumor_dna_gib=sizes_gib["tumor"],
        rna_gib=sizes_gib["rna"],
        assay_kind=assay_kind,
        genome_fraction=gfrac,
        contig_lengths=contig_lengths,
        contig_weights=contig_weights,
        wgs_format=wgs_format,
        size_source="verified" if has_measured else "fallback_default",
    )
    cap_snapshot = (
        capacity
        if capacity is not None
        else default_gcp_capacity_snapshot(
            home_region=home_region,
            remote_regions=tuple(remote_regions) if allow_remote else (),
            # Explicit sizes are provisional until the live quota check before submission.
            available_overrides=(
                {(home_region, "n2d-standard-224"): 2 * fixed_wave1_chunks + 1}
                if fixed_wave1_chunks in (3, 4) else None
            ),
        )
    )
    mode_norm = str(optimize or "balanced").strip().lower()
    if mode_norm not in ("speed", "balanced", "cost"):
        raise ValueError(f"Unsupported optimize mode: {optimize!r} (expected 'speed', 'balanced', or 'cost')")
    opt_mode: OptimizeMode = (
        "speed" if mode_norm == "speed" else ("cost" if mode_norm == "cost" else "balanced")
    )
    pinned = None if not accelerator or str(accelerator).lower() == "auto" else str(accelerator)
    eff_limit = float(limit_usd) if (limit_usd is not None and float(limit_usd) > 0.0) else None
    objective = TopologyObjective(
        mode=opt_mode,
        budget_limit_usd=eff_limit,
        prior_spend_usd=float(prior_usd),
        max_cross_region_gib=float(max_cross_region_gib),
        allow_wave1_chunking=allow_wave1_chunking and not parsed_subset,
        fixed_wave1_chunks=fixed_wave1_chunks,
        dna_timeout_minutes=(
            fast_stage_profile("normal", pipeline_profile="ultra").timeout_seconds / 60.0
            if allow_wave1_chunking and dataset.supports_wave1_read_chunking else None
        ),
        pinned_gpu=pinned,
        fixed_wave2_shards=fixed_wave2_shards,
    )
    return plan_optimal_topology(dataset, cap_snapshot, objective)


def cloud_dna_assay_kind(manifest: PatientManifest) -> AssayKind:
    """Resolve the paired DNA technology without silently treating unsupported inputs as HiFi."""
    dna = [a for a in manifest.assays if a.is_dna]
    if len(dna) != 2 or {a.role for a in dna} != {"normal", "tumor"}:
        raise ValueError("Expected exactly one normal and one tumor DNA assay")
    if any(a.is_multi_file or a.all_fastq_2 for a in dna):
        raise ValueError("Cloud alignment requires one single-end BAM or uBAM per DNA assay")
    if any(a.assay_type == "wes" for a in dna):
        return "wes"
    platforms = {a.platform for a in dna}
    if platforms == {"pacbio_hifi"}:
        return "hifi_wgs"
    if platforms == {"ont"}:
        return "ont_wgs"
    if platforms == {"illumina"}:
        return "illumina_wgs"
    raise ValueError("Cloud alignment requires matched DNA platforms")


def cloud_capacity(preflight, args, stockout_ledger):
    """Translate the authorized sites and the latest placement check into capacity."""
    zone = getattr(args, "zone", "us-east1-b") or "us-east1-b"
    home_region = region_from_zone(zone, default="us-east1")
    sites = gcp_sites_for_stage("call_phase_shard_00", args)
    if not any(site.is_home for site in sites):
        sites = [*gcp_sites_for_stage("normal", args), *sites]
    return capacity_snapshot_from_preflight(
        preflight,
        sites,
        stockout_ledger=stockout_ledger,
        home_region=home_region,
    )


def replan_topology_from_live_preflight(
    preflight: Mapping[str, Any],
    args,
    *,
    input_sizes_bytes: Mapping[str, int | float] | None = None,
    subset_contigs: Sequence[str] | None = None,
    stockout_ledger: StockoutLedger | None = None,
    assay_kind: AssayKind = "hifi_wgs",
) -> Any:
    """Re-run dynamic topology planning against live preflight quotas, forecasts, and StockoutLedger."""
    live_capacity = cloud_capacity(preflight, args, stockout_ledger)
    home_region = live_capacity.home_region
    remote_subnets = parse_gcp_remote_subnets(getattr(args, "remote_subnet", None))
    remote_regs = tuple(region_from_subnet(s, default="us-central1") for s in remote_subnets)
    return plan_cloud_topology(
        input_sizes_bytes=input_sizes_bytes,
        subset_contigs=subset_contigs,
        optimize=getattr(args, "optimize", "balanced") or "balanced",
        capacity=live_capacity,
        limit_usd=getattr(args, "limit_usd", None),
        prior_usd=float(getattr(args, "prior_usd", 0.0) or 0.0),
        allow_remote=bool(remote_subnets),
        home_region=home_region,
        remote_regions=remote_regs,
        accelerator=getattr(args, "accelerator", "auto") or "auto",
        max_cross_region_gib=512.0 if getattr(args, "max_cross_region_gib", None) is None else args.max_cross_region_gib,
        wgs_format=getattr(args, "wgs_format", "cram") or "cram",
        fixed_wave2_shards=getattr(args, "somatic_shards", None),
        fixed_wave1_chunks=getattr(args, "wave1_chunks", None),
        allow_wave1_chunking=getattr(args, "pipeline_profile", "ultra") in ("auto", "ultra")
        and not getattr(args, "gpu_align", False),
        assay_kind=assay_kind,
    )


# Hardware preferences are per stage. A low-memory ranking worker is
# never a substitute for a paired whole-genome caller.
PROFILES = {
    "somatic": ("A100", "L4", "T4"),
    "somatic_shard": ("A100", "L4", "T4"),
    "call_phase_shard": ("A100", "L4", "T4"),
    "probe": ("A100", "L4", "T4"),
    "germline": ("T4", "L4"),
    "rank": ("T4", "L4"),
    "rank_unified": ("L4", "T4"),
}


def profiles(role, allow_remote):
    key = _profile_key(role)
    if allow_remote and key in ("somatic", "somatic_shard", "call_phase_shard", "probe"):
        return (*PROFILES[key], "H100")
    return PROFILES[key]


def allocations(accelerator, *, deepvariant_t4_cpus=None, pipeline_profile="legacy"):
    if deepvariant_t4_cpus is not None and (accelerator != "T4" or deepvariant_t4_cpus not in (64, 96)):
        raise ValueError("DeepVariant T4 CPU selection requires --accelerator T4 and 64 or 96 vCPUs")
    if accelerator == "auto":
        primary = allocations("A100", pipeline_profile=pipeline_profile)
        for role, preferences in PROFILES.items():
            primary[role] = allocations(preferences[0], pipeline_profile=pipeline_profile)[role]
        return primary
    fast = pipeline_profile in ("fast", "ultra")
    ultra = pipeline_profile == "ultra"
    # No VM reuse, job retries or preemptible capacity. Per-worker duration is a hard GCE deadline.
    cpu = "c3-standard-176-lssd" if fast else "c3-standard-176"
    gpu = {
        "H100": "a3-highgpu-2g",
        "G4": "g4-standard-192",
        "A100": "a2-highgpu-4g",
        "L4": "g2-standard-96",
        "T4": "n1-highmem-64",
    }[accelerator]
    shard_gpu = {
        "H100": "a3-highgpu-2g",
        "G4": "g4-standard-96",
        "A100": "a2-highgpu-4g",
        "L4": "g2-standard-96",
        "T4": "n1-highmem-64",
    }[accelerator]
    t4 = accelerator == "T4"
    return {
        "normal": (cpu, 45 if fast else 115),
        "tumor": (cpu, 45 if fast else 115),
        # Ultra prefers n2d-standard-224 (0 C3_CPUS, ~24m RNA); keep 75m ceiling for safe headroom on 128-vCPU fallback.
        "rna": ("n2d-standard-224" if ultra else ("c3-standard-88-lssd" if fast else "n2-standard-64"), 75 if fast else 155),
        "germline": (
            "g4-standard-192"
            if accelerator == "G4"
            else (f"n1-highmem-{deepvariant_t4_cpus or 96}" if accelerator != "L4" else "g2-standard-96"),
            60 if fast else 110,
        ),
        "somatic": (gpu, 240 if t4 else 210),
        "somatic_shard": (shard_gpu, 75 if t4 else (45 if accelerator in ("G4", "H100") else 60)),
        "call_phase_shard": (shard_gpu, 60 if t4 else (40 if accelerator in ("G4", "H100") else 45)),
        "somatic_gather": ("n2-standard-16", 15),
        "phase": (cpu, 45 if fast else 110),
        "evidence": ("n2-standard-64", 100),
        # The two concurrent HLA conditions each use exactly one CUDA device.
        "rank": ("n1-highmem-32" if accelerator not in ("L4", "G4") else "g2-standard-24", 155),
        "rank_unified": ("n1-highmem-32" if t4 else "g2-standard-24", 75),
        "probe": (gpu, 25),
        "verify": ("n2-standard-64", 15),
    }


def rotate_zones_for_shard(role: str, zones: tuple[str, ...]) -> tuple[str, ...]:
    """Rotate sibling shard zone order by shard index so Wave 2 spreads evenly across zones."""
    if len(zones) <= 1 or not (is_call_phase_shard(role) or is_somatic_shard(role)):
        return zones
    suffix = role.rsplit("_", 1)[-1]
    if not suffix.isdigit():
        return zones
    idx = int(suffix)
    # Keep us-central1-f (A100-only overflow zone) at the tail while rotating the 3 primary zones evenly.
    if len(zones) == 4 and zones[-1].endswith("-f"):
        head = zones[:3]
        shift = idx % len(head)
        return head[shift:] + head[:shift] + (zones[3],)
    shift = idx % len(zones)
    return zones[shift:] + zones[:shift]


def resolve_provisioning_policy(
    provisioning: str = "auto",
    *,
    g4_provisioning: str | None = None,
    h100_provisioning: str | None = None,
) -> dict[str, str]:
    """Resolve per-GPU provisioning policy from unified ``--provisioning`` or explicit overrides."""
    mode = str(provisioning or "auto").strip().lower()
    if mode not in ("auto", "flex_start", "spot", "on_demand"):
        raise ValueError(f"Unsupported provisioning policy: {provisioning!r}")
    if mode == "auto":
        g4 = str(g4_provisioning or "flex_start").strip().lower()
        h100 = str(h100_provisioning or "flex_start").strip().lower()
        if g4 not in ("flex_start", "spot", "on_demand"):
            raise ValueError(f"Unsupported G4 provisioning: {g4!r}")
        if h100 not in ("flex_start", "spot", "on_demand"):
            raise ValueError(f"Unsupported H100 provisioning: {h100!r}")
        return {"G4": g4, "H100": h100}
    return {"G4": mode, "H100": mode, "L4": mode, "A100": mode, "T4": mode}


def gcp_sites_for_stage(role: str, args, *, preferred_region: str | None = None) -> list[GcpSite]:
    """Build approved GcpSite list for a stage from CLI arguments (supporting multi-region failover)."""
    zone = getattr(args, "zone", "us-east1-b") or "us-east1-b"
    home_region = region_from_zone(zone, default="us-east1")
    home_zones = rotate_zones_for_shard(
        role,
        default_zones_for_region(home_region, primary_zone=zone),
    )
    prov_map = resolve_provisioning_policy(
        getattr(args, "provisioning", "auto"),
        g4_provisioning=getattr(args, "g4_provisioning", None),
        h100_provisioning=getattr(args, "h100_provisioning", None),
    )
    use_iap = not getattr(args, "internal_ssh", False)
    home_site = GcpSite(
        project=args.project or "example",
        region=home_region,
        zones=home_zones,
        subnet=normalize_gcp_subnet(args.subnet) or "private",
        iap_tunnel=use_iap,
        provisioning_by_gpu=prov_map,
        is_home=True,
    )
    remote_subnets = parse_gcp_remote_subnets(getattr(args, "remote_subnet", None))
    if not remote_subnets:
        return [home_site]
    pkey = _profile_key(role)
    remote_sites: list[GcpSite] = []
    for rem_sub in remote_subnets:
        remote_region = region_from_subnet(rem_sub, default="us-central1")
        if remote_region == home_region:
            continue
        remote_zones = rotate_zones_for_shard(
            role,
            default_zones_for_region(remote_region) or ("us-central1-a", "us-central1-b", "us-central1-c", "us-central1-f"),
        )
        remote_sites.append(
            GcpSite(
                project=args.project or "example",
                region=remote_region,
                zones=remote_zones,
                subnet=normalize_gcp_subnet(rem_sub) or rem_sub,
                iap_tunnel=use_iap,
                provisioning_by_gpu=prov_map,
                is_home=False,
            )
        )
    if not remote_sites:
        return [home_site]
    pref_reg = preferred_region or getattr(args, "preferred_remote_region", None)
    if pref_reg:
        remote_sites.sort(key=lambda s: (0 if s.region == pref_reg else 1))
    is_ultra = getattr(args, "pipeline_profile", "legacy") == "ultra"
    if pkey in ("somatic", "somatic_shard", "call_phase_shard", "probe") or (is_ultra and pkey == "rank_unified"):
        if getattr(args, "accelerator", "auto") == "H100" and pkey != "rank_unified":
            return remote_sites
        return [home_site, *remote_sites]
    return [home_site]


def stage_max_per_family(role: str, pipeline_profile: str) -> int:
    """Allow multiple right-sized offerings per GPU family (e.g., 2xG4+1xG4, 2xH100+1xH100, 8xL4+4xL4) in ultra mode."""
    if pipeline_profile == "ultra":
        pkey = _profile_key(role)
        if pkey in ("call_phase_shard", "rank_unified"):
            return 3
    return 1


def subset_genome_fraction(subset_contigs: Sequence[str] | None) -> float:
    """Return fraction of GRCh38 primary assembly length covered by ``subset_contigs`` (1.0 for full genome)."""
    if not subset_contigs:
        return 1.0
    lengths = sharding.GRCH38_CONTIG_LENGTHS
    total_bp = sum(lengths.values())
    if total_bp <= 0:
        return 1.0
    matched_bp = 0
    seen: set[str] = set()
    for raw in subset_contigs:
        contig = str(raw).strip()
        if not contig:
            continue
        if contig not in lengths and f"chr{contig}" in lengths:
            contig = f"chr{contig}"
        if contig in lengths and contig not in seen:
            seen.add(contig)
            matched_bp += lengths[contig]
    if matched_bp <= 0:
        return 1.0
    return max(0.005, min(1.0, matched_bp / total_bp))


def effective_parallel_speedup(
    units: float,
    *,
    reference_units: float,
    serial_fraction: float = 0.08,
) -> float:
    """Amdahl-law relative throughput multiplier normalized to ``1.0`` at ``units == reference_units``."""
    u = max(float(units), 1e-6)
    ref = max(float(reference_units), 1e-6)
    s = max(0.0, min(0.95, float(serial_fraction)))
    return 1.0 / (s + (1.0 - s) * (ref / u))


def estimate_stage_duration_minutes(
    role: str,
    *,
    offering: MachineOfferingSpec,
    input_gib: Mapping[str, float] | None = None,
    genome_fraction: float = 1.0,
    shard_count: int = 1,
    chunk_count: int = 1,
    pipeline_profile: str = "ultra",
    gpu_align: bool = False,
    empirical_durations: Mapping[str, float] | None = None,
) -> tuple[float, str]:
    """Estimate stage runtime (minutes) from input size, machine specs, parallelism, and empirical timings.

    Parameters
    ----------
    role : str
        Workflow stage identifier (e.g. ``"normal"``, ``"rna"``, ``"call_phase_shard_00"``, ``"rank_unified"``).
    offering : MachineOfferingSpec
        Candidate machine specification providing vCPUs, GPU model/count, and RAM.
    input_gib : Mapping[str, float], optional
        Input dataset sizes in GiB keyed by ``"normal"``, ``"tumor"``, and ``"rna"``.
    genome_fraction : float
        Fraction of genome targeted (1.0 for full WGS; <1.0 for ``--subset-contigs``).
    shard_count : int
        Number of parallel genomic calling shards across which DNA calling/phasing is partitioned.
    pipeline_profile : str
        Execution profile (``"ultra"``, ``"fast"``, ``"legacy"``).
    gpu_align : bool
        Whether Wave 1 alignment executes on GPUs (``pbrun minimap2``) instead of CPU ``minimap2``.
    empirical_durations : Mapping[str, float], optional
        Observed durations in seconds keyed by stage ID or stage family; overrides analytical throughput
        estimates when present.

    Returns
    -------
    tuple[float, str]
        ``(estimated_minutes, source)`` where ``source`` is ``"empirical"`` or ``"throughput_model"``.
    """
    pkey = _profile_key(role)
    if empirical_durations:
        for key in ((role,) if is_align_chunk(role) else (role, pkey)):
            raw = empirical_durations.get(key)
            if isinstance(raw, (int, float)) and math.isfinite(raw) and raw > 0:
                return round(float(raw) / 60.0, 2), "empirical"

    sizes = {**DEFAULT_INPUT_GIB, **{k: float(v) for k, v in (input_gib or {}).items() if v is not None and float(v) > 0}}
    gfrac = max(0.005, min(1.0, float(genome_fraction)))
    shards = max(1, int(shard_count))
    vcpus = max(1.0, float(offering.vcpus or 16))
    gpu_caps = gpu_capabilities(offering.gpu) if offering.gpu else None
    total_tflops = (
        float(gpu_caps.tflops_fp16) * max(1, int(offering.gpu_count))
        if (gpu_caps is not None and offering.gpu_count > 0)
        else 0.0
    )
    # GPU inference + CPU pileup/postprocessing relative to 2x G4 Blackwell (990 FP16 TFLOPS).
    gpu_speed = effective_parallel_speedup(max(total_tflops, 65.0), reference_units=990.0, serial_fraction=0.20)
    normal_gib = sizes["normal"] * gfrac
    tumor_gib = sizes["tumor"] * gfrac

    if pkey in ("normal", "tumor"):
        chunks = max(1, int(chunk_count))
        data_gib = normal_gib if pkey == "normal" else tumor_gib
        if pipeline_profile == "ultra" and not gpu_align:
            estimate = estimate_wave1_assay_minutes(
                "normal" if pkey == "normal" else "tumor",
                offering=offering, data_gib=data_gib, chunk_count=chunks, shard_count=shards,
            )
            # ResolvedGcpCandidate.estimate_usd adds its own per-worker lifecycle buffer.
            return estimate["compute_m"], "throughput_model"
        if gpu_align and total_tflops > 0:
            minutes = 1.5 + data_gib / (4.5 * gpu_speed)
        else:
            # Empirically calibrated from PacBio HiFi WGS minimap2 + CRAM merge (~2.50 GiB/min at 224 vCPU).
            cpu_speed = effective_parallel_speedup(vcpus, reference_units=224.0, serial_fraction=0.08)
            minutes = 1.2 + data_gib / (2.50 * cpu_speed)
    elif pkey in ("rna", "rank_unified"):
        minutes = estimate_calibrated_stage_minutes(
            pkey, offering=offering, input_gib=sizes, genome_fraction=gfrac, shard_count=shards, gpu_align=gpu_align,
        )
    elif pkey == "call_phase_shard":
        from magnetar.topology import roofline_call_phase_shard_minutes

        n_shard = normal_gib / shards
        t_shard = tumor_gib / shards
        sh_est = roofline_call_phase_shard_minutes(
            offering=offering,
            normal_shard_gib=n_shard,
            tumor_shard_gib=t_shard,
            include_lifecycle_overhead=False,
        )
        minutes = sh_est["compute_m"]
    elif pkey == "germline":
        minutes = 1.5 + normal_gib / (2.4 * gpu_speed)
    elif pkey == "somatic":
        minutes = 2.0 + (normal_gib + tumor_gib) / (1.4 * gpu_speed)
    elif pkey == "somatic_shard":
        dna_shard = (normal_gib + tumor_gib) / shards
        minutes = 1.0 + dna_shard / (5.5 * gpu_speed)
    elif pkey == "phase":
        cpu_speed = effective_parallel_speedup(min(vcpus, 128.0), reference_units=128.0, serial_fraction=0.15)
        minutes = 1.2 + (normal_gib + tumor_gib) / (8.5 * cpu_speed)
    elif pkey == "somatic_gather":
        minutes = 1.0 + 1.5 * gfrac
    elif pkey == "probe":
        minutes = 4.0
    elif pkey == "verify":
        minutes = 2.0 + 1.5 * gfrac
    else:
        minutes = 15.0 * max(0.2, gfrac)
    return round(max(1.0, minutes), 2), "throughput_model"


def estimate_storage_and_network_usd(
    *,
    input_gib: Mapping[str, float] | None = None,
    genome_fraction: float = 1.0,
    allow_remote: bool = False,
    wgs_format: str = "cram",
    rate_usd_per_gib: float = 0.02,
) -> tuple[float, float]:
    """Estimate GCS storage/ops plus cross-region handoff egress USD from dataset size and format.

    Returns
    -------
    tuple[float, float]
        ``(storage_and_network_usd, cross_region_egress_gib)``.
    """
    sizes = {**DEFAULT_INPUT_GIB, **{k: float(v) for k, v in (input_gib or {}).items() if v is not None and float(v) > 0}}
    gfrac = max(0.005, min(1.0, float(genome_fraction)))
    dna_gib = (sizes["normal"] + sizes["tumor"]) * gfrac
    total_gib = dna_gib + sizes["rna"] * gfrac
    handoff_scale = 0.32 if str(wgs_format or "cram").strip().lower() == "cram" else 1.15
    egress_gib = round(dna_gib * handoff_scale + 0.5 * gfrac, 2) if allow_remote else 0.0
    egress_usd = egress_gib * float(rate_usd_per_gib)
    storage_ops_usd = max(0.05, 0.002 * total_gib)
    return round(egress_usd + storage_ops_usd, 2), egress_gib


def budget(
    roles,
    accelerator,
    prior,
    limit,
    *,
    deepvariant_t4_cpus=None,
    allow_remote=False,
    pipeline_profile="legacy",
    preferred_gpu="G4",
    gpu_align=False,
    max_limit_usd: float | None = 200.0,
    input_sizes_bytes: Mapping[str, int | float] | None = None,
    subset_contigs: Sequence[str] | None = None,
    wgs_format: str = "cram",
    empirical_durations: Mapping[str, float] | None = None,
):
    if not all(math.isfinite(x) and x >= 0 for x in (prior, limit)):
        raise ValueError("Invalid spending limit")
    if max_limit_usd is not None and limit > max_limit_usd:
        raise ValueError(f"Invalid spending limit ({limit} > max_limit_usd={max_limit_usd})")
    cap_enabled = limit > 0
    if pipeline_profile in ("fast", "ultra"):
        home_site = GcpSite(
            project="budget",
            region="us-east1",
            zones=("us-east1-b", "us-east1-c", "us-east1-d"),
            subnet="home",
            is_home=True,
        )
        remote_site = GcpSite(
            project="budget",
            region="us-central1",
            zones=("us-central1-a", "us-central1-b", "us-central1-c", "us-central1-f"),
            subnet="remote",
            is_home=False,
        )
        input_gib = {
            **DEFAULT_INPUT_GIB,
            **{
                k: round(float(v) / float(1 << 30), 3)
                for k, v in (input_sizes_bytes or {}).items()
                if isinstance(v, (int, float)) and v > 0
            },
        }
        gfrac = subset_genome_fraction(subset_contigs)
        shard_count = max(
            1,
            sum(1 for r in roles if is_call_phase_shard(r) or is_somatic_shard(r)),
        )
        wave1_chunk_count = max(
            1,
            sum(1 for r in roles if is_align_chunk(r) and align_chunk_assay_and_index(r)[0] == "normal"),
        )
        pinned = None if accelerator == "auto" else accelerator
        expected_workers: dict[str, float] = {}
        expected_minutes: dict[str, float] = {}
        stage_models: dict[str, dict[str, Any]] = {}
        costs: dict[str, float] = {}
        for role in roles:
            pkey = _profile_key(role)
            prof = fast_stage_profile(
                role, preferred_gpu=preferred_gpu, pinned_gpu=pinned, gpu_align=gpu_align, pipeline_profile=pipeline_profile,
            )
            sites = (
                [home_site, remote_site]
                if (
                    allow_remote
                    and (
                        pkey in ("somatic", "somatic_shard", "call_phase_shard", "probe")
                        or (pipeline_profile == "ultra" and pkey == "rank_unified")
                    )
                )
                else [home_site]
            )
            if pinned == "H100" and pkey in ("somatic", "somatic_shard", "call_phase_shard", "probe"):
                sites = [remote_site]
            cands, _ = resolve_gcp_candidates(prof, sites, max_per_family=stage_max_per_family(role, pipeline_profile))
            if not cands:
                raise ValueError(f"No eligible GCP offering satisfies {role} resource requirements")
            primary = cands[0]
            exp_min, dur_source = estimate_stage_duration_minutes(
                role,
                offering=primary.offering,
                input_gib=input_gib,
                genome_fraction=gfrac,
                shard_count=shard_count,
                chunk_count=wave1_chunk_count if is_align_chunk(role) else 1,
                pipeline_profile=pipeline_profile,
                gpu_align=gpu_align,
                empirical_durations=empirical_durations,
            )
            capped_min = min(exp_min, prof.timeout_seconds / 60.0)
            expected_minutes[role] = round(capped_min, 2)
            expected_workers[role] = primary.estimate_usd(capped_min * 60.0)
            stage_models[role] = {
                "primary_machine": primary.offering.name,
                "vcpus": primary.offering.vcpus,
                "gpu": primary.offering.gpu,
                "gpu_count": primary.offering.gpu_count,
                "estimated_minutes": round(capped_min, 2),
                "source": dur_source,
                "expected_usd": expected_workers[role],
            }
            max_cost = max(c.upper_usd(prof.timeout_seconds) for c in cands)
            if gpu_align and pinned is None and pkey in ("normal", "tumor", "rna"):
                cpu_prof = fast_stage_profile(role, gpu_align=False, pipeline_profile=pipeline_profile)
                cpu_cands, _ = resolve_gcp_candidates(cpu_prof, sites)
                if cpu_cands:
                    max_cost = max(max_cost, max(c.upper_usd(cpu_prof.timeout_seconds) for c in cpu_cands))
            costs[role] = max_cost
        storage_net_usd, egress_gib = estimate_storage_and_network_usd(
            input_gib=input_gib,
            genome_fraction=gfrac,
            allow_remote=allow_remote,
            wgs_format=wgs_format,
        )
        repeated_gib = (wave1_chunk_count - 1) * (input_gib["normal"] + input_gib["tumor"]) * gfrac
        storage_net_usd = round(storage_net_usd + 0.002 * repeated_gib, 2)
        expected_compute = sum(expected_workers.values())
        contingency_usd = round(max(2.0, 0.25 * expected_compute), 2)
        expected_total = round(expected_compute + prior + storage_net_usd, 2)
        planned_expected = round(expected_total + contingency_usd, 2)
        worst_case_ceiling = round(sum(costs.values()) + prior + storage_net_usd, 2)
        if cap_enabled and planned_expected > limit:
            raise ValueError(
                f"Expected plan cost including earlier spend and contingency "
                f"({planned_expected:.2f} USD; expected {expected_total:.2f} USD, "
                f"worst-case timeout ceiling {worst_case_ceiling:.2f} USD) exceeds limit ({limit:.2f} USD)"
            )
        return {
            "expected_workers_usd": expected_workers,
            "expected_stage_minutes": expected_minutes,
            "workers_usd": costs,
            "prior_usd": prior,
            "storage_and_network_usd": storage_net_usd,
            "contingency_usd": contingency_usd,
            "storage_network_and_contingency_usd": round(storage_net_usd + contingency_usd, 2),
            "expected_usd": expected_total,
            "planned_expected_usd": planned_expected,
            "planned_upper_usd": worst_case_ceiling,
            "limit_usd": limit if cap_enabled else None,
            "cost_model": {
                "input_gib": input_gib,
                "input_sizes_source": "verified_manifest" if input_sizes_bytes else "default_reference",
                "genome_fraction": round(gfrac, 4),
                "shard_count": shard_count,
                "wave1_chunks_per_dna": wave1_chunk_count,
                "dna_source_read_gib": (input_gib["normal"] + input_gib["tumor"]) * gfrac * wave1_chunk_count,
                "wgs_format": wgs_format,
                "cross_region_egress_gib": egress_gib,
                "stages": stage_models,
            },
        }
    sizes = allocations(accelerator, deepvariant_t4_cpus=deepvariant_t4_cpus, pipeline_profile=pipeline_profile)

    def upper(shape, minutes):
        return math.ceil((SHAPES[shape][4] + GCP_BOOT_DISK_HOURLY_USD) * (minutes + 2) / 60 * 100) / 100

    # A fallback is allowed only when no worker was created.
    costs = {
        k: max(
            upper(*allocations(gpu, pipeline_profile=pipeline_profile)[_profile_key(k)])
            for gpu in profiles(k, allow_remote)
        )
        if accelerator == "auto" and _profile_key(k) in PROFILES
        else upper(*sizes[_profile_key(k)])
        for k in roles
    }
    total = round(sum(costs.values()) + prior + 25, 2)
    if cap_enabled and total > limit:
        raise ValueError(f"Plan including earlier spend and reserve exceeds limit ({total:.2f} USD)")
    return {
        "workers_usd": costs,
        "prior_usd": prior,
        "storage_network_and_contingency_usd": 25,
        "planned_upper_usd": total,
        "limit_usd": limit if cap_enabled else None,
    }


def fixture(folder):
    ref = "".join(random.Random(321).choices("ACGT", k=20000))
    (folder / "ref.fa").write_text(">chr1\n" + ref + "\n")
    for role in ALIGN:
        sam = "@HD\tVN:1.6\tSO:unknown\n"
        for i in range(8):
            sam += f"{role}_{i}\t4\t*\t0\t0\t*\t*\t0\t0\t{ref[3000:5000]}\t{'I' * 2000}\tMM:Z:C+m,0;\tML:B:C,200\n"
        subprocess.run(
            ["samtools", "view", "-bo", str(folder / (role + ".bam")), "-"], input=sam, text=True, check=True
        )
    return {
        k: {
            "local": p,
            "size": (folder / p).stat().st_size,
            "sha256": hashlib.sha256((folder / p).read_bytes()).hexdigest(),
        }
        for k, p in {"ref": "ref.fa", **{s: s + ".bam" for s in ALIGN}}.items()
    }


def run_integration_preflight_fixture(
    work_dir: Path,
    *,
    out_formats: tuple[str, ...] = ("bam", "cram"),
) -> dict:
    """Exercise real multi-contig BAM/CRAM sharded handoffs, splice, supplementary reads, and negative checks (#166)."""
    root = Path(work_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    rng = random.Random(629)
    chr1_seq = "".join(rng.choices("ACGT", k=12000))
    chr2_seq = "".join(rng.choices("ACGT", k=12000))
    ref_fa = root / "ref.fa"
    ref_fa.write_text(f">chr1\n{chr1_seq}\n>chr2\n{chr2_seq}\n", encoding="utf-8")
    subprocess.run(["samtools", "faidx", str(ref_fa)], check=True)

    # Create paired normal + tumor multi-contig + supplementary reads, plus spliced RNA read.
    def _write_unaligned_bam(dst: Path, reads: list[tuple[str, str]]) -> None:
        sam_lines = ["@HD\tVN:1.6\tSO:unknown"]
        for rname, seq in reads:
            sam_lines.append(
                f"{rname}\t4\t*\t0\t0\t*\t*\t0\t0\t{seq}\t{'I' * len(seq)}\tMM:Z:C+m,0;\tML:B:C,200"
            )
        subprocess.run(
            ["samtools", "view", "-bo", str(dst), "-"],
            input="\n".join(sam_lines) + "\n",
            text=True,
            check=True,
        )

    normal_reads = [
        ("norm_c1_0", chr1_seq[1000:2500]),
        ("norm_c1_1", chr1_seq[4000:5500]),
        ("norm_c2_0", chr2_seq[2000:3500]),
        ("norm_c2_1", chr2_seq[6000:7500]),
    ]
    # Tumor includes a chimeric chr1->chr2 split read (produces primary + supplementary alignment).
    tumor_reads = [
        ("tum_c1_0", chr1_seq[1000:2500]),
        ("tum_c2_0", chr2_seq[2000:3500]),
        ("tum_bnd_0", chr1_seq[3000:4000] + chr2_seq[5000:6000]),
    ]
    # Spliced RNA read skipping intron [2500:4500] on chr1.
    rna_reads = [
        ("rna_splice_0", chr1_seq[1500:2500] + chr1_seq[4500:5500]),
        ("rna_c2_0", chr2_seq[2000:3200]),
    ]
    _write_unaligned_bam(root / "normal.in.bam", normal_reads)
    _write_unaligned_bam(root / "tumor.in.bam", tumor_reads)
    _write_unaligned_bam(root / "rna.in.bam", rna_reads)

    shards = [("shard_00", [("chr1", 0, 12000)]), ("shard_01", [("chr2", 0, 12000)])]
    format_results: dict[str, dict] = {}
    orig_cwd = Path.cwd()
    try:
        for fmt in out_formats:
            idx_ext = "crai" if fmt == "cram" else "bai"
            fmt_dir = root / f"handoff_{fmt}"
            fmt_dir.mkdir(exist_ok=True)
            role_counts: dict[str, dict] = {}
            for role, in_name, expected_n in (("normal", "normal.in.bam", 4), ("tumor", "tumor.in.bam", 3)):
                wdir = fmt_dir / f"work_{role}"
                odir = fmt_dir / f"out_{role}"
                wdir.mkdir(exist_ok=True)
                odir.mkdir(exist_ok=True)
                shutil.copy(ref_fa, wdir / "ref.fa")
                shutil.copy(root / "ref.fa.fai", wdir / "ref.fa.fai")
                shutil.copy(root / in_name, wdir / "input.bam")
                os.chdir(wdir)
                cnt = worker.align(role, odir, 4, True, emit_chr_shards=shards, out_format=fmt)
                if cnt != expected_n:
                    raise ValueError(f"{fmt} {role} primary count mismatch: {cnt} != {expected_n}")
                sc = json.loads((odir / f"{role}.shard-counts.json").read_text())
                shard_counts = sc["shard_primary_counts"] if isinstance(sc.get("shard_primary_counts"), dict) else sc
                if sum(shard_counts.values()) != expected_n:
                    raise ValueError(f"{fmt} {role} shard sum mismatch: {shard_counts} vs {expected_n}")
                for sid, _ in shards:
                    aln_p = odir / f"{role}_{sid}.{fmt}"
                    idx_p = odir / f"{role}_{sid}.{fmt}.{idx_ext}"
                    if not aln_p.is_file() or not idx_p.is_file():
                        raise ValueError(f"Missing {fmt} handoff artifact: {aln_p} / {idx_p}")
                role_counts[role] = {"primary": cnt, "shards": sc}
            # Negative corruption check: truncated file fails samtools quickcheck.
            bad_file = fmt_dir / f"corrupt.{fmt}"
            bad_file.write_bytes(b"NOT_A_VALID_ALIGNMENT")
            qc_bad = subprocess.run(["samtools", "quickcheck", str(bad_file)], capture_output=True, check=False)
            if qc_bad.returncode == 0:
                raise ValueError(f"Negative check failed: quickcheck accepted corrupt {fmt}")
            format_results[fmt] = {"roles": role_counts, "corrupt_rejected": True}
    finally:
        os.chdir(orig_cwd)

    return {
        "schema": "magnetar.integration_preflight.v1",
        "formats_verified": list(out_formats),
        "format_results": format_results,
        "uncovered_gpu_steps": ["pbrun_deepvariant", "pbrun_deepsomatic", "mhcflurry_cuda"],
    }


def extract_patient_config(manifest) -> dict[str, Any]:
    """Extract normalized patient/specimen metadata for cloud worker config from a ``PatientManifest``."""
    normal_assay = next((a for a in manifest.assays if a.role == "normal" and a.is_dna), None)
    tumor_dna = next((a for a in manifest.assays if a.role == "tumor" and a.is_dna), None)
    tumor_rna = next((a for a in manifest.assays if a.is_rna), None)
    patient_id = str(manifest.patient_id).strip()
    specimen_id = (
        (tumor_dna.specimen_id if tumor_dna and tumor_dna.specimen_id else None)
        or (tumor_rna.specimen_id if tumor_rna and tumor_rna.specimen_id else None)
        or patient_id
    )
    cancer_type = (
        manifest.cancer_type
        or (tumor_dna.cancer_type if tumor_dna and tumor_dna.cancer_type else None)
        or (tumor_dna.suspected_cancer_type if tumor_dna and tumor_dna.suspected_cancer_type else None)
        or (tumor_rna.cancer_type if tumor_rna and tumor_rna.cancer_type else None)
    )
    specimen_type = (
        (tumor_dna.specimen_type if tumor_dna and tumor_dna.specimen_type else None)
        or (tumor_rna.specimen_type if tumor_rna and tumor_rna.specimen_type else None)
        or manifest.specimen_type
        or "tissue"
    )
    normal_specimen_type = (
        normal_assay.specimen_type if normal_assay and normal_assay.specimen_type else None
    )
    tumor_purity = tumor_dna.tumor_purity if tumor_dna is not None else None
    hla_alleles = list(getattr(manifest, "existing_mhc_alleles", ()) or ())
    return {
        "patient_id": patient_id,
        "dna_platform": tumor_dna.platform if tumor_dna else None,
        "specimen_id": specimen_id,
        "normal_sample_id": (
            (normal_assay.specimen_id or normal_assay.assay_id) if normal_assay else f"{patient_id}_normal"
        ),
        "tumor_sample_id": (
            (tumor_dna.specimen_id or tumor_dna.assay_id) if tumor_dna else patient_id
        ),
        "rna_sample_id": (
            (tumor_rna.specimen_id or tumor_rna.assay_id) if tumor_rna else f"{patient_id}_rna"
        ),
        "genome_build": str(getattr(manifest, "genome_build", None) or "GRCh38"),
        "cancer_type": cancer_type,
        "specimen_type": specimen_type,
        "normal_specimen_type": normal_specimen_type,
        "hla_alleles": hla_alleles,
        "hla_typing_source": "manifest" if hla_alleles else "untyped",
        "tumor_purity": tumor_purity,
    }


def source(uri):
    if not uri.startswith("gs://") or any(c in uri for c in "#?*[]"):
        raise ValueError("Require concrete GCS input objects")
    info = json.loads(
        subprocess.check_output(
            [
                "gcloud",
                "storage",
                "objects",
                "describe",
                uri,
                "--format=json(generation,size,crc32c_hash)",
            ],
            timeout=45,
        )
    )
    if not info["generation"] or int(info["size"]) <= 0:
        raise ValueError("Expected nonempty versioned input")
    return {
        "uri": uri,
        "size": int(info["size"]),
        "version": str(info["generation"]),
        "crc32c": info.get("crc32c_hash"),
    }


def verify_sources(
    path,
    dest,
    *,
    scratch_dest: str | None = None,
    require_bai: bool = False,
    region: str = "us-east1",
):
    manifest = load_patient_manifest(path)
    if len(manifest.assays) != 3:
        raise ValueError(
            f"Multi-wave cloud pipeline expects 3 matched assays (normal DNA, tumor DNA, tumor bulk RNA); "
            f"got {len(manifest.assays)} for patient {manifest.patient_id!r}"
        )
    reads = {("rna" if a.assay_type == "bulk_rna" else a.role): a.bam or a.ubam for a in manifest.assays}
    if set(reads) != set(ALIGN) or any(not uri for uri in reads.values()) or any(not a.realign for a in manifest.assays):
        raise ValueError("Expected normal DNA, tumor DNA, and tumor RNA BAM/uBAM inputs with explicit realign=true")
    data = {**reads, "ref": manifest.reference_fasta, "gtf": manifest.annotation_gtf}
    if require_bai:
        for role_name, read_uri in reads.items():
            if not str(read_uri).endswith(".bam"):
                raise ValueError(
                    f"--subset-contigs requires indexed .bam inputs; {role_name} is {read_uri!r}"
                )
            data[f"{role_name}_bai"] = f"{read_uri}.bai"
    if getattr(manifest, "transcriptome_fasta", None):
        data["transcriptome"] = manifest.transcriptome_fasta
    dest_uris = [dest, *([scratch_dest] if scratch_dest else [])]
    expected_region = region.strip().lower()
    for bucket in {str(s).split("/")[2] for s in [*data.values(), *dest_uris] if s}:
        location = (
            subprocess.check_output(
                ["gcloud", "storage", "buckets", "describe", "gs://" + bucket, "--format=value(location)"],
                text=True,
                timeout=45,
            )
            .strip()
            .lower()
        )
        if location != expected_region:
            raise ValueError(
                f"Bucket gs://{bucket} is in {location!r}; all source and destination buckets must be in {expected_region!r}"
            )
    checked = {name: source(uri) for name, uri in reads.items()}
    report = run_preflight_checks(manifest, strict=True, allow_realign=True)
    if not report.ok or report.headers_checked != 3 or report.skipped_checks:
        raise ValueError("Incomplete input verification")
    pinned = {name: source(uri) for name, uri in data.items()}
    if any(pinned[name] != item for name, item in checked.items()):
        raise ValueError("BAM generation changed during preflight")
    return pinned


def stage_external_inputs(role: str, data: dict, *, local: bool, remote: bool) -> dict:
    """Return the exact external (non-handoff) immutable inputs required by ``role`` (#147)."""
    inputs = data.copy() if role == "probe" and not remote else {}
    if remote and role == "probe":
        inputs["ref"] = data["ref"]
    base_role = _profile_key(role)
    if base_role in ALIGN and base_role in data:
        inputs["reads"] = data[base_role]
        bai_key = f"{base_role}_bai"
        if bai_key in data:
            inputs["reads_bai"] = data[bai_key]
    if role not in ("verify", "probe", "somatic_gather") and "ref" in data:
        inputs["ref"] = data["ref"]
    if not local and base_role in ("rna", "evidence", "rank_unified") and "gtf" in data:
        inputs["gtf"] = data["gtf"]
    return inputs


def validate_fixture_receipt(
    check: dict,
    *,
    stream_reads: bool,
    subset_contigs: tuple[str, ...] | list[str] = (),
) -> None:
    """Validate that the paired local fixture receipt matches the requested cloud mode.

    ``--subset-contigs`` uses BAI-guided range slicing (incompatible with ``--stream-reads``),
    so any completed 24-read paired fixture receipt is accepted regardless of its streaming flag.
    """
    if check.get("state") != "completed" or check.get("metrics", {}).get("verify", {}).get("count") != 24:
        raise ValueError("No verified paired handoff")
    if not subset_contigs and any(
        check["metrics"][role].get("stream_reads", False) != stream_reads for role in ALIGN
    ):
        raise ValueError("Run the paired fixture with the requested streaming mode")


def validate_cloud_options(args, *, roles: tuple[str, ...] | list[str] | None = None) -> tuple[tuple[str, int, int], ...] | None:
    """Validate cloud runner CLI/plan options against wired DAG stages and caller capabilities (#144, #146).

    Returns parsed coding intervals when ``coding_first_shard`` is requested and valid.
    """
    if getattr(args, "personal_normal_refine", False) or getattr(args, "pangenome_gfa", None):
        raise ValueError(
            "--personal-normal-refine and --pangenome-gfa are not wired into the cloud runner DAG "
            "(use `magnetar workflow build` / `compile_manifest_to_workflow()` for personal-normal refinement; #104/#146)"
        )
    subset_contigs = sharding.parse_subset_contigs(getattr(args, "subset_contigs", None))
    if (getattr(args, "wave1_chunks", None) or 1) > 1 and (
        getattr(args, "pipeline_profile", "auto") not in ("auto", "ultra")
        or getattr(args, "mode", None) in ("fixture", "probe")
        or subset_contigs or getattr(args, "gpu_align", False)
    ):
        raise ValueError("--wave1-chunks > 1 requires full-genome CPU alignment with --pipeline-profile auto or ultra")
    if subset_contigs and getattr(args, "mode", None) == "fixture":
        raise ValueError("--subset-contigs is not supported in local --mode fixture")
    if getattr(args, "coding_first_shard", False):
        profile = getattr(args, "pipeline_profile", "legacy")
        shard_roles = [r for r in (roles or ()) if is_somatic_shard(r)]
        if profile != "fast" or (roles is not None and len(shard_roles) < 2):
            raise ValueError(
                "--coding-first-shard is only supported with --pipeline-profile fast and --somatic-shards >= 2 "
                "(whole-chromosome ultra and unsharded legacy do not partition sub-chromosome coding shards; #146)"
            )
        explicit_intervals = getattr(args, "coding_intervals", None)
        coding_bed = getattr(args, "coding_bed", None)
        if explicit_intervals:
            return tuple((str(c), int(s), int(e)) for c, s, e in explicit_intervals)
        if coding_bed:
            return sharding.load_coding_intervals_from_bed(coding_bed)
        raise ValueError(
            "--coding-first-shard requires --coding-bed PATH (or coding_intervals) providing non-empty coding BED intervals (#146)"
        )
    return None


def build(root, roles, args, metadata, *, patient: dict[str, Any] | None = None, packed_shards=None):
    local = args.mode == "fixture"
    profile = getattr(args, "pipeline_profile", "legacy")
    fast = profile in ("fast", "ultra") and not local
    ultra = profile == "ultra" and not local
    coding_intervals = validate_cloud_options(args, roles=roles)
    if patient is not None:
        metadata = {**metadata, "patient": dict(patient)}
    patient_cfg = dict(metadata.get("patient") or {})
    patient_id = str(patient_cfg.get("patient_id") or "patient")
    patient_slug = re.sub(r"[^a-z0-9_-]+", "-", patient_id.lower()).strip("-_") or "patient"
    subset_contigs = sharding.parse_subset_contigs(getattr(args, "subset_contigs", None))
    subset_lengths = (
        {c: sharding.GRCH38_CONTIG_LENGTHS[c] for c in subset_contigs}
        if subset_contigs
        else None
    )
    if subset_contigs:
        metadata = {**metadata, "subset_contigs": list(subset_contigs)}
    shard_roles = [r for r in roles if is_somatic_shard(r)]
    call_phase_roles = [r for r in roles if is_call_phase_shard(r)]
    shard_map = {}
    if shard_roles:
        shards = sharding.somatic_shards(
            len(shard_roles),
            contig_lengths=subset_lengths,
            coding_intervals=coding_intervals,
            coding_first=bool(getattr(args, "coding_first_shard", False)),
        )
        shard_map = dict(zip(shard_roles, shards, strict=True))
    call_phase_map = {}
    chr_shards = ()
    if call_phase_roles:
        chr_shards = packed_shards or sharding.whole_chromosome_shards(
            len(call_phase_roles),
            contig_lengths=subset_lengths,
            contig_weights=sharding.CALIBRATED_FUSED_SHARD_WEIGHTS,
        )
        call_phase_map = dict(zip(call_phase_roles, chr_shards, strict=True))
    wave1_chunks = max(
        1,
        sum(1 for r in roles if is_align_chunk(r) and align_chunk_assay_and_index(r)[0] == "normal"),
    )
    dna_platform = patient_cfg.get("dna_platform") or "pacbio_hifi"
    if dna_platform == "ont" and (not ultra or getattr(args, "gpu_align", False)):
        raise ValueError("ONT WGS requires the ultra profile and CPU minimap2 alignment")
    if wave1_chunks > 1:
        if not ultra or subset_contigs or getattr(args, "gpu_align", False):
            raise ValueError("Wave 1 chunks require full-genome CPU alignment in the ultra profile")
        metadata = {**metadata, "wave1_chunks": wave1_chunks}
    scratch_base = getattr(args, "scratch_storage", None) or args.storage
    prefix = "/workspace/published" if local else scratch_base.rstrip("/") + "/scratch"
    max_workers = max(4, max(len(shard_roles), len(call_phase_roles)) + 2 * wave1_chunks + 1) if fast else 4
    rt = BackendRuntimeConfig(
        backend="local" if local else "gcp",
        handoff_root=prefix,
        max_workers=max_workers,
        handoff_grace_seconds=0,
        gcp_project=args.project,
        gcp_zone=args.zone,
        gcp_boot_disk_type="pd-ssd",
        max_gpus=64 if fast else 16,
    )
    sizes = allocations(
        args.accelerator,
        deepvariant_t4_cpus=getattr(args, "deepvariant_t4_cpus", None),
        pipeline_profile=profile,
    )
    wgs_fmt = choose_wgs_handoff_format(
        local=local, pipeline_profile=profile, override=getattr(args, "wgs_format", None)
    )
    recover_transloc = bool(ultra and len(chr_shards) > 1)
    emit_per_chrom = bool(ultra and getattr(args, "emit_per_chrom_cram", False))
    include_sv_fusion = bool(fast)
    outputs_by_role = fused_stage_outputs_map(
        roles,
        ultra=ultra,
        local=local,
        wgs_format=wgs_fmt,
        chr_shards=chr_shards,
        shard_map=shard_map,
        call_phase_map=call_phase_map,
        recover_translocations=recover_transloc,
        emit_per_chrom_cram=emit_per_chrom,
    )
    stages = []
    preferred_gpu = getattr(args, "preferred_gpu", "G4") or "G4"
    for role in roles:
        pkey = _profile_key(role)
        deps, inputs = fused_stage_dependencies_and_inputs(
            role,
            roles=roles,
            outputs_by_role=outputs_by_role,
            call_phase_map=call_phase_map,
            shard_roles=shard_roles,
            call_phase_roles=call_phase_roles,
            wgs_format=wgs_fmt,
            local=local,
            include_sv_fusion=include_sv_fusion,
            phase_inputs=worker.PHASE_INPUTS,
            emit_per_chrom_cram=emit_per_chrom,
        )
        required = outputs_by_role[role]
        if fast:
            pinned = None if args.accelerator == "auto" else args.accelerator
            resources = fast_stage_profile(
                role, preferred_gpu=preferred_gpu, pinned_gpu=pinned,
                gpu_align=bool(getattr(args, "gpu_align", False)), pipeline_profile=profile,
            )
            if resources.gpu == "H100" and (
                pkey not in ("somatic", "somatic_shard", "call_phase_shard", "probe") or not getattr(args, "remote_subnet", None)
            ):
                raise ValueError("A remote H100 needs an approved private subnet")
            sites = gcp_sites_for_stage(role, args)
            resolved, _ = resolve_gcp_candidates(resources, sites, max_per_family=stage_max_per_family(role, profile))
            if not resolved:
                raise ValueError(f"No GCP offering satisfies {role} property profile")
            primary = resolved[0]
            home_region = region_from_zone(getattr(args, "zone", "us-east1-b"), default="us-east1")
            params = {"shape": primary.offering.name}
            if len(resolved) > 1:
                params["placement_shapes"] = ",".join(c.offering.name for c in resolved)
            if primary.site.region != home_region:
                params["compute_region"] = primary.site.region
        else:
            shape, minutes = sizes[pkey]
            cpu, memory, model, n, _ = SHAPES[shape]
            if model == "H100" and not local and (
                pkey not in ("somatic", "somatic_shard", "call_phase_shard", "probe") or not getattr(args, "remote_subnet", None)
            ):
                raise ValueError("A remote H100 needs an approved private subnet")
            resources = ResourceProfile(
                min_cpu=2 if local else cpu,
                min_memory_gb=2 if local else memory,
                gpu=model,
                min_gpus=max(1, n),
                min_disk_gb=1000,
                timeout_seconds=minutes * 60,
            )
            params = {"shape": shape}
            if model == "H100" and not local:
                params["compute_region"] = "us-central1"
            if args.accelerator == "auto" and not local and pkey in PROFILES:
                options = profiles(role, bool(getattr(args, "remote_subnet", None)))
                params["placement_shapes"] = ",".join(allocations(g, pipeline_profile=profile)[pkey][0] for g in options)
        if ultra and role != "rna":
            params["dna_platform"] = dna_platform
        if role == "rna" and getattr(args, "reuse_rna_reads", False):
            if local or resources.uses_gpu:
                raise ValueError("--reuse-rna-reads requires cloud CPU RNA alignment")
            params["reuse_rna_reads"] = "true"
        if role in shard_map:
            params["shard_id"] = shard_map[role].shard_id
            params["shard_regions_json"] = json.dumps(shard_map[role].regions)
            params["shard_padded_regions_json"] = json.dumps(shard_map[role].padded_regions)
            params["shard_padding_bp"] = str(shard_map[role].padding_bp)
        elif role == "somatic_gather" and shard_map:
            params["shard_specs_json"] = json.dumps(
                [shard_map[sr].to_genomic_shard_spec().to_dict() for sr in shard_roles]
            )
        elif role in call_phase_map:
            params["shard_id"] = call_phase_map[role].shard_id
            params["shard_regions_json"] = json.dumps(call_phase_map[role].regions)
            if wave1_chunks > 1:
                params["wave1_chunks"] = str(wave1_chunks)
        elif ultra and (role in ("normal", "tumor") or is_align_chunk(role)):
            if emit_per_chrom:
                emit_specs = sharding.per_chromosome_emit_specs(subset_lengths)
                params["emit_chr_shards_json"] = json.dumps(
                    [[sid, [list(r) for r in regs]] for sid, regs in emit_specs]
                )
            else:
                params["emit_chr_shards_json"] = json.dumps(
                    [[s.shard_id, [list(r) for r in s.regions]] for s in chr_shards]
                )
            if is_align_chunk(role):
                assay_name, chunk_idx = align_chunk_assay_and_index(role)
                params["wave1_chunk_assay"] = assay_name
                params["wave1_chunk_stride"] = str(wave1_chunks)
                params["wave1_chunk_offset"] = str(chunk_idx)
        elif ultra and role == "rank_unified" and chr_shards:
            params["shard_chrom_map_json"] = json.dumps(
                {r[0]: s.shard_id for s in chr_shards for r in s.regions}
            )
        if role == "germline" and not local:
            params["max_partitions"] = str(getattr(args, "deepvariant_max_partitions", worker.DEFAULT_DV_PARTITIONS))
        if subset_contigs and role not in ("verify", "probe"):
            params["subset_contigs_json"] = json.dumps(list(subset_contigs))
        stages.append(
            StageSpec(
                role,
                tool=pkey,
                container_image=args.image if local else "ubuntu:24.04",
                resources=resources,
                depends_on=deps,
                inputs={p: p for p in inputs},
                outputs={p: p for p in required},
                temp_outputs=tuple(required) if is_temp_role(role) else (),
                params=params,
                command_template=("python", "job.py", role),
            )
        )
    return WorkflowSpec(
        f"magnetar-{patient_slug}", patient_id, stages=tuple(stages), runtime=rt, metadata=metadata, output_uri=str(root)
    )


def prepare_code(folder, stream_reads=False):
    folder.mkdir()
    # Ship the magnetar package (including magnetar/cloud_pipeline worker modules & assets).
    package = Path(magnetar.__file__).parent
    shutil.copytree(package, folder / "magnetar", ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".*"))
    deps = ["runplz==5.35.1"]
    if stream_reads:
        deps.append("google-crc32c==1.9.1")
    (folder / "pyproject.toml").write_text(
        '[build-system]\nrequires=["setuptools>=68"]\nbuild-backend="setuptools.build_meta"\n'
        '[project]\nname="magnetar-worker"\nversion="0.1"\nrequires-python=">=3.11"\n'
        f'dependencies={json.dumps(deps)}\n'
        '[tool.setuptools.packages.find]\ninclude=["magnetar*"]\n'
        '[tool.setuptools.package-data]\n'
        'magnetar=["native/*.c","data/*.tsv","cloud_pipeline/*.c","cloud_pipeline/*.sh","cloud_pipeline/*.txt"]\n'
    )


def stage_accelerator(role: str):
    """Capability-based runplz 5.15+ Accelerator request for cloud GPU stages."""
    from runplz import Accelerator

    if role in ("somatic", "probe"):
        # Parabricks 4.6 DeepSomatic benefits from Ampere+/Blackwell bf16/tf32 with >=24 GB VRAM.
        return Accelerator(
            kind="gpu",
            runtimes=("cuda",),
            min_memory_gb=24,
            count=2,
            features=("bf16",),
            min_cuda_cc=(8, 0),
        )
    if role == "germline":
        return Accelerator(
            kind="gpu",
            runtimes=("cuda",),
            min_memory_gb=16,
            count=2,
            min_cuda_cc=(7, 5),
        )
    if role in ("rank", "rank_unified"):
        return Accelerator(
            kind="gpu",
            runtimes=("cuda",),
            min_memory_gb=16,
            count=1 if role == "rank_unified" else 2,
            min_cuda_cc=(7, 5),
        )
    return None


def plan_cloud_locality(
    spec,
    data,
    *,
    home_region="us-east1",
    remote_region="us-central1",
    rate_usd_per_gib=DEFAULT_CROSS_REGION_RATE_USD_PER_GIB,
    max_usd: float | None = None,
    execution_policy: CloudExecutionPolicy | None = None,
    wgs_format: str | None = None,
):
    """Compare local alignment + remote handoff transfer vs. streaming raw DNA to a GPU-rich region."""
    eff_policy = execution_policy or CloudExecutionPolicy(cross_region_rate_usd_per_gib=rate_usd_per_gib)
    eff_max_usd = eff_policy.effective_max_stage_usd if max_usd is None else float(max_usd)
    home = f"gcp/{home_region}"
    remote = f"gcp/{remote_region}"
    routes = (
        Route(Site("gcp", home_region), Site("gcp", remote_region), rate_usd_per_gib),
        Route(Site("gcp", remote_region), Site("gcp", home_region), rate_usd_per_gib),
    )
    stage_ids = {s.stage_id for s in spec.stages}
    shard_ids = sorted(sid for sid in stage_ids if is_somatic_shard(sid) or is_call_phase_shard(sid))
    normal_chunks = sorted(sid for sid in stage_ids if is_align_chunk(sid) and align_chunk_assay_and_index(sid)[0] == "normal")
    tumor_chunks = sorted(sid for sid in stage_ids if is_align_chunk(sid) and align_chunk_assay_and_index(sid)[0] == "tumor")
    # Somatic / call_phase shards target GPU-rich region; DNA alignments + germline + phase can colocate with it.
    candidates = {}
    for sid in stage_ids:
        if sid == "somatic" or sid in shard_ids:
            candidates[sid] = (remote,)
        elif sid in ("normal", "tumor", "germline", "phase", "somatic_gather") or is_align_chunk(sid):
            candidates[sid] = (home, remote)
        else:
            candidates[sid] = (home,)
    normal_raw = int(data.get("normal", {}).get("size", 58 << 30))
    tumor_raw = int(data.get("tumor", {}).get("size", 55 << 30))
    ref_size = int(data.get("ref", {}).get("size", 3 << 30))
    # Infer CRAM vs BAM directly from spec outputs when wgs_format is omitted:
    # aligned HiFi CRAM v3.1 is ~0.32x raw uBAM (72.5% smaller than ~1.15x level-1 BAM).
    if wgs_format is None:
        normal_stage = next((s for s in spec.stages if s.stage_id == "normal" or s.stage_id == "normal_chunk_0"), None)
        eff_fmt = (
            "cram"
            if normal_stage and any(str(name).endswith(".cram") for name in normal_stage.outputs)
            else "bam"
        )
    else:
        eff_fmt = str(wgs_format).strip().lower()
    handoff_scale = 0.32 if eff_fmt == "cram" else 1.15
    normal_bam = int(normal_raw * handoff_scale)
    tumor_bam = int(tumor_raw * handoff_scale)
    vcf_bytes = 300 << 20
    shard_vcf_bytes = max(1, vcf_bytes // max(1, len(shard_ids)))
    shard_normal_bam = max(1, normal_bam // max(1, len(shard_ids)))
    shard_tumor_bam = max(1, tumor_bam // max(1, len(shard_ids)))
    external_reads = {
        sid: size
        for sid, size in (
            ("normal", normal_raw + ref_size),
            ("tumor", tumor_raw + ref_size),
            *((cid, normal_raw + ref_size) for cid in normal_chunks),
            *((cid, tumor_raw + ref_size) for cid in tumor_chunks),
            ("germline", ref_size),
            ("somatic", ref_size),
            ("phase", ref_size),
            *((sid, ref_size) for sid in shard_ids),
        )
        if sid in stage_ids
    }
    edge_pairs: list[tuple[tuple[str, str], int]] = [
        (("normal", "germline"), normal_bam),
        (("normal", "somatic"), normal_bam),
        (("tumor", "somatic"), tumor_bam),
        (("normal", "phase"), normal_bam),
        (("tumor", "phase"), tumor_bam),
        (("germline", "phase"), vcf_bytes),
        (("somatic", "evidence"), vcf_bytes),
        (("phase", "evidence"), vcf_bytes),
        (("somatic", "rank_unified"), vcf_bytes),
        (("somatic_gather", "rank_unified"), vcf_bytes),
        (("phase", "rank_unified"), vcf_bytes),
    ]
    for sid in shard_ids:
        if normal_chunks:
            per_chunk_n = max(1, shard_normal_bam // len(normal_chunks))
            for cid in normal_chunks:
                edge_pairs.append(((cid, sid), per_chunk_n))
        else:
            edge_pairs.append((("normal", sid), shard_normal_bam))
        if tumor_chunks:
            per_chunk_t = max(1, shard_tumor_bam // len(tumor_chunks))
            for cid in tumor_chunks:
                edge_pairs.append(((cid, sid), per_chunk_t))
        else:
            edge_pairs.append((("tumor", sid), shard_tumor_bam))
        if is_call_phase_shard(sid):
            edge_pairs.append(((sid, "rank_unified"), shard_vcf_bytes * 4))
        else:
            edge_pairs.append(((sid, "somatic_gather"), shard_vcf_bytes))
    edge_bytes = {
        edge: size for edge, size in edge_pairs if edge[0] in stage_ids and edge[1] in stage_ids
    }
    final_writes = {
        sid: vcf_bytes for sid in ("germline", "somatic", "somatic_gather", "phase") if sid in stage_ids
    }
    return plan_dag_locality(
        spec,
        home=home,
        candidate_regions=candidates,
        external_reads=external_reads,
        edge_bytes=edge_bytes,
        final_writes=final_writes,
        routes=routes,
        max_usd=eff_max_usd,
    )


PREBAKED_IMPORTS = (
    "runplz",
    "parakeet",
    "flyby",
    "vaxrank",
    "isovar",
    "topiary",
    "varcode",
    "pyensembl",
    "mhcflurry",
    "pirlygenes",
    "google_crc32c",
)


def bake_native_worker_image(
    cfg,
    *,
    image: str | None = None,
    output_path: Path | None = None,
    ref_gcs_uri: str | None = None,
    gtf_gcs_uri: str | None = None,
    transcripts_gcs_uri: str | None = None,
    pull_parabricks: bool = True,
    vaxrank_pip_spec: str | None = None,
    diag_gcs_uri: str | None = None,
    prebake_progress_gcs_uri: str | None = None,
    pyensembl_cache_gcs_uri: str | None = None,
    python: str = "/opt/magnetar-venv/bin/python",
    lifetime_seconds: int = 3600,
    profile=None,
):
    """Bake a verified Magnetar GCE NativeEnvironment image via ``magnetar.cloud.bake_native_image``."""
    image_name = image or default_worker_image_name()
    env = {
        "PULL_PARABRICKS": "1" if pull_parabricks else "0",
        "PREBAKE_IMAGE_NAME": image_name,
    }
    if ref_gcs_uri:
        env["REF_GCS_URI"] = ref_gcs_uri
    if gtf_gcs_uri:
        env["GTF_GCS_URI"] = gtf_gcs_uri
    if transcripts_gcs_uri:
        env["TRANSCRIPTS_GCS_URI"] = transcripts_gcs_uri
    if vaxrank_pip_spec:
        env["VAXRANK_PIP_SPEC"] = vaxrank_pip_spec
    if diag_gcs_uri:
        env["BAKE_DIAG_GCS_URI"] = diag_gcs_uri
    if prebake_progress_gcs_uri:
        env["PREBAKE_PROGRESS_GCS_URI"] = prebake_progress_gcs_uri
    if pyensembl_cache_gcs_uri:
        env["PYENSEMBL_CACHE_GCS_URI"] = pyensembl_cache_gcs_uri
    native_scan_c = Path(magnetar.__file__).resolve().parent / "native" / "align_profile_scan.c"
    assets = {name: HERE / name for name in ("bootstrap.sh", "linux-64.txt", "gpu.sh", "sa_stream_fix.c", "bam_reset_fastq.c")}
    if native_scan_c.is_file():
        assets["align_profile_scan.c"] = native_scan_c
    return bake_native_image(
        cfg,
        image=image_name,
        setup_script=(HERE / "prebake.sh").read_text(encoding="utf-8"),
        python=python,
        imports=PREBAKED_IMPORTS,
        assets=assets,
        env=env,
        output_path=output_path,
        lifetime_seconds=lifetime_seconds,
        profile=profile,
    )


def refresh_native_worker_image_binaries(
    cfg,
    *,
    image: str,
    output_path: Path | None = None,
    python: str = "/opt/magnetar-venv/bin/python",
    lifetime_seconds: int = 1800,
    profile=None,
):
    """Incrementally re-bake an existing Magnetar GCE image to compile & verify native C99+htslib binaries.

    Boots a lightweight builder VM from ``cfg.native_environment`` (preserving Driver 595,
    Parabricks 4.8, micromamba, Python 3.12 venv, and all prebaked reference/model caches),
    compiles ``sa_stream_fix`` (``-DUSE_HTSLIB``), ``bam_reset_fastq``, and ``align_profile_scan``
    into ``/opt/magnetar-tools/tools/bin/``, verifies ``--print-mode == htslib`` on all three,
    and snapshots the refreshed image in ~3 minutes with zero GPU or C3 quota usage.
    """
    native_scan_c = Path(magnetar.__file__).resolve().parent / "native" / "align_profile_scan.c"
    assets = {
        "sa_stream_fix.c": HERE / "sa_stream_fix.c",
        "bam_reset_fastq.c": HERE / "bam_reset_fastq.c",
        "align_profile_scan.c": native_scan_c,
    }
    setup_script = r"""#!/usr/bin/env bash
set -euo pipefail
TOOLS_DIR="${MAGNETAR_TOOLS_DIR:-/opt/magnetar-tools}"
HERE="${MAGNETAR_BAKE_ASSET_DIR}"
INC_DIR="$TOOLS_DIR/tools/include"
LIB_DIR="$TOOLS_DIR/tools/lib"
BIN_DIR="$TOOLS_DIR/tools/bin"

if [[ ! -f "$INC_DIR/htslib/sam.h" ]]; then
  sudo apt-get update -qq
  sudo apt-get install -y -q libhts-dev
  INC_DIR="/usr/include"
  LIB_DIR="/usr/lib/x86_64-linux-gnu"
fi

compile_hts() {
  local src="$1"
  local dst="$2"
  local extra_def="${3:-}"
  sudo gcc -std=c99 -O3 -Wall -Wextra -Werror $extra_def \
    -I"$INC_DIR" "$src" \
    -L"$LIB_DIR" -Wl,-rpath,"$LIB_DIR" -lhts -lm \
    -o "$dst"
  sudo chmod 0755 "$dst"
  local mode
  mode="$("$dst" --print-mode)"
  echo "Verified $(basename "$dst"): mode=$mode"
  test "$mode" = "htslib"
}

compile_hts "$HERE/sa_stream_fix.c" "$BIN_DIR/sa_stream_fix" "-DUSE_HTSLIB"
compile_hts "$HERE/bam_reset_fastq.c" "$BIN_DIR/bam_reset_fastq" ""
compile_hts "$HERE/align_profile_scan.c" "$BIN_DIR/align_profile_scan" ""
echo "Incremental native htslib binary refresh complete."
"""
    return bake_native_image(
        cfg,
        image=image,
        setup_script=setup_script,
        python=python,
        imports=PREBAKED_IMPORTS,
        assets=assets,
        output_path=output_path,
        lifetime_seconds=lifetime_seconds,
        profile=profile,
    )


def refresh_native_worker_image_stack(
    cfg,
    *,
    image: str | None = None,
    ref_gcs_uri: str,
    gtf_gcs_uri: str,
    transcripts_gcs_uri: str | None = None,
    output_path: Path | None = None,
    python: str = "/opt/magnetar-venv/bin/python",
    lifetime_seconds: int = 2400,
    profile=None,
):
    """Incrementally refresh an existing Magnetar GCE image to the latest stack in ~5 min.

    Boots from ``cfg.native_environment`` (preserving Driver 595, Parabricks 4.8.0-1,
    micromamba tools, Ensembl 115, MHCflurry, and minimap2 .mmi indexes), upgrades
    ``/opt/magnetar-venv`` to ``pins.worker_pip_specs()``, installs SHA256-verified
    ``longphase v2.1.2`` and IPD-IMGT/HLA ``3650`` ``hla_nuc.fasta``, recompiles
    C99+htslib binaries (``sa_stream_fix``, ``bam_reset_fastq``, ``align_profile_scan``),
    persists ``vaxrank`` mmap reference proteome caches, generates validated ``coding.bed``
    + ``coding-bed-identity.json`` (#163), and writes verified ``bundle-identity.json`` (#142).
    """
    image_name = image or default_worker_image_name()
    native_scan_c = Path(magnetar.__file__).resolve().parent / "native" / "align_profile_scan.c"
    assets = {
        "sa_stream_fix.c": HERE / "sa_stream_fix.c",
        "bam_reset_fastq.c": HERE / "bam_reset_fastq.c",
        "align_profile_scan.c": native_scan_c,
    }
    env = {
        "PREBAKE_IMAGE_NAME": image_name,
        "REF_GCS_URI": ref_gcs_uri,
        "GTF_GCS_URI": gtf_gcs_uri,
        "TRANSCRIPTS_GCS_URI": transcripts_gcs_uri or "",
    }
    pip_pkgs_block = "\n".join(f'  "{spec}"' for spec in pins.worker_pip_specs())
    parabricks_ref = f"{worker.PARABRICKS_IMAGE}@{worker.PARABRICKS_IMAGE_DIGEST}"
    setup_script = (
        r"""#!/usr/bin/env bash
set -euo pipefail
TOOLS_DIR="${MAGNETAR_TOOLS_DIR:-/opt/magnetar-tools}"
VENV_DIR="${MAGNETAR_VENV_DIR:-/opt/magnetar-venv}"
PREBAKED_DIR="${MAGNETAR_PREBAKED_DIR:-/opt/magnetar-prebaked}"
HERE="${MAGNETAR_BAKE_ASSET_DIR}"
"""
        + f'PARABRICKS_REF="{parabricks_ref}"\n'
        + r"""export PYENSEMBL_CACHE_DIR="$PREBAKED_DIR/cache/pyensembl"
export MHCFLURRY_DATA_DIR="$PREBAKED_DIR/cache/mhcflurry"
export VAXRANK_REF_PEPTIDES_DIR="$PREBAKED_DIR/cache/vaxrank"
export PATH="$VENV_DIR/bin:$TOOLS_DIR/tools/bin:$HOME/.local/bin:/usr/local/bin:$PATH"

echo "[1/5] Upgrading /opt/magnetar-venv to pinned Magnetar worker stack..."
PIP_PKGS=(
"""
        + pip_pkgs_block
        + "\n)\n"
        + r"""if command -v uv >/dev/null 2>&1; then
  sudo -E uv pip install --python "$VENV_DIR/bin/python" --upgrade "${PIP_PKGS[@]}"
else
  sudo -E "$VENV_DIR/bin/pip" install --upgrade "${PIP_PKGS[@]}"
fi

echo "[2/5] Installing SHA256-verified LongPhase v2.1.2 & recompiling native C99+htslib binaries..."
LONGPHASE_VERSION="2.1.2"
LONGPHASE_URL="https://github.com/twolinin/longphase/releases/download/v${LONGPHASE_VERSION}/longphase_linux-x64.tar.xz"
LONGPHASE_SHA256="02fd88966d7d8e1a21a05e75bf135cdb1670c463c1700b16d06f9d2f69db89f1"
INC_DIR="$TOOLS_DIR/tools/include"
LIB_DIR="$TOOLS_DIR/tools/lib"
BIN_DIR="$TOOLS_DIR/tools/bin"
tmp_lp="/tmp/prebake-longphase"
rm -rf "$tmp_lp"
mkdir -p "$tmp_lp"
curl -fsSL --retry 3 "$LONGPHASE_URL" -o "$tmp_lp/longphase.tar.xz"
echo "${LONGPHASE_SHA256}  $tmp_lp/longphase.tar.xz" | sha256sum -c -
tar -xJf "$tmp_lp/longphase.tar.xz" -C "$tmp_lp"
sudo install -m 0755 "$tmp_lp/longphase_linux-x64" "$BIN_DIR/longphase"
rm -rf "$tmp_lp"
lp_phase_help="$("$BIN_DIR/longphase" phase --help 2>&1 || true)"
echo "$lp_phase_help" | grep -q -- "--indels"
lp_ht_help="$("$BIN_DIR/longphase" haplotag --help 2>&1 || true)"
echo "$lp_ht_help" | grep -q -- "--tagSupplementary"
echo "Verified longphase v${LONGPHASE_VERSION} (--indels & --tagSupplementary present)"
ISOBATH_VERSION="0.5.0"
ISOBATH_URL="https://github.com/COMBINE-lab/isobath/releases/download/v${ISOBATH_VERSION}/isobath-cli-x86_64-unknown-linux-musl.tar.xz"
ISOBATH_SHA256="7e1fa89f6883f7e9b964e52856d1e99ab0b3b1fa01349652d76a211d4f7875e7"
if ! "$BIN_DIR/isobath" --version 2>/dev/null | grep -q "${ISOBATH_VERSION}"; then
  tmp_ib="/tmp/prebake-isobath"
  rm -rf "$tmp_ib"
  mkdir -p "$tmp_ib"
  curl -fsSL --retry 3 "$ISOBATH_URL" -o "$tmp_ib/isobath.tar.xz"
  echo "${ISOBATH_SHA256}  $tmp_ib/isobath.tar.xz" | sha256sum -c -
  tar -xJf "$tmp_ib/isobath.tar.xz" -C "$tmp_ib"
  sudo install -m 0755 "$tmp_ib/isobath-cli-x86_64-unknown-linux-musl/isobath" "$BIN_DIR/isobath"
  rm -rf "$tmp_ib"
fi
echo "Verified $("$BIN_DIR/isobath" --version)"
"""
        + f'IMGTHLA_RELEASE="{IMGTHLA_RELEASE}"\n'
        + f'IMGTHLA_NUC_URL="{IMGTHLA_NUC_FASTA_URL}"\n'
        + f'IMGTHLA_NUC_SHA256="{IMGTHLA_NUC_FASTA_SHA256}"\n'
        + r"""curl -fsSL --retry 3 "$IMGTHLA_NUC_URL" -o /tmp/hla_nuc.fasta
echo "${IMGTHLA_NUC_SHA256}  /tmp/hla_nuc.fasta" | sha256sum -c -
sudo install -m 0644 /tmp/hla_nuc.fasta "$PREBAKED_DIR/hla_nuc.fasta"
rm -f /tmp/hla_nuc.fasta
echo "Verified IPD-IMGT/HLA ${IMGTHLA_RELEASE} hla_nuc.fasta installed"
if [[ ! -f "$INC_DIR/htslib/sam.h" ]]; then
  sudo apt-get update -qq
  sudo apt-get install -y -q libhts-dev
  INC_DIR="/usr/include"
  LIB_DIR="/usr/lib/x86_64-linux-gnu"
fi
compile_hts() {
  local src="$1"
  local dst="$2"
  local extra_def="${3:-}"
  sudo gcc -std=c99 -O3 -Wall -Wextra -Werror $extra_def \
    -I"$INC_DIR" "$src" \
    -L"$LIB_DIR" -Wl,-rpath,"$LIB_DIR" -lhts -lm \
    -o "$dst"
  sudo chmod 0755 "$dst"
  local mode
  mode="$("$dst" --print-mode)"
  echo "Verified $(basename "$dst"): mode=$mode"
  test "$mode" = "htslib"
}
compile_hts "$HERE/sa_stream_fix.c" "$BIN_DIR/sa_stream_fix" "-DUSE_HTSLIB"
compile_hts "$HERE/bam_reset_fastq.c" "$BIN_DIR/bam_reset_fastq" ""
compile_hts "$HERE/align_profile_scan.c" "$BIN_DIR/align_profile_scan" ""

echo "[3/5] Pre-warming vaxrank persisted mmap reference proteome caches..."
sudo rm -rf "$VAXRANK_REF_PEPTIDES_DIR"
sudo mkdir -p "$VAXRANK_REF_PEPTIDES_DIR"
sudo chmod 1777 "$VAXRANK_REF_PEPTIDES_DIR"
"$VENV_DIR/bin/python" -c "
import parakeet, vaxrank
from pathlib import Path
from pyensembl import EnsemblRelease
from vaxrank.cli.arg_parser import make_vaxrank_arg_parser
from vaxrank.reference_proteome import prebake_reference_proteome
assert make_vaxrank_arg_parser() is not None, 'vaxrank CLI parser failed to initialize'
g = EnsemblRelease(115, species='homo_sapiens')
summary = prebake_reference_proteome(g, include_cta=True, force=True)
src_dir = Path(summary['source_proteome_dir'])
assert src_dir.is_dir() and summary['total_bytes'] > 0, f'Failed to persist source proteome cache: {summary}'
cta_p = summary.get('cta_cache_path')
assert cta_p and Path(cta_p).is_file(), f'Failed to persist CTA cache: {summary}'
print(f'Verified vaxrank {vaxrank.__version__} mmap proteome caches & CLI parser: {summary}')
"
"$VENV_DIR/bin/vaxrank" --help >/dev/null

echo "[4/5] Building validated coding.bed, junctions.bed, transcript_to_gene.tsv, and genes_spans.bed..."
sudo "$VENV_DIR/bin/python" - "$PREBAKED_DIR/genes.gtf" "$PREBAKED_DIR/ref.fa" "$PREBAKED_DIR/ref.fa.fai" "$PREBAKED_DIR" <<'PY'
import hashlib, itertools, json, re, sys
from collections import defaultdict
from pathlib import Path

gtf_p, ref_p, fai_p, out_dir = map(Path, sys.argv[1:5])
bed_p = out_dir / "coding.bed"
meta_p = out_dir / "coding-bed-identity.json"
junc_p = out_dir / "junctions.bed"
t2g_p = out_dir / "transcript_to_gene.tsv"
gspans_p = out_dir / "genes_spans.bed"
ann_meta_p = out_dir / "annotation-cache-identity.json"
ATTR_RE = re.compile(r'(\w+) "([^"]*)"')


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(4 << 20), b""):
            h.update(chunk)
    return "sha256:" + h.hexdigest()


ref_contigs = {ln.split()[0] for ln in fai_p.read_text(encoding="utf-8").splitlines() if ln.strip()}
coding = defaultdict(list)
exons = defaultdict(list)
genes = {}
gene_spans = {}
pad_bp = 25
with gtf_p.open("r", encoding="utf-8") as fh:
    for row in fh:
        if not row or row[0] == "#":
            continue
        fields = row.rstrip("\r\n").split("\t")
        if len(fields) != 9:
            continue
        chrom, _, kind, start_s, end_s, _, strand, _, tags = fields
        assert chrom in ref_contigs, f"GTF contig {chrom!r} missing from ref.fa.fai"
        if kind in ("CDS", "start_codon", "stop_codon"):
            coding[chrom].append((max(0, int(start_s) - 1 - pad_bp), int(end_s) + pad_bp))
        elif kind == "gene":
            s0, e0 = max(0, int(start_s) - 1), int(end_s)
            attrs = dict(ATTR_RE.findall(tags))
            gid = attrs.get("gene_id", "")
            if gid:
                prev = gene_spans.get(gid)
                gene_spans[gid] = (chrom, min(prev[1], s0), max(prev[2], e0)) if prev else (chrom, s0, e0)
        elif kind in ("exon", "transcript"):
            attrs = dict(ATTR_RE.findall(tags))
            tx = attrs.get("transcript_id")
            if not tx:
                continue
            if kind == "exon":
                exons[(chrom, strand, tx)].append((int(start_s) - 1, int(end_s)))
            else:
                raw_gid = attrs.get("gene_id", "")
                gid_norm = raw_gid.split(".")[0] if ("." in raw_gid and "_PAR_Y" not in raw_gid) else raw_gid
                genes[tx] = (gid_norm, attrs.get("gene_name", ""))

intervals = 0
with bed_p.open("w", encoding="utf-8") as out:
    for chrom in sorted(coding):
        spans = sorted(coding[chrom])
        a, b = spans[0]
        for s, e in spans[1:]:
            if s > b:
                out.write(f"{chrom}\t{a}\t{b}\n")
                intervals += 1
                a, b = s, e
            elif e > b:
                b = e
        out.write(f"{chrom}\t{a}\t{b}\n")
        intervals += 1

junctions = set()
for (chrom, strand, _), spans in exons.items():
    spans.sort()
    for (_, left), (right, _) in itertools.pairwise(spans):
        if right > left:
            junctions.add((chrom, left, right, strand))
with junc_p.open("w", encoding="utf-8") as out:
    for i, (chrom, start, end, strand) in enumerate(sorted(junctions)):
        a, b = max(0, start - 1), end + 1
        out.write(f"{chrom}\t{a}\t{b}\tj{i}\t0\t{strand}\t{a}\t{b}\t0\t2\t1,1\t0,{b - a - 1}\n")

with t2g_p.open("w", encoding="utf-8") as out:
    for tx in sorted(genes):
        gid, gname = genes[tx]
        out.write(f"{tx}\t{gid}\t{gname}\n")

with gspans_p.open("w", encoding="utf-8") as out:
    for gid, (chrom, s0, e0) in sorted(gene_spans.items(), key=lambda kv: (kv[1][0], kv[1][1], kv[1][2])):
        out.write(f"{chrom}\t{s0}\t{e0}\t{gid}\n")

ref_sha = sha256_file(ref_p)
gtf_sha = sha256_file(gtf_p)
meta_p.write_text(
    json.dumps(
        {
            "schema": "magnetar.coding_bed.v1",
            "ref_sha256": ref_sha,
            "gtf_sha256": gtf_sha,
            "bed_sha256": sha256_file(bed_p),
            "pad_bp": pad_bp,
            "intervals": intervals,
        },
        indent=2,
        sort_keys=True,
    )
    + "\n",
    encoding="utf-8",
)
ann_meta_p.write_text(
    json.dumps(
        {
            "schema": "magnetar.annotation_cache.v1",
            "ref_sha256": ref_sha,
            "gtf_sha256": gtf_sha,
            "junctions_sha256": sha256_file(junc_p),
            "transcript_to_gene_sha256": sha256_file(t2g_p),
            "genes_spans_sha256": sha256_file(gspans_p),
            "junctions": len(junctions),
            "transcripts": len(genes),
            "genes": len(gene_spans),
        },
        indent=2,
        sort_keys=True,
    )
    + "\n",
    encoding="utf-8",
)
print(f"Pre-baked coding.bed ({intervals}), junctions.bed ({len(junctions)}), transcript_to_gene.tsv ({len(genes)}), genes_spans.bed ({len(gene_spans)}).")
PY
if [[ -f "$PREBAKED_DIR/transcripts.fa" && -x "$TOOLS_DIR/tools/bin/spearfish" ]]; then
  need_sfi=1
  if [[ -s "$PREBAKED_DIR/transcripts.sfi" && -f "$PREBAKED_DIR/bundle-identity.json" ]]; then
    if "$VENV_DIR/bin/python" - "$PREBAKED_DIR" "$TOOLS_DIR/tools/bin/spearfish" <<'PY'
import hashlib, json, subprocess, sys
from pathlib import Path
prebaked, sf_bin = Path(sys.argv[1]), sys.argv[2]
try:
    ident = json.loads((prebaked / "bundle-identity.json").read_text(encoding="utf-8"))
    sfi = ident.get("spearfish_index") or {}
    h = hashlib.sha256()
    with (prebaked / "transcripts.fa").open("rb") as fh:
        for chunk in iter(lambda: fh.read(4 << 20), b""):
            h.update(chunk)
    tx_sha = "sha256:" + h.hexdigest()
    sf_ver = subprocess.check_output([sf_bin, "--version"], text=True, stderr=subprocess.STDOUT).strip().splitlines()[0]
    ok = (
        sfi.get("transcriptome_sha256") == tx_sha
        and sfi.get("spearfish_version") == sf_ver
        and int(sfi.get("size") or 0) == (prebaked / "transcripts.sfi").stat().st_size
    )
    raise SystemExit(0 if ok else 1)
except Exception:
    raise SystemExit(1)
PY
    then
      echo "Reusing verified prebaked spearfish transcriptome index ($PREBAKED_DIR/transcripts.sfi)."
      need_sfi=0
    fi
  fi
  if [[ "$need_sfi" == "1" ]]; then
    echo "Building prebaked spearfish transcriptome index ($PREBAKED_DIR/transcripts.sfi)..."
    sudo "$TOOLS_DIR/tools/bin/spearfish" index "$PREBAKED_DIR/transcripts.fa" -o "$PREBAKED_DIR/transcripts.sfi" -t "$(nproc)"
  fi
fi

echo "[5/5] Writing verified bundle-identity.json and fixing permissions..."
"$VENV_DIR/bin/python" - "$PREBAKED_DIR" "$TOOLS_DIR" "$PARABRICKS_REF" "${REF_GCS_URI:-}" "${GTF_GCS_URI:-}" "${TRANSCRIPTS_GCS_URI:-}" "${PREBAKE_IMAGE_NAME:-}" /tmp/bundle-identity.json <<'PY'
import hashlib, json, subprocess, sys
from importlib.metadata import PackageNotFoundError, version as pkg_version
from pathlib import Path

prebaked = Path(sys.argv[1])
tools_dir = Path(sys.argv[2])
pb_ref = sys.argv[3]
ref_uri, gtf_uri, tx_uri, img_name, out_json = sys.argv[4:9]


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(4 << 20), b""):
            h.update(chunk)
    return "sha256:" + h.hexdigest()


def gcs_generation(uri: str) -> str | None:
    if not uri.startswith("gs://"):
        return None
    out = subprocess.check_output(
        ["gcloud", "storage", "objects", "describe", uri, "--format=value(generation)"],
        text=True,
        timeout=20,
    ).strip()
    if not out:
        raise RuntimeError(f"Empty GCS object generation for {uri}")
    return out


def tool_version(argv: list[str]) -> str | None:
    try:
        out = subprocess.check_output(argv, text=True, stderr=subprocess.STDOUT, timeout=10).strip()
        return out.splitlines()[0] if out else None
    except Exception:
        return None


env_bin = tools_dir / "tools" / "bin"
mm2_ver = tool_version([str(env_bin / "minimap2"), "--version"]) or tool_version(["minimap2", "--version"])
pbf_ver = tool_version([str(env_bin / "pbfusion"), "--version"]) or tool_version(["pbfusion", "--version"])
lp_ver = (
    tool_version([str(env_bin / "longphase"), "--version"])
    or ("2.1.2" if (env_bin / "longphase").is_file() else None)
)

identity: dict = {
    "schema": "magnetar.prebaked_bundle.v1",
    "image_name": img_name or None,
    "parabricks_image": pb_ref,
    "longphase_version": lp_ver,
    "ranking_packages": {},
}
for pkg in (
    "runplz", "google-crc32c", "parakeet", "flyby", "vaxrank", "isovar",
    "serializable", "datacache", "mhcgnomes", "gtfparse", "oncoref", "hitlist",
    "topiary", "varcode", "pyensembl", "mhcflurry", "mhctools", "orfdata", "pirlygenes",
):
    try:
        identity["ranking_packages"][pkg] = pkg_version(pkg)
    except PackageNotFoundError:
        pass

ref_fa = prebaked / "ref.fa"
ref_fai = prebaked / "ref.fa.fai"
if ref_fa.is_file() and ref_fai.is_file():
    contigs = [ln.split()[0] for ln in ref_fai.read_text(encoding="utf-8").splitlines() if ln.strip()]
    ref_sha = sha256_file(ref_fa)
    fai_sha = sha256_file(ref_fai)
    transform = "v7_194_subset" if len(contigs) == 194 else "no_alt_intact"
    identity["ref"] = {
        "uri": ref_uri or None,
        "version": gcs_generation(ref_uri),
        "source_size": ref_fa.stat().st_size,
        "size": ref_fa.stat().st_size,
        "sha256": ref_sha,
        "fai_sha256": fai_sha,
        "contig_transform": transform,
        "contig_count": len(contigs),
    }
    indexes = {}
    for preset, fname in (("map-hifi", "ref.map-hifi.mmi"), ("splice:hq", "ref.splice-hq.mmi")):
        mmi = prebaked / fname
        if mmi.is_file():
            indexes[preset] = {
                "file": fname,
                "size": mmi.stat().st_size,
                "ref_sha256": ref_sha,
                "minimap2_version": mm2_ver,
            }
    identity["indexes"] = indexes

gtf_p = prebaked / "genes.gtf"
if gtf_p.is_file():
    gtf_sha = sha256_file(gtf_p)
    identity["gtf"] = {
        "uri": gtf_uri or None,
        "version": gcs_generation(gtf_uri),
        "size": gtf_p.stat().st_size,
        "sha256": gtf_sha,
    }
    genes_bin = prebaked / "genes.bin"
    if genes_bin.is_file():
        identity["pbfusion_cache"] = {
            "file": "genes.bin",
            "size": genes_bin.stat().st_size,
            "gtf_sha256": gtf_sha,
            "pbfusion_version": pbf_ver,
        }

tx_p = prebaked / "transcripts.fa"
if tx_p.is_file():
    tx_sha = sha256_file(tx_p)
    tx_entry: dict = {
        "uri": tx_uri or None,
        "file": "transcripts.fa",
        "size": tx_p.stat().st_size,
        "sha256": tx_sha,
    }
    if "gtf" in identity:
        tx_entry["gtf_sha256"] = identity["gtf"]["sha256"]
    identity["transcriptome"] = tx_entry
    sfi_p = prebaked / "transcripts.sfi"
    if sfi_p.is_file():
        sf_ver = tool_version([str(env_bin / "spearfish"), "--version"]) or tool_version(["spearfish", "--version"])
        sfi_entry: dict = {
            "file": "transcripts.sfi",
            "size": sfi_p.stat().st_size,
            "transcriptome_sha256": tx_sha,
            "spearfish_version": sf_ver,
        }
        if "gtf" in identity:
            sfi_entry["gtf_sha256"] = identity["gtf"]["sha256"]
        identity["spearfish_index"] = sfi_entry

hla_fa = prebaked / "hla_nuc.fasta"
if hla_fa.is_file():
    identity["imgthla"] = {
        "release": "3650",
        "file": "hla_nuc.fasta",
        "size": hla_fa.stat().st_size,
        "sha256": sha256_file(hla_fa),
    }

Path(out_json).write_text(json.dumps(identity, indent=2, sort_keys=True) + "\n", encoding="utf-8")
print(f"Prepared verified bundle-identity.json: {out_json}")
PY
sudo mv /tmp/bundle-identity.json "$PREBAKED_DIR/bundle-identity.json"
echo "Installed verified bundle-identity.json: $PREBAKED_DIR/bundle-identity.json"
sudo chmod -R a+rX "$TOOLS_DIR" "$VENV_DIR" "$PREBAKED_DIR"
sudo chmod 1777 "$VAXRANK_REF_PEPTIDES_DIR"
echo "Incremental Magnetar stack refresh complete."
"""
    )
    return bake_native_image(
        cfg,
        image=image_name,
        setup_script=setup_script,
        python=python,
        imports=PREBAKED_IMPORTS,
        assets=assets,
        env=env,
        output_path=output_path,
        lifetime_seconds=lifetime_seconds,
        profile=profile,
    )


def result_prefix(spec, args, role):
    base = "/workspace/published" if spec.runtime.backend == "local" else args.storage.rstrip("/")
    return base + "/" + spec.metadata["run_id"] + "/" + role


def handoffs(stages, spec, args):
    plans = plan_handoff(stages, spec.runtime.handoff_root, spec.metadata["run_id"])
    for role, plan in plans.items():
        # Callsets feed downstream stages directly from their retained publication.
        if not is_temp_role(role):
            plan["prefix"] = result_prefix(spec, args, role)
    # Only this worker publishes an immutable subset before the rest of its
    # outputs. A scatter or a retry would need a distinct marker per attempt.
    phase_consumer = "rank_unified" if "rank_unified" in stages else "evidence"
    needed = plans.get("phase", {}).get("files", {}).get(phase_consumer, {})
    if (
        spec.runtime.backend == "gcp"
        and spec.runtime.max_workers > 1
        and needed.keys() == {"None"}
        and set(needed["None"]) == set(worker.PHASE_INPUTS)
        and all(
            stages[key]["tool"] == key
            and not stages[key].get("scatter_by")
            and not stages[key].get("scatter_items")
            and not stages[key].get("retries")
            for key in ("phase", phase_consumer)
        )
    ):
        plans["phase"]["checkpoint"] = {
            "prefix": checkpoint_prefix(spec.runtime.handoff_root, "phase"),
            "run_id": spec.metadata["run_id"],
            "attempt_id": uuid.uuid4().hex,
            "consumer": phase_consumer,
        }
    # Only emit small-variant shard checkpoints when the checkpoint file set actually satisfies
    # rank_unified's full required input set from that shard (otherwise Delivery.try_early_handoff
    # cannot release rank_unified early and the extra GCS upload is pure duplicate overhead; #204).
    if (
        spec.runtime.backend == "gcp"
        and spec.runtime.max_workers > 1
        and "rank_unified" in stages
        and not stages["rank_unified"].get("retries")
    ):
        for role, st in stages.items():
            if not is_call_phase_shard(role) or st.get("retries") or st.get("scatter_by"):
                continue
            sid = st.get("params", {}).get("shard_id")
            if not sid:
                continue
            sv_files = list(worker.shard_small_variant_files(sid))
            needed_from_shard = set(plans.get(role, {}).get("files", {}).get("rank_unified", {}).get("None", ()))
            if role in plans and needed_from_shard and needed_from_shard <= set(sv_files):
                plans[role]["checkpoint"] = {
                    "prefix": checkpoint_prefix(spec.runtime.handoff_root, role),
                    "run_id": spec.metadata["run_id"],
                    "attempt_id": uuid.uuid4().hex,
                    "consumer": "rank_unified",
                    "shard_id": sid,
                    "files": sv_files,
                }
    return plans


def bind_stage(
    folder,
    spec,
    stage,
    args,
    data,
    links,
    stages,
    *,
    stockout_ledger=None,
    reservations=None,
    egress_budget: CrossRegionEgressBudget | None = None,
    execution_policy: CloudExecutionPolicy | None = None,
):
    """Compile independent jobs across property-equivalent shapes, then admit one placement at a time."""
    role = stage.stage_id
    pkey = _profile_key(role)
    profile = getattr(args, "pipeline_profile", "legacy")
    fast_profile = profile in ("fast", "ultra") and spec.runtime.backend != "local"
    exec_policy = (
        execution_policy
        or (egress_budget.policy if egress_budget is not None else None)
        or CloudExecutionPolicy.from_env(max_cross_region_run_gib=getattr(args, "max_cross_region_gib", None))
    )
    if fast_profile:
        sites = gcp_sites_for_stage(role, args)
        resolved, _ = resolve_gcp_candidates(stage.resources, sites, max_per_family=stage_max_per_family(role, profile))
        if not resolved:
            raise ValueError(f"No GCP offering satisfies {role} property requirements")
        # When --gpu-align is active in auto mode on Wave 1 (normal/tumor/rna), append the
        # fast NVMe CPU shape as a last-resort fallback so a regional GPU stockout falls back
        # seamlessly to sharded CPU minimap2 + zero-pass C99 sa_stream_fix rather than failing.
        cpu_fallback_prof = None
        if (
            getattr(args, "gpu_align", False)
            and getattr(args, "accelerator", "auto") == "auto"
            and pkey in ("normal", "tumor", "rna")
        ):
            cpu_fallback_prof = fast_stage_profile(role, gpu_align=False, pipeline_profile=profile)
            cpu_cands, _ = resolve_gcp_candidates(cpu_fallback_prof, sites)
            for c in cpu_cands:
                if all(existing.offering.name != c.offering.name for existing in resolved):
                    resolved.append(c)

        def concrete_resources(cand):
            base = cpu_fallback_prof if (cpu_fallback_prof is not None and not cand.offering.gpu) else stage.resources
            return replace(
                base,
                min_cpu=cand.offering.vcpus,
                min_memory_gb=cand.offering.memory_gb,
                gpu=cand.offering.gpu,
                min_gpus=max(1, cand.offering.gpu_count),
                desired_cpu=None,
                desired_memory_gb=None,
                desired_gpu_memory_gb=None,
                desired_gpus=None,
                preferred_gpu=None,
            )

        base_params = {k: v for k, v in stage.params.items() if k != "compute_region"}
        home_region = region_from_zone(getattr(args, "zone", "us-east1-b"), default="us-east1")
        if len(resolved) == 1:
            cand = resolved[0]
            variant = replace(
                stage,
                params={**base_params, "shape": cand.offering.name, **({"compute_region": cand.site.region} if cand.site.region != home_region else {})},
                resources=concrete_resources(cand),
            )
            return bind(folder, spec, variant, args, data, links, resolved=cand)
        choices = []
        request = stages[role]["resources"]
        remote_regions: set[str] = set()
        primary_cand = resolved[0]
        for cand in resolved:
            suffix = f"_{cand.site.region}_{cand.offering.name}"
            params = {**base_params, "shape": cand.offering.name}
            if cand.site.region != home_region:
                params["compute_region"] = cand.site.region
                remote_regions.add(cand.site.region)
            variant = replace(
                stage,
                params=params,
                resources=concrete_resources(cand),
            )
            fn = bind(folder, spec, variant, args, data, links, suffix=suffix, resolved=cand)
            plan = json.loads((folder.parent / f"{role}{suffix}.plan.json").read_text())
            choices.append((fn, plan))
            if reservations is None:
                for key in ("min_cpu", "min_memory_gb", "min_gpus"):
                    request[key] = max(request[key], getattr(variant.resources, key))
        if reservations is not None:
            # With per-family runplz.quota.Reservations active, charge the primary target's
            # resources instead of inflating every shard to the worst-case fallback max (e.g. 8 L4s).
            primary_res = concrete_resources(primary_cand)
            for key in ("min_cpu", "min_memory_gb", "min_gpus"):
                request[key] = getattr(primary_res, key)
        path = folder.parent / f"{role}.placements.jsonl"
        discover = args.mode in ("probe", "full")

        def rank_key(candidate, _plan):
            return capability_rank_key(candidate, profile=stage.resources)

        allow_spot = any(c.provisioning == "spot" for c in resolved)
        if not remote_regions:
            return PlacementPool(
                choices, path, discover=discover, rank_key=rank_key, allow_flex_start=True, allow_spot=allow_spot,
                stockout_ledger=stockout_ledger, reservations=reservations, demote_slow_flex_start=True,
            )
        home = Site("gcp", home_region)
        remote_sites = tuple(Site("gcp", r) for r in sorted(remote_regions))
        rate = exec_policy.cross_region_rate_usd_per_gib
        routes = tuple(
            route
            for rem in remote_sites
            for route in (Route(home, rem, rate), Route(rem, home, rate))
        )
        output_limit = exec_policy.cross_region_output_allowance_bytes
        policy = Locality(
            (home, *remote_sites),
            routes,
            exec_policy.effective_max_stage_total_bytes,
            exec_policy.effective_max_stage_usd,
        )
        remote_externals = stage_external_inputs(role, data, local=False, remote=True)
        extra_externals = {k: v for k, v in remote_externals.items() if k != "ref"}

        def inventory(bindings):
            for item in remote_externals.values():
                yield Flow(home, item["size"])
            for item in bindings.values():
                yield Flow(home, item["size"])
            yield Flow(home, output_limit, "write")

        def authorize(plan, bindings):
            dest_region = plan["candidates"][0]["region"]
            if dest_region != home_region:
                if "regional_transfer" not in plan:
                    raise ValueError("Missing remote data contract")
                if pkey in ("somatic", "somatic_shard", "call_phase_shard", "rank_unified"):
                    record_transfer(
                        folder.parent, bindings, data["ref"],
                        stage_name=role, expected_files=set(stage.inputs),
                        extra_externals=extra_externals or None,
                        source_region=home_region,
                        destination_region=dest_region,
                        max_bytes=exec_policy.max_cross_region_stage_bytes,
                        rate_usd_per_gib=rate,
                    )
                elif bindings or not data["ref"].get("version"):
                    raise ValueError("Unexpected probe inputs")

        primary_hourly = primary_cand.offering.hourly_usd or GCP_HOURLY_USD.get(primary_cand.offering.name, 4.5)
        spillover_benefit = (
            max(2.0, round(primary_hourly * 0.25, 2))
            if pkey in ("somatic", "somatic_shard", "call_phase_shard")
            else max(0.5, round(primary_hourly * 0.15, 2))
        )
        return PlacementPool(
            choices, path, locality=policy, flows=inventory, before_submit=authorize,
            discover=discover, rank_key=rank_key, allow_flex_start=True, allow_spot=allow_spot,
            stockout_ledger=stockout_ledger, reservations=reservations, demote_slow_flex_start=True,
            egress_budget=egress_budget, stage_name=role, estimated_spillover_benefit_usd=spillover_benefit,
        )
    if "placement_shapes" not in stage.params:
        return bind(folder, spec, stage, args, data, links)
    choices = []
    request = stages[role]["resources"]
    options = profiles(role, bool(getattr(args, "remote_subnet", None)))
    base_params = {k: v for k, v in stage.params.items() if k != "compute_region"}
    for gpu in options:
        shape, minutes = allocations(gpu, pipeline_profile=profile)[pkey]
        cpu, ram, model, n, _ = SHAPES[shape]
        params = {**base_params, "shape": shape}
        if gpu == "H100":
            params["compute_region"] = "us-central1"
        variant = replace(
            stage, params=params,
            resources=replace(stage.resources, min_cpu=cpu, min_memory_gb=ram, gpu=model,
                              min_gpus=n, timeout_seconds=minutes * 60),
        )
        fn = bind(folder, spec, variant, args, data, links, suffix="_" + gpu)
        plan = json.loads((folder.parent / f"{role}_{gpu}.plan.json").read_text())
        choices.append((fn, plan))
        # Charge the maximum in each dimension, including while moving
        # between configurations. The concrete jobs keep their exact sizes.
        for key in ("min_cpu", "min_memory_gb", "min_gpus"):
            request[key] = max(request[key], getattr(variant.resources, key))
    path = folder.parent / f"{role}.placements.jsonl"
    discover = args.mode in ("probe", "full")
    if "H100" not in options:
        return PlacementPool(choices, path, discover=discover)
    home, remote = Site("gcp", "us-east1"), Site("gcp", "us-central1")
    # Bound return traffic using the worker's publication ceiling. Reserve
    # the same conservative per-GiB allowance in both directions.
    rate = exec_policy.cross_region_rate_usd_per_gib
    output_limit = exec_policy.cross_region_output_allowance_bytes
    policy = Locality(
        (home, remote),
        (Route(home, remote, rate), Route(remote, home, rate)),
        exec_policy.effective_max_stage_total_bytes,
        exec_policy.effective_max_stage_usd,
    )
    remote_externals = stage_external_inputs(role, data, local=False, remote=True)
    extra_externals = {k: v for k, v in remote_externals.items() if k != "ref"}

    def inventory(bindings):
        for item in remote_externals.values():
            yield Flow(home, item["size"])
        for item in bindings.values():
            yield Flow(home, item["size"])
        yield Flow(home, output_limit, "write")

    def authorize(plan, bindings):
        if plan["candidates"][0]["region"] == "us-central1":
            if "regional_transfer" not in plan:
                raise ValueError("Missing remote data contract")
            if pkey in ("somatic", "somatic_shard"):
                record_transfer(
                    folder.parent, bindings, data["ref"],
                    stage_name=role, expected_files=set(stage.inputs),
                    extra_externals=extra_externals or None,
                    max_bytes=exec_policy.max_cross_region_stage_bytes,
                    rate_usd_per_gib=rate,
                )
            elif bindings or not data["ref"].get("version"):
                raise ValueError("Unexpected probe inputs")

    return PlacementPool(
        choices, path, locality=policy, flows=inventory, before_submit=authorize, discover=discover,
        egress_budget=egress_budget, stage_name=role,
    )


def bind(folder, spec, stage, args, data, links, *, suffix="", resolved=None):
    role = stage.stage_id
    pkey = _profile_key(role)
    is_shard = is_somatic_shard(role)
    is_cp_shard = is_call_phase_shard(role)
    local = spec.runtime.backend == "local"
    gpu = stage.resources.gpu
    uses_gpu = stage.resources.uses_gpu
    shape = stage.params.get("shape", "")
    is_g4 = gpu == "G4" or shape.startswith("g4-")
    baked_env_path = getattr(args, "baked_env", None)
    native_image = getattr(args, "native_image", None)
    native_image_id = getattr(args, "native_image_id", None)
    if baked_env_path and (native_image or native_image_id):
        raise ValueError("Use --baked-env instead of --native-image / --native-image-id")
    if bool(native_image) != bool(native_image_id):
        raise ValueError("Specify both --native-image and --native-image-id for NativeEnvironment")
    baked = None if local else baked_env_path
    if isinstance(baked, (str, Path)) and baked:
        baked = load_baked_environment(baked)
    has_native = bool(baked or (native_image and native_image_id and not local))
    remote = stage.params.get("compute_region")
    provision = "on_demand"
    if resolved is not None and not local:
        provision = resolved.provisioning
        gcp = resolved.gcp_config_kwargs(
            timeout_seconds=stage.resources.timeout_seconds,
            baked_env=baked,
            native_image=native_image,
            native_image_id=native_image_id,
            native_python=getattr(args, "native_python", "/opt/magnetar-venv/bin/python"),
            capacity_wait_seconds=0 if (suffix or role == "probe" or resolved.provisioning != "on_demand") else (120 if uses_gpu else 0),
        )
    else:
        family = "ubuntu-accelerator-2404-amd64-with-nvidia-595" if uses_gpu else "ubuntu-2404-lts-amd64"
        g4_local_zones = ("us-east1-b", "us-east1-d")
        zone = "us-east1-b" if gpu == "A100" else (args.zone if not is_g4 or args.zone in g4_local_zones else "us-east1-b")
        if gpu == "A100":
            fallbacks: tuple[str, ...] = ()
        elif is_g4:
            fallbacks = tuple(z for z in g4_local_zones if z != zone)
        else:
            fallbacks = tuple(z for z in ("us-east1-b", "us-east1-c", "us-east1-d") if z != zone)
        g4_provision = getattr(args, "g4_provisioning", "flex_start")
        if is_g4 and g4_provision not in ("flex_start", "spot", "on_demand"):
            raise ValueError("Unsupported G4 provisioning")
        gcp = {
            "project": args.project,
            "zone": zone,
            "subnet": args.subnet,
            "no_address": True,
            "iap_tunnel": not getattr(args, "internal_ssh", False),
            "scopes": "storage-rw",
            "machine_type": shape or None,
            "image_family": family,
            "image_project": "ubuntu-os-accelerator-images" if uses_gpu else "ubuntu-os-cloud",
            "use_docker": False,
            "boot_disk_type": "hyperdisk-balanced" if is_g4 else "pd-ssd",
            "boot_disk_gb": 1000,
            # Retry confirmed placement shortages only, never a started job.
            "capacity_wait_seconds": 0 if is_g4 and g4_provision == "flex_start" else (120 if uses_gpu and role != "probe" and not suffix else 0),
            "fallback_zones": fallbacks,
        }
        if is_g4 and g4_provision == "flex_start":
            gcp["flex_start"] = FlexStart(DEFAULT_FLEX_START_WAIT_SECONDS, stage.resources.timeout_seconds)
            provision = "flex_start"
        elif is_g4 and g4_provision == "spot":
            gcp["spot"] = True
            provision = "spot"
        if baked is not None:
            gcp["image_project"] = baked.image_project
            gcp["native_environment"] = baked.native_environment
            if baked.readiness_receipt is not None and gcp.get("readiness") is not None:
                gcp["readiness_receipt"] = baked.readiness_receipt
        elif native_image and native_image_id and not local:
            from runplz.readiness import NativeEnvironment

            gcp["native_environment"] = NativeEnvironment(
                image=native_image,
                image_id=native_image_id,
                python=getattr(args, "native_python", "/opt/magnetar-venv/bin/python"),
            )
        if remote:
            allowed_remote = pkey in ("somatic", "somatic_shard", "call_phase_shard", "probe") and gpu == "H100"
            remote_subs = parse_gcp_remote_subnets(getattr(args, "remote_subnet", None))
            matched_remote_sub = next(
                (s for s in remote_subs if region_from_subnet(s, default="us-central1") == remote),
                None,
            )
            if local or not allowed_remote or matched_remote_sub is None:
                raise ValueError("Unapproved regional worker")
            norm_remote_subnet = normalize_gcp_subnet(matched_remote_sub) or matched_remote_sub
            rem_zones = default_zones_for_region(remote) or ("us-central1-a", "us-central1-b", "us-central1-c")
            if gpu == "H100":
                provision = getattr(args, "h100_provisioning", "flex_start")
                if provision not in ("spot", "flex_start"):
                    raise ValueError("Unsupported H100 provisioning")
                gcp.update(
                    zone=rem_zones[0], fallback_zones=rem_zones[1:3],
                    subnet=norm_remote_subnet, spot=provision == "spot", capacity_wait_seconds=0,
                    flex_start=FlexStart(660, stage.resources.timeout_seconds) if provision == "flex_start" else None,
                )
            elif is_g4:
                provision = g4_provision
                gcp.update(
                    zone=rem_zones[0], fallback_zones=rem_zones[1:3],
                    subnet=norm_remote_subnet, spot=g4_provision == "spot", capacity_wait_seconds=0,
                    flex_start=FlexStart(660, stage.resources.timeout_seconds) if g4_provision == "flex_start" else None,
                )
            else:
                provision = "on_demand"
                gcp.update(
                    zone=rem_zones[0], fallback_zones=rem_zones[1:3],
                    subnet=norm_remote_subnet, spot=False, capacity_wait_seconds=0,
                )
    results = result_prefix(spec, args, role)
    primary = links[role]["prefix"] if role in links else results
    if is_temp_role(role):
        rules = storage.RetentionProfile("magnetar", {"default": (primary, 0), "reports": (results, None)})
        names = tuple(stage.outputs.values())
        outputs = [rules.output("default", include=names), rules.output("reports", exclude=names)]
    else:
        outputs = [storage.output(primary)]
    inputs = stage_external_inputs(role, data, local=local, remote=bool(remote))
    profile = getattr(args, "pipeline_profile", "legacy")
    multi_chr_shards = sum(1 for st in spec.stages if is_call_phase_shard(st.stage_id)) > 1
    bind_subset_contigs = (
        tuple(json.loads(stage.params["subset_contigs_json"]))
        if "subset_contigs_json" in stage.params
        else sharding.parse_subset_contigs(getattr(args, "subset_contigs", None))
    )
    stream_reads_flag = getattr(args, "stream_reads", None)
    if stream_reads_flag is None:
        stream_reads_flag = should_stream_reads(local=local, subset_contigs=bind_subset_contigs, sources=data)
    config: dict[str, Any] = {
        "role": "call_phase_shard" if is_cp_shard else ("somatic_shard" if is_shard else role),
        "tiny": local,
        "inputs": inputs,
        "required": list(stage.outputs.values()),
        "devices": stage.resources.min_gpus if gpu else 0,
        "gpu": gpu,
        "gpu_gib": gpu_vram_gb(gpu),
        "cpus": stage.resources.min_cpu,
        "host_gib": stage.resources.min_memory_gb,
        "stream_reads": _profile_key(role) in ALIGN and bool(stream_reads_flag),
        "wgs_format": choose_wgs_handoff_format(
            local=local, pipeline_profile=profile, override=getattr(args, "wgs_format", None)
        ),
        "recover_translocations": bool(profile == "ultra" and not local and multi_chr_shards),
        "rna_antigen_subset": bool(getattr(args, "rna_antigen_subset", False)),
        "retain_rna_subset": bool(getattr(args, "retain_rna_subset", False)),
        "include_sv_fusion_candidates": bool(profile in ("fast", "ultra") and not local),
        "gpu_align_chunks": int(getattr(args, "gpu_align_chunks", 1) or 1),
    }
    if "wave1_chunk_stride" in stage.params:
        config["wave1_chunk_stride"] = int(stage.params["wave1_chunk_stride"])
        config["wave1_chunk_offset"] = int(stage.params["wave1_chunk_offset"])
    if role == "rna" and stage.params.get("reuse_rna_reads") == "true":
        config["reuse_rna_reads"] = True
    if "dna_platform" in stage.params:
        config["dna_platform"] = stage.params["dna_platform"]
    if "wave1_chunks" in stage.params:
        config["wave1_chunks"] = int(stage.params["wave1_chunks"])
    if is_shard or is_cp_shard:
        config["shard_id"] = stage.params["shard_id"]
        config["shard_regions"] = json.loads(stage.params["shard_regions_json"])
        if "shard_padded_regions_json" in stage.params:
            config["shard_padded_regions"] = json.loads(stage.params["shard_padded_regions_json"])
        if "shard_padding_bp" in stage.params:
            config["shard_padding_bp"] = int(stage.params["shard_padding_bp"])
    if "shard_specs_json" in stage.params:
        config["shard_specs"] = json.loads(stage.params["shard_specs_json"])
    if "emit_chr_shards_json" in stage.params:
        config["emit_chr_shards"] = json.loads(stage.params["emit_chr_shards_json"])
    if "shard_chrom_map_json" in stage.params:
        config["shard_chrom_map"] = json.loads(stage.params["shard_chrom_map_json"])
    if "subset_contigs_json" in stage.params:
        config["subset_contigs"] = json.loads(stage.params["subset_contigs_json"])
    if role in ("rank", "evidence", "rank_unified") or (role == "probe" and has_native):
        use_latest = getattr(args, "pipeline_profile", "legacy") in ("fast", "ultra")
        config["pins"] = pins.LATEST_PINS if use_latest else pins.PINS
        if use_latest and has_native:
            config["pins"] = pins.WORKER_BASE_PINS | pins.LATEST_PINS
        if role == "rank_unified":
            config["epitopes_relpath"] = pins.rank_unified_epitopes_relpath(config["pins"].get("vaxrank"))
        baked_pkgs = None
        if baked is not None and isinstance(getattr(baked, "metadata", None), dict):
            baked_pkgs = baked.metadata.get("ranking_packages")
        if baked_pkgs is None and isinstance(getattr(args, "baked_bundle_identity", None), dict):
            baked_pkgs = args.baked_bundle_identity.get("ranking_packages")
        if isinstance(baked_pkgs, dict) and baked_pkgs:
            worker.verify_installed_ranking_pins(config["pins"], installed_versions=baked_pkgs)
    if spec.metadata.get("patient"):
        config["patient"] = dict(spec.metadata["patient"])
    if has_native:
        config["native_prebaked"] = True
    worker_env = {}
    if getattr(args, "pipeline_profile", "legacy") in ("fast", "ultra"):
        worker_env["RUNPLZ_TELEMETRY"] = "1"
    composite_parts = getattr(args, "gcs_composite_parts", 0)
    if should_use_gcs_composite_parts(
        role,
        composite_parts=composite_parts,
        local=local,
        scratch_storage=getattr(args, "scratch_storage", None),
    ):
        worker_env["RUNPLZ_GCS_COMPOSITE_PARTS"] = str(composite_parts)
    if role == "phase" and links.get(role, {}).get("checkpoint"):
        config["phase_checkpoint"] = links[role]["checkpoint"]
    if is_cp_shard and links.get(role, {}).get("checkpoint"):
        config["shard_checkpoint"] = links[role]["checkpoint"]
    caller = None
    if not local and pkey in ("germline", "somatic", "somatic_shard", "call_phase_shard"):
        if pkey == "call_phase_shard":
            worker.caller_plan(
                "deepvariant", stage.resources.min_gpus, stage.resources.min_memory_gb, 1,
                gpu=gpu, cpus=stage.resources.min_cpu, sharded=True,
            )
            caller = worker.caller_plan(
                "deepsomatic", stage.resources.min_gpus, stage.resources.min_memory_gb, 1,
                gpu=gpu, cpus=stage.resources.min_cpu, sharded=True,
            )
            config["max_partitions"] = 1
        else:
            tool = "deepvariant" if pkey == "germline" else "deepsomatic"
            max_partitions = int(stage.params.get("max_partitions", worker.DEFAULT_DV_PARTITIONS))
            caller = worker.caller_plan(
                tool, stage.resources.min_gpus, stage.resources.min_memory_gb, max_partitions,
                gpu=gpu, cpus=stage.resources.min_cpu,
            )
            config["max_partitions"] = max_partitions
    # runplz loads decorated functions by file path on both sides.
    fn_options = dict(stage.resources.runplz_options())
    if worker_env:
        fn_options["env"] = worker_env
    entry = folder / ("job_" + role + suffix + ".py")
    entry.write_text(f"""from runplz import Accelerator, App, FlexStart, GcpConfig, Image, Workload, storage
from runplz.readiness import NativeEnvironment, Receipt
app = App("magnetar-{role}",gcp_config={("GcpConfig(**" + repr(gcp) + ")") if not local else "None"})
outputs = [storage.OutputDestination.from_dict(d) for d in {[d.to_dict() for d in outputs]!r}]
@app.function(image=Image.from_registry({stage.container_image!r}), stage={role!r}, outputs=outputs,
              **{fn_options!r})
def execute(bindings):
    from magnetar.cloud_pipeline import worker
    return worker.execute({config!r}, bindings)
""")
    mod = runpy.run_path(str(entry))
    app, fn = mod["app"], mod["execute"]
    lifetime = None if local else stage.resources.timeout_seconds
    app.bind(
        spec.runtime.backend,
        repo_root=folder,
        outputs_dir="out",
        group_id=spec.metadata["run_id"],
        worker_lifetime_seconds=lifetime,
    )
    if not local:
        plan = fn.plan("gcp", worker_lifetime_seconds=lifetime)
        bound = plan["worker"]["lifetime"]
        if remote:
            if gpu == "H100":
                expected_machine = stage.params["shape"]
                expected_gpus = stage.resources.min_gpus
                for c in plan["candidates"]:
                    if (
                        c["machine"] != expected_machine or c["gpu"] != "H100" or c["gpu_count"] != expected_gpus
                        or c["provisioning"] != provision
                    ):
                        raise ValueError("Unexpected remote GPU placement")
            wgs_fmt = choose_wgs_handoff_format(
                local=local, pipeline_profile=profile, override=getattr(args, "wgs_format", None)
            )
            wgs_idx = "crai" if wgs_fmt == "cram" else "bai"
            if pkey == "call_phase_shard":
                sid = stage.params["shard_id"]
                n_w1_chunks = int(stage.params.get("wave1_chunks", "1") or "1")
                prefixes = wave1_dna_roles(n_w1_chunks)
                per_shard_expected = [
                    f"{p}_{sid}.{ext}" for p in prefixes for ext in (wgs_fmt, f"{wgs_fmt}.{wgs_idx}")
                ]
                if n_w1_chunks > 1:
                    per_shard_expected.extend(f"{p}.shard-counts.json" for p in prefixes)
                per_shard_expected.sort()
                if sorted(stage.inputs) == per_shard_expected:
                    expected = per_shard_expected
                else:
                    chroms = list(dict.fromkeys(r[0] for r in json.loads(stage.params["shard_regions_json"])))
                    chrom_expected = [
                        f"{p}_{chrom}.{ext}"
                        for p in prefixes
                        for chrom in chroms
                        for ext in (wgs_fmt, f"{wgs_fmt}.{wgs_idx}")
                    ]
                    if n_w1_chunks > 1:
                        chrom_expected.extend(f"{p}.shard-counts.json" for p in prefixes)
                    expected = sorted(chrom_expected)
            elif pkey in ("somatic", "somatic_shard"):
                expected = sorted([
                    f"normal.{wgs_fmt}",
                    f"normal.{wgs_fmt}.{wgs_idx}",
                    f"tumor.{wgs_fmt}",
                    f"tumor.{wgs_fmt}.{wgs_idx}",
                ])
            elif pkey == "rank_unified":
                expected = sorted(stage.inputs)
            else:
                expected = []
            allowed_external = {"ref", "gtf"} if pkey == "rank_unified" else {"ref"}
            if sorted(stage.inputs) != expected or not set(inputs).issubset(allowed_external) or "ref" not in inputs:
                raise ValueError("Unexpected remote inputs")
            home_region = region_from_zone(getattr(args, "zone", "us-east1-b"), default="us-east1")
            plan["regional_transfer"] = {
                "source": home_region, "destination": remote, "files": [*expected, *sorted(inputs)],
                "reference_bytes": inputs["ref"]["size"],
                "external_bytes": sum(item["size"] for item in inputs.values()),
                "max_bytes": MAX_CROSS_REGION_STAGE_BYTES,
            }
        expected_region = remote or region_from_zone(getattr(args, "zone", "us-east1-b"), default="us-east1")
        if (
            bound["termination_action"] != "DELETE"
            or bound["worker_lifetime_seconds"] != lifetime
            or not bound["survives_launcher_loss"]
            or not plan["ok"]
            or any(c["gpu_count"] != stage.resources.min_gpus for c in plan["candidates"] if gpu)
            or plan["worker"].get("error")
            or not plan["candidates"]
            or any(c["machine"] != stage.params["shape"] or c["region"] != expected_region for c in plan["candidates"])
        ):
            raise ValueError(str(plan["worker"]))
        # runplz may leave CPU and RAM unknown for pinned N1 highmem.
        # Fill only from the exact shape after confirming the machine ID.
        if resolved is not None:
            cpu, ram = resolved.offering.vcpus, resolved.offering.memory_gb
        else:
            cpu, ram, _, _, _ = SHAPES[stage.params["shape"]]
        for c in plan["candidates"]:
            if c["vcpus"] not in (None, cpu) or c["memory_gb"] not in (None, ram):
                raise ValueError("Pinned shape disagrees with runplz")
            if c["vcpus"] is None or c["memory_gb"] is None:
                c.update(vcpus=cpu, memory_gb=ram, hardware_source="recipe")
        if resolved is not None:
            plan["equivalence"] = resolved.equivalence
        if "phase_checkpoint" in config:
            consumer = config["phase_checkpoint"].get("consumer", "evidence")
            plan["checkpoint"] = {"consumer": consumer, "files": list(worker.PHASE_INPUTS)}
        if caller:
            plan["caller"] = {**caller, "image": worker.PARABRICKS_IMAGE}
        (folder.parent / (role + suffix + ".plan.json")).write_text(json.dumps(plan, indent=2))
    return fn


def read_phase_manifest(marker):
    # The GCP driver authenticates with gcloud for preflight. It may have no
    # application-default credentials. Never forward its token to the worker.
    if marker.uri.startswith("gs://"):
        try:
            result = subprocess.run(
                ["gcloud", "storage", "cat", marker.uri], capture_output=True, timeout=15, check=False,
            )
        except subprocess.TimeoutExpired:
            return None
        # Missing or unreadable checkpoint: wait for the ordinary stage receipt.
        if result.returncode:
            return None
        return json.loads(result.stdout)
    try:
        with marker.open() as stream:
            return json.load(stream)
    except storage.StorageNotFoundError:
        return None


def remote_bytes(
    selected,
    reference,
    *,
    expected_files=None,
    extra_externals=None,
    max_bytes: int = MAX_CROSS_REGION_STAGE_BYTES,
):
    """Require the exact verified, immutable file set before crossing regions."""
    expected = set(expected_files) if expected_files is not None else set(READS["normal"] + READS["tumor"])
    if set(selected) != expected:
        raise ValueError("Unexpected remote files")
    for item in selected.values():
        if not item.get("verified") or not re.fullmatch("sha256:[0-9a-f]{64}", item.get("sha256", "")):
            raise ValueError("Unverified remote input")
    items = [*selected.values(), reference, *(extra_externals.values() if extra_externals else ())]
    for item in items:
        if (
            not item.get("version") or not item["uri"].startswith("gs://")
            or type(item["size"]) is not int or item["size"] <= 0
        ):
            raise ValueError("Unpinned remote input")
    size = sum(item["size"] for item in items)
    if size > max_bytes:
        raise ValueError("Regional transfer exceeds byte limit")
    return size


def record_transfer(
    root,
    selected,
    reference,
    *,
    stage_name="somatic",
    expected_files=None,
    extra_externals=None,
    source_region: str = "us-east1",
    destination_region: str = "us-central1",
    max_bytes: int = MAX_CROSS_REGION_STAGE_BYTES,
    rate_usd_per_gib: float = DEFAULT_CROSS_REGION_RATE_USD_PER_GIB,
):
    size = remote_bytes(
        selected,
        reference,
        expected_files=expected_files,
        extra_externals=extra_externals,
        max_bytes=max_bytes,
    )
    extra_names = sorted(extra_externals) if extra_externals else []
    filename = "regional-transfer.json" if stage_name == "somatic" else f"regional-transfer-{stage_name}.json"
    (root / filename).write_text(json.dumps({
        "stage": stage_name, "source": source_region, "destination": destination_region,
        "input_bytes": size, "max_bytes": max_bytes, "files": [*sorted(selected), "ref", *extra_names],
        "estimated_read_transfer_usd": round(size / (1 << 30) * rate_usd_per_gib, 4),
    }, indent=2))


class Delivery(ReceiptHandoff):
    def __init__(self, root, plans, stages, local):
        super().__init__(plans, stages)
        self.root = root
        self.local = local
        self.metrics = {}
        self.early_phase = {}
        self.early_shards = {}
        self.early_shard_injected: dict[str, set[str]] = {}

    def inputs(self, key, shard):
        selected = super().inputs(key, shard)
        if key == "somatic" and self.stages[key].get("params", {}).get("compute_region"):
            reference = json.loads((self.root / "inputs.json").read_text())["ref"]
            expected = sorted(
                name
                for parent in ("normal", "tumor")
                for name in (self.stages.get(parent, {}).get("outputs") or ())
                if name in selected
            ) or None
            record_transfer(self.root, selected, reference, expected_files=expected)
        if key == "rank":
            # Only this invocation's successful CPU result can authorize
            # transport. Never derive the digest from a bucket or a cache.
            trusted = self.metrics["evidence"]["transport"]
            item = selected["rna-evidence.bin"]
            if item["sha256"] != trusted["sha256"] or not item.get("version"):
                raise ValueError("Unexpected evidence publication")
            selected["rna-evidence.bin"] = {**item, "transport": trusted}
        return selected

    def try_early_handoff(self, parent, child):
        checkpoint = self.plans.get(parent, {}).get("checkpoint")
        if not checkpoint or checkpoint.get("consumer", "evidence") != child:
            return False
        if parent == "phase" and child in ("evidence", "rank_unified"):
            expected_files = tuple(worker.PHASE_INPUTS)
            dest = worker.phase_destination(checkpoint["prefix"])
        elif is_call_phase_shard(parent) and child == "rank_unified":
            sid = checkpoint.get("shard_id")
            if not sid:
                return False
            expected_files = tuple(checkpoint.get("files") or worker.shard_small_variant_files(sid))
            dest = worker.shard_checkpoint_destination(checkpoint["prefix"], sid)
        else:
            return False
        root = dest.attempt_root(checkpoint["run_id"], checkpoint["attempt_id"])
        marker = root.join(publication.MANIFEST_FILENAME, kind="file")
        manifest = read_phase_manifest(marker)
        if manifest is None:
            return False
        if (
            manifest.get("schema_version") != 1
            or manifest.get("run_id") != checkpoint["run_id"]
            or manifest.get("attempt_id") != checkpoint["attempt_id"]
            or manifest.get("destination") != dest.name
            or manifest.get("complete") is not True
            or manifest.get("compute_status") != "succeeded"
        ):
            raise ValueError(f"Invalid {parent} early checkpoint manifest")
        files = {}
        for item in manifest["files"]:
            name = item["path"]
            if (
                name not in expected_files
                or name in files
                or item["uri"] != root.join(name, kind="file").uri
                or item.get("profile") is not None
                or item.get("verified") is not True
                or not item.get("version")
                or not re.fullmatch(r"sha256:[0-9a-f]{64}", item["sha256"])
                or item["size"] <= 0
            ):
                raise ValueError(f"Invalid {parent} early checkpoint file: {name!r}")
            files[name] = item
        if set(files) != set(expected_files):
            raise ValueError(f"Incomplete {parent} early checkpoint")
        if parent == "phase":
            needed = self.plans[parent]["files"][child]["None"]
            if set(files) != set(needed):
                raise ValueError("Incomplete phased VCF checkpoint")
            (self.root / "phase-early.json").write_text(json.dumps(manifest, indent=2))
            self.early_phase = files
            self.artifacts.update(files)
            return True
        # Shard small-variant checkpoint (#158): verify and record early small-variant files.
        # Only release ``child`` early when the checkpoint covers EVERY file ``child`` requires
        # from ``parent``; otherwise keep ``parent`` active so ``dispatch_ready`` waits for full
        # shard delivery (SV/CN/translocation outputs) instead of crashing in ``inputs()``.
        (self.root / f"{parent}-early.json").write_text(json.dumps(manifest, indent=2))
        self.early_shards[parent] = files
        needed = set(self.plans.get(parent, {}).get("files", {}).get(child, {}).get("None", ()))
        if needed and needed <= set(files):
            self.early_shard_injected[parent] = set(files)
            self.artifacts.update(files)
            return True
        return False

    def commit(self, key, shard, future):
        if key == "phase":
            for name in self.early_phase:
                self.artifacts.pop(name, None)
        if key in self.early_shard_injected:
            for name in self.early_shard_injected.pop(key):
                self.artifacts.pop(name, None)
        super().commit(key, shard, future)
        if key == "phase" and any(
            self.artifacts[name][field] != item[field]
            for name, item in self.early_phase.items()
            for field in ("size", "sha256")
        ):
            raise ValueError("Final phased callset differs from the ranking checkpoint")
        if key in self.early_shards and any(
            self.artifacts[name][field] != item[field]
            for name, item in self.early_shards[key].items()
            for field in ("size", "sha256")
        ):
            raise ValueError(f"Final {key} small-variant outputs differ from the early checkpoint")
        receipt = publication.read_publication_receipt(
            Path(future.outputs_dir) / publication.PUBLICATION_RECEIPT_RELPATH
        )
        if (
            not receipt.delivery_ok
            or receipt.compute_status != "succeeded"
            or any(
                d.status != "published" or not d.manifest_uri or (not self.local and not d.manifest_version)
                for d in receipt.destinations
            )
        ):
            raise ValueError("Worker delivery failed")
        files = {f.path: f for dest in receipt.destinations for f in dest.files}
        expected = set(self.stages[key]["outputs"].values()) | {"metrics.yaml"}
        if expected - files.keys() or any(
            not f.verified or not f.sha256 or (not self.local and not f.version) for f in files.values()
        ):
            raise ValueError(f"Incomplete {key} delivery")
        if any(not files[name].size for name in expected):
            raise ValueError("Empty output")
        (self.root / (key + ".receipt.json")).write_text(receipt.to_json())
        self.metrics[key] = dict(future.result())
        if key == "phase":
            # Record the scratch copy even if somatic calling finished too
            # late to use it. Cleanup must never target the retained results.
            checkpoint = self.metrics[key].pop("checkpoint_receipt", None)
            if checkpoint and checkpoint["delivery_ok"]:
                expected_id = self.plans[key]["checkpoint"]
                if any(checkpoint[k] != expected_id[k] for k in ("run_id", "attempt_id")):
                    raise ValueError("Unexpected phase checkpoint identity")
                self.receipts.append({"stage": key, "checkpoint_for": "evidence", "receipt": checkpoint})
        if self.metrics[key]["count"] <= 0:
            raise ValueError("No verified records")
        admission = self.metrics[key].pop("admission", [])
        if admission:
            with (self.root / "decisions.jsonl").open("a", encoding="utf-8") as trace:
                for entry in admission:
                    print(json.dumps(worker_decision(self.root.name, key, entry)), file=trace)
        print("VERIFIED", key, self.metrics[key], flush=True)


def build_cloud_prewarm_controller(
    pool,
    stages,
    functions,
    *,
    record=None,
    unsupported: dict[str, str] | None = None,
    stockout_ledger: StockoutLedger | None = None,
    scope_registry: object | None = None,
) -> PrewarmController | None:
    """Create a ``PrewarmController`` wired to live per-app ``worker_pool`` scopes and final-parent gates (#159, #200, #267)."""
    triggers = build_prewarm_triggers(stages, functions)
    if not triggers:
        return None
    has_app_pools = any(
        getattr(getattr(fn, "app", None), "worker_pool", None) is not None
        for targets in triggers.values()
        for _, fn in targets
    )
    if pool is None and not has_app_pools and not unsupported:
        return None
    if pool is not None and not callable(getattr(pool, "warm", None)) and not has_app_pools and not unsupported:
        return None
    req_parents = {
        str(sid): tuple(str(p) for p in (st.get("depends_on") or ()))
        for sid, st in stages.items()
        if st.get("depends_on")
    }
    lead_groups: dict[str, tuple[Collection[str], ...]] = {}
    lead_min_seen: dict[str, int] = {}
    lead_tasks: dict[str, tuple[str, ...]] = {
        role: (f"merge_{_profile_key(role)}",) for role in stages if _profile_key(role) in ("normal", "tumor")
    }
    for sid, parents in req_parents.items():
        cp_parents = tuple(p for p in parents if is_call_phase_shard(p))
        if len(cp_parents) >= 2:
            # Gate Wave 3 prewarming on ALL Wave 2 shards reaching their final severus_and_cn
            # tail step (~3-4.5m remaining) or publishing, plus RNA, so one lagging shard never
            # causes the prewarmed Wave 3 VM to expire its idle timer before Wave 2 finishes.
            lead_groups[sid] = (frozenset(cp_parents),)
            lead_min_seen[sid] = len(cp_parents)
            for cp_parent in cp_parents:
                lead_tasks[cp_parent] = ("severus_and_cn",)
            # Task signals apply to every child. Never wake a separate RNA
            # consumer before publication just to overlap the rank VM boot.
            if sid == "rank_unified" and "rna" in parents and len(triggers.get("rna", ())) == 1:
                lead_tasks["rna"] = ("indexed_rna_quant",)
    min_pub = {role: 1 << 20 for role in stages if _profile_key(role) in ALIGN}
    placement_pools = {sid: fn for sid, fn in functions.items() if isinstance(fn, PlacementPool)}
    return PrewarmController(
        pool,
        triggers,
        record=record,
        required_parents=req_parents,
        lead_parent_groups=lead_groups,
        lead_parent_min_seen=lead_min_seen,
        lead_task_triggers=lead_tasks,
        unsupported=unsupported,
        min_publication_bytes=min_pub,
        stockout_ledger=stockout_ledger,
        placement_pools=placement_pools,
        scope_registry=scope_registry,
    )


def build_parser() -> argparse.ArgumentParser:
    from magnetar.cli_args import add_cloud_pipeline_option_groups

    parser = argparse.ArgumentParser(
        prog="magnetar cloud run",
        usage="magnetar cloud run {fixture,plan,probe,full} --directory DIR [options]",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=(
            "Run or plan a multi-wave Magnetar cloud pipeline across GCE workers via runplz.\n"
            "\n"
            "Modes:\n"
            "  fixture : Run local zero-cloud-spend verification harness and write fixture receipt.\n"
            "  plan    : Verify inputs and emit workflow_spec.json / equivalence-plan.json without launching VMs.\n"
            "  probe   : Run a single lightweight GCE worker smoke probe.\n"
            "  full    : Execute all waves end-to-end across GCE workers.\n"
        ),
    )
    parser.add_argument(
        "mode",
        choices=("fixture", "plan", "probe", "full"),
        help="Execution mode: fixture (local smoke), plan (no cloud VMs), probe, or full.",
    )
    groups = add_cloud_pipeline_option_groups(
        parser,
        manifest_required=False,
        project_required=False,
        subnet_required=False,
        storage_required=False,
        path_types=True,
        zone_choices=None,
        default_limit_usd=200.0,
    )
    groups["manifest_storage"].add_argument(
        "--directory",
        type=Path,
        required=True,
        help="Local controller/driver working directory where run logs, receipts, and specs are written.",
    )
    groups["images_data"].add_argument(
        "--image",
        default="magnetar-smoke:local",
        help="Local container image tag used in fixture mode (default: %(default)s).",
    )
    groups["images_data"].add_argument(
        "--native-python",
        default="/opt/magnetar-venv/bin/python",
        help="Python interpreter path inside NativeEnvironment workers (default: %(default)s).",
    )
    groups["budget_network"].add_argument(
        "--internal-ssh",
        action="store_true",
        help="Connect from an in-VPC GCE controller directly to worker private IPs (--internal-ip) instead of IAP tunneling.",
    )
    return parser


def save_cloud_budget(root, roles, args, verified_sizes, subset_contigs):
    """Check the spend limit against the concrete stages and persist the approved estimate."""
    cap = budget(
        roles,
        args.accelerator,
        args.prior_usd,
        args.limit_usd,
        allow_remote=bool(args.remote_subnet),
        pipeline_profile=args.pipeline_profile,
        input_sizes_bytes=verified_sizes or None,
        subset_contigs=subset_contigs,
        wgs_format=args.wgs_format,
    )
    print(cap, flush=True)
    (root / "budget.json").write_text(json.dumps(cap, indent=2))


def plan_delivered_chromosomes(
    args, delivery, dna_roles, capacity, live_plan, *, elapsed_minutes, rna_done, prior_budget,
):
    """Repack verified alignment parts while reserving prior spend and all Wave 1 workers."""
    subset = sharding.parse_subset_contigs(args.subset_contigs)
    contigs = subset or tuple(sharding.GRCH38_CONTIG_LENGTHS)
    sizes = {assay: dict.fromkeys(contigs, 0) for assay in ("normal", "tumor")}
    for role in dna_roles:
        for chrom in contigs:
            name = f"{role}_{chrom}.{args.wgs_format}"
            size = delivery.artifacts.get(name, {}).get("size")
            if type(size) is not int or size <= 0:
                raise ValueError(f"Expected a verified positive byte count for {name}")
            sizes[_profile_key(role)][chrom] += size

    wave1 = (*dna_roles, "rna")
    reserved = max(
        live_plan.selected.wave1_cost_usd,
        sum(prior_budget["expected_workers_usd"][key] for key in wave1),
    )
    limit = args.limit_usd
    egress = args.max_cross_region_gib
    objective = TopologyObjective(
        mode=args.optimize or "balanced",
        prior_spend_usd=args.prior_usd + reserved,
        budget_limit_usd=limit if limit and limit > 0 else None,
        max_total_vms=24 - len(wave1),
        fixed_wave2_shards=args.somatic_shards,
        pinned_gpu=None if args.accelerator == "auto" else args.accelerator,
        max_cross_region_gib=512.0 if egress is None else egress,
    )
    remaining_rna = 0.0 if rna_done else max(0.0, live_plan.selected.wave1_rna_minutes - elapsed_minutes)
    return replan_wave2_from_chrom_crams(
        sizes["normal"], sizes["tumor"], capacity=capacity, objective=objective,
        rna_gib=prior_budget["cost_model"]["input_gib"]["rna"],
        remaining_rna_minutes=remaining_rna, wgs_format=args.wgs_format,
    )


def check_pending_placements(root, stages, functions, ledger, *, filename):
    """Check only pending GPU jobs. Active Wave 1 workers already consume quota."""
    pending = {k: s for k, s in stages.items() if is_call_phase_shard(k) or k == "rank_unified"}
    check = preflight_gcp_placements(
        pending, {key: functions[key] for key in pending}, check_forecasts=True, stockout_ledger=ledger,
    )
    (root / filename).write_text(json.dumps(check, indent=2) + "\n")
    if not check["ok"]:
        raise RuntimeError("Wave 2 placement check failed: " + "; ".join(check["errors"]))
    return check


def prefer_topology_placements(functions, selected):
    """Use the same per-stage preferences for prewarming, dispatch and late replanning.

    Keep all candidates and the original fallback order. Stockouts, reservations,
    proven availability, active workers and the transfer policy still take priority.
    """
    shards = sorted(sid for sid in functions if is_call_phase_shard(sid))
    preferences = [
        (group.region, group.machine_type)
        for group in selected.wave2_assignments
        for _ in range(group.shard_count)
    ]
    preferences.append((selected.wave3_region, selected.wave3_machine))
    for sid, preferred in zip([*shards, "rank_unified"], preferences, strict=True):
        pool = functions[sid]
        if not isinstance(pool, PlacementPool):
            continue

        def rank(candidate, plan, choice=preferred, fallback=pool.rank_key):
            different = (candidate["region"], candidate["machine"]) != choice
            return different, fallback(candidate, plan) if fallback is not None else ()

        # Prewarming reads remaining in sequence. Locality-aware dispatch
        # later recalculates the priority with actual input sizes.
        pool.rank_key = rank
        pool.remaining.sort(key=lambda item: rank(item[1]["candidates"][0], item[1])[0])


def extend_cloud_workflow(
    completed, *, root, args, data, delivery, functions, meta, patient, live_plan,
    started, verified_sizes, stockout_ledger, reservations, egress_budget, execution_policy,
):
    """Bind only the measured calling and ranking jobs after both DNA publications arrive."""
    check = check_pending_placements(
        root, delivery.stages, functions, stockout_ledger, filename="preflight-before-wave2.json",
    )
    wave1_chunks = live_plan.wave1_chunks_per_dna
    dna_roles = wave1_dna_roles(wave1_chunks)
    plan, packed = plan_delivered_chromosomes(
        args, delivery, dna_roles, cloud_capacity(check, args, stockout_ledger), live_plan,
        elapsed_minutes=(time.monotonic() - started) / 60, rna_done="rna" in completed,
        prior_budget=json.loads((root / "budget.json").read_text()),
    )
    roles = ultra_roles(plan.wave2_shards, wave1_chunks=wave1_chunks)
    subset = sharding.parse_subset_contigs(args.subset_contigs)
    save_cloud_budget(root, roles, args, verified_sizes, subset)
    spec = build(root, roles, args, meta, patient=patient, packed_shards=packed)
    stages = {s.stage_id: s.to_dict() for s in spec.stages}
    links = handoffs(stages, spec, args)
    for key in (*dna_roles, "rna"):
        if (
            stages[key]["outputs"] != delivery.stages[key]["outputs"]
            or links[key]["prefix"] != delivery.plans[key]["prefix"]
        ):
            raise ValueError(f"Wave 2 replan changed publication contract for {key}")
        stages[key] = delivery.stages[key]

    jobs = [s for s in spec.stages if is_call_phase_shard(s.stage_id) or s.stage_id == "rank_unified"]
    folder = root / "jobs_wave2"
    prepare_code(folder, stream_reads=bool(args.stream_reads))
    bindings = {
        s.stage_id: bind_stage(
            folder, spec, s, args, data, links, stages,
            stockout_ledger=stockout_ledger, reservations=reservations, egress_budget=egress_budget,
            execution_policy=execution_policy,
        )
        for s in jobs
    }
    prefer_topology_placements(bindings, plan.selected)
    check_pending_placements(root, stages, bindings, stockout_ledger, filename="preflight-wave2.json")
    save_workflow_spec(spec, root / "workflow_spec.json")
    (root / "topology-plan-wave2.json").write_text(json.dumps(plan.to_dict(), indent=2) + "\n")
    delivery.plans = links
    delivery.stages = stages
    return {k: stages[k] for k in bindings}, bindings, spec.runtime.max_workers


def main(argv: Sequence[str] | None = None):
    parser = build_parser()
    args = parser.parse_args(argv)
    local = args.mode == "fixture"
    try:
        subset_contigs = sharding.parse_subset_contigs(args.subset_contigs)
        resolved_profile, somatic_shards = resolve_execution_profile(
            args.pipeline_profile,
            mode=args.mode,
            somatic_shards=args.somatic_shards,
            subset_contigs=subset_contigs,
        )
    except ValueError as exc:
        parser.error(str(exc))
    args.pipeline_profile = resolved_profile
    if (
        (args.accelerator == "H100" and not args.remote_subnet)
        or (args.remote_subnet and (args.accelerator not in ("H100", "auto") or args.mode == "fixture"))
    ):
        parser.error("Remote regional placement requires --remote-subnet and a compatible cloud profile")
    if local:
        roles = (*ALIGN, "verify")
    elif args.mode == "probe":
        roles = ("probe",)
    elif args.pipeline_profile == "ultra":
        roles = ultra_roles(somatic_shards)
    elif args.pipeline_profile == "fast":
        roles = fast_roles(somatic_shards)
    else:
        roles = (*ALIGN, "germline", "somatic", "phase", "evidence", "rank")
    try:
        validate_cloud_options(args, roles=roles)
    except (ValueError, FileNotFoundError) as exc:
        parser.error(str(exc))
    patient_cfg: dict[str, Any] | None = None
    assay_kind: AssayKind = "hifi_wgs"
    sample_slug = "fixture" if local else "patient"
    if not local and args.manifest:
        manifest_obj = load_patient_manifest(args.manifest)
        patient_cfg = extract_patient_config(manifest_obj)
        if args.mode in ("plan", "full"):
            assay_kind = cloud_dna_assay_kind(manifest_obj)
            if args.mode == "full" and assay_kind not in ("hifi_wgs", "ont_wgs"):
                parser.error("The fused cloud caller requires paired HiFi or ONT WGS. Use the platform-specific workflow.")
            if assay_kind == "ont_wgs" and (args.pipeline_profile != "ultra" or getattr(args, "gpu_align", False)):
                parser.error("ONT WGS requires the ultra profile and CPU minimap2 alignment")
            if assay_kind in ("hifi_wgs", "ont_wgs") and any(
                a.is_rna and a.platform != "pacbio_hifi" for a in manifest_obj.assays
            ):
                parser.error("The cloud RNA worker requires PacBio Kinnex RNA")
        sample_slug = re.sub(r"[^a-z0-9_-]+", "-", manifest_obj.patient_id.lower()).strip("-_") or "patient"
    platform_name = "ont" if assay_kind == "ont_wgs" else "pacbio"
    meta = named_run_metadata(f"{platform_name}-{args.mode}", sample=sample_slug)
    root = args.directory.resolve() / meta["run_id"]
    folder = root / "code"
    root.mkdir(parents=True, exist_ok=False)
    print(root, flush=True)
    prepare_code(folder, stream_reads=not bool(subset_contigs))
    if local:
        args.stream_reads = should_stream_reads(local=True, subset_contigs=subset_contigs)
        args.gcs_composite_parts = 0
        args.wgs_format = choose_wgs_handoff_format(local=True)
        data = fixture(folder)
    else:
        if not (args.project and args.subnet and args.storage and args.storage.startswith("gs://") and args.manifest):
            parser.error("GCP requires --project, --subnet, --storage and --manifest")
        try:
            scratch_uri, scratch_source = resolve_scratch_storage_uri(args.storage, args.scratch_storage)
        except ValueError as exc:
            parser.error(str(exc))
        if scratch_source == "env":
            args.scratch_storage = scratch_uri
        if args.accelerator == "A100" and args.zone != "us-east1-b":
            parser.error("A100 requires us-east1-b")
        args.wgs_format = choose_wgs_handoff_format(
            local=False, pipeline_profile=args.pipeline_profile, override=getattr(args, "wgs_format", None)
        )
        if args.mode != "plan":
            retention_s = check_gcs_soft_delete(scratch_uri)
            args.gcs_composite_parts = choose_gcs_composite_parts(
                local=False, scratch_soft_delete_seconds=retention_s
            )
            retention_desc = f"{retention_s}s" if retention_s is not None else "unknown (composite disabled)"
            print(
                f"Scheduler I/O policy: wgs_format={args.wgs_format} gcs_composite_parts={args.gcs_composite_parts} "
                f"(scratch={scratch_uri} source={scratch_source} soft-delete={retention_desc})",
                flush=True,
            )
            soft_delete_warn = format_scratch_soft_delete_warning(
                args.storage, scratch_uri, retention_s, source=scratch_source
            )
            if soft_delete_warn:
                LOGGER.warning("%s", soft_delete_warn)
                print(f"WARNING: {soft_delete_warn}", flush=True)
        else:
            args.gcs_composite_parts = 0
        home_region = region_from_zone(args.zone, default="us-east1")
        remote_subnets = parse_gcp_remote_subnets(args.remote_subnet)
        if args.mode != "plan":
            try:
                validate_gcp_subnet(args.project, home_region, args.subnet, role="--subnet")
                for rem_sub in remote_subnets:
                    remote_region = region_from_subnet(rem_sub, default="us-central1")
                    validate_gcp_subnet(
                        args.project,
                        remote_region,
                        rem_sub,
                        role="--remote-subnet",
                    )
            except ValueError as exc:
                parser.error(str(exc))
        # Resolve mutable GCS pointers exactly once per invocation, including live replans.
        if args.baked_env:
            args.baked_env = load_baked_environment(args.baked_env)
        data = verify_sources(
            args.manifest,
            args.storage,
            scratch_dest=args.scratch_storage,
            require_bai=bool(subset_contigs),
            region=home_region,
        )
        verified_sizes = {
            name: int(data[name]["size"])
            for name in ALIGN
            if isinstance(data.get(name), dict) and isinstance(data[name].get("size"), (int, float))
        }
        wave1_chunks = 1
        if args.pipeline_profile in ("ultra", "fast") and args.mode != "probe":
            from magnetar.topology import format_topology_plan_table

            remote_regs = tuple(
                region_from_subnet(s, default="us-central1") for s in remote_subnets
            )
            topo_plan = plan_cloud_topology(
                input_sizes_bytes=verified_sizes or None,
                subset_contigs=subset_contigs,
                optimize=getattr(args, "optimize", "balanced") or "balanced",
                limit_usd=args.limit_usd,
                prior_usd=args.prior_usd,
                allow_remote=bool(remote_subnets),
                home_region=home_region,
                remote_regions=remote_regs,
                accelerator=args.accelerator,
                max_cross_region_gib=512.0 if getattr(args, "max_cross_region_gib", None) is None else args.max_cross_region_gib,
                wgs_format=args.wgs_format,
                fixed_wave2_shards=args.somatic_shards,
                assay_kind=assay_kind,
                fixed_wave1_chunks=args.wave1_chunks,
                allow_wave1_chunking=args.pipeline_profile == "ultra" and not getattr(args, "gpu_align", False),
            )
            if args.somatic_shards is None and topo_plan.wave2_shards != somatic_shards:
                somatic_shards = topo_plan.wave2_shards
            wave1_chunks = topo_plan.wave1_chunks_per_dna
            roles = (
                ultra_roles(somatic_shards, wave1_chunks=wave1_chunks)
                if args.pipeline_profile == "ultra"
                else fast_roles(somatic_shards)
            )
            if topo_plan.selected.wave2_assignments:
                w2_pref_reg = topo_plan.selected.wave2_assignments[0].region
                if w2_pref_reg != home_region:
                    args.preferred_remote_region = w2_pref_reg
            (root / "topology-plan.json").write_text(json.dumps(topo_plan.to_dict(), indent=2) + "\n")
            print(format_topology_plan_table(topo_plan), flush=True)
        save_cloud_budget(root, roles, args, verified_sizes, subset_contigs)
        args.stream_reads = should_stream_reads(local=False, subset_contigs=subset_contigs, sources=data)
        if args.mode != "plan" and args.fixture_receipt:
            check = json.loads(args.fixture_receipt.read_text())
            validate_fixture_receipt(check, stream_reads=bool(args.stream_reads), subset_contigs=subset_contigs)
    (root / "inputs.json").write_text(json.dumps(data, indent=2))
    spec = build(root, roles, args, meta, patient=patient_cfg)
    save_workflow_spec(spec, root / "workflow_spec.json")
    if not local and args.pipeline_profile in ("fast", "ultra") and args.mode in ("plan", "full"):
        equiv_report = {}
        for st in spec.stages:
            cands, excl = resolve_gcp_candidates(
                st.resources,
                gcp_sites_for_stage(st.stage_id, args),
                max_per_family=stage_max_per_family(st.stage_id, args.pipeline_profile),
            )
            equiv_report[st.stage_id] = {
                "demand": st.resources.to_dict(),
                "candidates": [c.to_metadata() for c in cands],
                "excluded": excl,
            }
        (root / "equivalence-plan.json").write_text(json.dumps(equiv_report, indent=2))
    if not local and args.pipeline_profile in ("fast", "ultra") and args.remote_subnet and args.mode in ("plan", "full"):
        primary_remote_sub = parse_gcp_remote_subnets(args.remote_subnet)[0]
        locality_plan = plan_cloud_locality(
            spec,
            data,
            home_region=region_from_zone(args.zone, default="us-east1"),
            remote_region=getattr(args, "preferred_remote_region", None)
            or region_from_subnet(primary_remote_sub, default="us-central1"),
            wgs_format=args.wgs_format,
        )
        (root / "locality-plan.json").write_text(json.dumps(locality_plan, indent=2))
    stages = {s.stage_id: s.to_dict() for s in spec.stages}
    links = handoffs(stages, spec, args)
    stockout_ledger = StockoutLedger()
    execution_policy = CloudExecutionPolicy.from_env(
        max_cross_region_run_gib=getattr(args, "max_cross_region_gib", None)
    )
    egress_budget = CrossRegionEgressBudget(execution_policy)
    reservations = None
    if not local and args.pipeline_profile in ("fast", "ultra"):
        from runplz import quota as rp_quota

        reservations = rp_quota.Reservations()
    functions = {
        s.stage_id: bind_stage(
            folder, spec, s, args, data, links, stages,
            stockout_ledger=stockout_ledger,
            reservations=reservations,
            egress_budget=egress_budget,
            execution_policy=execution_policy,
        )
        for s in spec.stages
    }
    if args.mode == "plan":
        return root
    if not local and args.pipeline_profile in ("fast", "ultra") and args.mode == "full":
        preflight = preflight_gcp_placements(
            stages,
            functions,
            check_forecasts=True,
            stockout_ledger=stockout_ledger,
        )
        (root / "preflight-placement.json").write_text(json.dumps(preflight, indent=2) + "\n", encoding="utf-8")
        for advisory in preflight.get("advisories", ()):
            print(f"PREFLIGHT ADVISORY: {advisory}", flush=True)
        if not preflight["ok"]:
            raise RuntimeError("Pre-flight GCP placement check failed: " + "; ".join(preflight["errors"]))
        # Bridge live preflight quotas, Flex-Start forecasts, and seeded StockoutLedger into
        # topology planning before launching Wave 1 so shard count and preferred spillover region
        # adapt to real-time GPU availability (#346 Phase 2).
        from magnetar.topology import format_topology_plan_table

        live_plan = replan_topology_from_live_preflight(
            preflight,
            args,
            input_sizes_bytes=verified_sizes or None,
            subset_contigs=subset_contigs,
            stockout_ledger=stockout_ledger,
            assay_kind=assay_kind,
        )
        (root / "topology-plan-live.json").write_text(
            json.dumps(live_plan.to_dict(), indent=2) + "\n",
            encoding="utf-8",
        )
        new_pref_region = (
            live_plan.selected.wave2_assignments[0].region
            if live_plan.selected.wave2_assignments
            else None
        )
        home_reg = region_from_zone(args.zone, default="us-east1")
        if new_pref_region == home_reg:
            new_pref_region = None
        shards_changed = args.somatic_shards is None and live_plan.wave2_shards != somatic_shards
        chunks_changed = live_plan.wave1_chunks_per_dna != wave1_chunks
        region_changed = new_pref_region != getattr(args, "preferred_remote_region", None)
        if shards_changed or chunks_changed or region_changed:
            if shards_changed:
                somatic_shards = live_plan.wave2_shards
            if chunks_changed:
                wave1_chunks = live_plan.wave1_chunks_per_dna
            if shards_changed or chunks_changed:
                roles = (
                    ultra_roles(somatic_shards, wave1_chunks=wave1_chunks)
                    if args.pipeline_profile == "ultra"
                    else fast_roles(somatic_shards)
                )
            if region_changed:
                args.preferred_remote_region = new_pref_region
            save_cloud_budget(root, roles, args, verified_sizes, subset_contigs)
            print("LIVE TOPOLOGY REPLAN (from preflight quotas/forecasts):", flush=True)
            print(format_topology_plan_table(live_plan), flush=True)
            spec = build(root, roles, args, meta, patient=patient_cfg)
            save_workflow_spec(spec, root / "workflow_spec.json")
            stages = {s.stage_id: s.to_dict() for s in spec.stages}
            links = handoffs(stages, spec, args)
            replan_folder = root / "jobs_live"
            prepare_code(replan_folder, stream_reads=bool(args.stream_reads))
            functions = {
                s.stage_id: bind_stage(
                    replan_folder, spec, s, args, data, links, stages,
                    stockout_ledger=stockout_ledger,
                    reservations=reservations,
                    egress_budget=egress_budget,
                    execution_policy=execution_policy,
                )
                for s in spec.stages
            }
            checked = preflight_gcp_placements(stages, functions, check_forecasts=True, stockout_ledger=stockout_ledger)
            (root / "preflight-placement-live.json").write_text(json.dumps(checked, indent=2) + "\n")
            if not checked["ok"]:
                raise RuntimeError("Live placement check failed: " + "; ".join(checked["errors"]))
        if args.pipeline_profile == "ultra" and not args.emit_per_chrom_cram:
            prefer_topology_placements(functions, live_plan.selected)
    delivery = Delivery(root, links, stages, local)
    invocation = uuid.uuid4().hex
    progress = {"invocation": invocation, "started_at": datetime.now(UTC).isoformat(), "state": "running"}
    record = root / "submission.json"
    record.write_text(json.dumps(progress))
    start = time.monotonic()
    on_publication = None
    on_spawn = None
    on_failure = None
    on_allocation = None
    on_stage_done = None
    on_task_event = None
    prewarm = None
    prewarm_stack = None
    dispatch = dispatch_ready
    if not local and args.mode == "full" and args.pipeline_profile == "ultra" and args.emit_per_chrom_cram:
        # Do not prewarm a speculative GPU graph. Keep RNA in the same dispatch
        # loop while we replace the pending jobs after the last DNA receipt.
        extend = partial(
            extend_cloud_workflow, root=root, args=args, data=data, delivery=delivery,
            functions=functions, meta=meta, patient=patient_cfg, live_plan=live_plan,
            started=start, verified_sizes=verified_sizes, stockout_ledger=stockout_ledger,
            reservations=reservations, egress_budget=egress_budget, execution_policy=execution_policy,
        )
        producers = wave1_dna_roles(wave1_chunks)
        dispatch = partial(dispatch_ready, extend_after=(producers, extend))
        stages = {key: stages[key] for key in (*producers, "rna")}
        functions = {key: functions[key] for key in stages}
    elif not local and args.pipeline_profile in ("fast", "ultra"):
        from magnetar.placement import open_prewarm_scopes

        prewarm_targets = {s.stage_id for s in spec.stages if s.depends_on}
        prewarm_stack, prewarm_statuses = open_prewarm_scopes(
            functions,
            idle_seconds=450,
            target_stages=prewarm_targets,
        )
        unsupported_map = {
            sid: msg.removeprefix("unsupported: ")
            for sid, msg in prewarm_statuses.items()
            if msg.startswith("unsupported:")
        }
        prewarm = build_cloud_prewarm_controller(
            None,
            stages,
            functions,
            unsupported=unsupported_map,
            stockout_ledger=stockout_ledger,
            scope_registry=prewarm_stack,
        )
        if prewarm is not None:
            on_publication = prewarm.on_publication
            on_allocation = prewarm.on_allocation
            on_task_event = prewarm.on_task_event

            def _on_spawn(stage_key, _shard=None):
                fn_or_pool = functions.get(stage_key)
                spawned_fn = fn_or_pool.active_fn if isinstance(fn_or_pool, PlacementPool) else fn_or_pool
                machine = fn_or_pool.selected if isinstance(fn_or_pool, PlacementPool) else None
                prewarm.on_spawn(stage_key, spawned_fn=spawned_fn, machine=machine)

            def _on_stage_done(stage_key, _shard=None, *, ok: bool = True):
                if ok and prewarm is not None:
                    stage_plan = delivery.plans.get(str(stage_key)) or {}
                    for child, shard_files in (stage_plan.get("files") or {}).items():
                        names = shard_files.get("None") or ()
                        batch = {
                            name: delivery.artifacts[name]
                            for name in names
                            if name in delivery.artifacts
                        }
                        if batch:
                            prewarm.prestage_inputs(str(child), batch, source_stage=str(stage_key))
                if prewarm_stack is not None:
                    prewarm_stack.close_stage(str(stage_key))

            on_spawn = _on_spawn
            on_failure = prewarm.on_failure
            on_stage_done = _on_stage_done
    try:
        observe_run(
            dispatch, stages, functions, None, spec.runtime.max_workers, root, meta["run_id"],
            delivery, (None, spec.runtime.max_gpus, None),
            on_publication=on_publication,
            on_spawn=on_spawn,
            on_failure=on_failure,
            on_allocation=on_allocation,
            on_stage_done=on_stage_done,
            on_task_event=on_task_event,
        )
        progress.update(state="completed", metrics=delivery.metrics)
        first_read = min(v["fetch_started"] for v in delivery.metrics.values())
        progress["first_download_to_delivery_s"] = round(time.time() - first_read, 3)
    except BaseException:
        progress["state"] = "failed"
        raise
    finally:
        with suppress(Exception):
            delivery.save(root, invocation)
        if prewarm_stack is not None:
            prewarm_stack.close()
        if prewarm is not None:
            prewarm_summary = prewarm.summary()
            (root / "prewarm-summary.json").write_text(json.dumps(prewarm_summary, indent=2) + "\n")
            progress["prewarm"] = prewarm_summary
        egress_summary = egress_budget.summary()
        (root / "egress-budget.json").write_text(json.dumps(egress_summary, indent=2) + "\n")
        progress["egress_budget"] = egress_summary
        progress.update(ended_at=datetime.now(UTC).isoformat(), elapsed_seconds=round(time.monotonic() - start, 3))
        record.write_text(json.dumps(progress, indent=2))
        if not local and progress.get("state") == "completed":
            cleanup_summary = reap_completed_run_scratch(
                root,
                meta["run_id"],
                handoff_grace_seconds=spec.runtime.handoff_grace_seconds,
                local=local,
            )
            progress["scratch_cleanup"] = cleanup_summary
            record.write_text(json.dumps(progress, indent=2))
            deleted_gib = cleanup_summary.get("deleted_bytes", 0) / (1 << 30)
            c_status = cleanup_summary.get("status")
            if c_status == "cleaned":
                print(
                    f"Reaped ephemeral GCS scratch: {deleted_gib:.2f} GiB deleted across "
                    f"{len(cleanup_summary.get('stages', ()))} stage(s).",
                    flush=True,
                )
            elif c_status in ("partial", "error"):
                print(
                    f"WARNING: Ephemeral GCS scratch cleanup finished with status={c_status!r} "
                    f"({deleted_gib:.2f} GiB deleted; detail={cleanup_summary.get('reason') or 'see scratch-cleanup.json'}).",
                    flush=True,
                )
        print(progress, flush=True)


if __name__ == "__main__":
    main()
