"""General-purpose multi-wave PacBio/WGS/RNA cloud execution engine for ``magnetar``.

Provides the patient-agnostic multi-wave ``runplz`` runner, worker execution entrypoints,
balanced whole-chromosome sharding, GCE NativeEnvironment image baking/refreshing,
and autonomous remote GCE controller launcher.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

from . import fusion_input, pins, sharding, worker
from .sharding import (
    SomaticShard,
    parse_subset_contigs,
    somatic_shards,
    subset_contig_regions,
    whole_chromosome_shards,
)
from .worker import (
    PREBAKED_BUNDLE_SCHEMA,
    PROBE_CANARY_SCHEMA,
    audit_table,
    audit_vaxrank_report,
    build_ranking_contract,
    evaluate_ranking_audit,
    resolve_patient_context,
)

_LAZY_SUBMODULES = frozenset({"remote", "runner"})
_LAZY_ATTRS: dict[str, tuple[str, str]] = {
    "Delivery": ("runner", "Delivery"),
    "PREBAKED_IMPORTS": ("runner", "PREBAKED_IMPORTS"),
    "bake_native_worker_image": ("runner", "bake_native_worker_image"),
    "build": ("runner", "build"),
    "build_cloud_prewarm_controller": ("runner", "build_cloud_prewarm_controller"),
    "build_cloud_workflow_command": ("remote", "build_cloud_workflow_command"),
    "build_controller_spec": ("remote", "build_controller_spec"),
    "extract_patient_config": ("runner", "extract_patient_config"),
    "format_scratch_soft_delete_warning": ("runner", "format_scratch_soft_delete_warning"),
    "plan_cloud_locality": ("runner", "plan_cloud_locality"),
    "reap_completed_run_scratch": ("runner", "reap_completed_run_scratch"),
    "refresh_native_worker_image_binaries": ("runner", "refresh_native_worker_image_binaries"),
    "refresh_native_worker_image_stack": ("runner", "refresh_native_worker_image_stack"),
    "resolve_execution_profile": ("runner", "resolve_execution_profile"),
    "resolve_scratch_storage_uri": ("runner", "resolve_scratch_storage_uri"),
    "validate_cloud_options": ("runner", "validate_cloud_options"),
}


def __getattr__(name: str) -> Any:
    if name in _LAZY_SUBMODULES:
        return import_module(f"{__name__}.{name}")
    target = _LAZY_ATTRS.get(name)
    if target is not None:
        submod_name, attr_name = target
        return getattr(import_module(f"{__name__}.{submod_name}"), attr_name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "PREBAKED_BUNDLE_SCHEMA",
    "PREBAKED_IMPORTS",
    "PROBE_CANARY_SCHEMA",
    "Delivery",
    "SomaticShard",
    "audit_table",
    "audit_vaxrank_report",
    "bake_native_worker_image",
    "build",
    "build_cloud_prewarm_controller",
    "build_cloud_workflow_command",
    "build_controller_spec",
    "build_ranking_contract",
    "evaluate_ranking_audit",
    "extract_patient_config",
    "format_scratch_soft_delete_warning",
    "fusion_input",
    "parse_subset_contigs",
    "pins",
    "plan_cloud_locality",
    "reap_completed_run_scratch",
    "refresh_native_worker_image_binaries",
    "refresh_native_worker_image_stack",
    "remote",
    "resolve_execution_profile",
    "resolve_patient_context",
    "resolve_scratch_storage_uri",
    "runner",
    "sharding",
    "somatic_shards",
    "subset_contig_regions",
    "validate_cloud_options",
    "whole_chromosome_shards",
    "worker",
]
