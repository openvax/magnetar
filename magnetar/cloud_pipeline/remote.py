#!/usr/bin/env python3
"""One-command launcher for running the Magnetar cloud pipeline on a self-terminating GCE controller VM.

Eliminates any dependency on keeping a local laptop awake or online:
  1. Provisions a lightweight GCE controller VM (default ``e2-standard-4``) with
     hard provider-enforced ``--max-run-duration`` + ``--instance-termination-action=DELETE``
     + ``--boot-disk-auto-delete``.
  2. Starts the live Magnetar progress console (``magnetar status --serve``) on the
     controller VM and optionally publishes snapshots to GCS.
  3. Runs ``magnetar.cloud_pipeline.runner`` directly from the controller VM inside GCP.
  4. Prints the IAP SSH port-forward command, live console URL, log tail command,
     and GCS console URI.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import subprocess
import sys
from collections.abc import Sequence
from contextlib import suppress
from pathlib import Path

from magnetar.cloud import (
    RemoteControllerHandle,
    RemoteControllerSpec,
    build_remote_controller_startup_script,
    launch_remote_controller,
    parse_gcp_remote_subnets,
    region_from_subnet,
    region_from_zone,
    validate_gcp_subnet,
)


def build_parser() -> argparse.ArgumentParser:
    from magnetar.cli_args import add_cloud_pipeline_option_groups, add_json_output_arg

    parser = argparse.ArgumentParser(
        prog="magnetar cloud launch",
        usage="magnetar cloud launch --manifest FILE --project PROJECT --subnet SUBNET --storage GS_URI [options]",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=(
            "Launch a Magnetar patient manifest on an autonomous, self-terminating GCE controller VM\n"
            "with a live progress console (`magnetar status --serve`) and GCS status mirroring.\n"
        ),
    )
    groups = add_cloud_pipeline_option_groups(
        parser,
        manifest_required=True,
        project_required=True,
        subnet_required=True,
        storage_required=True,
        path_types=False,
        zone_choices=None,
        default_limit_usd=200.0,
    )
    groups["topology_accel"].add_argument(
        "--mode",
        choices=("plan", "probe", "full"),
        default="full",
        help="Execution mode run on the controller VM (default: %(default)s).",
    )
    groups["budget_network"].add_argument(
        "--worker-ssh",
        choices=("internal", "iap"),
        default="internal",
        help=(
            "SSH transport from the GCE controller VM to private worker VMs: "
            "'internal' uses direct in-VPC private IPs (--internal-ip, default); "
            "'iap' tunnels controller->worker SSH through IAP."
        ),
    )

    g_ctrl = parser.add_argument_group("Controller VM")
    g_ctrl.add_argument(
        "--controller-machine-type",
        default="e2-standard-4",
        help="Lightweight CPU machine type for the controller VM (default: %(default)s).",
    )
    g_ctrl.add_argument("--controller-name", default=None, help="Optional explicit GCE controller VM name.")
    g_ctrl.add_argument(
        "--controller-max-hours",
        type=float,
        default=4.0,
        help="Hard GCE auto-delete ceiling in hours (default: %(default)s; range 0.1..24.0).",
    )
    g_ctrl.add_argument("--controller-disk-gb", type=int, default=100, help="Controller boot disk GiB (default: %(default)s).")
    g_ctrl.add_argument("--console-port", type=int, default=8765, help="Live console port on controller VM (default: %(default)s).")
    g_ctrl.add_argument("--service-account", default=None, help="Optional GCP service account email for controller VM.")
    g_ctrl.add_argument(
        "--repo-url",
        default="https://github.com/openvax/magnetar.git",
        help="Git URL cloned onto controller VM (default: %(default)s).",
    )
    g_ctrl.add_argument("--repo-ref", default="main", help="Git branch/tag/commit checked out on controller VM (default: %(default)s).")
    g_ctrl.add_argument(
        "--keep-console-seconds",
        type=int,
        default=900,
        help="Grace window after workflow finish before controller self-deletes (default: %(default)ss).",
    )
    g_ctrl.add_argument("--script-dir", type=Path, default=None, help="Optional local directory to save generated startup script.")
    g_ctrl.add_argument("--dry-run", action="store_true", help="Print gcloud create command and connection handle without provisioning.")
    add_json_output_arg(g_ctrl)
    return parser


def _plan_staged_inputs(
    args: argparse.Namespace,
    *,
    gcs_console_uri: str,
) -> tuple[dict[str, str], list[tuple[Path, str]], dict[str, str]]:
    """Map local or gs:// manifest, baked-env, and fixture-receipt inputs to controller paths."""
    gcs_input_files: dict[str, str] = {}
    local_uploads: list[tuple[Path, str]] = []
    remote_paths: dict[str, str] = {}
    repo_root = Path(__file__).resolve().parents[2]

    raw_manifest = getattr(args, "manifest", None)
    if raw_manifest:
        raw_m = str(raw_manifest).strip()
        if raw_m.startswith("gs://"):
            gcs_input_files["manifest.yaml"] = raw_m
            remote_paths["manifest"] = "$MAGNETAR_CONTROLLER_RUN_DIR/inputs/manifest.yaml"
        else:
            manifest_path = Path(raw_m).expanduser()
            should_stage = manifest_path.is_absolute()
            if not should_stage and manifest_path.is_file():
                repo_candidate = (repo_root / manifest_path).resolve()
                local_resolved = manifest_path.resolve()
                should_stage = not repo_candidate.is_file() or local_resolved != repo_candidate
            if should_stage:
                resolved_m = manifest_path.resolve()
                if not resolved_m.is_file():
                    raise FileNotFoundError(f"--manifest file not found: {resolved_m}")
                dest_uri = f"{gcs_console_uri.rstrip('/')}/inputs/manifest.yaml"
                gcs_input_files["manifest.yaml"] = dest_uri
                local_uploads.append((resolved_m, dest_uri))
                remote_paths["manifest"] = "$MAGNETAR_CONTROLLER_RUN_DIR/inputs/manifest.yaml"

    raw_baked = getattr(args, "baked_env", None)
    baked_remote_name = (
        "baked-env.yaml"
        if raw_baked and str(raw_baked).strip().lower().endswith((".yaml", ".yml"))
        else "baked-env.json"
    )
    for attr, remote_name in (
        ("baked_env", baked_remote_name),
        ("fixture_receipt", "fixture-receipt.json"),
    ):
        raw = getattr(args, attr, None)
        if not raw:
            continue
        raw_s = str(raw).strip()
        if raw_s.startswith("gs://"):
            gcs_input_files[remote_name] = raw_s
            remote_paths[attr] = f"$MAGNETAR_CONTROLLER_RUN_DIR/inputs/{remote_name}"
        else:
            local_path = Path(raw_s).expanduser().resolve()
            if not local_path.is_file():
                raise FileNotFoundError(f"--{attr.replace('_', '-')} file not found: {local_path}")
            dest_uri = f"{gcs_console_uri.rstrip('/')}/inputs/{remote_name}"
            gcs_input_files[remote_name] = dest_uri
            local_uploads.append((local_path, dest_uri))
            remote_paths[attr] = f"$MAGNETAR_CONTROLLER_RUN_DIR/inputs/{remote_name}"
    return gcs_input_files, local_uploads, remote_paths


def build_cloud_workflow_command(
    args: argparse.Namespace,
    *,
    staged_remote_paths: dict[str, str] | None = None,
) -> str:
    """Build the remote Magnetar cloud pipeline command executed inside the controller VM."""
    subset_raw = getattr(args, "subset_contigs", None)
    if subset_raw:
        from magnetar.cloud_pipeline.sharding import parse_subset_contigs

        parse_subset_contigs(subset_raw)
    staged = staged_remote_paths or {}
    manifest_arg = staged.get("manifest") or args.manifest
    argv = [
        "python",
        "-m",
        "magnetar.cloud_pipeline.runner",
        args.mode,
        "--directory",
        "$MAGNETAR_CONTROLLER_RUN_DIR",
        "--manifest",
        manifest_arg,
        "--project",
        args.project,
        "--subnet",
        args.subnet,
        "--storage",
        args.storage,
        "--zone",
        args.zone,
        "--pipeline-profile",
        args.pipeline_profile,
        "--accelerator",
        args.accelerator,
        "--limit-usd",
        str(args.limit_usd),
        "--prior-usd",
        str(args.prior_usd),
    ]
    provisioning = getattr(args, "provisioning", "auto") or "auto"
    if provisioning != "auto":
        argv.extend(["--provisioning", str(provisioning)])
    optimize = getattr(args, "optimize", "balanced") or "balanced"
    if optimize != "balanced":
        argv.extend(["--optimize", str(optimize)])
    if args.pipeline_profile in ("auto", "fast", "ultra") and args.somatic_shards is not None:
        argv.extend(["--somatic-shards", str(args.somatic_shards)])
    if getattr(args, "wave1_chunks", None) is not None:
        argv.extend(["--wave1-chunks", str(args.wave1_chunks)])
    if args.remote_subnet:
        for rem_sub in parse_gcp_remote_subnets(args.remote_subnet):
            argv.extend(["--remote-subnet", rem_sub])
    if getattr(args, "emit_per_chrom_cram", False):
        argv.append("--emit-per-chrom-cram")
    max_egress_gib = getattr(args, "max_cross_region_gib", None)
    if max_egress_gib is not None:
        argv.extend(["--max-cross-region-gib", str(max_egress_gib)])
    scratch_arg = getattr(args, "scratch_storage", None) or os.environ.get("MAGNETAR_SCRATCH_STORAGE", "").strip()
    if scratch_arg:
        argv.extend(["--scratch-storage", str(scratch_arg)])
    baked_env_arg = staged.get("baked_env") or args.baked_env
    if baked_env_arg:
        argv.extend(["--baked-env", baked_env_arg])
    if args.native_image:
        argv.extend(["--native-image", args.native_image])
    if args.native_image_id:
        argv.extend(["--native-image-id", args.native_image_id])
    fixture_arg = staged.get("fixture_receipt") or args.fixture_receipt
    if fixture_arg:
        argv.extend(["--fixture-receipt", fixture_arg])
    if getattr(args, "reuse_rna_reads", False):
        argv.append("--reuse-rna-reads")
    if getattr(args, "rna_antigen_subset", False):
        argv.append("--rna-antigen-subset")
    if getattr(args, "retain_rna_subset", False):
        argv.append("--retain-rna-subset")
    if getattr(args, "subset_contigs", None):
        argv.extend(["--subset-contigs", str(args.subset_contigs)])
    if getattr(args, "worker_ssh", "internal") == "internal":
        argv.append("--internal-ssh")
    # Preserve $MAGNETAR_CONTROLLER_RUN_DIR expansion while quoting all user values safely.
    quoted = [
        f'"{tok}"' if tok.startswith("$MAGNETAR_CONTROLLER_RUN_DIR") else shlex.quote(tok)
        for tok in argv
    ]
    return " ".join(quoted)


def _workflow_label_from_manifest(manifest_arg: str | None) -> str:
    if manifest_arg and not str(manifest_arg).startswith("gs://"):
        candidate = Path(str(manifest_arg)).expanduser()
        if candidate.is_file():
            with suppress(Exception):
                from magnetar.manifest import load_patient_manifest

                patient_id = load_patient_manifest(candidate).patient_id
                cleaned = re.sub(r"[^a-z0-9_-]+", "-", patient_id.lower()).strip("-_")[:63]
                if cleaned:
                    return cleaned
    return "cloud-pipeline"


def build_controller_spec(
    args: argparse.Namespace,
) -> tuple[RemoteControllerSpec, list[tuple[Path, str]]]:
    """Construct and validate the :class:`RemoteControllerSpec` and any local GCS input uploads."""
    if not args.storage.startswith("gs://"):
        raise ValueError(f"--storage must be a gs:// URI (got {args.storage!r})")
    scratch = getattr(args, "scratch_storage", None) or os.environ.get("MAGNETAR_SCRATCH_STORAGE", "").strip() or None
    if scratch and not str(scratch).startswith("gs://"):
        raise ValueError(f"--scratch-storage must be a gs:// URI (got {scratch!r})")
    baked_env = getattr(args, "baked_env", None)
    native_image = getattr(args, "native_image", None)
    native_image_id = getattr(args, "native_image_id", None)
    if baked_env and (native_image or native_image_id):
        raise ValueError("Use --baked-env instead of --native-image / --native-image-id")
    if bool(native_image) != bool(native_image_id):
        raise ValueError("Specify both --native-image and --native-image-id for NativeEnvironment")
    if args.accelerator == "H100" and not getattr(args, "remote_subnet", None):
        raise ValueError("--accelerator H100 requires --remote-subnet")
    if getattr(args, "remote_subnet", None) and args.accelerator not in ("H100", "auto"):
        raise ValueError("--remote-subnet requires --accelerator auto or H100")
    max_duration_s = round(float(args.controller_max_hours) * 3600)
    storage_base = args.storage.rstrip("/")
    console_slug = args.controller_name or "latest"
    gcs_console_uri = f"{storage_base}/console/{console_slug}"
    gcs_log_uri = f"{gcs_console_uri}/controller.log"
    gcs_input_files, local_uploads, staged_remote_paths = _plan_staged_inputs(
        args,
        gcs_console_uri=gcs_console_uri,
    )
    spec = RemoteControllerSpec(
        project=args.project,
        workflow_command=build_cloud_workflow_command(args, staged_remote_paths=staged_remote_paths),
        zone=args.zone,
        subnet=args.subnet,
        instance_name=args.controller_name,
        machine_type=args.controller_machine_type,
        boot_disk_gb=args.controller_disk_gb,
        max_run_duration_seconds=max_duration_s,
        console_port=args.console_port,
        gcs_console_uri=gcs_console_uri,
        gcs_log_uri=gcs_log_uri,
        gcs_input_files=gcs_input_files,
        repo_url=args.repo_url,
        repo_ref=args.repo_ref,
        service_account=args.service_account,
        keep_console_seconds_after_finish=args.keep_console_seconds,
        labels={"magnetar-workflow": _workflow_label_from_manifest(getattr(args, "manifest", None))},
    )
    return spec, local_uploads


def format_handle_summary(handle: RemoteControllerHandle) -> str:
    mode_tag = "[DRY RUN] " if handle.dry_run else ""
    lines = [
        f"{mode_tag}Magnetar remote GCE controller: {handle.instance_name}",
        f"  Project / Zone     : {handle.project} / {handle.zone}",
        f"  Auto-delete ceiling: {handle.max_run_duration_seconds}s (DELETE + boot-disk-auto-delete)",
        f"  Remote run dir     : {handle.remote_run_dir}",
        f"  Live web console   : {handle.console_url}",
        f"  SSH tunnel (IAP)   : {handle.ssh_tunnel_command}",
        f"  Tail remote logs   : {handle.log_command}",
    ]
    if handle.gcs_console_uri:
        lines.append(f"  GCS console mirror : {handle.gcs_console_uri}")
    lines.append(f"  gcloud create cmd  : {shlex.join(handle.gcloud_create_command)}")
    return "\n".join(lines)


def report_worker_releases() -> None:
    """Report stale or unverified pins before provisioning, without changing a run."""
    from magnetar.doctor import collect_stack_versions

    versions = collect_stack_versions(check_updates=True, timeout_seconds=2.0)
    for pkg in versions.python_packages:
        if pkg.scope not in {"worker_base", "ranking"}:
            continue
        if pkg.update_available:
            print(
                f"Worker image pins {pkg.name} {pkg.pinned_version}. "
                f"Version {pkg.latest_version} is available for the next image.",
                file=sys.stderr,
            )
        elif pkg.update_available is None:
            print(f"Could not check the published version of {pkg.name}.", file=sys.stderr)


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        spec, local_uploads = build_controller_spec(args)
        if not args.dry_run:
            home_region = region_from_zone(args.zone, default="us-east1")
            validate_gcp_subnet(args.project, home_region, args.subnet, role="--subnet")
            if getattr(args, "remote_subnet", None):
                for rem_sub in parse_gcp_remote_subnets(args.remote_subnet):
                    remote_region = region_from_subnet(rem_sub, default="us-central1")
                    validate_gcp_subnet(
                        args.project,
                        remote_region,
                        rem_sub,
                        role="--remote-subnet",
                    )
            if args.mode == "full" and args.pipeline_profile != "legacy":
                report_worker_releases()
            for local_path, dest_uri in local_uploads:
                subprocess.run(["gcloud", "storage", "cp", str(local_path), dest_uri], check=True)
        handle = launch_remote_controller(
            spec,
            dry_run=args.dry_run,
            script_dir=args.script_dir,
        )
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))
    if args.output_json:
        payload = {
            "handle": handle.to_dict(),
            "startup_script": build_remote_controller_startup_script(spec, instance_name=handle.instance_name),
        }
        print(json.dumps(payload, indent=2))
    else:
        print(format_handle_summary(handle))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
