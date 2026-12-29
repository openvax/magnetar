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
import re
import shlex
import subprocess
from collections.abc import Sequence
from contextlib import suppress
from pathlib import Path

from magnetar.cloud import (
    RemoteControllerHandle,
    RemoteControllerSpec,
    build_remote_controller_startup_script,
    launch_remote_controller,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="magnetar cloud launch",
        description="Launch a Magnetar patient manifest on an autonomous remote GCE controller VM with live progress console.",
    )
    parser.add_argument("--project", required=True, help="GCP project ID.")
    parser.add_argument("--subnet", required=True, help="Private VPC subnet for controller and workers.")
    parser.add_argument("--storage", required=True, help="GCS output & scratch prefix (gs://bucket/prefix).")
    parser.add_argument(
        "--scratch-storage",
        default=None,
        help="Optional separate gs:// prefix (e.g. 0-day soft-delete bucket) for transient scratch handoffs (#204).",
    )
    parser.add_argument("--zone", default="us-east1-b", help="GCE zone for controller & home workers (default: us-east1-b).")
    parser.add_argument(
        "--manifest",
        required=True,
        help="Path or gs:// URI to a patient manifest YAML (local paths outside the repo are staged to GCS automatically).",
    )
    parser.add_argument("--mode", choices=("plan", "probe", "full"), default="full", help="Execution mode (default: full).")
    parser.add_argument(
        "--pipeline-profile",
        choices=("auto", "ultra", "fast", "legacy"),
        default="auto",
        help="Execution topology: auto (default; scheduler selects balanced 6-shard ultra DAG), ultra, fast, or legacy.",
    )
    parser.add_argument(
        "--accelerator",
        choices=("auto", "G4", "L4", "A100", "T4", "H100"),
        default="auto",
        help="Worker accelerator mode (default: auto).",
    )
    parser.add_argument(
        "--preferred-gpu",
        choices=("G4", "A100", "L4", "T4", "H100"),
        default="G4",
        help="Soft GPU preference in fast auto mode (default: G4).",
    )
    parser.add_argument("--somatic-shards", type=int, default=None, help="Override scheduler-selected chromosome shard count (default: auto).")
    parser.add_argument("--coding-first-shard", action="store_true", help="Enable coding-first priority shard (requires --coding-bed).")
    parser.add_argument("--coding-bed", default=None, help="Local path or gs:// URI to 0-based coding BED required by --coding-first-shard.")
    parser.add_argument("--h100-subnet", default=None, help="Optional us-central1 subnet for remote H100 fallback/colocation.")
    parser.add_argument(
        "--h100-provisioning",
        choices=("flex_start", "spot"),
        default="flex_start",
        help="Provisioning model for H100 fallback/colocation workers (default: flex_start).",
    )
    parser.add_argument(
        "--g4-provisioning",
        choices=("flex_start", "spot", "on_demand"),
        default="flex_start",
        help="Provisioning model for G4 RTX PRO 6000 workers (default: flex_start).",
    )
    parser.add_argument("--gcs-composite-parts", type=int, default=0, help="Parallel GCS composite upload part count (0=disabled).")
    parser.add_argument(
        "--baked-env",
        default=None,
        help="Optional worker image receipt (.json, .yaml, or pointer YAML) path or gs:// URI.",
    )
    parser.add_argument("--native-image", default=None, help="Optional pre-baked GCE NativeEnvironment image name.")
    parser.add_argument("--native-image-id", default=None, help="Optional immutable numeric GCE image ID.")
    parser.add_argument("--fixture-receipt", default=None, help="Optional fixture receipt JSON path for --mode full.")
    parser.add_argument("--gpu-align", action="store_true", help="Run Wave 1 normal/tumor/rna long-read alignments on GPU workers via Parabricks 4.8 pbrun minimap2.")
    parser.add_argument("--gpu-align-chunks", type=int, default=1, help="Double-buffered chunk count overlapping CPU reset with GPU pbrun minimap2 (default: 1).")
    parser.add_argument("--use-gds", action="store_true", help="Pass --use-gds to Parabricks 4.8 GPU stages.")
    parser.add_argument("--wgs-format", choices=("bam", "cram"), default="bam", help="WGS alignment format across Wave 1->2 edges (default: bam).")
    parser.add_argument("--rna-antigen-subset", action="store_true", help="Opt-in (#106): emit & use semantics-preserving antigen-locus RNA subset BAM for isovar/Vaxrank.")
    parser.add_argument("--retain-rna-subset", action="store_true", help="Keep transient antigen-locus RNA subset BAM/BAI in published rank outputs.")
    parser.add_argument("--personal-normal-refine", action="store_true", help="Opt-in (#104): enable 100%%-read hifiasm personal normal Q3/Q4 & chr6p MHC refinement.")
    parser.add_argument("--pangenome-gfa", default=None, help="Opt-in (#104): HPRC minigraph pangenome GFA path/URI for Q3/Q4 refinement.")
    parser.add_argument(
        "--subset-contigs",
        default=None,
        help="Optional comma-separated GRCh38 contigs (e.g. 'chr20') for fast full-depth BAI-sliced end-to-end smoke validation.",
    )
    parser.add_argument("--stream-reads", action="store_true", help="Enable generation-pinned ranged streaming reads.")
    parser.add_argument(
        "--worker-ssh",
        choices=("internal", "iap"),
        default="internal",
        help=(
            "SSH transport from the GCE controller VM to private worker VMs: "
            "'internal' uses direct in-VPC private IPs (--internal-ip, default, no IAP role required on compute SA); "
            "'iap' tunnels controller->worker SSH through IAP (requires roles/iap.tunnelResourceAccessor)."
        ),
    )
    parser.add_argument("--prior-usd", type=float, default=0.0, help="Prior spend USD for budget cap.")
    parser.add_argument("--limit-usd", type=float, default=200.0, help="Hard USD budget cap (default: 200.0).")

    # Controller VM settings
    parser.add_argument(
        "--controller-machine-type",
        default="e2-standard-4",
        help="Lightweight CPU machine type for the controller VM (default: e2-standard-4).",
    )
    parser.add_argument("--controller-name", default=None, help="Optional explicit GCE controller VM name.")
    parser.add_argument(
        "--controller-max-hours",
        type=float,
        default=4.0,
        help="Hard GCE auto-delete ceiling in hours (default: 4.0; range 0.1..24.0).",
    )
    parser.add_argument("--controller-disk-gb", type=int, default=100, help="Controller boot disk GiB (default: 100).")
    parser.add_argument("--console-port", type=int, default=8765, help="Live console port on controller VM (default: 8765).")
    parser.add_argument("--service-account", default=None, help="Optional GCP service account email for controller VM.")
    parser.add_argument(
        "--repo-url",
        default="https://github.com/openvax/magnetar.git",
        help="Git URL cloned onto controller VM.",
    )
    parser.add_argument("--repo-ref", default="main", help="Git branch/tag/commit checked out on controller VM.")
    parser.add_argument(
        "--keep-console-seconds",
        type=int,
        default=900,
        help="Grace window after workflow finish before controller self-deletes (default: 900s).",
    )
    parser.add_argument("--script-dir", type=Path, default=None, help="Optional local directory to save generated startup script.")
    parser.add_argument("--dry-run", action="store_true", help="Print gcloud create command and connection handle without provisioning.")
    parser.add_argument("--json", dest="output_json", action="store_true", help="Emit JSON output.")
    return parser


def _plan_staged_inputs(
    args: argparse.Namespace,
    *,
    gcs_console_uri: str,
) -> tuple[dict[str, str], list[tuple[Path, str]], dict[str, str]]:
    """Map local or gs:// manifest, baked-env, fixture-receipt, and coding-bed inputs to controller paths."""
    gcs_input_files: dict[str, str] = {}
    local_uploads: list[tuple[Path, str]] = []
    remote_paths: dict[str, str] = {}

    raw_manifest = getattr(args, "manifest", None)
    if raw_manifest:
        raw_m = str(raw_manifest).strip()
        if raw_m.startswith("gs://"):
            gcs_input_files["manifest.yaml"] = raw_m
            remote_paths["manifest"] = "$MAGNETAR_CONTROLLER_RUN_DIR/inputs/manifest.yaml"
        else:
            manifest_path = Path(raw_m).expanduser()
            if manifest_path.is_absolute():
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
        ("coding_bed", "coding.bed"),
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
    if getattr(args, "personal_normal_refine", False) or getattr(args, "pangenome_gfa", None):
        raise ValueError(
            "--personal-normal-refine and --pangenome-gfa are not wired into the cloud runner DAG "
            "(use `magnetar workflow build` / `compile_manifest_to_workflow()` instead; #104/#146)"
        )
    if getattr(args, "use_gds", False) and not getattr(args, "gpu_align", False):
        raise ValueError(
            "--use-gds requires --gpu-align (Parabricks 4.8 documents --use-gds only for pbrun minimap2 with --gpuwrite; #144)"
        )
    subset_raw = getattr(args, "subset_contigs", None)
    if subset_raw:
        from magnetar.cloud_pipeline.sharding import parse_subset_contigs

        parse_subset_contigs(subset_raw)
        if getattr(args, "stream_reads", False):
            raise ValueError("--subset-contigs cannot be combined with --stream-reads")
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
        "--preferred-gpu",
        args.preferred_gpu,
        "--g4-provisioning",
        getattr(args, "g4_provisioning", "flex_start"),
        "--h100-provisioning",
        getattr(args, "h100_provisioning", "flex_start"),
        "--limit-usd",
        str(args.limit_usd),
        "--prior-usd",
        str(args.prior_usd),
    ]
    if args.pipeline_profile in ("auto", "fast", "ultra") and args.somatic_shards is not None:
        argv.extend(["--somatic-shards", str(args.somatic_shards)])
    if args.coding_first_shard:
        argv.append("--coding-first-shard")
    coding_bed_arg = staged.get("coding_bed") or getattr(args, "coding_bed", None)
    if coding_bed_arg:
        argv.extend(["--coding-bed", coding_bed_arg])
    if args.h100_subnet:
        argv.extend(["--h100-subnet", args.h100_subnet])
    if args.gcs_composite_parts:
        argv.extend(["--gcs-composite-parts", str(args.gcs_composite_parts)])
    if getattr(args, "scratch_storage", None):
        argv.extend(["--scratch-storage", str(args.scratch_storage)])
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
    if getattr(args, "gpu_align", False):
        argv.append("--gpu-align")
    if getattr(args, "gpu_align_chunks", 1) > 1:
        argv.extend(["--gpu-align-chunks", str(args.gpu_align_chunks)])
    if getattr(args, "use_gds", False):
        argv.append("--use-gds")
    if getattr(args, "wgs_format", "bam") == "cram":
        argv.extend(["--wgs-format", "cram"])
    if getattr(args, "rna_antigen_subset", False):
        argv.append("--rna-antigen-subset")
    if getattr(args, "retain_rna_subset", False):
        argv.append("--retain-rna-subset")
    if getattr(args, "personal_normal_refine", False):
        argv.append("--personal-normal-refine")
    if getattr(args, "pangenome_gfa", None):
        argv.extend(["--pangenome-gfa", str(args.pangenome_gfa)])
    if getattr(args, "subset_contigs", None):
        argv.extend(["--subset-contigs", str(args.subset_contigs)])
    if args.stream_reads:
        argv.append("--stream-reads")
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


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        spec, local_uploads = build_controller_spec(args)
        if not args.dry_run:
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
