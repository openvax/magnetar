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

"""Reusable CLI option-group builders shared across ``magnetar`` commands."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

RUN_NAME_HELP = (
    "Create a new UTC-dated subdirectory under --output and any cloud staging directory. "
    "The directory name includes the description and de-identified sample or patient ID."
)

JSON_OUTPUT_HELP = "Emit machine-readable JSON output."

CLOUD_PIPELINE_PROFILES = ("auto", "ultra", "fast", "legacy")
CLOUD_OPTIMIZE_MODES = ("speed", "balanced", "cost")
CLOUD_ACCELERATORS = ("auto", "G4", "L4", "A100", "T4", "H100")
CLOUD_PROVISIONING_MODES = ("auto", "flex_start", "spot", "on_demand")


def validate_regional_placement(args: argparse.Namespace) -> None:
    """Validate remote GPU placement before launching or planning a controller."""
    if not args.remote_subnet:
        if args.accelerator == "H100":
            raise ValueError("--accelerator H100 requires --remote-subnet")
        return
    if args.mode == "fixture":
        raise ValueError("Local fixtures cannot use --remote-subnet")
    if args.accelerator == "G4" and args.pipeline_profile in ("auto", "ultra"):
        return
    if args.accelerator not in ("H100", "auto"):
        raise ValueError("--remote-subnet requires --accelerator auto or H100, or G4 with the auto or ultra profile")


def add_manifest_and_mirror_args(
    group: argparse._ActionsContainer,
    *,
    required: bool = False,
    manifest_help: str | None = None,
) -> None:
    """Register shared ``--manifest`` and ``--mirror`` options."""
    group.add_argument(
        "--manifest",
        required=required,
        default=None,
        help=manifest_help or "Multi-modality PatientManifest YAML/JSON file.",
    )
    group.add_argument(
        "--mirror",
        default=None,
        help="Named storage mirror defined in --manifest (e.g. 'r2' or 'gcp') to rewrite input URIs.",
    )


def add_realign_arg(group: argparse._ActionsContainer) -> None:
    """Register the shared ``--allow-realign`` safety opt-in."""
    group.add_argument(
        "--allow-realign",
        action="store_true",
        help="Explicitly authorize realigning existing aligned BAM/CRAM samples marked `realign: true` in --manifest.",
    )


def add_output_args(
    group: argparse._ActionsContainer,
    *,
    output_help: str,
    include_staging: bool = False,
) -> None:
    """Register shared ``--output/-o``, ``--run-name``, and optional ``--staging-dir`` options."""
    group.add_argument("--output", "-o", required=True, help=output_help)
    group.add_argument("--run-name", metavar="DESCRIPTION", help=RUN_NAME_HELP)
    if include_staging:
        group.add_argument("--staging-dir", default=None, help="Local staging directory when --output is s3:// or gs://.")


def add_json_output_arg(target: argparse._ActionsContainer, *, help_text: str = JSON_OUTPUT_HELP) -> None:
    """Register the standard ``--json`` flag with consistent help text.

    Parameters
    ----------
    target : argparse._ActionsContainer
        Parser or argument group receiving ``--json``.
    help_text : str, optional
        Custom help description (defaults to :data:`JSON_OUTPUT_HELP`).
    """
    target.add_argument("--json", dest="output_json", action="store_true", help=help_text)


def add_specimen_selection_args(group: argparse._ActionsContainer) -> None:
    """Register shared manifest specimen-selection options.

    Parameters
    ----------
    group : argparse._ActionsContainer
        Argument group on ``run`` or ``finalize``.
    """
    group.add_argument("--specimen-id", help="Select one biopsy/specimen from --manifest.")
    group.add_argument("--site", help="Select one anatomic site from --manifest.")
    group.add_argument("--timepoint", help="Select one collection timepoint from --manifest.")


def add_purity_and_cancer_args(
    group: argparse._ActionsContainer,
    *,
    include_aliquot: bool = False,
    include_suspected: bool = False,
    cancer_type_help: str = "Annotated cancer type code (e.g. SKCM, LUAD) for QC, Trufflepig, and Vaxrank.",
) -> None:
    """Register shared cancer-type, tumor-purity, and purity-prior options.

    Parameters
    ----------
    group : argparse._ActionsContainer
        Argument group on ``run``, ``assemble``, or ``finalize``.
    include_aliquot : bool, optional
        Include ``--purity-aliquot-id`` for multi-aliquot ``purity_evidence.json`` records.
    include_suspected : bool, optional
        Include QC prior options ``--suspected-purity`` and ``--suspected-cancer-type``.
    cancer_type_help : str, optional
        Help text for ``--cancer-type``.
    """
    group.add_argument("--cancer-type", default=None, help=cancer_type_help)
    group.add_argument("--tumor-purity", type=float, default=None, help="Known or measured tumor purity in [0, 1].")
    if include_aliquot:
        group.add_argument(
            "--purity-aliquot-id",
            default=None,
            help="Target DNA aliquot ID when selecting an estimate from purity_evidence.json.",
        )
    if include_suspected:
        group.add_argument(
            "--suspected-purity",
            type=float,
            default=None,
            help="Suspected prior tumor purity in [0, 1] compared against measured purity in QC.",
        )
        group.add_argument(
            "--suspected-cancer-type",
            default=None,
            help="Suspected prior cancer lineage compared against independent RNA inference in QC.",
        )
    group.add_argument(
        "--allow-rna-purity-proxy",
        action="store_true",
        help="Explicitly authorize RNA-derived purity proxy fallback for Vaxrank direct DNA CCF.",
    )


def add_vaxrank_handoff_args(
    group: argparse._ActionsContainer,
    *,
    run_vaxrank_help: str,
    include_design_toggle: bool = True,
    include_mhc_predictor: bool = False,
) -> None:
    """Register shared Vaxrank execution and flag-forwarding options.

    Parameters
    ----------
    group : argparse._ActionsContainer
        Argument group on ``run``, ``assemble``, or ``finalize``.
    run_vaxrank_help : str
        Command-specific help explaining prerequisites for ``--run-vaxrank``.
    include_design_toggle : bool, optional
        Include ``--no-vaccine-design`` (default ``True``).
    include_mhc_predictor : bool, optional
        Include ``--mhc-predictor`` (used by ``finalize``).
    """
    group.add_argument("--run-vaxrank", action="store_true", help=run_vaxrank_help)
    if include_design_toggle:
        group.add_argument(
            "--no-vaccine-design",
            dest="design_vaccine",
            action="store_false",
            default=True,
            help="Run Vaxrank epitope ranking only without peptide/mRNA vaccine construct design.",
        )
    group.add_argument(
        "--vaxrank-bin",
        default=None,
        help="Explicit path to the vaxrank executable (defaults to PATH or MAGNETAR_VAXRANK_BIN).",
    )
    group.add_argument(
        "--vaxrank-output-dir",
        default=None,
        help="Output directory for Vaxrank reports and constructs when --run-vaxrank is enabled.",
    )
    if include_mhc_predictor:
        group.add_argument(
            "--mhc-predictor",
            default=None,
            help="MHC binding/presentation predictor passed to Vaxrank (default: mhcflurry).",
        )
    group.add_argument(
        "--vaxrank-arg",
        action="append",
        default=None,
        metavar="ARG",
        help="Extra flag or value forwarded verbatim to Vaxrank (repeatable; use --vaxrank-arg=--flag for dashed values).",
    )


def add_stage_acceleration_args(group: argparse._ActionsContainer) -> None:
    """Register shared per-stage GPU/CPU override flags.

    Parameters
    ----------
    group : argparse._ActionsContainer
        Argument group on ``workflow build`` or ``schedule``.
    """
    group.add_argument(
        "--force-gpu",
        action="append",
        default=None,
        metavar="STAGE",
        help="Force a stage ID or glob pattern (e.g. star_*, align_*) to its GPU implementation (repeatable).",
    )
    group.add_argument(
        "--force-cpu",
        action="append",
        default=None,
        metavar="STAGE",
        help="Force a stage ID or glob pattern (e.g. star_*, snv_*) to its CPU implementation (repeatable).",
    )


class _CommaOrRepeatRemoteSubnetAction(argparse.Action):
    """Accept single, comma-separated, or repeated ``--remote-subnet`` values while keeping ``str``."""

    def __call__(self, parser, namespace, values, option_string=None):
        current = getattr(namespace, self.dest, None)
        incoming = str(values or "").strip()
        if not incoming:
            return
        if current:
            setattr(namespace, self.dest, f"{current},{incoming}")
        else:
            setattr(namespace, self.dest, incoming)


def add_cloud_pipeline_option_groups(
    parser: argparse.ArgumentParser,
    *,
    manifest_required: bool = False,
    project_required: bool = False,
    subnet_required: bool = False,
    storage_required: bool = False,
    path_types: bool = False,
    zone_choices: Sequence[str] | None = None,
    default_limit_usd: float = 200.0,
) -> dict[str, argparse._ArgumentGroup]:
    """Register shared task-grouped options for ``magnetar cloud run`` and ``magnetar cloud launch``.

    Parameters
    ----------
    parser : argparse.ArgumentParser
        Parser for ``magnetar cloud run`` or ``magnetar cloud launch``.
    manifest_required : bool, optional
        Whether ``--manifest`` is required at parse time.
    project_required : bool, optional
        Whether ``--project`` is required at parse time.
    subnet_required : bool, optional
        Whether ``--subnet`` is required at parse time.
    storage_required : bool, optional
        Whether ``--storage`` is required at parse time.
    path_types : bool, optional
        Use ``pathlib.Path`` converters for ``--manifest`` and ``--fixture-receipt``
        (``cloud run`` reads local staged files; ``cloud launch`` accepts local paths or ``gs://`` URIs).
    zone_choices : Sequence[str] or None, optional
        Optional explicit zone allowlist (used by ``cloud run``).
    default_limit_usd : float, optional
        Default hard spend cap for ``--limit-usd`` (default 200.0; set 0 to disable cap).

    Returns
    -------
    dict[str, argparse._ArgumentGroup]
        Named argument groups (``manifest_storage``, ``topology_accel``, ``images_data``, ``budget_network``)
        so callers can attach mode-specific flags cleanly to each group.
    """
    path_type = Path if path_types else str

    g_io = parser.add_argument_group("Manifest & GCP storage")
    g_io.add_argument(
        "--manifest",
        type=path_type,
        required=manifest_required,
        help=(
            "PatientManifest YAML/JSON file"
            + (" (local path or gs:// URI; local paths are staged to GCS automatically)." if not path_types else " (required for plan/probe/full modes).")
        ),
    )
    g_io.add_argument(
        "--project",
        required=project_required,
        help="GCP project ID used for Compute Engine workers and quota checks.",
    )
    g_io.add_argument(
        "--subnet",
        required=subnet_required,
        help="Private VPC subnet for GCE workers (and controller VM when launched).",
    )
    g_io.add_argument(
        "--storage",
        required=storage_required,
        help="GCS output prefix (gs://bucket/prefix) for retained results, receipts, and console snapshots.",
    )
    g_io.add_argument(
        "--scratch-storage",
        default=None,
        help=(
            "Optional separate gs:// prefix for transient Wave 1/2 scratch handoffs (defaults to --storage). "
            "A 0-day soft-delete scratch bucket automatically enables parallel GCS composite uploads while keeping retained results protected."
        ),
    )
    g_io.add_argument(
        "--zone",
        default="us-east1-b",
        choices=list(zone_choices) if zone_choices is not None else None,
        help="Primary GCE zone for workers and home placement (default: %(default)s).",
    )

    g_topo = parser.add_argument_group("Execution topology & accelerators")
    g_topo.add_argument(
        "--pipeline-profile",
        choices=CLOUD_PIPELINE_PROFILES,
        default="auto",
        help="Execution topology: auto (default; scheduler selects balanced ultra DAG dynamically from dataset size & live capacity), ultra, fast, or legacy.",
    )
    g_topo.add_argument(
        "--optimize",
        choices=CLOUD_OPTIMIZE_MODES,
        default="balanced",
        help="Scheduler time/cost optimization target when choosing shard counts and shapes: balanced (default), speed, or cost.",
    )
    g_topo.add_argument(
        "--accelerator",
        choices=CLOUD_ACCELERATORS,
        default="auto",
        help="Worker GPU placement policy: 'auto' chooses across property-equivalent GPUs using live availability, or pin a specific model (default: %(default)s).",
    )
    g_topo.add_argument(
        "--somatic-shards",
        type=int,
        default=None,
        help="Override scheduler-selected chromosome shard count (default: dynamically chosen by magnetar.topology from input size, quota, and --optimize).",
    )
    g_topo.add_argument(
        "--wave1-chunks",
        type=int,
        default=None,
        choices=(1, 2, 3, 4),
        help=(
            "Override scheduler-selected Wave 1 alignment VMs per long-read DNA assay (1..4; "
            "default: dynamically chosen by magnetar.topology when profitable, strictly disabled for Illumina/WES)."
        ),
    )
    g_topo.add_argument(
        "--remote-subnet",
        action=_CommaOrRepeatRemoteSubnetAction,
        default=None,
        help=(
            "One or more secondary-region VPC subnets authorizing cross-region GPU spillover "
            "(comma-separated or repeated, e.g. us-central1 and us-east5 for multi-region G4/H100 failover) "
            "under the run-wide egress budget. With --accelerator G4, use the auto or ultra profile."
        ),
    )
    g_topo.add_argument(
        "--emit-per-chrom-cram",
        action="store_true",
        help=(
            "Opt-in: emit 24 per-chromosome CRAMs from Wave 1 alignment so Wave 2 can dynamically "
            "re-pack any shard count just-in-time if regional GPU capacity changes mid-run."
        ),
    )
    g_topo.add_argument(
        "--provisioning",
        choices=CLOUD_PROVISIONING_MODES,
        default="auto",
        help="Worker GPU provisioning policy: auto (default; Flex-Start for G4/H100, on-demand for others), flex_start, spot, or on_demand.",
    )

    g_img = parser.add_argument_group("Worker image & data handling")
    g_img.add_argument(
        "--baked-env",
        default=None,
        help="Path or gs:// URI to a worker image receipt (.yaml, .json, or pointer YAML such as gs://magnetar-images-us-east1/latest-grch38-gencode49.yaml).",
    )
    g_img.add_argument(
        "--native-image",
        default=None,
        help="Pre-baked GCE NativeEnvironment disk image name (alternative to --baked-env).",
    )
    g_img.add_argument(
        "--native-image-id",
        default=None,
        help="Immutable numeric GCE source image ID for NativeEnvironment.",
    )
    g_img.add_argument(
        "--fixture-receipt",
        type=path_type,
        default=None,
        help="Optional verified local fixture receipt JSON (validated before cloud submission when supplied).",
    )
    g_img.add_argument(
        "--subset-contigs",
        default=None,
        help="Comma-separated GRCh38 contigs (e.g. 'chr20' or 'chr7,chr20') for fast full-depth BAI-sliced smoke validation.",
    )
    g_img.add_argument(
        "--reuse-rna-reads",
        action="store_true",
        help="Reuse primary FASTQ reads from CPU RNA alignment for indexed oarfish quantification. "
        "Experimental. Requires a transcript index and up to 128 GiB of local scratch.",
    )
    g_img.add_argument(
        "--rna-antigen-subset",
        action="store_true",
        help="Opt-in: feed isovar/Vaxrank a semantics-preserving antigen-locus RNA subset BAM paired with 100%%-RNA expression.tsv.",
    )
    g_img.add_argument(
        "--retain-rna-subset",
        action="store_true",
        help="Retain the transient antigen-locus RNA subset BAM/BAI in published rank outputs (default: scratch only).",
    )

    g_budget = parser.add_argument_group("Budget & networking")
    g_budget.add_argument(
        "--prior-usd",
        type=float,
        default=0.0,
        help="Already-incurred campaign spend in USD counted toward --limit-usd (default: 0.0).",
    )
    g_budget.add_argument(
        "--limit-usd",
        type=float,
        default=default_limit_usd,
        help=f"Hard USD spend cap for this run (default: {default_limit_usd:g}; 0 disables cap).",
    )
    g_budget.add_argument(
        "--max-cross-region-gib",
        type=float,
        default=None,
        help=(
            "Run-wide cross-region egress cap in GiB before gracefully degrading to home-region placement "
            "(default: 512 GiB or MAGNETAR_MAX_CROSS_REGION_RUN_GIB)."
        ),
    )

    return {
        "manifest_storage": g_io,
        "topology_accel": g_topo,
        "images_data": g_img,
        "budget_network": g_budget,
    }
