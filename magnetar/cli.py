# PYTHON_ARGCOMPLETE_OK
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

"""Command-line interface for ``magnetar``."""

from __future__ import annotations

import argparse
import importlib
import json
import shlex
import sys
from collections.abc import Sequence
from dataclasses import replace
from typing import Any

from .assemble import assemble_vaxrank_inputs, build_vaxrank_command, run_vaxrank
from .cloud import GcpSite
from .compare import benchmark_against_truth, compare_pipeline_runs
from .consensus import reconcile_somatic_vcfs, reconcile_sv_vcfs
from .doctor import run_doctor
from .genomics_interpretation import (
    compute_hrd_scar_scores,
    compute_variant_qc_and_tmb,
    decompose_mutational_signatures,
    extract_sbs96_spectrum_from_vcf,
)
from .intake import intake_from_sources
from .manifest import (
    VALID_MINIMAP2_PRESETS,
    load_patient_manifest,
    manifest_from_intake,
    save_patient_manifest,
)
from .planner import VALID_DEEPSOMATIC_MODELS, PipelineInputs, build_plan
from .postprocess import run_postprocess_pipeline
from .preflight import run_preflight_checks
from .purity import (
    VALID_CONFLICT_POLICIES,
    detect_purity_conflicts,
    load_purity_evidence_record,
    select_purity_for_dna_ccf,
)
from .read_router import (
    CONSUMER_SUBSET_CONTRACTS,
    VALID_INPUT_KINDS,
    SubsetContractViolation,
    compute_global_alignment_stats,
    validate_consumer_subset_input,
)
from .registry import PRESETS, TOOL_CONTAINER_IMAGES, VALID_BACKENDS, list_presets, list_tools, tool_target
from .report import build_run_report, render_run_report_html, render_run_report_markdown, write_run_report
from .rna_subset import RnaSubsetPolicy, build_antigen_locus_rna_subset
from .runner import run_pipeline
from .sample_report import build_sample_report, write_sample_report
from .scheduler import SchedulerPolicy, detect_host_hardware, emit_scheduled_workflow, plan_autonomous_schedule
from .sleuth import run_holistic_sleuth
from .smoke import run_smoke_validation
from .version import __version__
from .workflow import (
    BackendRuntimeConfig,
    compile_manifest_to_workflow,
    load_runtime_profile,
    load_workflow_spec,
    render_multicontainer_runplz_script,
    save_workflow_spec,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="magnetar",
        description=(
            "Modern OpenVax end-to-end input pipeline (minibwa, Mutect2, Manta/DELLY/Severus/SAVANA/nanomonsv SVs, "
            "matched germline, STAR chimeric RNA, Arriba fusions with DNA SV -d wiring, LILAC + MHC-BAF, T1K, "
            "piscem/oarfish Rust RNA quant) with local & cloud I/O and runplz execution."
        ),
    )
    parser.add_argument("--version", action="version", version=f"magnetar {__version__}")
    sub = parser.add_subparsers(dest="command", metavar="COMMAND")

    run_name_help = (
        "Create a new UTC-dated subdirectory under --output and any cloud staging directory. "
        "The directory name includes the description and de-identified sample or patient ID."
    )

    from pathlib import Path

    inventory = sub.add_parser("inventory", help="Read approved GCE and EC2 machine catalogs without launching workers.")
    inventory.add_argument("sites", type=Path, help="JSON list of runplz scopes and allowed machines.")
    inventory.add_argument("--workflow", type=Path, help="Compare an existing workflow directory using a site policy.")
    status = sub.add_parser("status", help="Inspect a generated workflow directory.")
    status.add_argument("--html", action="store_true", help="Write a local status.html timeline.")
    status.add_argument("--stage", help="Show one stage and its decisions, keeping the overall run state.")
    status.add_argument("--host", default="127.0.0.1", help="Bind host when --serve is enabled (default: 127.0.0.1).")
    status.add_argument("--port", type=int, default=8765, help="Bind port when --serve is enabled (default: 8765).")
    status.add_argument(
        "--publish-uri",
        default=None,
        help="Optional local directory or gs:// URI to periodically publish index.html and status.json during --serve.",
    )
    status.add_argument(
        "--prebake-progress",
        default=None,
        help="Optional explicit path to prebake-progress.json or prebake-progress.jsonl.",
    )
    clock = status.add_mutually_exclusive_group()
    clock.add_argument("--at", metavar="TIMESTAMP", help="Replay dispatch at an ISO 8601 time with zone (HTML writes status-at.html).")
    clock.add_argument("--watch", action="store_true", help="Refresh until success or failure.")
    clock.add_argument("--serve", action="store_true", help="Serve a live HTTP progress console with auto-updating JSON API.")
    estimate = sub.add_parser("estimate", help="Simulate a workflow using offline rates and timings.")
    estimate.add_argument("--rates", help="Site rate card JSON.")
    for command in (status, estimate):
        command.add_argument("directory", help="Directory containing workflow_spec.json.")
        command.add_argument("--json", dest="output_json", action="store_true")

    cleanup = sub.add_parser("cleanup", help="Preview expiry of completed temporary handoffs.")
    cleanup.add_argument("directory", help="Trusted, completed local submission directory.")
    cleanup.add_argument("--hold", action="append", default=[], help="Protect a producer stage ID for this pass.")
    cleanup.add_argument("--confirm", metavar="RUN_ID", help="Apply the preview rules to this exact run ID.")

    # tools
    p_tools = sub.add_parser("tools", help="List curated optional bioinformatics tools.")
    view = p_tools.add_mutually_exclusive_group()
    view.add_argument("--versions", action="store_true", help="List workflow image references and target versions.")
    view.add_argument("--workflow", metavar="SPEC", help="Inspect images and command templates in a saved workflow spec.")
    p_tools.add_argument("--execution", action="store_true", help="Inspect CPU, GPU and read access policies.")
    p_tools.add_argument("--json", dest="output_json", action="store_true", help="Emit JSON.")

    # presets
    p_presets = sub.add_parser("presets", help="List named workflow presets.")
    p_presets.add_argument("--json", dest="output_json", action="store_true", help="Emit JSON.")

    # doctor
    p_doc = sub.add_parser("doctor", help="Check local/cloud environment readiness for magnetar tools and Vaxrank.")
    p_doc.add_argument("--preset", default="openvax", choices=list(PRESETS))
    p_doc.add_argument("--tools", default=None, help="Comma-separated tool override to check.")
    p_doc.add_argument("--backend", default="local", choices=list(VALID_BACKENDS))
    p_doc.add_argument("--json", dest="output_json", action="store_true", help="Emit JSON.")

    # intake
    p_intake = sub.add_parser(
        "intake",
        help="Extract & classify genomic URIs from vendor PDFs (BostonGene/Tempus), manifests, dirs, or cloud URIs.",
    )
    p_intake.add_argument("sources", nargs="+", help="PDFs, CSV/TSV/TXT/JSON manifests, directories, or URIs.")
    p_intake.add_argument("--sample", default=None, help="Optional sample name override.")
    p_intake.add_argument("--pdf-password", default=None, help="Password for encrypted clinical PDFs.")
    p_intake.add_argument("--output", "-o", default=None, help="Write JSON intake report to this path.")
    p_intake.add_argument(
        "--manifest-out",
        default=None,
        help="Write a multi-modality OpenVax YAML (.yaml/.yml) or JSON PatientManifest to this path.",
    )
    p_intake.add_argument("--json", dest="output_json", action="store_true", help="Print JSON report.")

    # run
    p_run = sub.add_parser(
        "run",
        help="Plan, render, and optionally execute an magnetar pipeline via runplz or locally.",
    )
    p_run.add_argument("--specimen-id", help="Select one biopsy from the patient manifest.")
    p_run.add_argument("--site", help="Select one anatomic site from the patient manifest.")
    p_run.add_argument("--timepoint", help="Select one collection time from the patient manifest.")
    p_run.add_argument("--manifest", default=None, help="Multi-modality PatientManifest JSON/YAML file.")
    p_run.add_argument("--worker-image", help="Complete runplz container image with the selected callers and dependencies.")
    p_run.add_argument("--mirror", default=None, help="Named storage mirror defined in --manifest (e.g. 'r2' or 'gcp') to rewrite input URIs.")
    p_run.add_argument("--dna-modality", default=None, help="Select DNA modality from --manifest (e.g. illumina_wgs, pacbio_hifi_wgs, ont_wgs).")
    p_run.add_argument("--rna-modality", default=None, help="Select RNA modality from --manifest (e.g. illumina_bulk_rna, pacbio_hifi_scrna).")
    p_run.add_argument("--intake", nargs="+", default=None, metavar="SRC", help="Vendor PDF(s), manifest(s), dirs, or URIs to auto-classify.")
    p_run.add_argument("--pdf-password", default=None, help="Password for encrypted clinical PDFs passed to --intake.")
    p_run.add_argument("--sample", default=None, help="Sample identifier.")
    p_run.add_argument("--species", default="human", help="Host species (default: %(default)s).")
    p_run.add_argument("--genome-build", default="GRCh38", help="Reference build: GRCh37 or GRCh38 (default: %(default)s).")
    p_run.add_argument("--long-reads", action="store_true", help="Use long-read aligner/SV/RNA quant (minimap2 + severus + oarfish).")
    p_run.add_argument(
        "--minimap2-preset",
        default=None,
        choices=list(VALID_MINIMAP2_PRESETS),
        help="Explicit minimap2 -x preset (default: auto-detects map-hifi vs map-ont).",
    )
    p_run.add_argument("--no-stream", dest="no_stream", action="store_true", help="Disable streaming cloud FASTQ downloads via FIFOs (stage locally first).")
    p_run.add_argument("--gpu", dest="use_gpu", action="store_true", help="Enable GPU acceleration for Parabricks, DeepSomatic, ClairS, or Mutect2.")
    p_run.add_argument("--gpu-type", default=None, help="GPU model requested when --gpu is enabled (e.g. L4, A100, T4; default: L4).")
    p_run.add_argument(
        "--deepsomatic-model",
        default=None,
        choices=list(VALID_DEEPSOMATIC_MODELS),
        help="Explicit DeepSomatic --model_type (default: auto-detects WGS/WES/PACBIO/ONT + tumor-only).",
    )
    p_run.add_argument("--clairs-platform", default=None, help="Explicit ClairS --platform (e.g. ont_r10_dorado_sup_5khz, hifi_revio, ilmn).")
    p_run.add_argument(
        "--mutect2-chromosomes",
        default=None,
        help="Comma-separated chromosome intervals for parallel chromosome-scattered Mutect2 (e.g. chr1,chr2,...,chrX).",
    )
    p_run.add_argument("--suspected-purity", type=float, help="Compare an expected tumor fraction with measured purity in QC.")
    p_run.add_argument("--suspected-cancer-type", help="Compare a suspected lineage with independent RNA inference.")
    p_run.add_argument("--tumor-purity", type=float, default=None, help="Tumor purity in [0, 1].")
    p_run.add_argument("--tumor-dna-fastq-1", default=None)
    p_run.add_argument("--tumor-dna-fastq-2", default=None)
    p_run.add_argument("--normal-dna-fastq-1", default=None)
    p_run.add_argument("--normal-dna-fastq-2", default=None)
    p_run.add_argument("--tumor-dna-bam", default=None, help="Tumor DNA BAM or CRAM (local, s3://, gs://, https://).")
    p_run.add_argument("--normal-dna-bam", default=None, help="Matched normal DNA BAM or CRAM (local, s3://, gs://, https://).")
    p_run.add_argument("--rna-fastq-1", default=None)
    p_run.add_argument("--rna-fastq-2", default=None)
    p_run.add_argument("--rna-sra-url", default=None, help="RNA SRA URL or bare SRR accession.")
    p_run.add_argument("--rna-bam", default=None, help="Aligned RNA BAM or CRAM.")
    p_run.add_argument("--reference-fasta", default=None)
    p_run.add_argument("--transcriptome-fasta", default=None)
    p_run.add_argument("--annotation-gtf", default=None)
    p_run.add_argument("--star-index", default=None)
    p_run.add_argument("--fingerprint-panel-vcf", help="Small common-SNP panel for pre-call tumor/normal concordance QC.")
    p_run.add_argument("--snp-panel-vcf", default=None, help="Common-SNP VCF for FACETS snp-pileup.")
    p_run.add_argument("--scrna-chemistry", default=None, help="10x scRNA chemistry (e.g. 10xv3, 10xv2, 5prime).")
    p_run.add_argument("--simpleaf-index", help="Worker-visible simpleaf index directory with a two-column gene map.")
    p_run.add_argument("--barcode-whitelist", default=None, help="10x cell barcode whitelist for STARsolo / PacBio isoseq.")
    p_run.add_argument("--kinnex-adapters", default=None, help="PacBio Kinnex MAS-Seq adapter FASTA for skera split.")
    p_run.add_argument("--isoseq-primers", default=None, help="PacBio Iso-Seq 5'/3' primer FASTA for lima / isoseq refine.")
    p_run.add_argument("--vdj-fastq-1", default=None, help="10x 5' V(D)J TCR repertoire R1 FASTQ.")
    p_run.add_argument("--vdj-fastq-2", default=None, help="10x 5' V(D)J TCR repertoire R2 FASTQ.")
    p_run.add_argument("--vdj-dir", default=None, help="Pre-built Cell Ranger / TRUST4 V(D)J directory feeding tcrsift.")
    p_run.add_argument("--gex-dir", default=None, help="Pre-built 10x GEX MEX directory feeding tcrsift.")
    p_run.add_argument("--vdj-reference", default=None, help="Cell Ranger V(D)J reference or TRUST4 IMGT reference FASTA.")
    p_run.add_argument("--tcrsift-context", default=None, help="tcrsift biological context (solid-tumor, blood, mpe, marrow, stimulated).")
    p_run.add_argument("--cancer-type", default=None, help="Optional cancer type (e.g. SKCM, LUAD) for Trufflepig and Vaxrank.")
    p_run.add_argument("--existing-vcf", default=None)
    p_run.add_argument("--existing-sv-vcf", default=None)
    p_run.add_argument("--existing-germline-vcf", default=None)
    p_run.add_argument("--existing-rna-bam", default=None)
    p_run.add_argument("--existing-fusions", default=None)
    p_run.add_argument("--existing-mhc-alleles", default=None)
    p_run.add_argument("--existing-mhc-status", default=None)
    p_run.add_argument("--existing-gene-expression", default=None)
    p_run.add_argument("--existing-clonality-input", default=None)
    p_run.add_argument("--existing-cn-segments", default=None)
    p_run.add_argument("--existing-purity-evidence", default=None)
    p_run.add_argument("--purity-aliquot-id", default=None, help="Target aliquot ID when resolving purity_evidence.json.")
    p_run.add_argument(
        "--allow-rna-purity-proxy",
        action="store_true",
        help="Explicitly authorize RNA-derived purity proxy fallback for Vaxrank direct DNA CCF.",
    )
    p_run.add_argument("--preset", default="auto", choices=list(PRESETS))
    p_run.add_argument("--tools", default=None, help="Comma-separated tool override (e.g. minibwa,manta,lilac,piscem).")
    p_run.add_argument("--skip-tools", default=None, help="Comma-separated tools to skip.")
    p_run.add_argument("--backend", default="colab", choices=list(VALID_BACKENDS))
    p_run.add_argument("--output", "-o", required=True, help="Output destination: local directory, s3://bucket/prefix, or gs://bucket/prefix.")
    p_run.add_argument("--run-name", metavar="DESCRIPTION", help=run_name_help)
    p_run.add_argument("--staging-dir", default=None, help="Local staging directory when --output is s3:// or gs://.")
    p_run.add_argument("--runplz-bin", default=None)
    p_run.add_argument("--max-runtime-seconds", type=int, default=5400)
    p_run.add_argument("--no-high-mem", action="store_true")
    p_run.add_argument("--force", action="store_true", help="Re-run stages instead of resuming completed outputs.")
    p_run.add_argument("--fail-fast", action="store_true", help="Stop immediately on the first stage failure.")
    p_run.add_argument(
        "--allow-realign",
        action="store_true",
        help="Explicitly authorize realigning existing aligned BAM/CRAM samples marked `realign: true`.",
    )
    p_run.add_argument("--run-vaxrank", action="store_true", help="Execute Vaxrank automatically on assembled outputs after pipeline completion.")
    p_run.add_argument("--no-vaccine-design", dest="design_vaccine", action="store_false", default=True, help="Run Vaxrank ranking only without vaccine construct design.")
    p_run.add_argument("--vaxrank-bin", default=None, help="Optional explicit path to the vaxrank executable.")
    p_run.add_argument("--vaxrank-output-dir", default=None, help="Output directory for Vaxrank when --run-vaxrank is set.")
    p_run.add_argument("--vaxrank-arg", action="append", default=None, metavar="ARG", help="Extra flag/value forwarded to Vaxrank (repeatable).")
    p_run.add_argument("--dry-run", action="store_true", help="Write plan and runplz script without executing.")
    p_run.add_argument("--json", dest="output_json", action="store_true", help="Print JSON output.")

    # assemble
    p_asm = sub.add_parser("assemble", help="Assemble completed pipeline outputs into Vaxrank-ready inputs & flags.")
    p_asm.add_argument("output_dir", help="Local directory containing completed tool outputs.")
    p_asm.add_argument("--sample", default="patient")
    p_asm.add_argument("--tumor-purity", type=float, default=None)
    p_asm.add_argument("--purity-aliquot-id", default=None, help="Target aliquot ID when selecting from purity_evidence.json.")
    p_asm.add_argument(
        "--allow-rna-purity-proxy",
        action="store_true",
        help="Explicitly allow falling back to an RNA-derived purity proxy when no matched DNA purity exists.",
    )
    p_asm.add_argument(
        "--reference-fallback",
        default=None,
        choices=("never", "rna_alt", "always"),
        help="Explicit --reference-fallback policy emitted for Vaxrank (default: 'always' when pairing --bam with --gene-expression).",
    )
    p_asm.add_argument("--cancer-type", default=None, help="Optional cancer type forwarded to Vaxrank (--cancer-type).")
    p_asm.add_argument(
        "--reconcile-vcfs",
        action="store_true",
        help="Reconcile multiple somatic SNV/indel and SV VCFs into provenance-annotated consensus VCFs before Vaxrank handoff.",
    )
    p_asm.add_argument("--run-vaxrank", action="store_true", help="Invoke Vaxrank directly on the assembled inputs.")
    p_asm.add_argument("--vaxrank-bin", default=None, help="Optional explicit path to the vaxrank executable.")
    p_asm.add_argument("--vaxrank-output-dir", default=None, help="Output directory for Vaxrank when --run-vaxrank is set.")
    p_asm.add_argument("--vaxrank-arg", action="append", default=None, metavar="ARG", help="Extra flag/value forwarded to Vaxrank (repeatable).")
    p_asm.add_argument("--json", dest="output_json", action="store_true")

    # finalize / postprocess (single unified command: consensus + sleuth + benchmark + assemble + vaxrank preserving isovar/topiary)
    p_fin = sub.add_parser(
        "finalize",
        aliases=["postprocess"],
        help="Single unified post-NGS command: reconcile VCFs, run sleuth QC + truth benchmark, assemble, and run Vaxrank preserving standalone Isovar/Topiary outputs.",
    )
    p_fin.add_argument("output_dir", help="Directory containing completed NGS outputs.")
    p_fin.add_argument("--specimen-id", help="Select one biopsy from the patient manifest.")
    p_fin.add_argument("--site", help="Select one anatomic site from the patient manifest.")
    p_fin.add_argument("--timepoint", help="Select one collection time from the patient manifest.")
    p_fin.add_argument("--manifest", default=None, help="Optional PatientManifest YAML/JSON providing patient HLA, cancer type, and truth VCFs.")
    p_fin.add_argument("--sample", default=None, help="Sample/patient ID override.")
    p_fin.add_argument("--cancer-type", default=None, help="Annotated cancer type (e.g. SKCM, LUAD).")
    p_fin.add_argument("--specimen-type", default=None, help="Specimen type (e.g. cell_line, fresh_frozen, ffpe).")
    p_fin.add_argument("--mhc-alleles", default=None, help="Comma-separated patient HLA alleles.")
    p_fin.add_argument("--tumor-purity", type=float, default=None, help="Tumor purity in [0, 1].")
    p_fin.add_argument("--suspected-purity", type=float, default=None, help="Suspected prior tumor purity in [0, 1] for QC comparison.")
    p_fin.add_argument("--suspected-cancer-type", default=None, help="Suspected cancer type for independent RNA lineage comparison.")
    p_fin.add_argument(
        "--allow-rna-purity-proxy",
        action="store_true",
        help="Explicitly authorize RNA-derived purity proxy fallback for Vaxrank direct DNA CCF.",
    )
    p_fin.add_argument("--no-reconcile", dest="reconcile_vcfs", action="store_false", default=True)
    p_fin.add_argument("--no-sleuth", dest="run_sleuth", action="store_false", default=True)
    p_fin.add_argument("--run-vaxrank", action="store_true", help="Execute Vaxrank directly (preserving isovar/ and topiary/ outputs).")
    p_fin.add_argument("--no-vaccine-design", dest="design_vaccine", action="store_false", default=True, help="Run Vaxrank ranking only without vaccine construct design.")
    p_fin.add_argument("--vaxrank-bin", default=None)
    p_fin.add_argument("--vaxrank-output-dir", default=None)
    p_fin.add_argument("--mhc-predictor", default=None, help="MHC predictor for Vaxrank (default: mhcflurry).")
    p_fin.add_argument("--vaxrank-arg", action="append", default=None, metavar="ARG")
    p_fin.add_argument("--json", dest="output_json", action="store_true")

    # purity
    p_pur = sub.add_parser("purity", help="Inspect or resolve shared specimen/aliquot tumor purity evidence records.")
    pur_sub = p_pur.add_subparsers(dest="purity_command", metavar="ACTION")

    p_pur_ins = pur_sub.add_parser("inspect", help="Validate and summarize a purity_evidence.v1 JSON record.")
    p_pur_ins.add_argument("record_path", help="Path to a purity_evidence.v1 JSON file.")
    p_pur_ins.add_argument("--json", dest="output_json", action="store_true")

    p_pur_sel = pur_sub.add_parser("select", help="Select a purity input for DNA CCF estimation from a purity evidence record.")
    p_pur_sel.add_argument("record_path", help="Path to a purity_evidence.v1 JSON file.")
    p_pur_sel.add_argument("--aliquot-id", default=None, help="Target DNA aliquot identifier.")
    p_pur_sel.add_argument("--fraction", default=None, help="Target aliquot enrichment/fraction label.")
    p_pur_sel.add_argument("--timepoint", default=None, help="Target collection timepoint.")
    p_pur_sel.add_argument("--region", default=None, help="Target anatomic region.")
    p_pur_sel.add_argument("--allow-rna-proxy", action="store_true", help="Explicitly opt into RNA-derived purity proxy fallback.")
    p_pur_sel.add_argument("--rna-proxy-reason", default=None, help="Audit reason recorded when opting into RNA proxy fallback.")
    p_pur_sel.add_argument("--allow-unmatched-dna-aliquot", action="store_true")
    p_pur_sel.add_argument("--conflict-policy", default="fail_ambiguous", choices=list(VALID_CONFLICT_POLICIES))
    p_pur_sel.add_argument("--include-ccf-sensitivity", action="store_true")
    p_pur_sel.add_argument("--vaf", type=float, action="append", default=None, help="Variant VAF(s) for CCF sensitivity evaluation.")
    p_pur_sel.add_argument("--json", dest="output_json", action="store_true")

    # workflow (simple Python NGS workflow DSL -> single backend: runplz)
    p_wf = sub.add_parser(
        "workflow",
        help="Compile a multi-modality PatientManifest into a readable workflow DAG + multi-container runplz script (Slurm/Modal/GCP/Colab).",
    )
    wf_sub = p_wf.add_subparsers(dest="workflow_command", metavar="ACTION")
    p_wf_build = wf_sub.add_parser("build", help="Compile a PatientManifest into workflow_spec.json and a multi-container runplz script.")
    p_wf_build.add_argument("--manifest", required=True, help="Path to a PatientManifest YAML/JSON file.")
    p_wf_build.add_argument("--scratch-root", help="Absolute scratch directory accessible on workers.")
    p_wf_build.add_argument("--max-workers", type=int, help="Maximum concurrent runplz calls, including shards (default 8).")
    p_wf_build.add_argument("--profile", default=None, help="Path to a reusable cluster/cloud RuntimeProfile YAML/JSON file (e.g. hpc-slurm.yaml).")
    p_wf_build.add_argument("--mirror", default=None, help="Named storage mirror defined in manifest (e.g. 'r2' for Cloudflare R2 or 'gcp' for GCS).")
    p_wf_build.add_argument("--output", "-o", required=True, help="Directory to write rendered workflow artifacts.")
    p_wf_build.add_argument("--run-name", metavar="DESCRIPTION", help=run_name_help)
    p_wf_build.add_argument("--backend", default=None, choices=list(VALID_BACKENDS), help="Execution backend override (default: from --profile or 'slurm').")
    p_wf_build.add_argument("--submit", action="store_true", help="Strictly preflight and submit a fresh plan via runplz.")
    p_wf_build.add_argument("--run-vaxrank", action="store_true", help="After submission, finalize delivered files on the driver.")
    p_wf_build.add_argument("--sample", help="Sample name for --run-vaxrank (defaults to the patient ID).")
    p_wf_build.add_argument("--no-reconcile", action="store_true", help="Skip consensus during --run-vaxrank.")
    p_wf_build.add_argument("--worker-lifetime-seconds", type=int, help="Require a provider-enforced GCP VM lifetime.")
    p_wf_build.add_argument("--gpu", action="store_true", help="Enable GPU acceleration on Parabricks/DeepSomatic/ClairS stages.")
    p_wf_build.add_argument(
        "--force-gpu",
        action="append",
        default=None,
        metavar="STAGE",
        help="Force a specific stage ID or glob pattern (e.g. star_*, align_*) to its GPU implementation (repeatable).",
    )
    p_wf_build.add_argument(
        "--force-cpu",
        action="append",
        default=None,
        metavar="STAGE",
        help="Force a specific stage ID or glob pattern (e.g. star_*, snv_*) to its CPU implementation (repeatable).",
    )
    p_wf_build.add_argument("--gpu-model", default=None, help="Request a specific GPU model. Otherwise, the profile and backend determine placement.")
    p_wf_build.add_argument("--hifiasm-minisv", action="store_true", help="Include Heng Li hifiasm diploid normal assembly + lh3/minisv SV filtering.")
    p_wf_build.add_argument("--personal-normal-refine", action="store_true", help="Opt-in (#104): run 100%%-read hifiasm diploid normal + Q3/Q4 competitive realignment & personal chr6p MHC extraction.")
    p_wf_build.add_argument("--pangenome-gfa", default=None, help="Opt-in (#104): HPRC minigraph pangenome GFA path/URI for Q3/Q4 & SV refinement.")
    p_wf_build.add_argument("--allow-realign", action="store_true", help="Explicitly authorize realigning existing aligned BAM/CRAM samples marked `realign: true`.")
    p_wf_build.add_argument("--preflight", action="store_true", help="Run preflight file/header/reference sanity checks before compiling workflow.")
    p_wf_build.add_argument("--scrna-quantifier", default="simpleaf", choices=("simpleaf", "starsolo"), help="Illumina 10x scRNA quantifier (default: simpleaf; starsolo adds cellsnp-lite).")
    p_wf_build.add_argument("--vdj-caller", default="cellranger-vdj", choices=("cellranger-vdj", "trust4"), help="10x 5' V(D)J TCR repertoire assembler feeding tcrsift.")
    p_wf_build.add_argument("--slurm-partition", default=None, help="Slurm CPU partition name.")
    p_wf_build.add_argument("--slurm-gpu-partition", default=None, help="Slurm GPU partition name.")
    p_wf_build.add_argument("--slurm-host", default=None, help="Optional remote Slurm login host over SSH.")
    p_wf_build.add_argument("--slurm-runtime", default="apptainer", choices=("apptainer", "singularity", "docker"))
    p_wf_build.add_argument("--gcp-project", default=None, help="GCP project ID when --backend gcp.")
    p_wf_build.add_argument("--gcp-zone", default=None, help="GCP zone when --backend gcp.")
    p_wf_build.add_argument("--modal-volume", default=None, help="Modal Volume name mounted at /out when --backend modal.")
    p_wf_build.add_argument("--shared-fs-root", default=None, help="Cluster shared filesystem path (e.g. GPFS/Lustre root).")
    p_wf_build.add_argument("--json", dest="output_json", action="store_true")

    # preflight (expand patterns, check file presence/BGZF completeness, BAM/CRAM headers, build compatibility)
    p_pre = sub.add_parser(
        "preflight",
        help="Run preflight sanity checks (pattern expansion, R1/R2 lockstep, file completeness, BAM/CRAM headers, reference build compatibility).",
    )
    p_pre.add_argument("--manifest", required=True, help="Path to a patient YAML/JSON manifest.")
    p_pre.add_argument("--mirror", default=None, help="Optional named storage mirror (e.g. 'r2' or 'gcp') before checking.")
    p_pre.add_argument("--strict", action="store_true", help="Require verifiable remote metadata and alignment headers.")
    p_pre.add_argument("--allow-realign", action="store_true", help="Authorize realigning aligned BAM/CRAM files marked `realign: true`.")
    p_pre.add_argument("--resolve-out", default=None, help="Write frozen manifest with expanded file lists to this YAML/JSON path.")
    p_pre.add_argument("--json", dest="output_json", action="store_true")

    # consensus (pure-Python cross-modality somatic SNV/indel + SV reconciler)
    p_cons = sub.add_parser(
        "consensus",
        help="Reconcile per-modality somatic SNV/indel and SV VCFs (ILMN WES/WGS + PacBio + ONT) into provenance-annotated consensus VCFs.",
    )
    p_cons.add_argument(
        "--somatic",
        action="append",
        default=None,
        metavar="LABEL=PATH",
        help="Somatic SNV/indel VCF entry as LABEL=PATH (e.g. ILMN_WES=/path/wes.vcf.gz; repeatable).",
    )
    p_cons.add_argument(
        "--sv",
        action="append",
        default=None,
        metavar="LABEL=PATH",
        help="Somatic SV VCF entry as LABEL=PATH (e.g. PB_SEVERUS=/path/sv.vcf.gz; repeatable).",
    )
    p_cons.add_argument("--output-dir", "-o", required=True, help="Directory to write consensus VCFs and summary JSON.")
    p_cons.add_argument("--sample", default="TUMOR", help="Sample identifier for consensus VCF header (default: TUMOR).")
    p_cons.add_argument("--min-assays", type=int, default=1, help="Minimum supporting assays required per variant (default: 1).")
    p_cons.add_argument("--slop-bp", type=int, default=500, help="Breakpoint clustering tolerance in bp for SVs (default: 500).")
    p_cons.add_argument("--include-filtered", action="store_true", help="Include non-PASS VCF records during reconciliation.")
    p_cons.add_argument("--json", dest="output_json", action="store_true")

    # compare (head-to-head sanity check, e.g. modern magnetar vs legacy openvax-v1)
    p_cmp = sub.add_parser(
        "compare",
        help="Compare two pipeline output directories (e.g. modern magnetar vs legacy openvax-v1 baseline).",
    )
    p_cmp.add_argument("modern_dir", help="Modern magnetar run output directory.")
    p_cmp.add_argument("baseline_dir", help="Baseline / legacy openvax-v1 run output directory.")
    p_cmp.add_argument("--modern-label", default="modern")
    p_cmp.add_argument("--baseline-label", default="openvax-v1")
    p_cmp.add_argument("--output-md", default=None, help="Optional path to write Markdown comparison report.")
    p_cmp.add_argument("--json", dest="output_json", action="store_true")

    # sleuth (holistic sample-set QC: swaps, TiN, replicate concordance, multi-site clonality, RNA lineage & Trufflepig deconvolution)
    p_sl = sub.add_parser(
        "sleuth",
        help="Holistic sample-set biological QC (sample swaps, TiN, long-vs-short agreement, multi-site clonality, RNA lineage & Trufflepig deconvolution).",
    )
    p_sl.add_argument("--sample", default="patient", help="Patient / cohort identifier.")
    p_sl.add_argument("--cancer-type", default=None, help="Annotated cancer type (e.g. SKCM, LUAD, COAD); inferred from RNA if omitted.")
    p_sl.add_argument("--specimen-type", default="tissue", help="Specimen type: tissue, cell_line (e.g. COLO829), pdx, organoid, liquid_biopsy.")
    p_sl.add_argument("--germline", action="append", default=None, metavar="LABEL=VCF", help="Germline/fingerprint VCF for swap checks (repeatable).")
    p_sl.add_argument("--somatic", action="append", default=None, metavar="LABEL=VCF", help="Per-assay somatic VCF for replicate/long-vs-short agreement & TiN check (repeatable).")
    p_sl.add_argument("--site", action="append", default=None, metavar="LABEL=VCF", help="Per-site or per-timepoint somatic VCF for clonal sharing & driver checks (repeatable).")
    p_sl.add_argument("--gene-expression", default=None, help="Bulk RNA gene_expression.tsv for lineage, contamination & MHC/APM sleuthing.")
    p_sl.add_argument("--trufflepig", default=None, help="Trufflepig output dir or JSON (deconvolution, purity, cancer-type inference; therapy recs excluded).")
    p_sl.add_argument("--output-dir", "-o", default=None, help="Directory to write <sample>.sleuth_report.json and .md.")
    p_sl.add_argument("--json", dest="output_json", action="store_true")

    # benchmark (score somatic SNV/indel or SV calls against a truth set like COLO829)
    p_bm = sub.add_parser(
        "benchmark",
        help="Score called somatic SNV/indel or SV VCF against a benchmark truth set (e.g. COLO829 NYGC / Valle-Inclan).",
    )
    p_bm.add_argument("called_vcf", help="Called somatic SNV/indel or SV VCF (.vcf or .vcf.gz).")
    p_bm.add_argument("truth_vcf", help="Reference truth-set VCF (.vcf or .vcf.gz).")
    p_bm.add_argument("--regions-bed", default=None, help="Optional high-confidence BED regions to restrict evaluation.")
    p_bm.add_argument("--sv", action="store_true", help="Evaluate structural variants with breakpoint slop tolerance.")
    p_bm.add_argument("--slop-bp", type=int, default=500, help="Breakpoint tolerance in bp when --sv is set (default: 500).")
    p_bm.add_argument("--label", default="called", help="Label for this benchmark run.")
    p_bm.add_argument("--output-md", default=None, help="Optional path to write Markdown benchmark summary.")
    p_bm.add_argument("--json", dest="output_json", action="store_true")

    # schedule (autonomous hardware-aware machine + CPU/GPU tool + <1hr sharding planner)
    p_sched = sub.add_parser(
        "schedule",
        help="Plan machines, sharding, and canonical CPU/GPU tool choices for a manifest under latency and budget constraints.",
    )
    p_sched.add_argument("manifest", help="Patient manifest YAML/JSON file.")
    p_sched.add_argument("--output", "-o", default="./magnetar_out", help="Output root URI/directory for compiled workflow.")
    p_sched.add_argument("--target-minutes", type=float, default=60.0, help="Target end-to-end wall-clock minutes (default: 60).")
    p_sched.add_argument("--max-machines", type=int, default=12, help="Maximum concurrent worker machines allowed (default: 12).")
    p_sched.add_argument("--budget-usd", type=float, default=200.0, help="Budget ceiling in USD (default: 200).")
    p_sched.add_argument("--gcp-project", default=None, help="Optional GCP project ID to plan against live GCE catalog.")
    p_sched.add_argument("--gcp-zone", default="us-east1-b", help="Primary GCE zone when --gcp-project is set.")
    p_sched.add_argument("--gcp-subnet", default="default", help="VPC subnet when --gcp-project is set.")
    p_sched.add_argument("--local-host", action="store_true", help="Auto-probe and schedule against the current local machine.")
    p_sched.add_argument("--force-gpu", action="append", default=None, metavar="STAGE", help="Force stage ID/glob to GPU (repeatable).")
    p_sched.add_argument("--force-cpu", action="append", default=None, metavar="STAGE", help="Force stage ID/glob to CPU (repeatable).")
    p_sched.add_argument("--shard-verified", action="store_true", help="Enable verified disjoint genomic sharding + gather on supported stages.")
    p_sched.add_argument("--emit-driver", action="store_true", help="Emit workflow_spec.json and runnable runplz driver directly from the resolved schedule into --out-dir.")
    p_sched.add_argument("--out-dir", default=None, help="Optional directory to write schedule_plan.json, decisions.jsonl (and driver when --emit-driver is set).")
    p_sched.add_argument("--json", dest="output_json", action="store_true", help="Emit machine-readable schedule plan JSON.")

    # report (comprehensive end-of-run report covering machines, tool choices, timings, and data processed)
    p_rep = sub.add_parser(
        "report",
        help="Generate an end-of-run execution report (machines, tool choices, timings, and data processed).",
    )
    p_rep.add_argument("run_dir", help="Run directory containing workflow_spec.json, events.jsonl, and decisions.jsonl.")
    p_rep.add_argument("--format", dest="report_format", choices=("md", "json", "html", "all"), default="md", help="Report format (default: md).")
    p_rep.add_argument("--out-dir", default=None, help="Directory to write run_report.{json,md,html} (required for --format all, optional otherwise).")
    p_rep.add_argument("--target-minutes", type=float, default=60.0, help="Target wall-clock SLA in minutes (default: 60).")
    p_rep.add_argument("--json", dest="output_json", action="store_true", help="Emit structured JSON report.")

    # smoke-test (offline zero-cloud-spend validation harness for streaming, sharding, barriers & fallback)
    p_smoke = sub.add_parser(
        "smoke-test",
        help="Run the offline reproducible mini-dataset smoke harness (streaming prefetch, shard reconciliation, commit barriers, staged fallback).",
    )
    p_smoke.add_argument("--work-dir", default=None, help="Optional directory to keep synthetic smoke artifacts.")
    p_smoke.add_argument("--output", "-o", default=None, help="Optional path to write structured benchmark summary JSON.")
    p_smoke.add_argument("--num-shards", type=int, default=4, help="Number of padded genomic shards to exercise (default: 4).")
    p_smoke.add_argument("--padding-bp", type=int, default=250, help="Genomic boundary padding in bp (default: 250).")
    p_smoke.add_argument("--read-pairs", type=int, default=200, help="Synthetic paired FASTQ read pairs (default: 200).")
    p_smoke.add_argument("--seed", type=int, default=42, help="Deterministic random seed (default: 42).")
    p_smoke.add_argument("--json", dest="output_json", action="store_true", help="Emit JSON benchmark summary.")

    p_srep = sub.add_parser(
        "sample-report",
        help="Build a self-contained zero-JS HTML/SVG + YAML 'Make Sense of the Sample' Report.",
    )
    p_srep.add_argument("--patient", required=True, help="Patient / sample identifier.")
    p_srep.add_argument("--specimen", default=None, help="Optional specimen identifier.")
    p_srep.add_argument("--genome-build", default="GRCh38", help="Reference genome build (default: GRCh38).")
    p_srep.add_argument("--cancer-type", default=None, help="Optional cancer type label (e.g. SKCM).")
    p_srep.add_argument("--align-scan-json", default=None, help="Optional align_profile_scan JSON report.")
    p_srep.add_argument("--tumor-profile-json", default=None, help="Optional UnifiedTumorProfile JSON summary.")
    p_srep.add_argument("--somatic-vcf", default=None, help="Optional somatic VCF(.gz) for TMB/VAF/signatures.")
    p_srep.add_argument("--reference-fasta", default=None, help="Optional reference FASTA(.fai) for COSMIC SBS96 signatures.")
    p_srep.add_argument("--run-dir", default=None, help="Optional magnetar run directory for execution/I/O provenance.")
    p_srep.add_argument("--output-dir", "-o", required=True, help="Directory to write sample_report.html and sample_report.yaml.")
    p_srep.add_argument("--json", dest="output_json", action="store_true", help="Print JSON summary to stdout.")

    p_route = sub.add_parser(
        "route-check",
        help="Validate a downstream bioinformatics consumer's read-subset safety contract (#105).",
    )
    p_route.add_argument("--consumer", required=True, choices=sorted(CONSUMER_SUBSET_CONTRACTS), help="Downstream tool/consumer name.")
    p_route.add_argument("--input-kind", required=True, choices=list(VALID_INPUT_KINDS), help="Read subset input kind.")
    p_route.add_argument("--no-spanning-reads", action="store_true", help="Mark input as lacking reference/spanning reads (blocked by contract).")
    p_route.add_argument("--post-hiphase", action="store_true", help="Confirm input is post-HiPhase haplotagged (HP/PS tags intact).")
    p_route.add_argument("--pad-bp", type=int, default=0, help="Window padding in bp around target loci.")
    p_route.add_argument("--global-stats", default=None, help="Path to global_stats.json computed on 100%% of reads.")
    p_route.add_argument("--global-tpm", default=None, help="Path to whole-transcriptome expression.tsv computed on 100%% of RNA reads.")
    p_route.add_argument("--json", dest="output_json", action="store_true", help="Emit JSON result.")

    p_rnasub = sub.add_parser(
        "rna-subset",
        help="Emit an opt-in semantics-preserving antigen-locus RNA subset BAM/CRAM for isovar & Vaxrank (#106).",
    )
    p_rnasub.add_argument("--rna-bam", required=True, help="Full aligned RNA BAM or CRAM path.")
    p_rnasub.add_argument("--expression-tsv", required=True, help="Global whole-transcriptome expression.tsv computed from 100%% of RNA reads.")
    p_rnasub.add_argument("--output", "-o", required=True, help="Output indexed subset BAM (.bam) or CRAM v3.1 (.cram) path.")
    p_rnasub.add_argument("--somatic-vcf", default=None, help="Somatic SNV/indel VCF(.gz).")
    p_rnasub.add_argument("--sv-vcf", default=None, help="Somatic SV/BND VCF(.gz).")
    p_rnasub.add_argument("--fusions", default=None, help="RNA fusions BEDPE/BED (pbfusion) or TSV (arriba).")
    p_rnasub.add_argument("--annotation-gtf", default=None, help="Gene annotation GTF(.gz) to expand mutated/fusion genes to full gene spans.")
    p_rnasub.add_argument("--reference-fasta", default=None, help="Reference FASTA (required for CRAM input or CRAM v3.1 output).")
    p_rnasub.add_argument("--global-stats", default=None, help="Optional global_stats.json (computed via samtools idxstats if omitted).")
    p_rnasub.add_argument("--receipt-out", default=None, help="Optional ReadPartitionReceipt JSON output path.")
    p_rnasub.add_argument("--regions-bed-out", default=None, help="Optional merged target intervals BED output path.")
    p_rnasub.add_argument("--patient", default="patient", help="Patient/sample identifier (default: patient).")
    p_rnasub.add_argument("--genome-build", default="GRCh38", help="Reference genome build (default: GRCh38).")
    p_rnasub.add_argument("--somatic-pad-bp", type=int, default=500, help="Padding around somatic SNVs/indels in bp (default: 500).")
    p_rnasub.add_argument("--sv-fusion-pad-bp", type=int, default=5000, help="Padding around SV/fusion partner breakends in bp (default: 5000).")
    p_rnasub.add_argument("--threads", type=int, default=4, help="samtools compression/sorting threads (default: 4).")
    p_rnasub.add_argument("--json", dest="output_json", action="store_true", help="Emit structured JSON summary.")
    p_cloud = sub.add_parser(
        "cloud",
        help="Run or launch the multi-wave PacBio/WGS/RNA cloud pipeline via runplz (`cloud run` | `cloud launch`).",
    )
    p_cloud.add_argument(
        "cloud_command",
        choices=("run", "launch"),
        help="'run' executes/plans locally or on a GCE controller; 'launch' provisions a self-terminating GCE controller VM.",
    )
    p_cloud.add_argument("cloud_args", nargs=argparse.REMAINDER, help="Arguments forwarded to `magnetar cloud run|launch`.")
    return parser


def _show_tool_targets(workflow: str | None, output_json: bool) -> int:
    rows: list[dict[str, Any]]
    if workflow is not None:
        try:
            rows = load_workflow_spec(workflow).tool_report()
        except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
            print(f"magnetar tools: cannot read workflow: {exc}", file=sys.stderr)
            return 2
    else:
        rows = [
            {"tool": name, "container_image": image, "target_version": tool_target(name, image).target_version}
            for name, image in sorted(TOOL_CONTAINER_IMAGES.items())
        ]
    if output_json:
        print(json.dumps(rows, indent=2))
    else:
        print("Workflow targets (installed versions unverified)")
        for row in rows:
            label = f"{row['stage_id']} / " if "stage_id" in row else ""
            print(f"{label}{row['tool']}  {row['target_version'] or 'unknown'}  {row['container_image']}")
            if "stage_id" in row:
                template = row["shell"] or shlex.join(row["command_template"]) or "(no command)"
                print("    " + template.replace("\n", "\n    "))
                if row["params"]:
                    print(f"    params = {json.dumps(row['params'], sort_keys=True)}")
                if row["scatter_by"]:
                    print(f"    {row['scatter_by']} = {json.dumps(row['scatter_items'])}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if len(raw_argv) >= 2 and raw_argv[0] == "cloud" and raw_argv[1] in ("run", "launch"):
        if raw_argv[1] == "run":
            from .cloud_pipeline import runner as cloud_runner

            cloud_runner.main(raw_argv[2:])
            return 0
        from .cloud_pipeline import remote as cloud_remote

        return int(cloud_remote.main(raw_argv[2:]))

    parser = build_parser()
    try:
        argcomplete_mod = importlib.import_module("argcomplete")
        argcomplete_mod.autocomplete(parser)
    except ImportError:
        pass

    args = parser.parse_args(argv)
    if not args.command:
        parser.print_help()
        return 0

    if args.command == "inventory":
        from .providers import inspect_sites

        try:
            config = json.loads(args.sites.read_text())
            if args.workflow:
                from .matching import match_workflow

                if not isinstance(config, dict) or set(config) - {"home", "sites", "stages"}:
                    raise ValueError("Expected home, sites and optional stage policies")
                spec = load_workflow_spec(args.workflow / "workflow_spec.json")
                catalogs = inspect_sites(config["sites"])
                matches = match_workflow(spec, catalogs, home=config["home"], stages=config.get("stages"))
                print(json.dumps({"catalogs": catalogs, "stages": matches}, indent=2))
            else:
                print(json.dumps(inspect_sites(config), indent=2))
            return 0
        except (OSError, RuntimeError, ValueError, KeyError, TypeError, ImportError) as exc:
            print(f"magnetar inventory: {exc}", file=sys.stderr)
            return 2

    if args.command == "cleanup":
        from .expiry import expire

        try:
            report = expire(args.directory, holds=args.hold, confirm=args.confirm)
            print(json.dumps(report, indent=2))
            return 1 if any(row["status"] == "incomplete" for row in report) else 0
        except (OSError, RuntimeError, ValueError, KeyError, TypeError, ImportError) as exc:
            print(f"magnetar cleanup: {exc}", file=sys.stderr)
            return 2

    if args.command in ("status", "estimate"):
        from .operations import inspect_workflow

        try:
            return inspect_workflow(args)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            print(f"magnetar {args.command}: {exc}", file=sys.stderr)
            return 2
        except KeyboardInterrupt:
            return 130

    if args.command == "tools":
        if args.execution:
            from .execution import ACCESS_BY_TOOL, stage_policy, tool_policy

            if args.versions:
                parser.error("--execution can be combined with --workflow instead of --versions")
            try:
                if args.workflow:
                    rows = [stage_policy(s) for s in load_workflow_spec(args.workflow).stages]
                else:
                    rows = [tool_policy(name) for name in sorted(ACCESS_BY_TOOL)]
            except (OSError, ValueError, TypeError, KeyError) as exc:
                print(f"magnetar tools: cannot inspect execution: {exc}", file=sys.stderr)
                return 2
            if args.output_json:
                print(json.dumps(rows, indent=2))
            else:
                for row in rows:
                    name = row.get("stage_id", row["tool"])
                    print(f"{name:<35} {row['profile']:<14} {row['read_access']}")
                    if "resources" in row:
                        res = row["resources"]
                        print(f"  {res['min_cpu']} CPUs ({row['cpu_binding']}), {row['requested_gpus']} GPUs, "
                              f"{res['min_memory_gb']} GB RAM, {row['scatter_tasks']} task(s)")
                        for message in row["warnings"]:
                            print(f"  Warning: {message}")
            return 0
        if args.versions or args.workflow is not None:
            return _show_tool_targets(args.workflow, args.output_json)
        if args.output_json:
            print(json.dumps([t.to_dict() for t in list_tools()], indent=2))
        else:
            print("Curated optional magnetar tools (CPU-only by default):\n")
            for spec in list_tools():
                tag = "auto" if spec.default_in_auto else "opt-in"
                print(f"  {spec.name:<18s} [{tag:<6s} | {spec.species_support:<13s} | ~{spec.recommended_ram_gb:>2d}G] -> {', '.join(spec.produces)}")
                print(f"                     {spec.display_name}: {spec.summary}")
        return 0

    if args.command == "presets":
        if args.output_json:
            print(json.dumps([p.to_dict() for p in list_presets()], indent=2))
        else:
            print("Curated magnetar presets (CPU-only):\n")
            for p in list_presets():
                tools_s = ", ".join(p.tools) if p.tools else "(inferred from inputs)"
                print(f"  {p.name:<18s} (~{p.recommended_ram_gb:>2d}G)  {p.summary}")
                print(f"                     tools: {tools_s}")
        return 0

    if args.command == "doctor":
        try:
            report = run_doctor(preset=args.preset, tools=args.tools, backend=args.backend)
        except ValueError as exc:
            print(f"magnetar: error: {exc}", file=sys.stderr)
            raise SystemExit(2) from exc
        if args.output_json:
            print(json.dumps(report.to_dict(), indent=2))
        else:
            status_tag = "READY" if report.ready else "NEEDS SETUP"
            print(f"magnetar doctor [{status_tag}] (Python {report.python_version}, backend={report.backend}):")
            print(f"  Tools checked: {', '.join(report.tools_checked)}")
            for item in report.checks:
                loc = f" ({item.resolved_path})" if item.resolved_path else ""
                print(f"  [{item.status:<10s}] {item.name:<28s} {item.detail}{loc}")
            print("  Optional Python integrations:")
            for item in report.optional_packages:
                print(f"  [{item.status:<10s}] {item.name:<28s} {item.detail}")
            for w in report.warnings:
                print(f"  Warning: {w}", file=sys.stderr)
        return 0

    if args.command == "intake":
        report = intake_from_sources(args.sources, sample=args.sample, pdf_password=args.pdf_password)
        if args.manifest_out:
            manifest = manifest_from_intake(report, patient_id=args.sample)
            save_patient_manifest(manifest, args.manifest_out)
        if args.output:
            from pathlib import Path

            out_p = Path(args.output)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
        if args.output_json:
            print(json.dumps(report.to_dict(), indent=2))
        else:
            print(f"Intake report for sample={report.sample} (vendors: {', '.join(report.vendor_hints) or 'generic'}):")
            for item in report.items:
                print(f"  [{item.confidence:<6s}] {item.role:<24s} <- {item.uri}")
            if report.unclassified:
                print(f"  Unclassified ({len(report.unclassified)}): {', '.join(report.unclassified[:5])}")
            for w in report.warnings:
                print(f"  Warning: {w}", file=sys.stderr)
        return 0

    if args.command == "assemble":
        assembled = assemble_vaxrank_inputs(
            args.output_dir,
            sample=args.sample,
            tumor_purity=args.tumor_purity,
            purity_aliquot_id=args.purity_aliquot_id,
            allow_rna_purity_proxy=args.allow_rna_purity_proxy,
            reference_fallback=args.reference_fallback,
            cancer_type=args.cancer_type,
            reconcile_multi_assay=args.reconcile_vcfs,
        )
        vaxrank_cmd: tuple[str, ...] | None = None
        vaxrank_rc: int | None = None
        if args.run_vaxrank:
            try:
                vaxrank_cmd = build_vaxrank_command(
                    assembled,
                    vaxrank_bin=args.vaxrank_bin,
                    output_dir=args.vaxrank_output_dir,
                    extra_args=args.vaxrank_arg or (),
                )
                proc = run_vaxrank(
                    assembled,
                    vaxrank_bin=args.vaxrank_bin,
                    output_dir=args.vaxrank_output_dir,
                    extra_args=args.vaxrank_arg or (),
                    check=True,
                )
                vaxrank_rc = proc.returncode
            except (ValueError, FileNotFoundError, RuntimeError) as exc:
                print(f"magnetar: error: {exc}", file=sys.stderr)
                raise SystemExit(2) from exc
        if args.output_json:
            payload = assembled.to_dict()
            if vaxrank_cmd is not None:
                payload["vaxrank_command"] = list(vaxrank_cmd)
                payload["vaxrank_returncode"] = vaxrank_rc
            print(json.dumps(payload, indent=2))
        else:
            print(f"Assembled Vaxrank inputs in {assembled.output_dir}:")
            if assembled.recommended_vaxrank_flags:
                print(f"  vaxrank {shlex.join(assembled.recommended_vaxrank_flags)}")
            if vaxrank_cmd is not None:
                print(f"  Executed Vaxrank (rc={vaxrank_rc}): {shlex.join(vaxrank_cmd)}")
            for w in assembled.warnings:
                print(f"  Warning: {w}", file=sys.stderr)
        return 0

    if args.command == "purity":
        if not args.purity_command:
            parser.parse_args(["purity", "--help"])
            return 0
        try:
            record = load_purity_evidence_record(args.record_path)
        except (OSError, ValueError, TypeError) as exc:
            print(f"magnetar: error: {exc}", file=sys.stderr)
            raise SystemExit(2) from exc

        if args.purity_command == "inspect":
            conflicts = detect_purity_conflicts(record.estimates)
            if args.output_json:
                payload = record.to_dict()
                payload["detected_conflicts"] = [c.to_dict() for c in conflicts]
                print(json.dumps(payload, indent=2))
            else:
                print(f"Purity evidence record ({record.schema}) for specimen={record.specimen_id}:")
                for est in record.estimates:
                    pt_s = f"{est.point_estimate:.3f}" if est.point_estimate is not None else "missing"
                    iv_s = (
                        f"[{est.uncertainty.lower:.3f}, {est.uncertainty.upper:.3f}] ({est.uncertainty.interval_type})"
                        if est.uncertainty.status == "interval"
                        and est.uncertainty.lower is not None
                        and est.uncertainty.upper is not None
                        else est.uncertainty.status
                    )
                    print(
                        f"  - {est.estimate_id}: assay={est.assay} aliquot={est.specimen.aliquot_id or '-'} "
                        f"fraction={est.specimen.fraction or '-'} quantity={est.quantity} "
                        f"value={pt_s} uncertainty={iv_s} qc={est.qc.status}"
                    )
                for c in conflicts:
                    print(f"  Conflict [{c.kind}]: {c.summary}")
            return 0

        if args.purity_command == "select":
            vafs = tuple(args.vaf) if args.vaf else (0.10, 0.25, 0.40)
            selection = select_purity_for_dna_ccf(
                record,
                target_aliquot_id=args.aliquot_id,
                target_fraction=args.fraction,
                target_timepoint=args.timepoint,
                target_region=args.region,
                allow_rna_proxy=args.allow_rna_proxy,
                rna_proxy_requested_reason=args.rna_proxy_reason,
                allow_unmatched_dna_aliquot=args.allow_unmatched_dna_aliquot,
                conflict_policy=args.conflict_policy,
                include_ccf_sensitivity=args.include_ccf_sensitivity,
                vafs=vafs,
            )
            if args.output_json:
                print(json.dumps(selection.to_dict(), indent=2))
            else:
                print(f"Purity selection for specimen={selection.specimen_id}: status={selection.status}")
                if selection.selected is not None and selection.selected_purity is not None:
                    print(
                        f"  Selected: {selection.selected.estimate_id} "
                        f"({selection.selected.quantity}={selection.selected_purity:.3f}, "
                        f"units={selection.selected.units}, modality={selection.vaxrank_purity_modality})"
                    )
                if selection.ccf_sensitivity is not None:
                    sens = selection.ccf_sensitivity
                    print(
                        f"  CCF sensitivity over purity [{sens.lower_purity:.3f}, {sens.upper_purity:.3f}] "
                        f"({sens.interval_type or sens.interval_source}, calibrated_ci={sens.is_calibrated_ci}):"
                    )
                    for prof in sens.profiles:
                        print(
                            f"    VAF={prof.vaf:.2f} -> CCF={prof.ccf_at_point:.3f} "
                            f"(range {prof.ccf_min:.3f}..{prof.ccf_max:.3f}, span={prof.ccf_span:.3f}, "
                            f"label_changes={prof.clonality_label_changes})"
                        )
                for w in selection.warnings:
                    print(f"  Warning: {w}", file=sys.stderr)
            return 0

    if args.command == "workflow":
        if not args.workflow_command:
            parser.parse_args(["workflow", "--help"])
            return 0
        if args.workflow_command == "build":
            from pathlib import Path

            from .submission import bind_external_inputs, submit_workflow, worker_workflow

            submission = None
            try:
                if not args.submit and (args.run_vaxrank or args.worker_lifetime_seconds is not None):
                    raise ValueError("Use --submit for execution options")
                if not args.run_vaxrank and (args.sample or args.no_reconcile):
                    raise ValueError("--sample and --no-reconcile require --run-vaxrank")
                if "://" in args.output:
                    raise ValueError("Workflow plans require a local output directory")
                manifest = load_patient_manifest(args.manifest)
                base_rt = load_runtime_profile(args.profile) if args.profile else BackendRuntimeConfig()
                rt = replace(
                    base_rt,
                    backend=args.backend or base_rt.backend,
                    scratch_root=args.scratch_root or base_rt.scratch_root,
                    max_workers=args.max_workers if args.max_workers is not None else base_rt.max_workers,
                    mirror=args.mirror if args.mirror is not None else base_rt.mirror,
                    slurm_partition=args.slurm_partition or base_rt.slurm_partition,
                    slurm_gpu_partition=args.slurm_gpu_partition or base_rt.slurm_gpu_partition,
                    slurm_host=args.slurm_host or base_rt.slurm_host,
                    slurm_runtime=args.slurm_runtime if args.slurm_runtime != "apptainer" else base_rt.slurm_runtime,
                    gcp_project=args.gcp_project or base_rt.gcp_project,
                    gcp_zone=args.gcp_zone or base_rt.gcp_zone,
                    modal_volume=args.modal_volume or base_rt.modal_volume,
                    shared_fs_root=args.shared_fs_root or base_rt.shared_fs_root,
                    use_gpu=bool(args.gpu or args.gpu_model) or base_rt.use_gpu,
                    gpu_model=args.gpu_model if args.gpu_model is not None else base_rt.gpu_model,
                    personal_normal_refine=bool(args.personal_normal_refine) or base_rt.personal_normal_refine,
                    pangenome_gfa=args.pangenome_gfa if args.pangenome_gfa is not None else base_rt.pangenome_gfa,
                )
                if args.preflight or args.submit:
                    pre_manifest = manifest.with_mirror(rt.mirror) if rt.mirror else manifest
                    pre_rep = run_preflight_checks(
                        pre_manifest, allow_realign=bool(args.allow_realign), strict=args.submit
                    )
                    manifest = pre_rep.resolved_manifest
                    if not pre_rep.ok:
                        for err in pre_rep.errors:
                            print(f"magnetar preflight ERROR [{err.code}]: {err.message}", file=sys.stderr)
                        return 2
                stage_accel_overrides: dict[str, str] = {}
                for pat in args.force_gpu or ():
                    stage_accel_overrides[str(pat)] = "gpu"
                for pat in args.force_cpu or ():
                    stage_accel_overrides[str(pat)] = "cpu"
                wf_spec = compile_manifest_to_workflow(
                    manifest,
                    output=str(Path(args.output).expanduser().resolve()),
                    run_name=args.run_name,
                    runtime=rt,
                    include_hifiasm_minisv=bool(args.hifiasm_minisv),
                    scrna_quantifier=args.scrna_quantifier,
                    vdj_caller=args.vdj_caller,
                    mirror="" if args.preflight or args.submit else args.mirror,
                    resolve_patterns=not (args.preflight or args.submit),
                    stage_acceleration=stage_accel_overrides or None,
                    allow_realign=bool(args.allow_realign),
                )
                if args.preflight or args.submit:
                    wf_spec.metadata["mirror"] = rt.mirror
                out_dir = Path(wf_spec.output_uri)
                if args.submit:
                    wf_spec = bind_external_inputs(worker_workflow(wf_spec))
                    out_dir.mkdir(parents=True, exist_ok=False)
                spec_path = save_workflow_spec(wf_spec, out_dir / "workflow_spec.json")
                script_path = out_dir / f"{wf_spec.name}.py"
                script_path.write_text(render_multicontainer_runplz_script(wf_spec), encoding="utf-8")
                script_path.chmod(0o755)
                if args.submit:
                    submission = submit_workflow(
                        wf_spec, script_path, manifest, lifetime=args.worker_lifetime_seconds,
                        rank=args.run_vaxrank, sample=args.sample, reconcile=not args.no_reconcile,
                    )
            except (OSError, ValueError, TypeError, ImportError, RuntimeError) as exc:
                print(f"magnetar: error: {exc}", file=sys.stderr)
                raise SystemExit(2) from exc

            if args.output_json:
                print(
                    json.dumps(
                        {
                            **({"run_id": wf_spec.metadata["run_id"]} if "run_id" in wf_spec.metadata else {}),
                            **({"submission": submission} if submission else {}),
                            "workflow_spec_path": str(spec_path),
                            "runplz_script_path": str(script_path),
                            "workflow": wf_spec.to_dict(),
                        },
                        indent=2,
                    )
                )
            else:
                print(wf_spec.render_summary())
                print(f"  Spec:   {spec_path}")
                print(f"  Script: {script_path}")
                if submission:
                    print(f"  Completed in {submission['elapsed_seconds']}s. See {script_path.parent / 'submission.json'}")
            return 0

    if args.command == "preflight":
        try:
            manifest = load_patient_manifest(args.manifest)
            if args.mirror:
                manifest = manifest.with_mirror(args.mirror)
            report = run_preflight_checks(manifest, allow_realign=bool(args.allow_realign), strict=args.strict)
            if args.resolve_out:
                save_patient_manifest(report.resolved_manifest, args.resolve_out)
        except (OSError, ValueError, TypeError, ImportError) as exc:
            print(f"magnetar: error: {exc}", file=sys.stderr)
            raise SystemExit(2) from exc

        if args.output_json:
            print(json.dumps(report.to_dict(), indent=2))
        else:
            print(report.render_markdown())
        return 0 if report.ok else 2

    if args.command == "consensus":
        from pathlib import Path

        def _parse_kv_entries(entries: Sequence[str] | None, flag_name: str) -> dict[str, Path]:
            out: dict[str, Path] = {}
            for raw in entries or ():
                if "=" not in raw:
                    raise ValueError(f"{flag_name} expects LABEL=PATH; got {raw!r}")
                label, path_s = raw.split("=", 1)
                out[label.strip()] = Path(path_s.strip())
            return out

        try:
            som_map = _parse_kv_entries(args.somatic, "--somatic")
            sv_map = _parse_kv_entries(args.sv, "--sv")
            if not som_map and not sv_map:
                raise ValueError("Pass at least one --somatic LABEL=PATH or --sv LABEL=PATH entry.")
            out_dir = Path(args.output_dir).expanduser().resolve()
            out_dir.mkdir(parents=True, exist_ok=True)
            payload: dict = {"sample": args.sample}
            if som_map:
                som_sum = reconcile_somatic_vcfs(
                    som_map,
                    out_dir / f"{args.sample}.consensus.somatic_snv_indel.vcf",
                    sample=args.sample,
                    pass_only=not args.include_filtered,
                    min_assays=args.min_assays,
                )
                payload["somatic"] = som_sum.to_dict()
            if sv_map:
                sv_sum = reconcile_sv_vcfs(
                    sv_map,
                    out_dir / f"{args.sample}.consensus.somatic_sv.vcf",
                    breakpoint_slop_bp=args.slop_bp,
                    pass_only=not args.include_filtered,
                    min_assays=args.min_assays,
                )
                payload["sv"] = sv_sum.to_dict()
            summary_path = out_dir / f"{args.sample}.consensus_summary.json"
            summary_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            payload["summary_path"] = str(summary_path)
        except (OSError, ValueError) as exc:
            print(f"magnetar: error: {exc}", file=sys.stderr)
            raise SystemExit(2) from exc

        if args.output_json:
            print(json.dumps(payload, indent=2))
        else:
            print(f"Cross-modality consensus outputs for {args.sample} in {out_dir}:")
            if "somatic" in payload:
                s = payload["somatic"]
                print(
                    f"  SNV/indel: {s['total_variants']} variants "
                    f"({s['multi_platform_variants']} multi-platform, {s['single_lr_variants']} LR-only) -> {s['out_vcf']}"
                )
            if "sv" in payload:
                v = payload["sv"]
                print(
                    f"  SV:        {v['total_events']} events "
                    f"({v['multi_platform_events']} multi-platform, {v['longread_anchored_events']} LR-anchored) -> {v['out_vcf']}"
                )
        return 0

    if args.command == "compare":
        from pathlib import Path

        try:
            report = compare_pipeline_runs(
                args.modern_dir,
                args.baseline_dir,
                modern_label=args.modern_label,
                baseline_label=args.baseline_label,
            )
            if args.output_md:
                md_p = Path(args.output_md).expanduser().resolve()
                md_p.parent.mkdir(parents=True, exist_ok=True)
                md_p.write_text(report.render_markdown(), encoding="utf-8")
        except (OSError, ValueError) as exc:
            print(f"magnetar: error: {exc}", file=sys.stderr)
            raise SystemExit(2) from exc

        if args.output_json:
            print(json.dumps(report.to_dict(), indent=2))
        else:
            print(report.render_markdown())
        return 0

    if args.command == "sleuth":
        from pathlib import Path

        def _parse_kv(entries: Sequence[str] | None, flag_name: str) -> dict[str, Path]:
            out: dict[str, Path] = {}
            for raw in entries or ():
                if "=" not in raw:
                    raise ValueError(f"{flag_name} expects LABEL=PATH; got {raw!r}")
                lbl, pth = raw.split("=", 1)
                out[lbl.strip()] = Path(pth.strip())
            return out

        try:
            germ_map = _parse_kv(args.germline, "--germline")
            som_map = _parse_kv(args.somatic, "--somatic")
            site_map = _parse_kv(args.site, "--site")
            report = run_holistic_sleuth(
                sample=args.sample,
                annotated_cancer_type=args.cancer_type,
                specimen_type=args.specimen_type,
                germline_vcfs=germ_map or None,
                assay_somatic_vcfs=som_map or None,
                site_vcfs=site_map or None,
                gene_expression_tsv=args.gene_expression,
                trufflepig_path=args.trufflepig,
                output_dir=args.output_dir,
            )
        except (OSError, ValueError) as exc:
            print(f"magnetar: error: {exc}", file=sys.stderr)
            raise SystemExit(2) from exc

        if args.output_json:
            print(json.dumps(report.to_dict(), indent=2))
        else:
            print(report.render_markdown())
        return 0

    if args.command == "benchmark":
        from pathlib import Path

        try:
            bm = benchmark_against_truth(
                args.called_vcf,
                args.truth_vcf,
                truth_regions_bed=args.regions_bed,
                is_sv=bool(args.sv),
                slop_bp=args.slop_bp,
                label=args.label,
            )
            if args.output_md:
                md_p = Path(args.output_md).expanduser().resolve()
                md_p.parent.mkdir(parents=True, exist_ok=True)
                md_p.write_text(bm.render_markdown(), encoding="utf-8")
        except (OSError, ValueError) as exc:
            print(f"magnetar: error: {exc}", file=sys.stderr)
            raise SystemExit(2) from exc

        if args.output_json:
            print(json.dumps(bm.to_dict(), indent=2))
        else:
            print(bm.render_markdown())
        return 0

    if args.command == "schedule":
        try:
            manifest = load_patient_manifest(args.manifest)
            accel_map: dict[str, str] = {}
            for pat in args.force_gpu or ():
                accel_map[str(pat)] = "gpu"
            for pat in args.force_cpu or ():
                accel_map[str(pat)] = "cpu"
            wf = compile_manifest_to_workflow(
                manifest,
                output=args.output,
                runtime=BackendRuntimeConfig(
                    backend="gcp" if args.gcp_project else ("local" if args.local_host else "slurm"),
                    use_gpu=not args.local_host,
                    gcp_project=args.gcp_project,
                    gcp_zone=args.gcp_zone if args.gcp_project else None,
                    stage_acceleration=accel_map,
                ),
                resolve_patterns=False,
            )
            sites = ()
            if args.gcp_project:
                region = "-".join(str(args.gcp_zone).split("-")[:2])
                sites = (GcpSite(project=args.gcp_project, region=region, zones=(args.gcp_zone,), subnet=args.gcp_subnet),)
            host_hw = detect_host_hardware() if args.local_host else None
            policy = SchedulerPolicy(
                target_wall_clock_s=float(args.target_minutes) * 60.0,
                max_concurrent_machines=int(args.max_machines),
                budget_limit_usd=float(args.budget_usd),
                sites=sites,
                host_hardware=host_hw,
                stage_acceleration=accel_map,
                auto_shard_verified_stages=bool(args.shard_verified),
            )
            plan = plan_autonomous_schedule(wf, policy)
            emitted: dict[str, Path] = {}
            if args.emit_driver:
                target_dir = args.out_dir or args.output
                emitted = emit_scheduled_workflow(plan, target_dir)
            elif args.out_dir:
                plan.write_artifacts(args.out_dir)
            payload = plan.to_dict()
            if emitted:
                payload["emitted_artifacts"] = {k: str(v) for k, v in emitted.items()}
        except (OSError, ValueError, TypeError) as exc:
            print(f"magnetar schedule: error: {exc}", file=sys.stderr)
            return 2
        if args.output_json:
            print(json.dumps(payload, indent=2, sort_keys=True))
        else:
            s = payload["summary"]
            scope_lbl = "complete scope" if s["scope_complete"] else "planned stages only"
            print(
                f"Magnetar Autonomous Schedule ({plan.run_id}): "
                f"{scope_lbl}, est={s['estimated_wall_clock_s'] / 60.0:.1f}m / {s['target_wall_clock_s'] / 60.0:.0f}m target "
                f"({s['verdict']}), "
                f"peak={s['peak_concurrent_machines']} machines, "
                f"cost=${s['estimated_total_usd']:.2f} / ${s['budget_limit_usd']:.2f} budget"
            )
            for dec in plan.stage_decisions:
                gpu_lbl = f"{dec.gpu_count}x{dec.gpu}" if dec.gpu else "CPU"
                print(
                    f"  W{dec.wave_index} {dec.stage_id:<26s} {dec.selected_tool:<14s} "
                    f"[{dec.accelerator_mode}/{dec.acceleration_policy}] "
                    f"{dec.machine_count}x {dec.machine_type} ({gpu_lbl}) "
                    f"~{dec.estimated_duration_s / 60.0:.1f}m ${dec.estimated_cost_usd:.2f}"
                )
            if plan.normalization_actions:
                print("Normalization / comparability notes:")
                for n in plan.normalization_actions:
                    print(f"  - {n.stage_id} ({n.selected_tool}): {n.postprocess_notes}")
        return 0

    if args.command == "report":
        try:
            target_s = float(args.target_minutes) * 60.0
            if args.report_format == "all" or args.out_dir:
                written = write_run_report(
                    args.run_dir,
                    output_dir=args.out_dir or args.run_dir,
                    target_wall_clock_s=target_s,
                )
                if args.output_json:
                    print(json.dumps({k: str(v) for k, v in written.items()}, indent=2, sort_keys=True))
                else:
                    for k, p in written.items():
                        print(f"  {k:<8s}: {p}")
            else:
                rep = build_run_report(args.run_dir, target_wall_clock_s=target_s)
                if args.output_json or args.report_format == "json":
                    print(json.dumps(rep, indent=2, sort_keys=True))
                elif args.report_format == "html":
                    print(render_run_report_html(rep))
                else:
                    print(render_run_report_markdown(rep))
        except (OSError, ValueError, TypeError) as exc:
            print(f"magnetar report: error: {exc}", file=sys.stderr)
            return 2
        return 0

    if args.command == "route-check":
        try:
            contract = validate_consumer_subset_input(
                args.consumer,
                input_kind=args.input_kind,
                includes_spanning_reads=not args.no_spanning_reads,
                post_hiphase=bool(args.post_hiphase),
                global_stats=args.global_stats,
                pad_bp=args.pad_bp,
                global_tpm_path=args.global_tpm,
            )
        except (SubsetContractViolation, KeyError, ValueError) as exc:
            if args.output_json:
                print(json.dumps({"ok": False, "consumer": args.consumer, "error": str(exc)}, indent=2))
            else:
                print(f"magnetar route-check: VIOLATION: {exc}", file=sys.stderr)
            return 2
        if args.output_json:
            print(json.dumps({"ok": True, "contract": contract.to_dict()}, indent=2))
        else:
            print(f"OK: {contract.consumer} accepts {args.input_kind} ({contract.rationale})")
        return 0

    if args.command == "rna-subset":
        try:
            gstats: Any = (
                args.global_stats
                if args.global_stats
                else compute_global_alignment_stats(
                    args.rna_bam,
                    sample_id=args.patient,
                    reference_fasta=args.reference_fasta,
                )
            )
            out_fmt = "cram" if str(args.output).endswith(".cram") else "bam"
            pol = RnaSubsetPolicy(
                somatic_pad_bp=args.somatic_pad_bp,
                sv_fusion_pad_bp=args.sv_fusion_pad_bp,
                genome_build=args.genome_build,
                out_format=out_fmt,
            )
            res = build_antigen_locus_rna_subset(
                args.rna_bam,
                args.output,
                expression_tsv=args.expression_tsv,
                global_stats=gstats,
                policy=pol,
                somatic_vcf=args.somatic_vcf,
                sv_vcf=args.sv_vcf,
                fusions_path=args.fusions,
                annotation_gtf=args.annotation_gtf,
                reference_fasta=args.reference_fasta,
                threads=args.threads,
                patient_id=args.patient,
                receipt_out=args.receipt_out,
                regions_bed_out=args.regions_bed_out,
            )
        except (OSError, ValueError, RuntimeError, SubsetContractViolation) as exc:
            print(f"magnetar rna-subset: error: {exc}", file=sys.stderr)
            return 2
        if args.output_json:
            print(json.dumps(res.to_dict(), indent=2))
        else:
            print(
                f"RNA antigen subset written to {res.artifact.path}: "
                f"{res.total_retained_reads}/{res.total_input_reads} reads ({res.retention_fraction:.2%}), "
                f"global expression={res.expression_tsv} ({res.expression_sha256[:19]}...)"
            )
        return 0

    if args.command == "sample-report":
        from pathlib import Path

        from .align_scanner import parse_align_scan_json
        from .tumor_profiler import CopyNumberSegment

        try:
            scan = parse_align_scan_json(args.align_scan_json) if args.align_scan_json else None
            prof_doc = json.loads(Path(args.tumor_profile_json).read_text(encoding="utf-8")) if args.tumor_profile_json else None
            vqc = None
            sigs = None
            if args.somatic_vcf:
                callable_bp = scan.callable_bp_10x if (scan and scan.callable_bp_10x > 0) else 2_800_000_000
                vqc = compute_variant_qc_and_tmb(args.somatic_vcf, callable_genome_bp=callable_bp)
                if args.reference_fasta:
                    c96, _n, uv_dbs = extract_sbs96_spectrum_from_vcf(args.somatic_vcf, args.reference_fasta)
                    sigs = decompose_mutational_signatures(c96, uv_dbs1_count=uv_dbs)
            hrd = None
            raw_segs = (prof_doc or {}).get("cn_segments") or []
            if raw_segs:
                hrd = compute_hrd_scar_scores([CopyNumberSegment(**s) for s in raw_segs])
            run_rep = build_run_report(args.run_dir) if args.run_dir else None
            sample_rep = build_sample_report(
                patient_id=args.patient,
                specimen_id=args.specimen,
                genome_build=args.genome_build,
                cancer_type=args.cancer_type,
                alignment_scan=scan,
                tumor_profile=prof_doc,
                cn_segments=raw_segs,
                variant_qc=vqc,
                signatures=sigs,
                hrd=hrd,
                run_report=run_rep,
            )
            written = write_sample_report(sample_rep, args.output_dir)
            if args.output_json:
                print(json.dumps({k: str(v) for k, v in written.items()}, indent=2))
            else:
                print(f"Sample report written: {written['html']} ({written['yaml']})")
            return 0
        except (OSError, ValueError, TypeError, KeyError) as exc:
            print(f"magnetar sample-report: error: {exc}", file=sys.stderr)
            return 2

    if args.command == "smoke-test":
        try:
            report = run_smoke_validation(
                work_dir=args.work_dir,
                seed=args.seed,
                num_shards=args.num_shards,
                padding_bp=args.padding_bp,
                read_pairs=args.read_pairs,
                output_json=args.output,
            )
        except (OSError, ValueError, RuntimeError) as exc:
            print(f"magnetar: error: {exc}", file=sys.stderr)
            raise SystemExit(2) from exc
        if args.output_json:
            print(json.dumps(report.to_dict(), indent=2))
        else:
            print(report.render_markdown())
        return 0 if report.ok else 1

    if args.command in ("finalize", "postprocess"):
        alleles_t = tuple(tok.strip() for tok in (args.mhc_alleles or "").split(",") if tok.strip())
        try:
            if (args.specimen_id or args.site or args.timepoint) and not args.manifest:
                raise ValueError("Specimen selection requires --manifest")
            selected_manifest = load_patient_manifest(args.manifest).select_specimen(
                specimen_id=args.specimen_id, site=args.site, timepoint=args.timepoint,
            ) if args.manifest else None
            res = run_postprocess_pipeline(
                args.output_dir,
                sample=args.sample,
                manifest=selected_manifest,
                cancer_type=args.cancer_type,
                specimen_type=args.specimen_type,
                mhc_alleles=alleles_t,
                tumor_purity=args.tumor_purity,
                suspected_purity=args.suspected_purity,
                suspected_cancer_type=args.suspected_cancer_type,
                allow_rna_purity_proxy=bool(args.allow_rna_purity_proxy),
                reconcile_vcfs=bool(args.reconcile_vcfs),
                run_sleuth=bool(args.run_sleuth),
                execute_vaxrank=bool(args.run_vaxrank),
                design_vaccine=bool(args.design_vaccine),
                vaxrank_bin=args.vaxrank_bin,
                vaxrank_output_dir=args.vaxrank_output_dir,
                vaxrank_extra_args=args.vaxrank_arg or (),
                mhc_predictor=args.mhc_predictor,
            )
        except (OSError, ValueError, FileNotFoundError, RuntimeError) as exc:
            print(f"magnetar: error: {exc}", file=sys.stderr)
            raise SystemExit(2) from exc
        if args.output_json:
            print(json.dumps(res.to_dict(), indent=2))
        else:
            print(f"magnetar finalize for {res.sample} -> {res.output_dir}")
            if res.sleuth_verdict:
                print(f"  Sleuth QC: {res.sleuth_verdict} ({res.sleuth_md_path})")
            for b_key, b_path in res.benchmark_reports.items():
                print(f"  Benchmark ({b_key}): {b_path}")
            if res.vaxrank_command:
                print(f"  Vaxrank ({'executed' if res.vaxrank_executed else 'ready'}): {shlex.join(res.vaxrank_command)}")
            print(f"  Summary: {res.summary_path}")
        return 0

    if args.command == "run":
        if (args.specimen_id or args.site or args.timepoint) and not args.manifest:
            parser.error("Specimen selection requires --manifest")
        merged_kwargs: dict = {}
        if args.manifest:
            try:
                patient_manifest = load_patient_manifest(args.manifest)
                if args.mirror:
                    patient_manifest = patient_manifest.with_mirror(args.mirror)
                patient_manifest = patient_manifest.select_specimen(
                    specimen_id=args.specimen_id, site=args.site, timepoint=args.timepoint,
                )
                if not args.dry_run:
                    checks = run_preflight_checks(patient_manifest, allow_realign=bool(args.allow_realign))
                    if checks.errors:
                        raise ValueError(checks.render_markdown())
                elif any(a.realign for a in patient_manifest.assays) and not args.allow_realign:
                    raise ValueError(
                        "Manifest requests realignment of existing aligned BAM/CRAM (`realign: true`). "
                        "Pass `--allow-realign` to explicitly authorize realignment."
                    )
                projected = patient_manifest.to_pipeline_inputs(
                    dna_modality=args.dna_modality,
                    rna_modality=args.rna_modality,
                )
            except (OSError, ValueError, TypeError, ImportError) as exc:
                print(f"magnetar: error: {exc}", file=sys.stderr)
                raise SystemExit(2) from exc
            merged_kwargs.update(projected.to_dict())
            merged_kwargs["existing_mhc_alleles"] = tuple(merged_kwargs.get("existing_mhc_alleles") or ())
            for tuple_key in (
                "tumor_dna_fastq_1_lanes",
                "tumor_dna_fastq_2_lanes",
                "normal_dna_fastq_1_lanes",
                "normal_dna_fastq_2_lanes",
                "rna_fastq_1_lanes",
                "rna_fastq_2_lanes",
                "projection_notes",
                "mutect2_chromosomes",
            ):
                if tuple_key in merged_kwargs and isinstance(merged_kwargs[tuple_key], list):
                    merged_kwargs[tuple_key] = tuple(merged_kwargs[tuple_key])
        if args.intake:
            intake_report = intake_from_sources(args.intake, sample=args.sample, pdf_password=args.pdf_password)
            merged_kwargs.update(intake_report.slots_dict())

        explicit_fields = (
            "sample", "tumor_dna_fastq_1", "tumor_dna_fastq_2",
            "normal_dna_fastq_1", "normal_dna_fastq_2", "tumor_dna_bam", "normal_dna_bam",
            "rna_fastq_1", "rna_fastq_2", "rna_sra_url", "rna_bam", "reference_fasta",
            "transcriptome_fasta", "annotation_gtf", "star_index", "snp_panel_vcf", "fingerprint_panel_vcf",
            "minimap2_preset", "gpu_type", "deepsomatic_model", "clairs_platform", "cancer_type", "existing_vcf", "existing_sv_vcf", "existing_germline_vcf",
            "existing_rna_bam", "existing_fusions", "existing_mhc_status",
            "existing_gene_expression", "existing_clonality_input",
            "existing_cn_segments", "existing_purity_evidence",
            "tumor_purity", "purity_aliquot_id", "suspected_purity", "suspected_cancer_type",
            "scrna_chemistry", "simpleaf_index", "barcode_whitelist", "kinnex_adapters", "isoseq_primers",
            "vdj_fastq_1", "vdj_fastq_2", "vdj_dir", "gex_dir", "vdj_reference", "tcrsift_context",
        )
        for field_name in explicit_fields:
            val = getattr(args, field_name)
            if val is not None:
                merged_kwargs[field_name] = val
        if not args.manifest:
            merged_kwargs["species"] = args.species
            merged_kwargs["genome_build"] = args.genome_build
        elif args.species != "human":
            merged_kwargs["species"] = args.species
        if args.manifest and args.genome_build != "GRCh38":
            merged_kwargs["genome_build"] = args.genome_build
        if args.long_reads:
            merged_kwargs["long_reads"] = True
        if args.no_stream:
            merged_kwargs["stream_inputs"] = False
        if args.use_gpu:
            merged_kwargs["use_gpu"] = True
        if args.mutect2_chromosomes:
            merged_kwargs["mutect2_chromosomes"] = tuple(
                tok.strip() for tok in args.mutect2_chromosomes.split(",") if tok.strip()
            )
        if args.allow_rna_purity_proxy:
            merged_kwargs["allow_rna_purity_proxy"] = True
        if args.existing_mhc_alleles:
            merged_kwargs["existing_mhc_alleles"] = tuple(
                tok.strip() for tok in args.existing_mhc_alleles.split(",") if tok.strip()
            )
        merged_kwargs.setdefault("sample", "patient")

        skip_tools = tuple(tok.strip() for tok in (args.skip_tools or "").split(",") if tok.strip())
        try:
            inputs = PipelineInputs(**merged_kwargs)
            plan = build_plan(
                inputs,
                output=args.output,
                preset=args.preset,
                tools=args.tools,
                skip_tools=skip_tools,
                backend=args.backend,
                high_mem=not args.no_high_mem,
                max_runtime_seconds=args.max_runtime_seconds,
                local_staging_dir=args.staging_dir,
                run_name=args.run_name,
                worker_image=args.worker_image,
            )
            result = run_pipeline(
                plan,
                execute=not args.dry_run,
                runplz_bin=args.runplz_bin,
                resume=not args.force,
                fail_fast=args.fail_fast,
                execute_vaxrank=args.run_vaxrank,
                design_vaccine=bool(args.design_vaccine),
                vaxrank_bin=args.vaxrank_bin,
                vaxrank_output_dir=args.vaxrank_output_dir,
                vaxrank_extra_args=args.vaxrank_arg or (),
            )
        except (ValueError, FileNotFoundError, RuntimeError) as exc:
            print(f"magnetar: error: {exc}", file=sys.stderr)
            raise SystemExit(2) from exc

        if args.output_json:
            print(json.dumps(result.to_dict(), indent=2))
        else:
            rt_label = f"GPU={plan.gpu_type}" if plan.runtime_profile == "gpu" else "CPU-only"
            print(f"magnetar ({plan.preset}) for {plan.inputs.sample} -> {plan.output.raw} [{plan.backend}, {rt_label}, ~{plan.recommended_ram_gb}G]:")
            if plan.run_id:
                print(f"  Run ID:  {plan.run_id}")
            if plan.missing_resources:
                print("  Required before running " + ", ".join(plan.missing_resources))
            for note in plan.notes:
                print(f"  {note}")
            for st in plan.stages:
                print(f"  - {st.tool:<18s} ({st.display_name}): {st.reason}")
            print(f"  Plan:    {result.plan_path}")
            print(f"  Script:  {result.script_path}")
            print(f"  Command: {shlex.join(result.command)}")
        return 0

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
