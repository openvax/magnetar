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

"""Render a preset worker and verify selected results after driver-side QC and ranking."""

from __future__ import annotations

import importlib
import inspect
import json
import logging
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import expression, hla, read_inputs, tcrsift_bridge
from .assemble import (
    AssembledVaxrankInputs,
    assemble_vaxrank_inputs,
    build_vaxrank_command,
    run_vaxrank,
    validate_vaxrank_installation,
)
from .doctor import default_tool_binaries, unbundled_remote_tools, worker_binaries
from .hmf import (
    HMF_OUTPUT_MANIFEST_SCHEMA,
    HMF_RUN_RECEIPT_SCHEMA,
    VALID_HMF_SOMATIC_MODES,
    HmfToolVersions,
    _detect_vcf_caller_profile,
    _normalize_hmf_ref_version,
    _normalize_lilac_ref_version,
    _parse_ad_field,
    _parse_int_field,
    _require_nonempty,
    _safe_java_xmx_gb,
    build_amber_command,
    build_cobalt_command,
    build_lilac_command,
    build_purple_command,
)
from .io import resolve_s3_endpoint_url
from .planner import PipelinePlan
from .postprocess import evaluate_sample
from .registry import TOOL_RESOURCE_URLS, TRUFFLEPIG_REQUIREMENT, VALID_BACKENDS, get_tool
from .version import __version__

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PipelineRunResult:
    """Result of rendering (and optionally executing) an ``magnetar`` pipeline."""

    plan: PipelinePlan
    staging_dir: str
    output_uri: str
    script_path: str
    plan_path: str
    command: tuple[str, ...]
    executed: bool
    returncode: int | None = None
    assembled: AssembledVaxrankInputs | None = None
    vaxrank_command: tuple[str, ...] | None = None
    vaxrank_returncode: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "plan": self.plan.to_dict(),
            **({"run_id": self.plan.run_id} if self.plan.run_id else {}),
            "staging_dir": self.staging_dir,
            "output_uri": self.output_uri,
            "script_path": self.script_path,
            "plan_path": self.plan_path,
            "command": list(self.command),
            "executed": self.executed,
            "returncode": self.returncode,
            "assembled": self.assembled.to_dict() if self.assembled is not None else None,
            "vaxrank_command": list(self.vaxrank_command) if self.vaxrank_command is not None else None,
            "vaxrank_returncode": self.vaxrank_returncode,
        }


def build_command(
    script_path: str | Path,
    *,
    staging_dir: str | Path,
    backend: str = "colab",
    runplz_bin: str | None = None,
    resume: bool = True,
    fail_fast: bool = False,
) -> tuple[str, ...]:
    """Return the argv tuple used to execute a rendered ``magnetar`` script."""
    script_str = str(Path(script_path))
    out_str = str(Path(staging_dir))
    backend_norm = str(backend or "colab").strip().lower()
    if backend_norm not in VALID_BACKENDS:
        raise ValueError(f"Unknown backend {backend!r}; choose from: {', '.join(VALID_BACKENDS)}")
    if backend_norm == "local":
        cmd = [sys.executable, script_str, "--output-dir", out_str]
        if not resume:
            cmd.append("--force")
        if fail_fast:
            cmd.append("--fail-fast")
        return tuple(cmd)
    exe = runplz_bin or os.environ.get("MAGNETAR_RUNPLZ_BIN") or shutil.which("runplz") or "runplz"
    return (exe, "--outputs-dir", out_str, backend_norm, script_str)


def _needs_cloud_cli(plan: PipelinePlan) -> tuple[bool, bool]:
    """Include every selected URI, even when a second lane uses a different storage provider."""
    all_uris = [
        uri for value in plan.inputs.to_dict().values()
        for uri in (value if isinstance(value, (list, tuple)) else (value,))
        if isinstance(uri, str)
    ]
    needs_s3 = any(bool(u and str(u).lower().startswith(("s3://", "r2://"))) for u in all_uris)
    needs_gs = any(bool(u and str(u).lower().startswith("gs://")) for u in all_uris)
    return needs_s3, needs_gs


def _required_image_packages(plan: PipelinePlan) -> tuple[list[str], list[str]]:
    tools = set(plan.tool_names)
    apt: list[str] = ["curl", "unzip", "bzip2", "ca-certificates"]
    pip: list[str] = []

    needs_s3, needs_gs = _needs_cloud_cli(plan)
    if needs_s3:
        pip.append("awscli")
    if needs_gs:
        pip.append("gsutil")

    if tools & {
        "minibwa", "bwa-mem2", "minimap2", "mutect2", "strelka2", "bcftools-germline",
        "hiphase", "longphase", "manta", "delly", "severus", "minisv", "savana",
        "nanomonsv", "sniffles2", "modkit", "trgt", "purple",
        "lilac", "t1k-dna", "mhc-baf", "star", "starsolo", "arriba",
        "arcashla", "oarfish", "isoseq", "longcallr",
    } or plan.inputs.rna_bam or plan.inputs.existing_rna_bam:
        apt.append("samtools")
    if tools & {
        "bcftools-germline", "mhc-baf", "delly", "strelka2", "manta", "mutect2", "clairs", "deepsomatic",
        "hiphase", "longphase", "severus", "minisv", "savana", "nanomonsv", "sniffles2",
    }:
        apt.extend(["bcftools", "tabix"])
    if plan.inputs.fingerprint_panel_vcf:
        apt.extend(["samtools", "bcftools"])
    if "mhc-baf" in tools:
        pip.append("pysam")
    if tools & {"t1k-dna", "t1k-rna", "lilac", "pbstarphase"}:
        pip.append("mhcgnomes>=3.107,<4")
        apt.append("samtools")
    if tools & {"lilac", "purple", "mutect2"}:
        apt.append("default-jre-headless")
    if tools & {"minibwa", "hifiasm", "minisv", "t1k-dna", "t1k-rna"}:
        apt.extend(["git", "build-essential", "zlib1g-dev", "perl"])
    if tools & {"t1k-dna", "t1k-rna"}:
        pip.append("datacache>=2,<3")
    if tools & {"piscem", "oarfish", "chopper", "cramino"}:
        apt.extend(["git", "build-essential", "cmake", "pkg-config", "libssl-dev", "zlib1g-dev", "cargo", "rustc"])
    if tools & {"manta", "strelka2"}:
        apt.append("python2")
    if "severus" in tools:
        pip.append("severus")
    if "savana" in tools:
        pip.append("savana")
    if "nanomonsv" in tools:
        apt.extend(["mafft", "racon"])
        pip.append("nanomonsv")
    if "sniffles2" in tools:
        pip.append("sniffles")
    if "trufflepig" in tools:
        pip.append(TRUFFLEPIG_REQUIREMENT)
    if "tcrsift" in tools:
        pip.append("tcrsift>=3.46.9,<4")
    if "arcashla" in tools:
        apt.extend(["git", "bedtools", "pigz"])
    if tools & {"star", "starsolo"}:
        apt.extend(["build-essential", "zlib1g-dev"])

    return list(dict.fromkeys(apt)), list(dict.fromkeys(pip))


def _stage_blocks_for_plan(tools: set[str]) -> str:
    blocks: list[str] = []

    if "chopper" in tools:
        blocks.append('''
    # --- Stage: chopper (Rust NanoPack2) long-read FASTQ quality/length filtering ---
    if "chopper" in stages and not stage_already_done("chopper"):
        st_t0 = time.time()
        try:
            chop_bin = shutil.which("chopper")
            if chop_bin is None:
                run_cmd(["cargo", "install", "--locked", "chopper"])
                chop_bin = str(Path.home() / ".cargo" / "bin" / "chopper")
            qc_dir = out_dir / "qc" / "chopper"
            qc_dir.mkdir(parents=True, exist_ok=True)
            produced_qc: list[str] = []
            for role_key in ("normal_dna_fastq_1", "tumor_dna_fastq_1", "rna_fastq_1"):
                fq_raw = inputs.get(role_key)
                if not fq_raw:
                    continue
                fq_p = fetch_local(fq_raw, work_dir)
                out_fq = qc_dir / f"{sample}_{role_key}.filtered.fastq.gz"
                cat_cmd = f"gzip -dc {shlex.quote(str(fq_p))}" if str(fq_p).endswith(".gz") else f"cat {shlex.quote(str(fq_p))}"
                run_cmd(
                    f"{cat_cmd} | {shlex.quote(chop_bin)} -q 10 -l 500 --threads {ncpu} "
                    f"| gzip -c > {shlex.quote(str(out_fq))}"
                )
                produced_qc.append(str(out_fq.relative_to(out_dir)))
            manifest["stages"]["chopper"] = {"status": "ok", "elapsed_s": round(time.time() - st_t0, 1), "outputs": produced_qc}
        except Exception as exc:
            record_stage_error("chopper", exc)
''')

    if "parabricks" in tools:
        blocks.append('''
    # --- Stage: NVIDIA Clara Parabricks GPU-accelerated alignment (pbrun fq2bam / pbrun minimap2) ---
    if "parabricks" in stages:
        if stage_already_done("parabricks"):
            norm_full_bam, tum_full_bam = recover_resumed_dna_bams("parabricks", norm_full_bam, tum_full_bam)
        else:
            st_t0 = time.time()
            try:
                ref_fa = ensure_reference_fasta(genome_build, inputs.get("reference_fasta"), work_dir)
                pbrun_bin = shutil.which("pbrun")
                if pbrun_bin is None:
                    raise RuntimeError(
                        "pbrun not found on PATH. Use an NVIDIA Parabricks environment with GPU access."
                    )
                bam_dir = out_dir / "dna_bam"
                bam_dir.mkdir(exist_ok=True)
                produced_bams: list[str] = []
                is_long = bool(inputs.get("long_reads")) or (inputs.get("minimap2_preset") in ("map-ont", "map-hifi", "lr:hq"))
                for role, fq1_k, fq2_k in [
                    ("normal", "normal_dna_fastq_1", "normal_dna_fastq_2"),
                    ("tumor", "tumor_dna_fastq_1", "tumor_dna_fastq_2"),
                ]:
                    fq1_raw = inputs.get(fq1_k)
                    if not fq1_raw or (role == "normal" and norm_full_bam) or (role == "tumor" and tum_full_bam):
                        continue
                    fq1 = fetch_local(fq1_raw, work_dir)
                    fq2_raw = inputs.get(fq2_k)
                    fq2 = fetch_local(fq2_raw, work_dir) if fq2_raw else None
                    out_bam = bam_dir / f"{sample}_{role}.parabricks.sorted.bam"
                    if is_long:
                        preset_mm = inputs.get("minimap2_preset") or (
                            "map-hifi" if any(tok in str(fq1).lower() for tok in ("pacbio", "hifi", "revio", "ccs")) else "map-ont"
                        )
                        run_cmd([
                            pbrun_bin, "minimap2", "--ref", str(ref_fa),
                            "--in-fq", str(fq1), "--preset", str(preset_mm),
                            "--eqx", "--md", "--seeding-chaining-on-gpu", "on",
                            "--gpusort", "--gpuwrite", "--out-bam", str(out_bam),
                        ])
                    else:
                        dup_metrics = bam_dir / f"{sample}_{role}.parabricks.dup_metrics.txt"
                        fq_cmd = [
                            pbrun_bin, "fq2bam", "--ref", str(ref_fa),
                            "--in-fq", str(fq1),
                        ]
                        if fq2 is not None:
                            fq_cmd.append(str(fq2))
                        fq_cmd.extend([
                            "--read-group-sm", f"{sample}_{role}",
                            "--read-group-id-prefix", f"{sample}_{role}",
                            "--out-bam", str(out_bam),
                            "--out-duplicate-metrics", str(dup_metrics),
                        ])
                        run_cmd(fq_cmd)
                    if not Path(str(out_bam) + ".bai").is_file():
                        run_cmd(["samtools", "index", "-@", str(ncpu), str(out_bam)])
                    if role == "normal":
                        norm_full_bam = out_bam
                    else:
                        tum_full_bam = out_bam
                    produced_bams.append(str(out_bam.relative_to(out_dir)))
                manifest["stages"]["parabricks"] = {"status": "ok", "elapsed_s": round(time.time() - st_t0, 1), "outputs": produced_bams}
            except Exception as exc:
                record_stage_error("parabricks", exc)
''')

    if "minibwa" in tools:
        blocks.append('''
    # --- Stage: minibwa (Heng Li, lh3/minibwa) fast short-read DNA alignment ---
    if "minibwa" in stages:
        if stage_already_done("minibwa"):
            norm_full_bam, tum_full_bam = recover_resumed_dna_bams("minibwa", norm_full_bam, tum_full_bam)
        else:
            st_t0 = time.time()
            try:
                ref_fa = ensure_reference_fasta(genome_build, inputs.get("reference_fasta"), work_dir)
                mb_bin = shutil.which("minibwa")
                if mb_bin is None:
                    mb_dir = work_dir / "minibwa"
                    if not (mb_dir / "minibwa").exists():
                        run_cmd(["git", "clone", "--depth", "1", RESOURCE_URLS["minibwa_repo"], str(mb_dir)])
                        run_cmd(["make", f"-j{ncpu}"], cwd=mb_dir)
                    mb_bin = str(mb_dir / "minibwa")
                mb_idx_prefix = work_dir / ref_fa.name
                if not (Path(f"{mb_idx_prefix}.mbw").exists() and Path(f"{mb_idx_prefix}.l2b").exists()):
                    run_cmd([mb_bin, "index", "-t", str(ncpu), str(ref_fa), str(mb_idx_prefix)])
                bam_dir = out_dir / "dna_bam"
                bam_dir.mkdir(exist_ok=True)
                produced_bams: list[str] = []
                allow_stream = bool(inputs.get("stream_inputs", True))
                input_modes: list[str] = []
                for role, fq1_k, fq2_k in [
                    ("normal", "normal_dna_fastq_1", "normal_dna_fastq_2"),
                    ("tumor", "tumor_dna_fastq_1", "tumor_dna_fastq_2"),
                ]:
                    fq1_raw = inputs.get(fq1_k)
                    if not fq1_raw or (role == "normal" and norm_full_bam) or (role == "tumor" and tum_full_bam):
                        continue
                    fq2_raw = inputs.get(fq2_k)
                    rg = f"@RG\\\\tID:{sample}_{role}\\\\tSM:{sample}_{role}\\\\tPL:ILLUMINA"
                    out_bam = bam_dir / f"{sample}_{role}.sorted.markdup.bam"
                    with ExitStack() as stack:
                        fq1, m1 = stack.enter_context(open_streamed_input(fq1_raw, work_dir, allow_stream=allow_stream))
                        input_modes.append(m1)
                        if fq2_raw:
                            fq2, m2 = stack.enter_context(open_streamed_input(fq2_raw, work_dir, allow_stream=allow_stream))
                            input_modes.append(m2)
                            fq_args = f"{shlex.quote(str(fq1))} {shlex.quote(str(fq2))}"
                        else:
                            fq_args = shlex.quote(str(fq1))
                        run_cmd(
                            f"{shlex.quote(mb_bin)} map -t {ncpu} -R {shlex.quote(rg)} {shlex.quote(str(mb_idx_prefix))} {fq_args} "
                            f"| samtools fixmate -@ {ncpu} -m - - "
                            f"| samtools sort -@ {ncpu} - "
                            f"| samtools markdup -@ {ncpu} - {shlex.quote(str(out_bam))} "
                            f"&& samtools index -@ {ncpu} {shlex.quote(str(out_bam))}"
                        )
                    if role == "normal":
                        norm_full_bam = out_bam
                    else:
                        tum_full_bam = out_bam
                    produced_bams.append(str(out_bam.relative_to(out_dir)))
                manifest["stages"]["minibwa"] = {"status": "ok", "elapsed_s": round(time.time() - st_t0, 1), "input_mode": sorted(set(input_modes)), "outputs": produced_bams}
            except Exception as exc:
                record_stage_error("minibwa", exc)
''')

    if "bwa-mem2" in tools:
        blocks.append('''
    # --- Stage: bwa-mem2 short-read DNA alignment ---
    if "bwa-mem2" in stages:
        if stage_already_done("bwa-mem2"):
            norm_full_bam, tum_full_bam = recover_resumed_dna_bams("bwa-mem2", norm_full_bam, tum_full_bam)
        else:
            st_t0 = time.time()
            try:
                ref_fa = ensure_reference_fasta(genome_build, inputs.get("reference_fasta"), work_dir)
                bwa_bin = shutil.which("bwa-mem2")
                if bwa_bin is None:
                    bwa_tar = download_file(RESOURCE_URLS["bwa_mem2_tar"], work_dir / "bwa_mem2.tar.bz2")
                    run_cmd(["tar", "-xjf", str(bwa_tar), "-C", str(work_dir)])
                    bwa_bin = str(next(p for p in work_dir.rglob("bwa-mem2") if p.is_file()))
                if not Path(str(ref_fa) + ".bwt.2bit.64").exists():
                    run_cmd([bwa_bin, "index", str(ref_fa)])
                bam_dir = out_dir / "dna_bam"
                bam_dir.mkdir(exist_ok=True)
                produced_bams = []
                allow_stream = bool(inputs.get("stream_inputs", True))
                input_modes = []
                for role, fq1_k, fq2_k in [
                    ("normal", "normal_dna_fastq_1", "normal_dna_fastq_2"),
                    ("tumor", "tumor_dna_fastq_1", "tumor_dna_fastq_2"),
                ]:
                    fq1_raw = inputs.get(fq1_k)
                    if not fq1_raw or (role == "normal" and norm_full_bam) or (role == "tumor" and tum_full_bam):
                        continue
                    fq2_raw = inputs.get(fq2_k)
                    rg = f"@RG\\\\tID:{sample}_{role}\\\\tSM:{sample}_{role}\\\\tPL:ILLUMINA"
                    out_bam = bam_dir / f"{sample}_{role}.sorted.markdup.bam"
                    with ExitStack() as stack:
                        fq1, m1 = stack.enter_context(open_streamed_input(fq1_raw, work_dir, allow_stream=allow_stream))
                        input_modes.append(m1)
                        if fq2_raw:
                            fq2, m2 = stack.enter_context(open_streamed_input(fq2_raw, work_dir, allow_stream=allow_stream))
                            input_modes.append(m2)
                            fq_args = f"{shlex.quote(str(fq1))} {shlex.quote(str(fq2))}"
                        else:
                            fq_args = shlex.quote(str(fq1))
                        run_cmd(
                            f"{shlex.quote(bwa_bin)} mem -t {ncpu} -R {shlex.quote(rg)} {shlex.quote(str(ref_fa))} {fq_args} "
                            f"| samtools fixmate -@ {ncpu} -m - - "
                            f"| samtools sort -@ {ncpu} - "
                            f"| samtools markdup -@ {ncpu} - {shlex.quote(str(out_bam))} "
                            f"&& samtools index -@ {ncpu} {shlex.quote(str(out_bam))}"
                        )
                    if role == "normal":
                        norm_full_bam = out_bam
                    else:
                        tum_full_bam = out_bam
                    produced_bams.append(str(out_bam.relative_to(out_dir)))
                manifest["stages"]["bwa-mem2"] = {"status": "ok", "elapsed_s": round(time.time() - st_t0, 1), "input_mode": sorted(set(input_modes)), "outputs": produced_bams}
            except Exception as exc:
                record_stage_error("bwa-mem2", exc)
''')

    if "minimap2" in tools:
        blocks.append('''
    # --- Stage: minimap2 long-read DNA & splice-aware long-read RNA alignment (#123, #151) ---
    if "minimap2" in stages:
        if stage_already_done("minimap2"):
            norm_full_bam, tum_full_bam = recover_resumed_dna_bams("minimap2", norm_full_bam, tum_full_bam)
            resumed_rna = stage_resumed_output("minimap2", (".splice.bam", "rna.bam"))
            if resumed_rna is not None and rna_bam_path is None:
                rna_bam_path = resumed_rna
        else:
            st_t0 = time.time()
            try:
                ref_fa = ensure_reference_fasta(genome_build, inputs.get("reference_fasta"), work_dir)
                mm_bin = ensure_minimap2(work_dir)
                bam_dir = out_dir / "dna_bam"
                bam_dir.mkdir(exist_ok=True)
                produced_bams = []
                allow_stream = bool(inputs.get("stream_inputs", True))
                input_modes = []
                for role, fq_k, ubam_k in (
                    ("normal", "normal_dna_fastq_1", "normal_dna_ubam"),
                    ("tumor", "tumor_dna_fastq_1", "tumor_dna_ubam"),
                ):
                    fq_raw = inputs.get(fq_k)
                    ubam_raw = inputs.get(ubam_k)
                    src_raw = fq_raw or ubam_raw
                    if not src_raw or (role == "normal" and norm_full_bam) or (role == "tumor" and tum_full_bam):
                        continue
                    src_low = str(src_raw).lower()
                    mm_preset = inputs.get("minimap2_preset") or (
                        "map-hifi"
                        if (inputs.get("dna_platform") == "pacbio_hifi" or any(tok in src_low for tok in ("pacbio", "hifi", "pbmm2", "revio", "ccs")))
                        else "map-ont"
                    )
                    rg = f"@RG\\\\tID:{sample}_{role}\\\\tSM:{sample}_{role}"
                    out_bam = bam_dir / f"{sample}_{role}.longread.sorted.bam"
                    if ubam_raw and not fq_raw:
                        ubam_p = fetch_local(ubam_raw, work_dir)
                        input_modes.append("ubam_reset")
                        run_cmd(
                            f"samtools reset -@ {min(8, ncpu)} -O bam,level=0 --no-PG {shlex.quote(str(ubam_p))} "
                            f"| samtools fastq -@ {min(8, ncpu)} -T MM,ML,Mm,Ml - "
                            f"| {shlex.quote(str(mm_bin))} -y -Y --MD --eqx --cs -ax {shlex.quote(str(mm_preset))} -t {ncpu} -R {shlex.quote(rg)} {shlex.quote(str(ref_fa))} - "
                            f"| samtools sort -@ {ncpu} -o {shlex.quote(str(out_bam))} - "
                            f"&& samtools index -@ {ncpu} {shlex.quote(str(out_bam))}"
                        )
                    else:
                        with open_streamed_input(fq_raw, work_dir, allow_stream=allow_stream) as (fq, mode):
                            input_modes.append(mode)
                            run_cmd(
                                f"{shlex.quote(str(mm_bin))} -y -Y --MD --eqx --cs -ax {shlex.quote(str(mm_preset))} -t {ncpu} -R {shlex.quote(rg)} "
                                f"{shlex.quote(str(ref_fa))} {shlex.quote(str(fq))} "
                                f"| samtools sort -@ {ncpu} -o {shlex.quote(str(out_bam))} - "
                                f"&& samtools index -@ {ncpu} {shlex.quote(str(out_bam))}"
                            )
                    if role == "normal":
                        norm_full_bam = out_bam
                    else:
                        tum_full_bam = out_bam
                    produced_bams.append(str(out_bam.relative_to(out_dir)))
                    if Path(str(out_bam) + ".bai").is_file():
                        produced_bams.append(str(Path(str(out_bam) + ".bai").relative_to(out_dir)))

                # Splice-aware genomic alignment for long-read bulk RNA (Kinnex/Iso-Seq/ONT) so Isovar & pbfusion receive an indexed genomic RNA BAM (#151).
                rna_is_lr = bool(
                    inputs.get("rna_platform") in ("pacbio_hifi", "ont")
                    or (inputs.get("long_reads") and not inputs.get("rna_platform"))
                )
                rna_src_raw = inputs.get("rna_ubam") or inputs.get("rna_fastq_1")
                if rna_is_lr and rna_src_raw and rna_bam_path is None and "isoseq" not in stages:
                    rna_dir = out_dir / "rna_bam"
                    rna_dir.mkdir(exist_ok=True)
                    rna_out_bam = rna_dir / f"{sample}.rna.splice.bam"
                    rna_low = str(rna_src_raw).lower()
                    rna_is_pb = bool(
                        inputs.get("rna_platform") == "pacbio_hifi"
                        or inputs.get("minimap2_preset") == "map-hifi"
                        or any(tok in rna_low for tok in ("pacbio", "hifi", "kinnex", "flnc", "isoseq"))
                    )
                    rna_preset = "splice:hq" if rna_is_pb else "splice"
                    rna_rg = f"@RG\\\\tID:{sample}_rna\\\\tSM:{sample}"
                    if inputs.get("rna_ubam"):
                        rna_ubam_p = fetch_local(inputs["rna_ubam"], work_dir)
                        input_modes.append("rna_ubam_reset")
                        run_cmd(
                            f"samtools reset -@ {min(8, ncpu)} -O bam,level=0 --no-PG {shlex.quote(str(rna_ubam_p))} "
                            f"| samtools fastq -@ {min(8, ncpu)} -T MM,ML,Mm,Ml - "
                            f"| {shlex.quote(str(mm_bin))} -y -Y --MD --eqx --cs -ax {rna_preset} -uf -t {ncpu} -R {shlex.quote(rna_rg)} {shlex.quote(str(ref_fa))} - "
                            f"| samtools sort -@ {ncpu} -o {shlex.quote(str(rna_out_bam))} - "
                            f"&& samtools index -@ {ncpu} {shlex.quote(str(rna_out_bam))}"
                        )
                    else:
                        with open_streamed_input(inputs["rna_fastq_1"], work_dir, allow_stream=allow_stream) as (rfq, rmode):
                            input_modes.append(rmode)
                            run_cmd(
                                f"{shlex.quote(str(mm_bin))} -y -Y --MD --eqx --cs -ax {rna_preset} -uf -t {ncpu} -R {shlex.quote(rna_rg)} "
                                f"{shlex.quote(str(ref_fa))} {shlex.quote(str(rfq))} "
                                f"| samtools sort -@ {ncpu} -o {shlex.quote(str(rna_out_bam))} - "
                                f"&& samtools index -@ {ncpu} {shlex.quote(str(rna_out_bam))}"
                            )
                    rna_bam_path = rna_out_bam
                    produced_bams.append(str(rna_out_bam.relative_to(out_dir)))
                    if Path(str(rna_out_bam) + ".bai").is_file():
                        produced_bams.append(str(Path(str(rna_out_bam) + ".bai").relative_to(out_dir)))

                manifest["stages"]["minimap2"] = {
                    "status": "ok",
                    "elapsed_s": round(time.time() - st_t0, 1),
                    "input_mode": sorted(set(input_modes)),
                    "input_fingerprint": _stage_input_fingerprint("minimap2"),
                    "outputs": produced_bams,
                }
            except Exception as exc:
                record_stage_error("minimap2", exc)
''')

    blocks.append("""
    # Check alignment integrity, mapped reads, and optional SNP fingerprint whenever alignments exist (#219).
    libraries = {role: path for role, path in (
        ("normal", norm_full_bam),
        ("tumor", tum_full_bam),
        ("rna", None if ("skera" in stages or "isoseq" in stages) else rna_bam_path),
    ) if path is not None}
    panel = inputs.get("fingerprint_panel_vcf")
    if libraries or panel:
        qc_path = out_dir / "alignment_qc.json"
        try:
            manifest["alignment_qc"] = check_alignments(
                libraries, qc_path, fetch_local(panel, work_dir) if panel else None,
                ensure_reference_fasta(genome_build, inputs.get("reference_fasta"), work_dir) if panel else None,
            )
        except Exception as exc:
            record_stage_error("alignment_qc", exc)
            manifest["status"] = "failed"
            manifest_path.write_text(json.dumps(manifest, indent=2))
            raise
""")
    if "pbstarphase" in tools:
        blocks.append("""
    # Overlap normal HLA typing with independent DNA callers, using the indexed BAM directly.
    starphase_future = None
    if not stage_already_done("pbstarphase"):
        if norm_full_bam is None:
            raise ValueError("Missing matched normal for pb-StarPhase")
        starphase_output = out_dir / "normal.pbstarphase.json"
        starphase_output.unlink(missing_ok=True)
        starphase_ref = ensure_reference_fasta(genome_build, inputs.get("reference_fasta"), work_dir)
        starphase_bam = norm_full_bam
        if norm_full_bam.suffix.lower() == ".cram":
            norm_slice = slice_dna_alignment(
                str(norm_full_bam), f"{sample}_normal", genome_build, work_dir, ncpu, ref_fa=starphase_ref,
            )
            starphase_bam = norm_slice
        starphase_pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        starphase_future = starphase_pool.submit(
            run_starphase, starphase_bam, starphase_ref, starphase_output, work_dir / "pbstarphase", download_file
        )
""")

    if "cramino" in tools:
        blocks.append('''
    # --- Stage: cramino (Rust NanoPack2) long-read BAM/CRAM QC summary ---
    if "cramino" in stages and not stage_already_done("cramino"):
        st_t0 = time.time()
        try:
            cram_bin = shutil.which("cramino")
            if cram_bin is None:
                run_cmd(["cargo", "install", "--locked", "cramino"])
                cram_bin = str(Path.home() / ".cargo" / "bin" / "cramino")
            qc_dir = out_dir / "qc"
            qc_dir.mkdir(exist_ok=True)
            produced_qc = []
            for label, bam_p in (
                ("normal_dna", norm_full_bam),
                ("tumor_dna", tum_full_bam),
                ("rna", rna_bam_path),
            ):
                if bam_p is None or not bam_p.is_file():
                    continue
                qc_txt = qc_dir / f"{sample}_{label}.cramino.txt"
                run_cmd(f"{shlex.quote(cram_bin)} --threads {ncpu} {shlex.quote(str(bam_p))} > {shlex.quote(str(qc_txt))}")
                produced_qc.append(str(qc_txt.relative_to(out_dir)))
            manifest["stages"]["cramino"] = {"status": "ok", "elapsed_s": round(time.time() - st_t0, 1), "outputs": produced_qc}
        except Exception as exc:
            record_stage_error("cramino", exc)
''')

    if "hifiasm" in tools:
        blocks.append('''
    # --- Stage: hifiasm (Heng Li) diploid personal matched-normal assembly (vg-free) ---
    if "hifiasm" in stages and inputs.get("normal_dna_fastq_1"):
        if stage_already_done("hifiasm"):
            personal_normal_fa = stage_resumed_output("hifiasm", (".fa", ".fasta")) or personal_normal_fa
        else:
            st_t0 = time.time()
            try:
                norm_fq = fetch_local(inputs["normal_dna_fastq_1"], work_dir)
                hf_bin = shutil.which("hifiasm")
                if hf_bin is None:
                    hf_dir = work_dir / "hifiasm"
                    if not (hf_dir / "hifiasm").exists():
                        run_cmd(["git", "clone", "--depth", "1", RESOURCE_URLS["hifiasm_repo"], str(hf_dir)])
                        run_cmd(["make", f"-j{ncpu}"], cwd=hf_dir)
                    hf_bin = str(hf_dir / "hifiasm")
                hf_run = work_dir / "hifiasm_run"
                hf_run.mkdir(exist_ok=True)
                asm_pref = hf_run / f"{sample}_normal.asm"
                hf_cmd = [hf_bin, "-o", str(asm_pref), "-t", str(ncpu)]
                fq_low = str(inputs["normal_dna_fastq_1"]).lower()
                if inputs.get("minimap2_preset") == "map-ont" or (
                    any(tok in fq_low for tok in ("ont", "nanopore", "promethion", "dorado"))
                    and not any(tok in fq_low for tok in ("pacbio", "hifi", "revio"))
                ):
                    hf_cmd.append("--ont")
                hf_cmd.append(str(norm_fq))
                run_cmd(hf_cmd)
                hf_out = out_dir / "hifiasm"
                hf_out.mkdir(exist_ok=True)
                diploid_fa = hf_out / f"{sample}.normal.diploid.fa"
                gfas = sorted(hf_run.glob(f"{sample}_normal.asm*.p_ctg.gfa")) or sorted(hf_run.glob("*.gfa"))
                if not gfas:
                    raise RuntimeError(f"hifiasm produced no GFA contigs under {hf_run}")
                n_contigs = 0
                with open(diploid_fa, "w", encoding="utf-8") as oh:
                    for gfa in gfas:
                        hap_tag = gfa.stem.replace(".", "_")
                        with open(gfa, encoding="utf-8") as fh:
                            for line in fh:
                                if line.startswith("S\\t"):
                                    cols = line.rstrip("\\n").split("\\t")
                                    if len(cols) >= 3 and cols[2] and cols[2] != "*":
                                        oh.write(f">{hap_tag}_{cols[1]}\\n{cols[2]}\\n")
                                        n_contigs += 1
                if n_contigs == 0:
                    raise RuntimeError(f"hifiasm GFA files under {hf_run} contained no sequence records")
                personal_normal_fa = diploid_fa
                manifest["stages"]["hifiasm"] = {"status": "ok", "elapsed_s": round(time.time() - st_t0, 1), "n_contigs": n_contigs, "outputs": [str(diploid_fa.relative_to(out_dir))]}
            except Exception as exc:
                record_stage_error("hifiasm", exc)
''')

    if "deepsomatic" in tools:
        blocks.append('''
    # --- Stage: Google DeepSomatic cross-platform somatic SNV + indel calling (ILMN / PacBio / ONT) ---
    if "deepsomatic" in stages and tum_full_bam is not None:
        if normal_dna_expected and norm_full_bam is None:
            record_stage_error(
                "deepsomatic",
                RuntimeError("Refusing to run tumor-only DeepSomatic after matched normal DNA input failed or is missing (#126)."),
            )
        elif stage_already_done("deepsomatic"):
            somatic_vcf_path = stage_resumed_output("deepsomatic", (".vcf.gz", ".vcf")) or somatic_vcf_path
        else:
            st_t0 = time.time()
            try:
                ref_fa = ensure_reference_fasta(genome_build, inputs.get("reference_fasta"), work_dir)
                ds_out = out_dir / "deepsomatic"
                ds_out.mkdir(exist_ok=True)
                ds_work = work_dir / "deepsomatic_work"
                ds_work.mkdir(exist_ok=True)
                out_vcf = ds_out / f"{sample}.deepsomatic.somatic_snv_indel.vcf.gz"
                model_type = inputs.get("deepsomatic_model")
                if not model_type:
                    tum_low = str(tum_full_bam).lower()
                    if inputs.get("dna_platform") == "illumina":
                        base_model = "WES" if inputs.get("dna_assay_type") == "wes" else "WGS"
                    elif inputs.get("dna_platform") == "pacbio_hifi":
                        base_model = "PACBIO"
                    elif inputs.get("dna_platform") == "ont":
                        base_model = "ONT"
                    elif inputs.get("minimap2_preset") == "map-hifi" or any(tok in tum_low for tok in ("pacbio", "hifi", "pbmm2", "revio")):
                        base_model = "PACBIO"
                    elif inputs.get("minimap2_preset") == "map-ont" or inputs.get("long_reads") or any(tok in tum_low for tok in ("ont", "nanopore", "promethion", "dorado")):
                        base_model = "ONT"
                    elif any(tok in tum_low for tok in ("wes", "exome", "wxs")):
                        base_model = "WES"
                    else:
                        base_model = "WGS"
                    model_type = base_model if norm_full_bam is not None else f"{base_model}_TUMOR_ONLY"
                pbrun_bin = shutil.which("pbrun") if inputs.get("use_gpu") else None
                ds_bin = shutil.which("run_deepsomatic")
                if pbrun_bin is not None:
                    pb_mode_map = {
                        "PACBIO": "pacbio",
                        "PACBIO_TUMOR_ONLY": "pacbio",
                        "ONT": "ont",
                        "ONT_TUMOR_ONLY": "ont",
                        "WES": "wes",
                        "WES_TUMOR_ONLY": "wes",
                        "FFPE_WGS": "ffpe_wgs",
                        "FFPE_WES": "ffpe_wes",
                    }
                    pb_mode = pb_mode_map.get(str(model_type).upper(), "shortread")
                    cmd = [
                        pbrun_bin, "deepsomatic", "--mode", pb_mode, "--ref", str(ref_fa),
                        "--in-tumor-bam", str(tum_full_bam),
                        "--out-variants", str(out_vcf),
                    ]
                    if norm_full_bam is not None:
                        cmd.extend(["--in-normal-bam", str(norm_full_bam)])
                    run_cmd(cmd)
                elif ds_bin is not None:
                    cmd = [
                        ds_bin,
                        f"--model_type={model_type}",
                        f"--ref={ref_fa}",
                        f"--reads_tumor={tum_full_bam}",
                        f"--output_vcf={out_vcf}",
                        f"--sample_name_tumor={sample}_tumor",
                        f"--num_shards={ncpu}",
                        f"--intermediate_results_dir={ds_work}",
                    ]
                    if norm_full_bam is not None:
                        cmd.extend([
                            f"--reads_normal={norm_full_bam}",
                            f"--sample_name_normal={sample}_normal",
                        ])
                    run_cmd(cmd)
                else:
                    raise RuntimeError(
                        "Neither run_deepsomatic nor pbrun found on PATH. Check the selected Google DeepSomatic or NVIDIA Parabricks environment."
                    )
                if out_vcf.is_file() and shutil.which("tabix"):
                    tbi = Path(str(out_vcf) + ".tbi")
                    if not tbi.is_file() or tbi.stat().st_mtime_ns < out_vcf.stat().st_mtime_ns:
                        run_cmd(["tabix", "-f", "-p", "vcf", str(out_vcf)])
                somatic_vcf_path = out_vcf
                manifest["stages"]["deepsomatic"] = {
                    "status": "ok",
                    "elapsed_s": round(time.time() - st_t0, 1),
                    "model_type": model_type,
                    "outputs": [str(out_vcf.relative_to(out_dir))],
                }
            except Exception as exc:
                record_stage_error("deepsomatic", exc)
''')

    if "mutect2" in tools:
        blocks.append('''
    # --- Stage: GATK Mutect2 somatic SNV + indel calling (BAM/CRAM, optional chrom scatter-gather or GPU Parabricks) ---
    if "mutect2" in stages and tum_full_bam is not None:
        if stage_already_done("mutect2"):
            somatic_vcf_path = stage_resumed_output("mutect2", (".vcf.gz", ".vcf")) or somatic_vcf_path
        else:
            st_t0 = time.time()
            try:
                ref_fa = ensure_reference_fasta(genome_build, inputs.get("reference_fasta"), work_dir)
                m2_dir = out_dir / "mutect2"
                m2_dir.mkdir(exist_ok=True)
                filt_vcf = m2_dir / f"{sample}.mutect2.somatic_snv_indel.vcf.gz"
                scatter_chroms = list(inputs.get("mutect2_chromosomes") or [])
                pbrun_bin = shutil.which("pbrun") if inputs.get("use_gpu") else None
                norm_sm = read_bam_sample_name(norm_full_bam) if norm_full_bam is not None else None
                tum_sm = read_bam_sample_name(tum_full_bam) or f"{sample}_tumor"

                if pbrun_bin is not None:
                    raw_vcf = work_dir / f"{sample}.mutect2.unfiltered.vcf.gz"
                    pb_cmd = [
                        pbrun_bin, "mutectcaller", "--ref", str(ref_fa),
                        "--in-tumor-bam", str(tum_full_bam), "--tumor-name", tum_sm,
                        "--out-vcf", str(raw_vcf),
                    ]
                    if norm_full_bam is not None:
                        pb_cmd.extend(["--in-normal-bam", str(norm_full_bam)])
                        if norm_sm:
                            pb_cmd.extend(["--normal-name", norm_sm])
                    run_cmd(pb_cmd)
                    gatk_bin = shutil.which("gatk")
                    if gatk_bin is not None:
                        run_cmd([gatk_bin, "FilterMutectCalls", "-R", str(ref_fa), "-V", str(raw_vcf), "-O", str(filt_vcf)])
                    else:
                        shutil.copy2(raw_vcf, filt_vcf)
                    m2_mode = "parabricks_gpu"
                else:
                    gatk_bin = shutil.which("gatk")
                    if gatk_bin is None:
                        gatk_zip = download_file(RESOURCE_URLS["gatk_zip"], work_dir / "gatk.zip")
                        run_cmd(["unzip", "-o", str(gatk_zip), "-d", str(work_dir)])
                        gatk_bin = str(next(p for p in work_dir.rglob("gatk") if p.is_file()))
                    dict_path = ref_fa.with_suffix(".dict")
                    if not dict_path.exists():
                        run_cmd([gatk_bin, "CreateSequenceDictionary", "-R", str(ref_fa), "-O", str(dict_path)])
                    raw_vcf = work_dir / f"{sample}.mutect2.unfiltered.vcf.gz"
                    ro_model = work_dir / f"{sample}.mutect2.read_orientation_model.tar.gz"
                    if scatter_chroms:
                        scatter_dir = work_dir / "mutect2_scatter"
                        scatter_dir.mkdir(exist_ok=True)
                        workers = max(1, min(len(scatter_chroms), ncpu))
                        threads_per_worker = max(1, ncpu // workers)

                        def _run_chrom(chrom: str) -> tuple[Path, Path, Path]:
                            c_vcf = scatter_dir / f"{sample}.{chrom}.unfiltered.vcf.gz"
                            c_f1r2 = scatter_dir / f"{sample}.{chrom}.f1r2.tar.gz"
                            c_stats = Path(f"{c_vcf}.stats")
                            c_cmd = [
                                gatk_bin, "Mutect2", "-R", str(ref_fa), "-I", str(tum_full_bam),
                                "-L", str(chrom), "-O", str(c_vcf), "--f1r2-tar-gz", str(c_f1r2),
                                "--native-pair-hmm-threads", str(threads_per_worker),
                            ]
                            if norm_full_bam is not None:
                                c_cmd.extend(["-I", str(norm_full_bam)])
                                if norm_sm:
                                    c_cmd.extend(["-normal", norm_sm])
                            run_cmd(c_cmd)
                            return c_vcf, c_f1r2, c_stats

                        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
                            results = list(pool.map(_run_chrom, scatter_chroms))
                        merge_cmd = [gatk_bin, "MergeVcfs", "-O", str(raw_vcf)]
                        for c_vcf, _, _ in results:
                            merge_cmd.extend(["-I", str(c_vcf)])
                        run_cmd(merge_cmd)
                        stat_files = [c_stats for _, _, c_stats in results if c_stats.is_file()]
                        merged_stats = Path(f"{raw_vcf}.stats")
                        if stat_files:
                            ms_cmd = [gatk_bin, "MergeMutectStats", "-O", str(merged_stats)]
                            for sf in stat_files:
                                ms_cmd.extend(["-stats", str(sf)])
                            run_cmd(ms_cmd)
                        f1r2_files = [c_f1r2 for _, c_f1r2, _ in results if c_f1r2.is_file()]
                        filter_cmd = [gatk_bin, "FilterMutectCalls", "-R", str(ref_fa), "-V", str(raw_vcf), "-O", str(filt_vcf)]
                        if merged_stats.is_file():
                            filter_cmd.extend(["--stats", str(merged_stats)])
                        if f1r2_files:
                            ro_cmd = [gatk_bin, "LearnReadOrientationModel", "-O", str(ro_model)]
                            for f1 in f1r2_files:
                                ro_cmd.extend(["-I", str(f1)])
                            run_cmd(ro_cmd)
                            filter_cmd.extend(["--ob-priors", str(ro_model)])
                        run_cmd(filter_cmd)
                        m2_mode = f"scattered_{len(scatter_chroms)}_contigs"
                    else:
                        f1r2_tar = work_dir / f"{sample}.mutect2.f1r2.tar.gz"
                        cmd = [
                            gatk_bin, "Mutect2", "-R", str(ref_fa), "-I", str(tum_full_bam),
                            "-O", str(raw_vcf), "--f1r2-tar-gz", str(f1r2_tar),
                            "--native-pair-hmm-threads", str(ncpu),
                        ]
                        if norm_full_bam is not None:
                            cmd.extend(["-I", str(norm_full_bam)])
                            if norm_sm:
                                cmd.extend(["-normal", norm_sm])
                        run_cmd(cmd)
                        filter_cmd = [gatk_bin, "FilterMutectCalls", "-R", str(ref_fa), "-V", str(raw_vcf), "-O", str(filt_vcf)]
                        if f1r2_tar.is_file():
                            run_cmd([gatk_bin, "LearnReadOrientationModel", "-I", str(f1r2_tar), "-O", str(ro_model)])
                            filter_cmd.extend(["--ob-priors", str(ro_model)])
                        run_cmd(filter_cmd)
                        m2_mode = "single_pass"
                somatic_vcf_path = filt_vcf
                manifest["stages"]["mutect2"] = {
                    "status": "ok",
                    "elapsed_s": round(time.time() - st_t0, 1),
                    "mode": m2_mode,
                    "outputs": [str(filt_vcf.relative_to(out_dir))],
                }
            except Exception as exc:
                record_stage_error("mutect2", exc)
''')

    if "clairs" in tools:
        blocks.append('''
    # --- Stage: ClairS paired somatic SNV + indel calling (ONT / PacBio / Illumina) ---
    if "clairs" in stages and tum_full_bam is not None and norm_full_bam is not None:
        if stage_already_done("clairs"):
            if somatic_vcf_path is None:
                somatic_vcf_path = stage_resumed_output("clairs", (".vcf.gz", ".vcf"))
        else:
            st_t0 = time.time()
            try:
                ref_fa = ensure_reference_fasta(genome_build, inputs.get("reference_fasta"), work_dir)
                clairs_bin = shutil.which("run_clairs")
                if clairs_bin is None:
                    raise RuntimeError("run_clairs not found on PATH; run inside hkubal/clairs:v0.3.0 container.")
                cs_work = work_dir / "clairs_run"
                cs_work.mkdir(exist_ok=True)
                cs_out = out_dir / "clairs"
                cs_out.mkdir(exist_ok=True)
                platform = inputs.get("clairs_platform")
                if not platform:
                    dna_plat = inputs.get("dna_platform")
                    tum_low = str(tum_full_bam).lower()
                    if dna_plat == "pacbio_hifi":
                        platform = "hifi_revio"
                    elif dna_plat == "ont":
                        platform = "ont_r10_dorado_sup_5khz"
                    elif dna_plat == "illumina":
                        platform = "ilmn"
                    elif inputs.get("minimap2_preset") == "map-hifi" or any(tok in tum_low for tok in ("pacbio", "hifi", "pbmm2", "revio")):
                        platform = "hifi_revio"
                    elif inputs.get("minimap2_preset") == "map-ont" or inputs.get("long_reads") or any(tok in tum_low for tok in ("ont", "nanopore", "promethion", "dorado")):
                        platform = "ont_r10_dorado_sup_5khz"
                    else:
                        platform = "ilmn"
                cs_cmd = [
                    clairs_bin,
                    "--tumor_bam_fn", str(tum_full_bam),
                    "--normal_bam_fn", str(norm_full_bam),
                    "--ref_fn", str(ref_fa),
                    "--threads", str(ncpu),
                    "--platform", str(platform),
                    "--output_dir", str(cs_work),
                    "--sample_name", sample,
                    "--enable_indel_calling",
                ]
                run_cmd(cs_cmd)
                out_vcf = cs_out / f"{sample}.clairs.somatic_snv_indel.vcf.gz"
                combined = cs_work / "output.vcf.gz"
                snv_v = cs_work / "snv.vcf.gz"
                indel_v = cs_work / "indel.vcf.gz"
                if combined.is_file():
                    shutil.copy2(combined, out_vcf)
                    if Path(str(combined) + ".tbi").is_file():
                        shutil.copy2(Path(str(combined) + ".tbi"), Path(str(out_vcf) + ".tbi"))
                    elif shutil.which("tabix"):
                        run_cmd(["tabix", "-f", "-p", "vcf", str(out_vcf)])
                elif snv_v.is_file() and indel_v.is_file():
                    run_cmd(
                        f"bcftools concat -a -Oz -o {shlex.quote(str(out_vcf))} {shlex.quote(str(snv_v))} {shlex.quote(str(indel_v))} "
                        f"&& tabix -f -p vcf {shlex.quote(str(out_vcf))}"
                    )
                elif snv_v.is_file():
                    shutil.copy2(snv_v, out_vcf)
                    if Path(str(snv_v) + ".tbi").is_file():
                        shutil.copy2(Path(str(snv_v) + ".tbi"), Path(str(out_vcf) + ".tbi"))
                    elif shutil.which("tabix"):
                        run_cmd(["tabix", "-f", "-p", "vcf", str(out_vcf)])
                else:
                    raise RuntimeError(f"ClairS produced no somatic VCF under {cs_work}")
                if somatic_vcf_path is None:
                    somatic_vcf_path = out_vcf
                manifest["stages"]["clairs"] = {
                    "status": "ok",
                    "elapsed_s": round(time.time() - st_t0, 1),
                    "platform": platform,
                    "outputs": [str(out_vcf.relative_to(out_dir))],
                }
            except Exception as exc:
                record_stage_error("clairs", exc)
''')

    if "strelka2" in tools:
        blocks.append('''
    # --- Stage: Illumina Strelka2 paired somatic SNV + indel calling ---
    if "strelka2" in stages and tum_full_bam is not None and norm_full_bam is not None:
        if stage_already_done("strelka2"):
            if somatic_vcf_path is None:
                somatic_vcf_path = stage_resumed_output("strelka2", (".vcf.gz", ".vcf"))
        else:
            st_t0 = time.time()
            try:
                ref_fa = ensure_reference_fasta(genome_build, inputs.get("reference_fasta"), work_dir)
                cfg_bin = shutil.which("configureStrelkaSomaticWorkflow.py")
                if cfg_bin is not None:
                    cfg_script = Path(cfg_bin)
                else:
                    strelka_tar = download_file(RESOURCE_URLS["strelka2_tar"], work_dir / "strelka2.tar.bz2")
                    run_cmd(["tar", "-xjf", str(strelka_tar), "-C", str(work_dir)])
                    cfg_script = next(p for p in work_dir.rglob("configureStrelkaSomaticWorkflow.py") if p.is_file())
                strelka_run = work_dir / "strelka2_run"
                cmd = ["python2", str(cfg_script), "--normalBam", str(norm_full_bam), "--tumorBam", str(tum_full_bam), "--referenceFasta", str(ref_fa), "--runDir", str(strelka_run)]
                if inputs.get("dna_assay_type") == "wes":
                    cmd.append("--exome")
                manta_indels = work_dir / "manta_run" / "results" / "variants" / "candidateSmallIndels.vcf.gz"
                if manta_indels.is_file():
                    cmd.extend(["--indelCandidates", str(manta_indels)])
                run_cmd(cmd)
                run_cmd(["python2", str(strelka_run / "runWorkflow.py"), "-m", "local", "-j", str(ncpu)])
                st_out = out_dir / "strelka2"
                st_out.mkdir(exist_ok=True)
                produced = []
                for vname in ("somatic.snvs.vcf.gz", "somatic.indels.vcf.gz"):
                    src = strelka_run / "results" / "variants" / vname
                    if src.is_file():
                        dst = st_out / f"{sample}.{vname}"
                        shutil.copy2(src, dst)
                        if Path(str(src) + ".tbi").is_file():
                            shutil.copy2(Path(str(src) + ".tbi"), Path(str(dst) + ".tbi"))
                        produced.append(str(dst.relative_to(out_dir)))
                        if vname == "somatic.snvs.vcf.gz" and somatic_vcf_path is None:
                            somatic_vcf_path = dst
                manifest["stages"]["strelka2"] = {"status": "ok", "elapsed_s": round(time.time() - st_t0, 1), "outputs": produced}
            except Exception as exc:
                record_stage_error("strelka2", exc)
''')

    if "bcftools-germline" in tools:
        blocks.append('''
    # --- Stage: Matched normal germline calling (BAM or CRAM) ---
    if "bcftools-germline" in stages and norm_full_bam is not None:
        if stage_already_done("bcftools-germline"):
            germline_vcf_path = stage_resumed_output("bcftools-germline", (".vcf.gz", ".vcf")) or germline_vcf_path
        else:
            st_t0 = time.time()
            try:
                ref_fa = ensure_reference_fasta(genome_build, inputs.get("reference_fasta"), work_dir)
                germ_dir = out_dir / "germline"
                germ_dir.mkdir(exist_ok=True)
                germ_vcf = germ_dir / f"{sample}.germline.vcf.gz"
                run_cmd(
                    f"bcftools mpileup --threads {ncpu} -f {shlex.quote(str(ref_fa))} -q 20 -Q 20 -a FORMAT/AD,FORMAT/DP -Ou {shlex.quote(str(norm_full_bam))} "
                    f"| bcftools call --threads {ncpu} -mv -Oz -o {shlex.quote(str(germ_vcf))} && tabix -p vcf {shlex.quote(str(germ_vcf))}"
                )
                germline_vcf_path = germ_vcf
                manifest["stages"]["bcftools-germline"] = {"status": "ok", "elapsed_s": round(time.time() - st_t0, 1), "outputs": [str(germ_vcf.relative_to(out_dir))]}
            except Exception as exc:
                record_stage_error("bcftools-germline", exc)
''')

    if "hiphase" in tools:
        blocks.append('''
    # --- Stage: HiPhase (PacBio Rust) variant phasing & paired BAM haplotagging -> Severus --phasing-vcf (#152) ---
    if "hiphase" in stages and norm_full_bam is not None and germline_vcf_path is not None:
        if stage_already_done("hiphase"):
            phased_germline_vcf_path = stage_resumed_output("hiphase", (".vcf.gz", ".vcf")) or phased_germline_vcf_path
            resumed_norm = stage_resumed_output("hiphase", ("_normal.haplotagged.bam",))
            resumed_tum = stage_resumed_output("hiphase", ("_tumor.haplotagged.bam",))
            if resumed_norm is not None:
                norm_full_bam = resumed_norm
            if resumed_tum is not None:
                tum_full_bam = resumed_tum
        else:
            st_t0 = time.time()
            try:
                ref_fa = ensure_reference_fasta(genome_build, inputs.get("reference_fasta"), work_dir)
                hp_bin = shutil.which("hiphase")
                if hp_bin is None:
                    raise RuntimeError("hiphase not found on PATH; install PacBio HiPhase or use container ajslee/hiphase:1.6.0.")
                hp_out = out_dir / "hiphase"
                hp_out.mkdir(exist_ok=True)
                phased_vcf = hp_out / f"{sample}.normal.hiphase.phased.vcf.gz"
                norm_hap_bam = hp_out / f"{sample}_normal.haplotagged.bam"
                tum_hap_bam = hp_out / f"{sample}_tumor.haplotagged.bam"
                hap_tsv = hp_out / f"{sample}.normal.haplotag.tsv"
                hp_cmd = [
                    hp_bin, "--bam", str(norm_full_bam), "--reference", str(ref_fa),
                    "--vcf", str(germline_vcf_path), "--output-vcf", str(phased_vcf),
                    "--output-bam", str(norm_hap_bam), "--haplotag-file", str(hap_tsv),
                    "--threads", str(ncpu),
                ]
                if tum_full_bam is not None and tum_full_bam.is_file():
                    hp_cmd.extend(["--ignore-read-groups", "--bam", str(tum_full_bam), "--output-bam", str(tum_hap_bam)])
                run_cmd(hp_cmd)
                produced = [str(p.relative_to(out_dir)) for p in (phased_vcf, hap_tsv) if p.is_file()]
                if Path(str(phased_vcf) + ".tbi").is_file():
                    produced.append(str(Path(str(phased_vcf) + ".tbi").relative_to(out_dir)))
                elif phased_vcf.is_file() and shutil.which("tabix"):
                    run_cmd(["tabix", "-f", "-p", "vcf", str(phased_vcf)])
                    produced.append(str(Path(str(phased_vcf) + ".tbi").relative_to(out_dir)))
                if norm_hap_bam.is_file():
                    run_cmd(["samtools", "index", "-@", str(ncpu), str(norm_hap_bam)])
                    norm_full_bam = norm_hap_bam
                    produced.extend(str(p.relative_to(out_dir)) for p in (norm_hap_bam, Path(str(norm_hap_bam) + ".bai")) if p.is_file())
                if tum_hap_bam.is_file():
                    run_cmd(["samtools", "index", "-@", str(ncpu), str(tum_hap_bam)])
                    tum_full_bam = tum_hap_bam
                    produced.extend(str(p.relative_to(out_dir)) for p in (tum_hap_bam, Path(str(tum_hap_bam) + ".bai")) if p.is_file())
                phased_germline_vcf_path = phased_vcf
                manifest["stages"]["hiphase"] = {
                    "status": "ok",
                    "elapsed_s": round(time.time() - st_t0, 1),
                    "input_fingerprint": _stage_input_fingerprint("hiphase"),
                    "outputs": produced,
                }
            except Exception as exc:
                record_stage_error("hiphase", exc)
''')

    if "longphase" in tools:
        blocks.append('''
    # --- Stage: LongPhase (ONT/PacBio) phasing & tumor/normal BAM haplotagging -> Severus --phasing-vcf (#152) ---
    if "longphase" in stages and norm_full_bam is not None and germline_vcf_path is not None:
        if stage_already_done("longphase"):
            phased_germline_vcf_path = stage_resumed_output("longphase", (".vcf.gz", ".vcf")) or phased_germline_vcf_path
            resumed_norm = stage_resumed_output("longphase", ("_normal.haplotagged.bam",))
            resumed_tum = stage_resumed_output("longphase", ("_tumor.haplotagged.bam",))
            if resumed_norm is not None:
                norm_full_bam = resumed_norm
            if resumed_tum is not None:
                tum_full_bam = resumed_tum
        else:
            st_t0 = time.time()
            try:
                ref_fa = ensure_reference_fasta(genome_build, inputs.get("reference_fasta"), work_dir)
                lp_bin = shutil.which("longphase")
                if lp_bin is None:
                    raise RuntimeError(
                        "longphase not found on PATH; install LongPhase v2.1.2 or use container ajslee/longphase:2.0.1."
                    )
                lp_out = out_dir / "longphase"
                lp_out.mkdir(exist_ok=True)
                dna_plat = inputs.get("dna_platform")
                bam_low = str(norm_full_bam).lower()
                if dna_plat == "pacbio_hifi":
                    lp_platform = "--pb"
                elif dna_plat == "ont":
                    lp_platform = "--ont"
                elif inputs.get("minimap2_preset") == "map-hifi" or any(tok in bam_low for tok in ("pacbio", "hifi", "pbmm2", "revio")):
                    lp_platform = "--pb"
                else:
                    lp_platform = "--ont"
                phase_pref = lp_out / f"{sample}.normal.longphase"
                phase_threads = min(16, max(2, ncpu))
                germline_plain = None
                phase_input_vcf = germline_vcf_path
                try:
                    if str(germline_vcf_path).endswith((".gz", ".bgz")):
                        germline_plain = lp_out / f"{sample}.normal.germline.plain.vcf"
                        run_cmd(["bcftools", "view", "-Ov", "-o", str(germline_plain), str(germline_vcf_path)])
                        phase_input_vcf = germline_plain
                    run_cmd([
                        lp_bin, "phase", "-s", str(phase_input_vcf), "-b", str(norm_full_bam),
                        "-r", str(ref_fa), "-t", str(phase_threads), "-o", str(phase_pref),
                        lp_platform, "--indels",
                    ])
                    raw_phased = Path(f"{phase_pref}.vcf")
                    phased_vcf = lp_out / f"{sample}.normal.longphase.phased.vcf.gz"
                    run_cmd(
                        f"bcftools view -Oz -o {shlex.quote(str(phased_vcf))} {shlex.quote(str(raw_phased))} "
                        f"&& tabix -p vcf {shlex.quote(str(phased_vcf))}"
                    )
                    phased_germline_vcf_path = phased_vcf
                    produced = [str(phased_vcf.relative_to(out_dir))]
                    hap_targets = [
                        (role, cur_bam)
                        for role, cur_bam in (("normal", norm_full_bam), ("tumor", tum_full_bam))
                        if cur_bam is not None and cur_bam.is_file()
                    ]
                    hap_threads = max(1, ncpu // len(hap_targets)) if hap_targets else ncpu
                    idx_threads = min(16, max(1, hap_threads // 2))

                    def _haplotag_one(role_and_bam):
                        role, cur_bam = role_and_bam
                        hap_pref = lp_out / f"{sample}_{role}.haplotagged"
                        run_cmd([
                            lp_bin, "haplotag", "-r", str(ref_fa), "-s", str(raw_phased),
                            "-b", str(cur_bam), "-t", str(hap_threads), "--tagSupplementary",
                            "-o", str(hap_pref),
                        ])
                        hap_bam = Path(f"{hap_pref}.bam")
                        if hap_bam.is_file():
                            run_cmd(["samtools", "index", "-@", str(idx_threads), str(hap_bam)])
                        return role, hap_bam

                    if len(hap_targets) > 1:
                        from concurrent.futures import ThreadPoolExecutor

                        with ThreadPoolExecutor(max_workers=len(hap_targets)) as ex:
                            hap_results = list(ex.map(_haplotag_one, hap_targets))
                    else:
                        hap_results = [_haplotag_one(item) for item in hap_targets]
                    for role, hap_bam in hap_results:
                        if hap_bam.is_file():
                            if role == "normal":
                                norm_full_bam = hap_bam
                            else:
                                tum_full_bam = hap_bam
                            produced.append(str(hap_bam.relative_to(out_dir)))
                finally:
                    if germline_plain is not None and germline_plain.exists():
                        germline_plain.unlink(missing_ok=True)
                manifest["stages"]["longphase"] = {
                    "status": "ok",
                    "elapsed_s": round(time.time() - st_t0, 1),
                    "indels": True,
                    "tag_supplementary": True,
                    "outputs": produced,
                }
            except Exception as exc:
                record_stage_error("longphase", exc)
''')

    if "manta" in tools:
        blocks.append('''
    # --- Stage: Illumina Manta somatic structural variants (BAM or CRAM) -> --vcf & Arriba -d ---
    if "manta" in stages and tum_full_bam is not None:
        if stage_already_done("manta"):
            sv_vcf_path = stage_resumed_output("manta", (".vcf.gz", ".vcf")) or sv_vcf_path
        else:
            st_t0 = time.time()
            try:
                ref_fa = ensure_reference_fasta(genome_build, inputs.get("reference_fasta"), work_dir)
                cfg_bin = shutil.which("configManta.py")
                if cfg_bin is not None:
                    cfg_manta = Path(cfg_bin)
                else:
                    manta_tar = download_file(RESOURCE_URLS["manta_tar"], work_dir / "manta.tar.bz2")
                    run_cmd(["tar", "-xjf", str(manta_tar), "-C", str(work_dir)])
                    cfg_manta = next(p for p in work_dir.rglob("configManta.py") if p.is_file())
                manta_run = work_dir / "manta_run"
                cmd = ["python2", str(cfg_manta), "--tumorBam", str(tum_full_bam), "--referenceFasta", str(ref_fa), "--runDir", str(manta_run)]
                if inputs.get("dna_assay_type") == "wes":
                    cmd.append("--exome")
                if norm_full_bam is not None:
                    cmd.extend(["--normalBam", str(norm_full_bam)])
                run_cmd(cmd)
                run_cmd(["python2", str(manta_run / "runWorkflow.py"), "-m", "local", "-j", str(ncpu)])
                sv_out = out_dir / "manta"
                sv_out.mkdir(exist_ok=True)
                src_name = "somaticSV.vcf.gz" if norm_full_bam is not None else "tumorSV.vcf.gz"
                src_sv = manta_run / "results" / "variants" / src_name
                dst_sv = sv_out / f"{sample}.manta.somaticSV.vcf.gz"
                shutil.copy2(src_sv, dst_sv)
                if Path(str(src_sv) + ".tbi").is_file():
                    shutil.copy2(Path(str(src_sv) + ".tbi"), Path(str(dst_sv) + ".tbi"))
                sv_vcf_path = dst_sv
                manifest["stages"]["manta"] = {"status": "ok", "elapsed_s": round(time.time() - st_t0, 1), "outputs": [str(dst_sv.relative_to(out_dir))]}
            except Exception as exc:
                record_stage_error("manta", exc)
''')

    if "delly" in tools:
        blocks.append('''
    # --- Stage: DELLY paired somatic structural variants -> --vcf & Arriba -d ---
    if "delly" in stages and tum_full_bam is not None and norm_full_bam is not None:
        if stage_already_done("delly"):
            if sv_vcf_path is None:
                sv_vcf_path = stage_resumed_output("delly", (".vcf.gz", ".vcf"))
        else:
            st_t0 = time.time()
            try:
                ref_fa = ensure_reference_fasta(genome_build, inputs.get("reference_fasta"), work_dir)
                delly_bin = shutil.which("delly")
                if delly_bin is None:
                    delly_p = download_file(RESOURCE_URLS["delly_bin"], work_dir / "delly")
                    delly_p.chmod(0o755)
                    delly_bin = str(delly_p)
                delly_dir = out_dir / "delly"
                delly_dir.mkdir(exist_ok=True)
                raw_bcf = work_dir / f"{sample}.delly.raw.bcf"
                filt_bcf = work_dir / f"{sample}.delly.somatic.bcf"
                out_vcf = delly_dir / f"{sample}.delly.somatic_sv.vcf.gz"
                samples_tsv = work_dir / "delly_samples.tsv"
                tum_sm = read_bam_sample_name(tum_full_bam) or f"{sample}_tumor"
                norm_sm = read_bam_sample_name(norm_full_bam) or f"{sample}_normal"
                samples_tsv.write_text(f"{tum_sm}\\ttumor\\n{norm_sm}\\tcontrol\\n", encoding="utf-8")
                run_cmd([delly_bin, "call", "-g", str(ref_fa), "-o", str(raw_bcf), str(tum_full_bam), str(norm_full_bam)])
                run_cmd([delly_bin, "filter", "-f", "somatic", "-s", str(samples_tsv), "-o", str(filt_bcf), str(raw_bcf)])
                run_cmd(f"bcftools view -Oz -o {shlex.quote(str(out_vcf))} {shlex.quote(str(filt_bcf))} && tabix -p vcf {shlex.quote(str(out_vcf))}")
                if sv_vcf_path is None:
                    sv_vcf_path = out_vcf
                manifest["stages"]["delly"] = {"status": "ok", "elapsed_s": round(time.time() - st_t0, 1), "outputs": [str(out_vcf.relative_to(out_dir))]}
            except Exception as exc:
                record_stage_error("delly", exc)
''')

    if "severus" in tools:
        blocks.append('''
    # --- Stage: Severus long-read breakpoint-graph somatic structural variants -> --vcf & Arriba -d ---
    if "severus" in stages and tum_full_bam is not None:
        if stage_already_done("severus"):
            if sv_vcf_path is None:
                sv_vcf_path = stage_resumed_output("severus", (".vcf.gz", ".vcf"))
        else:
            st_t0 = time.time()
            try:
                sev_bin = shutil.which("severus")
                if sev_bin is None:
                    raise RuntimeError("severus not found on PATH; install via `pip install severus` or conda/bioconda.")
                sev_run = work_dir / "severus_run"
                sev_out = out_dir / "severus"
                sev_out.mkdir(exist_ok=True)
                vntr_bed: Path | None = None
                if is_human and genome_build in ("GRCh37", "GRCh38"):
                    vntr_key = "severus_vntr_grch37" if genome_build == "GRCh37" else "severus_vntr_grch38"
                    try:
                        vntr_bed = download_file(RESOURCE_URLS[vntr_key], work_dir / f"{genome_build}.vntr.trf.bed")
                    except Exception:
                        vntr_bed = None
                cmd = [sev_bin, "--target-bam", str(tum_full_bam), "--out-dir", str(sev_run), "-t", str(ncpu)]
                if norm_full_bam is not None:
                    cmd.extend(["--control-bam", str(norm_full_bam)])
                if phased_germline_vcf_path is not None and phased_germline_vcf_path.is_file():
                    cmd.extend(["--phasing-vcf", str(phased_germline_vcf_path)])
                if vntr_bed is not None and vntr_bed.is_file():
                    cmd.extend(["--vntr-bed", str(vntr_bed)])
                run_cmd(cmd)
                if norm_full_bam is not None:
                    # Paired somatic calling MUST come from somatic_SVs/severus_somatic.vcf; never fall back to all_SVs (#152).
                    src_vcf = sev_run / "somatic_SVs" / "severus_somatic.vcf"
                    if not src_vcf.is_file():
                        raise RuntimeError(
                            f"Severus paired somatic run did not produce {src_vcf}; refusing non-somatic all_SVs fallback (#152)."
                        )
                else:
                    src_vcf = sev_run / "all_SVs" / "severus_all.vcf"
                    if not src_vcf.is_file():
                        raise RuntimeError(f"Severus tumor-only run did not produce expected {src_vcf}")
                out_vcf = sev_out / f"{sample}.severus.somatic_sv.vcf.gz"
                run_cmd(
                    f"bcftools view -Oz -o {shlex.quote(str(out_vcf))} {shlex.quote(str(src_vcf))} "
                    f"&& tabix -p vcf {shlex.quote(str(out_vcf))}"
                )
                produced = [str(out_vcf.relative_to(out_dir))]
                clusters_src = src_vcf.parent / "breakpoint_clusters_list.tsv"
                if clusters_src.is_file():
                    clusters_dst = sev_out / f"{sample}.severus.breakpoint_clusters.tsv"
                    shutil.copy2(clusters_src, clusters_dst)
                    produced.append(str(clusters_dst.relative_to(out_dir)))
                if sv_vcf_path is None:
                    sv_vcf_path = out_vcf
                manifest["stages"]["severus"] = {"status": "ok", "elapsed_s": round(time.time() - st_t0, 1), "outputs": produced}
            except Exception as exc:
                record_stage_error("severus", exc)
''')

    if "minisv" in tools:
        blocks.append('''
    # --- Stage: minisv (Heng Li, lh3/minisv) vg-free multi-reference + personal-normal somatic SV caller ---
    if "minisv" in stages and (inputs.get("tumor_dna_fastq_1") or tum_full_bam is not None) and (inputs.get("normal_dna_fastq_1") or norm_full_bam is not None):
        if stage_already_done("minisv"):
            if sv_vcf_path is None:
                sv_vcf_path = stage_resumed_output("minisv", (".vcf.gz", ".vcf"))
        else:
            st_t0 = time.time()
            try:
                ref_fa = ensure_reference_fasta(genome_build, inputs.get("reference_fasta"), work_dir)
                mm_bin = ensure_minimap2(work_dir)
                k8_bin = shutil.which("k8")
                if k8_bin is None:
                    k8_tar = download_file(RESOURCE_URLS["k8_tar"], work_dir / "k8.tar.bz2")
                    run_cmd(["tar", "-xjf", str(k8_tar), "-C", str(work_dir)])
                    k8_bin = str(next(p for p in work_dir.rglob("k8-*") if p.is_file() and os.access(p, os.X_OK)))
                minisv_js = shutil.which("minisv.js")
                if minisv_js is None:
                    msv_dir = work_dir / "minisv"
                    if not (msv_dir / "minisv.js").exists():
                        run_cmd(["git", "clone", "--depth", "1", RESOURCE_URLS["minisv_repo"], str(msv_dir)])
                    minisv_js = str(msv_dir / "minisv.js")
                msv_work = work_dir / "minisv_work"
                msv_work.mkdir(exist_ok=True)
                tum_fq_raw = inputs.get("tumor_dna_fastq_1")
                norm_fq_raw = inputs.get("normal_dna_fastq_1")
                if tum_fq_raw:
                    tum_fq = fetch_local(tum_fq_raw, work_dir)
                else:
                    tum_fq = msv_work / f"{sample}_tumor.fastq.gz"
                    run_cmd(f"samtools fastq -@ {ncpu} {shlex.quote(str(tum_full_bam))} | gzip -c > {shlex.quote(str(tum_fq))}")
                if norm_fq_raw:
                    norm_fq = fetch_local(norm_fq_raw, work_dir)
                else:
                    norm_fq = msv_work / f"{sample}_normal.fastq.gz"
                    run_cmd(f"samtools fastq -@ {ncpu} {shlex.quote(str(norm_full_bam))} | gzip -c > {shlex.quote(str(norm_fq))}")
                fq_low = str(tum_fq).lower()
                mm_preset = inputs.get("minimap2_preset") or (
                    "map-hifi" if any(tok in fq_low for tok in ("pacbio", "hifi", "revio", "ccs")) else "map-ont"
                )
                tum_ref_paf = msv_work / f"{sample}_tumor.ref.paf.gz"
                norm_ref_paf = msv_work / f"{sample}_normal.ref.paf.gz"
                run_cmd(f"{shlex.quote(str(mm_bin))} -cx {shlex.quote(str(mm_preset))} --ds -t {ncpu} {shlex.quote(str(ref_fa))} {shlex.quote(str(tum_fq))} | gzip -c > {shlex.quote(str(tum_ref_paf))}")
                run_cmd(f"{shlex.quote(str(mm_bin))} -cx {shlex.quote(str(mm_preset))} --ds -t {ncpu} {shlex.quote(str(ref_fa))} {shlex.quote(str(norm_fq))} | gzip -c > {shlex.quote(str(norm_ref_paf))}")
                tum_rsv = msv_work / f"{sample}_tumor.rsv"
                norm_rsv = msv_work / f"{sample}_normal.rsv"
                if personal_normal_fa is not None and personal_normal_fa.is_file():
                    tum_self_paf = msv_work / f"{sample}_tumor.personal_normal.paf.gz"
                    run_cmd(f"{shlex.quote(str(mm_bin))} -cx {shlex.quote(str(mm_preset))} --ds -t {ncpu} {shlex.quote(str(personal_normal_fa))} {shlex.quote(str(tum_fq))} | gzip -c > {shlex.quote(str(tum_self_paf))}")
                    run_cmd(f"{shlex.quote(k8_bin)} {shlex.quote(minisv_js)} e -c {shlex.quote(f'{k8_bin} {minisv_js}')} -n {shlex.quote(f'{sample}_T')} {shlex.quote(str(tum_ref_paf))} {shlex.quote(str(tum_self_paf))} | bash > {shlex.quote(str(tum_rsv))}")
                else:
                    run_cmd(f"{shlex.quote(k8_bin)} {shlex.quote(minisv_js)} extract -n {shlex.quote(f'{sample}_T')} {shlex.quote(str(tum_ref_paf))} > {shlex.quote(str(tum_rsv))}")
                run_cmd(f"{shlex.quote(k8_bin)} {shlex.quote(minisv_js)} extract -n {shlex.quote(f'{sample}_N')} {shlex.quote(str(norm_ref_paf))} > {shlex.quote(str(norm_rsv))}")
                paired_msv = msv_work / f"{sample}.paired.msv"
                raw_vcf = msv_work / f"{sample}.minisv.somatic_sv.vcf"
                run_cmd(
                    f"sort -k1,1 -k2,2n -S2G {shlex.quote(str(tum_rsv))} {shlex.quote(str(norm_rsv))} "
                    f"| {shlex.quote(k8_bin)} {shlex.quote(minisv_js)} merge - "
                    f"| grep {shlex.quote(f'{sample}_T')} | grep -v {shlex.quote(f'{sample}_N')} > {shlex.quote(str(paired_msv))} || true"
                )
                run_cmd(f"{shlex.quote(k8_bin)} {shlex.quote(minisv_js)} genvcf {shlex.quote(str(paired_msv))} > {shlex.quote(str(raw_vcf))}")
                msv_out = out_dir / "minisv"
                msv_out.mkdir(exist_ok=True)
                out_vcf = msv_out / f"{sample}.minisv.somatic_sv.vcf.gz"
                run_cmd(
                    f"bcftools view -Oz -o {shlex.quote(str(out_vcf))} {shlex.quote(str(raw_vcf))} "
                    f"&& tabix -p vcf {shlex.quote(str(out_vcf))}"
                )
                if sv_vcf_path is None:
                    sv_vcf_path = out_vcf
                manifest["stages"]["minisv"] = {
                    "status": "ok",
                    "elapsed_s": round(time.time() - st_t0, 1),
                    "used_personal_normal_assembly": bool(personal_normal_fa is not None and personal_normal_fa.is_file()),
                    "outputs": [str(out_vcf.relative_to(out_dir))],
                }
            except Exception as exc:
                record_stage_error("minisv", exc)
''')

    if "savana" in tools:
        blocks.append('''
    # --- Stage: SAVANA paired long-read somatic SV + CNA/purity caller -> --vcf & Arriba -d ---
    if "savana" in stages and tum_full_bam is not None and norm_full_bam is not None:
        if stage_already_done("savana"):
            if sv_vcf_path is None:
                sv_vcf_path = stage_resumed_output("savana", (".vcf.gz", ".vcf"))
        else:
            st_t0 = time.time()
            try:
                ref_fa = ensure_reference_fasta(genome_build, inputs.get("reference_fasta"), work_dir)
                sav_bin = shutil.which("savana")
                if sav_bin is None:
                    raise RuntimeError("savana not found on PATH; install via `pip install savana` or conda/bioconda.")
                sav_run = work_dir / "savana_run"
                sav_run.mkdir(exist_ok=True)
                sav_out = out_dir / "savana"
                sav_out.mkdir(exist_ok=True)
                dna_plat = inputs.get("dna_platform")
                tum_low = str(tum_full_bam).lower()
                if dna_plat == "pacbio_hifi":
                    platform_flag = "--pb"
                elif dna_plat == "ont":
                    platform_flag = "--ont"
                elif inputs.get("minimap2_preset") == "map-hifi":
                    platform_flag = "--pb"
                elif inputs.get("minimap2_preset") == "map-ont":
                    platform_flag = "--ont"
                else:
                    platform_flag = "--pb" if any(tok in tum_low for tok in ("pbmm2", "pacbio", "hifi")) else "--ont"
                run_cmd([
                    sav_bin, "--tumour", str(tum_full_bam), "--normal", str(norm_full_bam),
                    "--ref", str(ref_fa), "--outdir", str(sav_run), "--sample", sample,
                    "--threads", str(ncpu), platform_flag,
                ])
                src_vcf = next(
                    (p for p in sorted(sav_run.rglob("*.classified.somatic.vcf*")) if p.is_file() and not p.name.endswith(".tbi")),
                    None,
                ) or next(
                    (p for p in sorted(sav_run.rglob("*.somatic.vcf*")) if p.is_file() and not p.name.endswith(".tbi")),
                    None,
                )
                if src_vcf is None:
                    raise RuntimeError(f"SAVANA produced no classified somatic VCF under {sav_run}")
                out_vcf = sav_out / f"{sample}.savana.somatic_sv.vcf.gz"
                run_cmd(
                    f"bcftools view -Oz -o {shlex.quote(str(out_vcf))} {shlex.quote(str(src_vcf))} "
                    f"&& tabix -p vcf {shlex.quote(str(out_vcf))}"
                )
                produced = [str(out_vcf.relative_to(out_dir))]
                for extra in sorted(sav_run.rglob("*")):
                    if not extra.is_file():
                        continue
                    el = extra.name.lower()
                    if el.endswith(".classified.somatic.bedpe") or (
                        any(tok in el for tok in ("cna", "purity", "ploidy", "copy_number"))
                        and el.endswith((".tsv", ".txt", ".csv", ".bed"))
                    ):
                        dst = sav_out / extra.name
                        shutil.copy2(extra, dst)
                        produced.append(str(dst.relative_to(out_dir)))
                if sv_vcf_path is None:
                    sv_vcf_path = out_vcf
                manifest["stages"]["savana"] = {"status": "ok", "elapsed_s": round(time.time() - st_t0, 1), "outputs": produced}
            except Exception as exc:
                record_stage_error("savana", exc)
''')

    if "nanomonsv" in tools:
        blocks.append('''
    # --- Stage: nanomonsv paired long-read somatic SV + MEI/viral integration -> --vcf & Arriba -d ---
    if "nanomonsv" in stages and tum_full_bam is not None and norm_full_bam is not None:
        if stage_already_done("nanomonsv"):
            if sv_vcf_path is None:
                sv_vcf_path = stage_resumed_output("nanomonsv", (".vcf.gz", ".vcf"))
        else:
            st_t0 = time.time()
            try:
                ref_fa = ensure_reference_fasta(genome_build, inputs.get("reference_fasta"), work_dir)
                nm_bin = shutil.which("nanomonsv")
                if nm_bin is None:
                    raise RuntimeError("nanomonsv not found on PATH; install via `pip install nanomonsv` or conda/bioconda.")
                if shutil.which("minimap2") is None:
                    mm_dir = str(ensure_minimap2(work_dir).parent)
                    os.environ["PATH"] = mm_dir + os.pathsep + os.environ.get("PATH", "")
                nm_work = work_dir / "nanomonsv_work"
                nm_work.mkdir(exist_ok=True)
                tum_pref = nm_work / f"{sample}_tumor"
                norm_pref = nm_work / f"{sample}_normal"
                run_cmd([nm_bin, "parse", "--reference_fasta", str(ref_fa), str(tum_full_bam), str(tum_pref)])
                run_cmd([nm_bin, "parse", "--reference_fasta", str(ref_fa), str(norm_full_bam), str(norm_pref)])
                get_cmd = [
                    nm_bin, "get", str(tum_pref), str(tum_full_bam), str(ref_fa),
                    "--control_prefix", str(norm_pref), "--control_bam", str(norm_full_bam),
                    "--processes", str(ncpu),
                ]
                if shutil.which("racon") is not None:
                    get_cmd.append("--use_racon")
                run_cmd(get_cmd)
                src_vcf = Path(f"{tum_pref}.nanomonsv.result.vcf")
                if not src_vcf.is_file():
                    raise RuntimeError(f"nanomonsv produced no result VCF at {src_vcf}")
                nm_out = out_dir / "nanomonsv"
                nm_out.mkdir(exist_ok=True)
                out_vcf = nm_out / f"{sample}.nanomonsv.somatic_sv.vcf.gz"
                run_cmd(
                    f"bcftools view -Oz -o {shlex.quote(str(out_vcf))} {shlex.quote(str(src_vcf))} "
                    f"&& tabix -p vcf {shlex.quote(str(out_vcf))}"
                )
                produced = [str(out_vcf.relative_to(out_dir))]
                res_txt = Path(f"{tum_pref}.nanomonsv.result.txt")
                if res_txt.is_file():
                    dst_txt = nm_out / f"{sample}.nanomonsv.result.txt"
                    shutil.copy2(res_txt, dst_txt)
                    produced.append(str(dst_txt.relative_to(out_dir)))
                if sv_vcf_path is None:
                    sv_vcf_path = out_vcf
                manifest["stages"]["nanomonsv"] = {"status": "ok", "elapsed_s": round(time.time() - st_t0, 1), "outputs": produced}
            except Exception as exc:
                record_stage_error("nanomonsv", exc)
''')

    if "sniffles2" in tools:
        blocks.append('''
    # --- Stage: Sniffles2 long-read somatic structural variants -> --vcf & Arriba -d ---
    if "sniffles2" in stages and tum_full_bam is not None:
        if stage_already_done("sniffles2"):
            if sv_vcf_path is None:
                sv_vcf_path = stage_resumed_output("sniffles2", (".vcf.gz", ".vcf"))
        else:
            st_t0 = time.time()
            try:
                ref_fa = ensure_reference_fasta(genome_build, inputs.get("reference_fasta"), work_dir)
                snf_dir = out_dir / "sniffles2"
                snf_dir.mkdir(exist_ok=True)
                out_vcf = snf_dir / f"{sample}.sniffles2.somatic_sv.vcf.gz"
                if norm_full_bam is not None:
                    tum_snf = work_dir / f"{sample}_tumor.snf"
                    norm_snf = work_dir / f"{sample}_normal.snf"
                    run_cmd(["sniffles", "--input", str(tum_full_bam), "--reference", str(ref_fa), "--snf", str(tum_snf), "--threads", str(ncpu)])
                    run_cmd(["sniffles", "--input", str(norm_full_bam), "--reference", str(ref_fa), "--snf", str(norm_snf), "--threads", str(ncpu)])
                    merged_vcf = work_dir / f"{sample}.sniffles2.merged.vcf"
                    run_cmd(["sniffles", "--input", str(tum_snf), str(norm_snf), "--vcf", str(merged_vcf), "--threads", str(ncpu)])
                    somatic_expr = 'GT[0]!="0/0" && GT[0]!="./." && (GT[1]=="0/0" || GT[1]=="./.")'
                    run_cmd(
                        f"bcftools view -i {shlex.quote(somatic_expr)} -Oz -o {shlex.quote(str(out_vcf))} {shlex.quote(str(merged_vcf))} "
                        f"&& tabix -p vcf {shlex.quote(str(out_vcf))}"
                    )
                else:
                    run_cmd(["sniffles", "--input", str(tum_full_bam), "--reference", str(ref_fa), "--vcf", str(out_vcf), "--threads", str(ncpu)])
                if sv_vcf_path is None:
                    sv_vcf_path = out_vcf
                manifest["stages"]["sniffles2"] = {"status": "ok", "elapsed_s": round(time.time() - st_t0, 1), "outputs": [str(out_vcf.relative_to(out_dir))]}
            except Exception as exc:
                record_stage_error("sniffles2", exc)
''')

    if "purple" in tools:
        blocks.append('''
    # --- Stage: Hartwig AMBER + COBALT (concurrent under one budget) + PURPLE purity/ploidy/copy-number ---
    if "purple" in stages and tum_full_bam is not None and norm_full_bam is not None and not stage_already_done("purple"):
        st_t0 = time.time()
        try:
            if genome_build not in ("GRCh37", "GRCh38"):
                raise RuntimeError(f"HMF AMBER/COBALT/PURPLE requires GRCh37 or GRCh38; got {genome_build!r}")
            ref_fa = ensure_reference_fasta(genome_build, inputs.get("reference_fasta"), work_dir)
            ref_dict = ref_fa.with_suffix(".dict")
            if not ref_dict.is_file() and shutil.which("samtools"):
                run_cmd(["samtools", "dict", "-o", str(ref_dict), str(ref_fa)])
            amber_jar = download_file(RESOURCE_URLS["amber_jar"], tool_cache_dir / "amber.jar")
            cobalt_jar = download_file(RESOURCE_URLS["cobalt_jar"], tool_cache_dir / "cobalt.jar")
            purple_jar = download_file(RESOURCE_URLS["purple_jar"], tool_cache_dir / "purple.jar")
            hmf_res = (
                Path(inputs["hmf_resources_dir"]).expanduser().resolve()
                if inputs.get("hmf_resources_dir")
                else ensure_hmf_resources(work_dir, genome_build, ("amber", "cobalt", "purple", "ensembl"))
            )
            ref_ver = "37" if genome_build == "GRCh37" else "38"
            amber_loci = next((p for p in hmf_res.rglob("*GermlineHetPon*.vcf.gz") if p.is_file()), None)
            gc_profile = next((p for p in hmf_res.rglob("*GC_profile*.cnp*") if p.is_file()), None)
            ensembl_dir = next((p.parent for p in hmf_res.rglob("ensembl_gene_data.csv") if p.is_file()), None)
            driver_panel = next((p for p in hmf_res.rglob("*DriverGenePanel*.tsv") if p.is_file()), None)
            somatic_hotspots = next((p for p in hmf_res.rglob("*KnownHotspots.somatic*.vcf*") if p.is_file()), None)
            missing_hmf = [
                k for k, v in (
                    ("reference_fai", Path(str(ref_fa) + ".fai") if Path(str(ref_fa) + ".fai").is_file() else None),
                    ("amber_loci", amber_loci),
                    ("gc_profile", gc_profile),
                    ("ensembl_data_dir", ensembl_dir),
                )
                if v is None
            ]
            if missing_hmf:
                raise RuntimeError(
                    f"Incomplete HMF setup before execution: missing {missing_hmf} under {hmf_res}"
                )
            tum_label = read_bam_sample_name(tum_full_bam) or f"{sample}_tumor"
            norm_label = read_bam_sample_name(norm_full_bam) or f"{sample}_normal"
            if tum_label == norm_label:
                raise RuntimeError(
                    f"Tumor and normal BAMs resolve to the same @RG SM identity {tum_label!r}; refusing self-paired PURPLE run."
                )
            amber_out = out_dir / "amber"
            cobalt_out = out_dir / "cobalt"
            purple_out = out_dir / "purple"
            amber_out.mkdir(exist_ok=True)
            cobalt_out.mkdir(exist_ok=True)
            purple_out.mkdir(exist_ok=True)

            # Share ONE CPU/RAM/I/O budget across concurrent AMBER + COBALT runs.
            total_ram_gb = max(8, int(PLAN.get("recommended_ram_gb") or 16))
            amber_cpus = max(1, ncpu // 2)
            cobalt_cpus = max(1, ncpu - amber_cpus)
            half_ram_gb = max(4, total_ram_gb // 2)
            amber_xmx_gb = _safe_java_xmx_gb(half_ram_gb)
            cobalt_xmx_gb = _safe_java_xmx_gb(max(4, total_ram_gb - half_ram_gb))
            purple_xmx_gb = _safe_java_xmx_gb(total_ram_gb)

            amber_cmd = list(build_amber_command(
                tumor_name=tum_label,
                normal_name=norm_label,
                tumor_bam=str(tum_full_bam),
                normal_bam=str(norm_full_bam),
                ref_genome=str(ref_fa),
                ref_genome_version=ref_ver,
                loci=str(amber_loci),
                output_dir=str(amber_out),
                threads=amber_cpus,
                java_xmx_gb=amber_xmx_gb,
                jar_path=str(amber_jar),
            ))
            cobalt_cmd = list(build_cobalt_command(
                tumor_name=tum_label,
                normal_name=norm_label,
                tumor_bam=str(tum_full_bam),
                normal_bam=str(norm_full_bam),
                ref_genome=str(ref_fa),
                ref_genome_version=ref_ver,
                gc_profile=str(gc_profile),
                output_dir=str(cobalt_out),
                threads=cobalt_cpus,
                java_xmx_gb=cobalt_xmx_gb,
                jar_path=str(cobalt_jar),
            ))

            def _timed_run(label: str, argv: list[str]) -> float:
                t_sub = time.time()
                run_cmd(argv)
                return round(time.time() - t_sub, 2)

            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as hmf_pool:
                f_amber = hmf_pool.submit(_timed_run, "amber", amber_cmd)
                f_cobalt = hmf_pool.submit(_timed_run, "cobalt", cobalt_cmd)
                amber_s = f_amber.result()
                cobalt_s = f_cobalt.result()

            # Barrier verification: require non-empty AMBER and COBALT outputs before launching PURPLE.
            amber_baf = amber_out / f"{tum_label}.amber.baf.tsv.gz"
            cobalt_ratio = cobalt_out / f"{tum_label}.cobalt.ratio.tsv.gz"
            if not any(amber_out.glob("*.amber.baf.tsv*")) or not any(cobalt_out.glob("*.cobalt.ratio.tsv*")):
                raise RuntimeError(
                    f"AMBER/COBALT barrier failed: missing expected outputs under {amber_out} / {cobalt_out}"
                )

            # Validate somatic VCF actual AD/DP fields (never inventing missing normal depths).
            selected_somatic_vcf: str | None = None
            somatic_mode = "no_small_variant"
            somatic_depth_report: dict | None = None
            allow_no_sv = bool(inputs.get("allow_hmf_no_small_variant", False))
            if somatic_vcf_path is not None and somatic_vcf_path.is_file():
                somatic_depth_report = validate_somatic_vcf_depths_inline(
                    somatic_vcf_path,
                    tumor_sample=tum_label,
                    normal_sample=norm_label,
                )
                if somatic_depth_report["usable_for_purple_somatic"]:
                    selected_somatic_vcf = str(somatic_vcf_path)
                    somatic_mode = "with_somatic_vcf"
                elif allow_no_sv and somatic_depth_report["missing_tumor_depth_records"] == 0:
                    somatic_mode = "no_small_variant"
                    _log_event(
                        "hmf_no_small_variant_mode",
                        f"Omitting -somatic_vcf for PURPLE (never inventing missing normal depths): {somatic_depth_report['errors']}",
                        level="WARN",
                    )
                else:
                    raise RuntimeError(
                        f"Somatic VCF {somatic_vcf_path} failed HMF depth/AD validation: {somatic_depth_report['errors']}"
                    )

            selected_sv_vcf = str(sv_vcf_path) if (sv_vcf_path is not None and sv_vcf_path.is_file()) else None
            purple_cmd = list(build_purple_command(
                tumor_name=tum_label,
                normal_name=norm_label,
                amber_dir=str(amber_out),
                cobalt_dir=str(cobalt_out),
                gc_profile=str(gc_profile),
                ref_genome=str(ref_fa),
                ref_genome_version=ref_ver,
                ensembl_data_dir=str(ensembl_dir),
                output_dir=str(purple_out),
                threads=ncpu,
                java_xmx_gb=purple_xmx_gb,
                jar_path=str(purple_jar),
                driver_gene_panel=str(driver_panel) if driver_panel is not None else None,
                somatic_hotspots=str(somatic_hotspots) if somatic_hotspots is not None else None,
                somatic_vcf=selected_somatic_vcf,
                somatic_sv_vcf=selected_sv_vcf,
                no_charts=True,
                somatic_mode=somatic_mode,
            ))
            purple_s = _timed_run("purple", purple_cmd)

            hmf_out_manifest = {
                "schema": HMF_OUTPUT_MANIFEST_SCHEMA,
                "pair_id": f"{sample}_purple",
                "specimen": {
                    "specimen_id": sample,
                    "aliquot_id": inputs.get("purity_aliquot_id"),
                    "fraction": None,
                    "collection_timepoint": None,
                    "anatomic_region": None,
                    "patient_id": sample,
                    "preservation": None,
                },
                "tumor_sample": tum_label,
                "normal_sample": norm_label,
                "output_dir": str(purple_out),
                "somatic_mode": somatic_mode,
                "files": {
                    "purity_tsv": str(purple_out / f"{tum_label}.purple.purity.tsv"),
                    "purity_range_tsv": str(purple_out / f"{tum_label}.purple.purity.range.tsv"),
                    "qc_file": str(purple_out / f"{tum_label}.purple.qc"),
                    "cnv_somatic_tsv": str(purple_out / f"{tum_label}.purple.cnv.somatic.tsv"),
                    "cnv_gene_tsv": str(purple_out / f"{tum_label}.purple.cnv.gene.tsv"),
                    "somatic_vcf_gz": str(purple_out / f"{tum_label}.purple.somatic.vcf.gz") if somatic_mode != "no_small_variant" else None,
                    "sv_vcf_gz": str(purple_out / f"{tum_label}.purple.sv.vcf.gz") if selected_sv_vcf else None,
                    "driver_catalog_tsv": str(purple_out / f"{tum_label}.driver.catalog.somatic.tsv"),
                    "amber_baf_tsv": str(amber_baf),
                    "cobalt_ratio_tsv": str(cobalt_ratio),
                },
                "assay": "dna_long_read" if inputs.get("long_reads") else "dna_wgs",
                "platform": "pacbio_hifi" if inputs.get("minimap2_preset") == "map-hifi" else ("ont" if inputs.get("long_reads") else "illumina"),
                "collection_order": None,
                "library_id": None,
                "source_run_id": PLAN.get("run_id"),
                "genome_build": genome_build,
                "tool_versions": HMF_TOOL_VERSIONS,
            }
            (purple_out / "hmf_output_manifest.json").write_text(json.dumps(hmf_out_manifest, indent=2) + "\\n", encoding="utf-8")
            hmf_receipt = {
                "schema": HMF_RUN_RECEIPT_SCHEMA,
                "pair_id": f"{sample}_purple",
                "specimen_id": sample,
                "tumor_sample": tum_label,
                "normal_sample": norm_label,
                "genome_build": genome_build,
                "somatic_mode": somatic_mode,
                "stage_timings_s": {"amber": amber_s, "cobalt": cobalt_s, "purple": purple_s},
                "total_wall_time_s": round(time.time() - st_t0, 2),
                "peak_rss_mb": _peak_rss_mb(),
                "peak_cpus": ncpu,
                "outputs": hmf_out_manifest,
                "tool_versions": HMF_TOOL_VERSIONS,
                "status": "ok",
                "generated_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
            }
            (purple_out / "hmf_run_receipt.json").write_text(json.dumps(hmf_receipt, indent=2) + "\\n", encoding="utf-8")
            produced = [str(p.relative_to(out_dir)) for p in sorted(purple_out.glob("*")) if p.is_file()]
            manifest["stages"]["purple"] = {
                "status": "ok",
                "elapsed_s": round(time.time() - st_t0, 1),
                "somatic_mode": somatic_mode,
                "stage_timings_s": {"amber": amber_s, "cobalt": cobalt_s, "purple": purple_s},
                "somatic_depth_report": somatic_depth_report,
                "outputs": produced,
            }
        except Exception as exc:
            record_stage_error("purple", exc)
''')

    if tools & {"lilac", "t1k-dna", "mhc-baf", "pbstarphase"}:
        blocks.append('''
    # --- Prepare MHC + APM BAM slices (handles local/remote BAM AND CRAM!) ---
    norm_src = str(norm_full_bam) if norm_full_bam is not None else inputs.get("normal_dna_bam")
    tum_src = str(tum_full_bam) if tum_full_bam is not None else inputs.get("tumor_dna_bam")
    slice_ref: Path | None = None
    if any(str(s or "").lower().split("?", 1)[0].endswith(".cram") for s in (norm_src, tum_src)):
        slice_ref = ensure_reference_fasta(genome_build, inputs.get("reference_fasta"), work_dir)
    if norm_src and norm_slice is None:
        norm_slice = slice_dna_alignment(norm_src, f"{sample}_normal", genome_build, work_dir, ncpu, ref_fa=slice_ref)
    if tum_src:
        tum_slice = slice_dna_alignment(tum_src, f"{sample}_tumor", genome_build, work_dir, ncpu, ref_fa=slice_ref)
''')

    if "lilac" in tools:
        blocks.append('''
    # --- Stage: Hartwig LILAC Class I + II HLA typing, somatic mutations & CN ---
    if "lilac" in stages and (norm_slice is not None or tum_slice is not None) and not stage_already_done("lilac"):
        st_t0 = time.time()
        try:
            ref_fa = ensure_reference_fasta(genome_build, inputs.get("reference_fasta"), work_dir)
            lilac_jar = download_file(RESOURCE_URLS["lilac_jar"], tool_cache_dir / "lilac_v2.0.1.jar")
            hmf_dir = (
                Path(inputs["hmf_resources_dir"]).expanduser().resolve()
                if inputs.get("hmf_resources_dir")
                else ensure_hmf_resources(work_dir, genome_build, ("lilac",))
            )
            flat_res = work_dir / "lilac_resource_dir"
            flat_res.mkdir(exist_ok=True)
            csvs = [p for p in sorted(hmf_dir.rglob("*.csv")) if p.is_file()]
            want_ver = "37" if genome_build == "GRCh37" else "38"
            other_ver = "38" if want_ver == "37" else "37"
            for p in csvs:
                if other_ver in p.parts and any(want_ver in q.parts and q.name == p.name for q in csvs):
                    continue
                shutil.copy2(p, flat_res / p.name)
            lilac_out = out_dir / "lilac"
            lilac_out.mkdir(exist_ok=True)
            purple_cn: Path | None = None
            hmf_manifest_p = out_dir / "purple" / "hmf_output_manifest.json"
            if hmf_manifest_p.is_file():
                try:
                    hmf_m = json.loads(hmf_manifest_p.read_text(encoding="utf-8"))
                    cand_cn = Path(hmf_m.get("files", {}).get("cnv_gene_tsv") or "")
                    if cand_cn.is_file():
                        purple_cn = cand_cn
                except (OSError, ValueError):
                    purple_cn = None
            if purple_cn is None:
                purple_cn = next(iter(out_dir.rglob("*.purple.cnv.gene.tsv")), None)
            cmd = list(build_lilac_command(
                sample_name=sample,
                ref_genome=str(ref_fa),
                ref_genome_version="V37" if genome_build == "GRCh37" else "V38",
                resource_dir=str(flat_res),
                output_dir=str(lilac_out),
                threads=ncpu,
                reference_bam=str(norm_slice) if norm_slice is not None else None,
                tumor_bam=str(tum_slice) if tum_slice is not None else None,
                gene_copy_number=str(purple_cn) if purple_cn is not None else None,
                write_types="SUMMARY",
                java_xmx_gb=6,
                jar_path=str(lilac_jar),
            ))
            run_cmd(cmd)
            for a in parse_lilac_alleles(lilac_out / f"{sample}.lilac.tsv"):
                if a not in discovered_alleles:
                    discovered_alleles.append(a)
            manifest["stages"]["lilac"] = {"status": "ok", "elapsed_s": round(time.time() - st_t0, 1), "outputs": [str(p.relative_to(out_dir)) for p in sorted(lilac_out.glob("*.tsv"))]}
        except Exception as exc:
            record_stage_error("lilac", exc)
''')

    if "t1k-dna" in tools:
        blocks.append('''
    # --- Stage: T1K DNA cross-species MHC genotyping ---
    if "t1k-dna" in stages and (norm_slice is not None or tum_slice is not None) and not stage_already_done("t1k-dna"):
        st_t0 = time.time()
        try:
            t1k_dna_out = out_dir / "t1k_dna"
            t1k_dna_out.mkdir(exist_ok=True)
            produced = []
            read_counts = {}
            typing_results = {}
            threads = max(1, ncpu - int("pbstarphase" in stages))
            for role, bam_p in (("normal", norm_slice), ("tumor", tum_slice)):
                if bam_p is None:
                    continue
                label = f"{sample}_{role}_dna"
                result = type_dna_reads(bam_p, label, work_dir, t1k_dna_out, threads)
                typing_results[role] = result
                read_counts[role] = result["reads"]
                gt = t1k_dna_out / f"{label}_genotype.tsv"
                produced.append(str(gt.relative_to(out_dir)))
                if role == "normal" or norm_slice is None:
                    discovered_alleles.extend(a for a in result["alleles"] if a not in discovered_alleles)
            manifest["stages"]["t1k-dna"] = {"status": "ok", "elapsed_s": round(time.time() - st_t0, 1),
                                             "reads": read_counts, "typing": typing_results, "outputs": produced}
        except Exception as exc:
            record_stage_error("t1k-dna", exc)
''')

    if "pbstarphase" in tools:
        blocks.append("""
    if starphase_future is not None:
        try:
            starphase_elapsed = starphase_future.result()
            if not json.loads(starphase_output.read_text()).get("gene_details"):
                raise ValueError("No pb-StarPhase genotype results")
            manifest["stages"]["pbstarphase"] = {
                "status": "ok", "outputs": [starphase_output.name], "version": "2.3.0", "database": "20261030",
                "elapsed_s": round(starphase_elapsed, 1),
            }
        except Exception as exc:
            record_stage_error("pbstarphase", exc)
        finally:
            starphase_pool.shutdown()
""")

    if "mhc-baf" in tools:
        blocks.append('''
    # --- Stage: Orthogonal chr6p MHC & chr15q21 B2M germline BAF audit ---
    if "mhc-baf" in stages and norm_slice is not None and tum_slice is not None and not stage_already_done("mhc-baf"):
        st_t0 = time.time()
        try:
            import pysam

            ref_fa = ensure_reference_fasta(genome_build, inputs.get("reference_fasta"), work_dir)
            joint_vcf = work_dir / "mhc_apm_joint.vcf.gz"
            run_cmd(
                f"bcftools mpileup -f {shlex.quote(str(ref_fa))} -q 20 -Q 20 -a FORMAT/AD,FORMAT/DP -Ou "
                f"{shlex.quote(str(norm_slice))} {shlex.quote(str(tum_slice))} "
                f"| bcftools call -mv -Oz -o {shlex.quote(str(joint_vcf))} && tabix -p vcf {shlex.quote(str(joint_vcf))}"
            )
            prefix = detect_bam_chr_prefix(str(norm_slice))
            baf_windows = (
                {"chr6p_MHC": (f"{prefix}6", 28_000_000, 34_000_000), "chr6p_HLA_ClassI": (f"{prefix}6", 29_800_000, 31_500_000), "chr6p_control": (f"{prefix}6", 45_000_000, 46_000_000), "chr6q_control": (f"{prefix}6", 100_000_000, 101_000_000), "chr15q_B2M": (f"{prefix}15", 44_950_000, 45_050_000)}
                if genome_build == "GRCh37"
                else {"chr6p_MHC": (f"{prefix}6", 28_500_000, 33_600_000), "chr6p_HLA_ClassI": (f"{prefix}6", 29_900_000, 31_400_000), "chr6p_control": (f"{prefix}6", 45_000_000, 46_000_000), "chr6q_control": (f"{prefix}6", 100_000_000, 101_000_000), "chr15q_B2M": (f"{prefix}15", 44_650_000, 44_800_000)}
            )
            baf_summary: dict = {}
            vf = pysam.VariantFile(str(joint_vcf))
            for label, (chrom, start, end) in baf_windows.items():
                minor_bafs: list[float] = []
                for rec in vf.fetch(chrom, start, end):
                    if len(rec.ref) != 1 or not rec.alts or any(len(a) != 1 for a in rec.alts):
                        continue
                    ad_n, ad_t = rec.samples[0].get("AD"), rec.samples[1].get("AD")
                    if not ad_n or not ad_t or len(ad_n) < 2 or len(ad_t) < 2:
                        continue
                    dp_n, dp_t = ad_n[0] + ad_n[1], ad_t[0] + ad_t[1]
                    if dp_n >= 15 and dp_t >= 15 and 0.30 <= (ad_n[1] / dp_n) <= 0.70:
                        vaf_t = ad_t[1] / dp_t
                        minor_bafs.append(min(vaf_t, 1.0 - vaf_t))
                baf_summary[label] = {
                    "n_germline_het_snps": len(minor_bafs),
                    "median_minor_baf": round(statistics.median(minor_bafs), 4) if minor_bafs else None,
                    "frac_near_loh_le_0.10": round(sum(1 for b in minor_bafs if b <= 0.10) / len(minor_bafs), 4) if minor_bafs else None,
                }
            baf_path = out_dir / "mhc_baf_audit.json"
            baf_path.write_text(json.dumps(baf_summary, indent=2), encoding="utf-8")
            manifest["stages"]["mhc-baf"] = {"status": "ok", "elapsed_s": round(time.time() - st_t0, 1), "outputs": [str(baf_path.relative_to(out_dir))]}
        except Exception as exc:
            record_stage_error("mhc-baf", exc)
''')

    if "modkit" in tools:
        blocks.append('''
    # --- Stage: modkit (ONT Rust) 5mC/5hmC methylation pileup ---
    if "modkit" in stages and (tum_full_bam is not None or norm_full_bam is not None) and not stage_already_done("modkit"):
        st_t0 = time.time()
        try:
            ref_fa = ensure_reference_fasta(genome_build, inputs.get("reference_fasta"), work_dir)
            mk_bin = shutil.which("modkit")
            if mk_bin is None:
                raise RuntimeError("modkit not found on PATH; install ONT modkit (Rust).")
            mk_out = out_dir / "modkit"
            mk_out.mkdir(exist_ok=True)
            produced_mk: list[str] = []
            for label, bam_p in (("normal", norm_full_bam), ("tumor", tum_full_bam)):
                if bam_p is None or not bam_p.is_file():
                    continue
                bed_p = mk_out / f"{sample}_{label}.bedMethyl"
                run_cmd([mk_bin, "pileup", str(bam_p), str(bed_p), "--ref", str(ref_fa), "--threads", str(ncpu), "--cpg"])
                produced_mk.append(str(bed_p.relative_to(out_dir)))
            manifest["stages"]["modkit"] = {"status": "ok", "elapsed_s": round(time.time() - st_t0, 1), "outputs": produced_mk}
        except Exception as exc:
            record_stage_error("modkit", exc)
''')

    if "trgt" in tools:
        blocks.append('''
    # --- Stage: TRGT (PacBio Rust) tandem repeat / MSI genotyping ---
    if "trgt" in stages and tum_full_bam is not None and not stage_already_done("trgt"):
        st_t0 = time.time()
        try:
            ref_fa = ensure_reference_fasta(genome_build, inputs.get("reference_fasta"), work_dir)
            trgt_bin = shutil.which("trgt")
            if trgt_bin is None:
                raise RuntimeError("trgt not found on PATH; install PacBio TRGT or use container ajslee/trgt:4.0.0.")
            trgt_out = out_dir / "trgt"
            trgt_out.mkdir(exist_ok=True)
            out_pref = trgt_out / f"{sample}.trgt"
            run_cmd([trgt_bin, "genotype", "--genome", str(ref_fa), "--reads", str(tum_full_bam), "--output-prefix", str(out_pref), "--threads", str(ncpu)])
            produced_tr = [str(p.relative_to(out_dir)) for p in sorted(trgt_out.glob("*")) if p.is_file()]
            manifest["stages"]["trgt"] = {"status": "ok", "elapsed_s": round(time.time() - st_t0, 1), "outputs": produced_tr}
        except Exception as exc:
            record_stage_error("trgt", exc)
''')

    if "star" in tools:
        blocks.append('''
    # --- Stage: STAR 2-pass chimeric RNA alignment (Pass 1 streams via tee-FIFO when remote) ---
    if "star" in stages and (rna_r1 is not None or inputs.get("rna_fastq_1")):
        if stage_already_done("star"):
            rna_bam_path = stage_resumed_output("star", (".bam", ".cram")) or rna_bam_path
        else:
            st_t0 = time.time()
            try:
                def _probe_host_gpu_vram_gb() -> tuple[int, int]:
                    if shutil.which("nvidia-smi") is None:
                        return 0, 0
                    try:
                        out = subprocess.check_output(
                            ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
                            text=True,
                            stderr=subprocess.DEVNULL,
                            timeout=10,
                        )
                    except Exception:
                        return 0, 0
                    mibs = [float(ln.strip()) for ln in out.splitlines() if ln.strip().replace(".", "", 1).isdigit()]
                    if not mibs:
                        return 0, 0
                    return len(mibs), int(round(min(mibs) / 1024.0))

                star_accel_pol = str((inputs.get("stage_acceleration") or {}).get("star", "auto")).strip().lower()
                host_gpus, host_vram_gb = _probe_host_gpu_vram_gb()
                has_pbrun = shutil.which("pbrun")
                use_pbrun_rna = False
                if star_accel_pol == "gpu":
                    if has_pbrun is None:
                        raise RuntimeError("star forced to GPU but pbrun is not installed on this machine.")
                    use_pbrun_rna = True
                elif star_accel_pol != "cpu":
                    use_pbrun_rna = has_pbrun is not None and (
                        (host_gpus > 0 and host_vram_gb >= 24) or bool(inputs.get("use_gpu"))
                    )
                pbrun_bin = has_pbrun if use_pbrun_rna else None
                star_idx = inputs.get("star_index")
                star_bin = shutil.which("STAR")
                if star_bin is None and (pbrun_bin is None or not star_idx):
                    star_tar = download_file(RESOURCE_URLS["star_tar"], work_dir / "star.tar.gz")
                    run_cmd(["tar", "-xzf", str(star_tar), "-C", str(work_dir)])
                    star_bin = str(
                        next(
                            (p for p in work_dir.rglob("Linux_x86_64_static/STAR") if p.is_file()),
                            next(p for p in work_dir.rglob("STAR") if p.is_file() and os.access(p, os.X_OK)),
                        )
                    )
                if not star_idx:
                    assert star_bin is not None
                    ref_fa = ensure_reference_fasta(genome_build, inputs.get("reference_fasta"), work_dir)
                    idx_dir = work_dir / "star_index"
                    idx_dir.mkdir(exist_ok=True)
                    idx_cmd = [star_bin, "--runMode", "genomeGenerate", "--runThreadN", str(ncpu), "--genomeDir", str(idx_dir), "--genomeFastaFiles", str(ref_fa)]
                    gtf_path = ensure_annotation_gtf(genome_build, inputs.get("annotation_gtf"), work_dir, is_human=is_human)
                    if gtf_path is not None:
                        idx_cmd.extend(["--sjdbGTFfile", str(gtf_path)])
                    run_cmd(idx_cmd)
                    star_idx = str(idx_dir)
                star_out = out_dir / "star"
                star_out.mkdir(exist_ok=True)
                raw_rna_r1 = inputs.get("rna_fastq_1")
                raw_rna_r2 = inputs.get("rna_fastq_2")
                allow_stream = bool(inputs.get("stream_inputs", True))
                star_input_mode = "local"
                if pbrun_bin is not None:
                    if rna_r1 is None and raw_rna_r1:
                        rna_r1 = fetch_local(raw_rna_r1, work_dir)
                        rna_r2 = fetch_local(raw_rna_r2, work_dir) if raw_rna_r2 else None
                    ref_fa = ensure_reference_fasta(genome_build, inputs.get("reference_fasta"), work_dir)
                    rna_bam_path = star_out / f"{sample}.Aligned.sortedByCoord.out.bam"
                    pb_cmd = [
                        pbrun_bin, "rna_fq2bam",
                        *(["--in-fq", str(rna_r1), str(rna_r2)] if rna_r2 is not None else ["--in-se-fq", str(rna_r1)]),
                        "--ref", str(ref_fa),
                        "--genome-lib-dir", str(star_idx),
                        "--output-dir", str(star_out),
                        "--out-bam", str(rna_bam_path),
                        "--two-pass-mode", "Basic",
                        "--min-chim-segment", "12",
                        "--min-chim-overhang", "10",
                        "--max-chim-multimap", "50",
                        "--out-chim-type", "WithinBAM_SoftClip",
                        "--gpusort",
                        "--gpuwrite",
                    ]
                    if str(rna_r1).endswith(".gz"):
                        pb_cmd.extend(["--read-files-command", "zcat"])
                    run_cmd(pb_cmd)
                    star_input_mode = "parabricks_gpu"
                elif rna_r1 is None and raw_rna_r1 and is_remote_uri(raw_rna_r1) and allow_stream:
                    # Pass 1 streams immediately from cloud via POSIX FIFO while tee-caching to work_dir!
                    pass1_dir = work_dir / "star_pass1"
                    pass1_dir.mkdir(exist_ok=True)
                    cached_r1 = work_dir / (Path(str(raw_rna_r1).split("?", 1)[0]).name or "rna_R1.fq.gz")
                    cached_r2 = (
                        work_dir / (Path(str(raw_rna_r2).split("?", 1)[0]).name or "rna_R2.fq.gz")
                        if raw_rna_r2
                        else None
                    )
                    with ExitStack() as stack:
                        fifo_r1, _ = stack.enter_context(open_streamed_input(raw_rna_r1, work_dir, allow_stream=True, tee_to=cached_r1))
                        p1_reads = [str(fifo_r1)]
                        if raw_rna_r2 and cached_r2 is not None:
                            fifo_r2, _ = stack.enter_context(open_streamed_input(raw_rna_r2, work_dir, allow_stream=True, tee_to=cached_r2))
                            p1_reads.append(str(fifo_r2))
                        p1_cmd = [
                            star_bin, "--runThreadN", str(ncpu), "--genomeDir", str(star_idx),
                            "--readFilesIn", *p1_reads, "--outFileNamePrefix", str(pass1_dir / f"{sample}.pass1."),
                            "--outSAMtype", "None",
                        ]
                        if str(cached_r1).endswith(".gz"):
                            p1_cmd.extend(["--readFilesCommand", "zcat"])
                        run_cmd(p1_cmd)
                    rna_r1 = cached_r1
                    rna_r2 = cached_r2
                    sj_tab = pass1_dir / f"{sample}.pass1.SJ.out.tab"
                    read_files = [str(rna_r1)] + ([str(rna_r2)] if rna_r2 is not None else [])
                    p2_cmd = [
                        star_bin, "--runThreadN", str(ncpu), "--genomeDir", str(star_idx),
                        "--readFilesIn", *read_files, "--outFileNamePrefix", str(star_out / f"{sample}."),
                        "--outSAMtype", "BAM", "SortedByCoordinate",
                        "--chimSegmentMin", "12", "--chimJunctionOverhangMin", "12",
                        "--chimOutType", "WithinBAM", "SoftClip", "--chimOutJunctionFormat", "1",
                        "--peOverlapNbasesMin", "10", "--peOverlapMMp", "0.1",
                    ]
                    if sj_tab.is_file():
                        p2_cmd.extend(["--sjdbFileChrStartEnd", str(sj_tab)])
                    if str(rna_r1).endswith(".gz"):
                        p2_cmd.extend(["--readFilesCommand", "zcat"])
                    run_cmd(p2_cmd)
                    star_input_mode = "stream_pass1_tee"
                else:
                    if rna_r1 is None and raw_rna_r1:
                        rna_r1 = fetch_local(raw_rna_r1, work_dir)
                        rna_r2 = fetch_local(raw_rna_r2, work_dir) if raw_rna_r2 else None
                        star_input_mode = "staged_download"
                    read_files = [str(rna_r1)] + ([str(rna_r2)] if rna_r2 is not None else [])
                    cmd = [
                        star_bin, "--runThreadN", str(ncpu), "--genomeDir", str(star_idx),
                        "--readFilesIn", *read_files, "--outFileNamePrefix", str(star_out / f"{sample}."),
                        "--outSAMtype", "BAM", "SortedByCoordinate", "--twopassMode", "Basic",
                        "--chimSegmentMin", "12", "--chimJunctionOverhangMin", "12",
                        "--chimOutType", "WithinBAM", "SoftClip", "--chimOutJunctionFormat", "1",
                        "--peOverlapNbasesMin", "10", "--peOverlapMMp", "0.1",
                    ]
                    if str(rna_r1).endswith(".gz"):
                        cmd.extend(["--readFilesCommand", "zcat"])
                    run_cmd(cmd)
                rna_bam_path = star_out / f"{sample}.Aligned.sortedByCoord.out.bam"
                run_cmd(["samtools", "index", "-@", str(ncpu), str(rna_bam_path)])
                rna_qc_summary = alignment_summary(rna_bam_path)
                qc_doc = manifest.get("alignment_qc")
                if not isinstance(qc_doc, dict):
                    qc_doc = {"status": "ok", "alignments": {}, "dna_pair": {"status": "not_assessed"}}
                qc_doc.setdefault("alignments", {})["rna"] = {
                    k: v for k, v in rna_qc_summary.items() if k != "lengths"
                }
                manifest["alignment_qc"] = qc_doc
                (out_dir / "alignment_qc.json").write_text(json.dumps(qc_doc, indent=2) + "\\n", encoding="utf-8")
                manifest["stages"]["star"] = {"status": "ok", "elapsed_s": round(time.time() - st_t0, 1), "input_mode": star_input_mode, "outputs": [str(rna_bam_path.relative_to(out_dir))]}
            except Exception as exc:
                record_stage_error("star", exc)
''')

    if "arriba" in tools:
        blocks.append('''
    # --- Stage: Arriba RNA gene-fusion calling on STAR chimeric BAM (decodes CRAM if needed) ---
    if "arriba" in stages and rna_bam_path is not None and not stage_already_done("arriba"):
        st_t0 = time.time()
        try:
            ref_fa = ensure_reference_fasta(genome_build, inputs.get("reference_fasta"), work_dir)
            arriba_bam = rna_bam_path
            if str(arriba_bam).lower().endswith(".cram"):
                converted_bam = work_dir / f"{sample}.rna_for_arriba.bam"
                run_cmd(["samtools", "view", "-@", str(ncpu), "-T", str(ref_fa), "-b", "-o", str(converted_bam), str(arriba_bam)])
                run_cmd(["samtools", "index", "-@", str(ncpu), str(converted_bam)])
                arriba_bam = converted_bam
            arriba_bin = shutil.which("arriba")
            if arriba_bin is None:
                arriba_tar = download_file(RESOURCE_URLS["arriba_tar"], work_dir / "arriba.tar.gz")
                run_cmd(["tar", "-xzf", str(arriba_tar), "-C", str(work_dir)])
                arriba_bin = str(next(p for p in work_dir.rglob("arriba") if p.is_file() and p.parent.name.startswith("arriba")))
            arriba_out = out_dir / "arriba"
            arriba_out.mkdir(exist_ok=True)
            gtf_path = ensure_annotation_gtf(genome_build, inputs.get("annotation_gtf"), work_dir, is_human=is_human)
            if gtf_path is None:
                raise RuntimeError("Arriba requires --annotation-gtf matching reference_fasta.")
            fusions_tsv = arriba_out / "fusions.tsv"
            arriba_cmd = [arriba_bin, "-x", str(arriba_bam), "-a", str(ref_fa), "-g", str(gtf_path), "-o", str(fusions_tsv), "-O", str(arriba_out / "fusions.discarded.tsv")]
            arriba_db_dir = Path(arriba_bin).resolve().parent / "database"
            if arriba_db_dir.is_dir():
                gb_low = genome_build.lower()
                if is_human:
                    build_tok = "GRCh37" if genome_build == "GRCh37" else "GRCh38"
                elif "mm10" in gb_low or "grcm38" in gb_low:
                    build_tok = "GRCm38"
                elif "mm39" in gb_low or "grcm39" in gb_low:
                    build_tok = "GRCm39"
                else:
                    build_tok = ""
                if build_tok:
                    bl = next((p for p in sorted(arriba_db_dir.glob(f"blacklist_*{build_tok}*")) if p.is_file()), None)
                    kf = next((p for p in sorted(arriba_db_dir.glob(f"known_fusions_*{build_tok}*")) if p.is_file()), None)
                    pd_gff = next((p for p in sorted(arriba_db_dir.glob(f"protein_domains_*{build_tok}*")) if p.is_file()), None)
                    if bl is not None:
                        arriba_cmd.extend(["-b", str(bl)])
                    if kf is not None:
                        arriba_cmd.extend(["-k", str(kf), "-t", str(kf)])
                    if pd_gff is not None:
                        arriba_cmd.extend(["-p", str(pd_gff)])
            sv_wired: str | None = None
            if sv_vcf_path is not None and sv_vcf_path.is_file():
                arriba_cmd.extend(["-d", str(sv_vcf_path)])
                sv_wired = str(sv_vcf_path)
            run_cmd(arriba_cmd)
            arriba_meta: dict = {"status": "ok", "elapsed_s": round(time.time() - st_t0, 1), "outputs": [str(fusions_tsv.relative_to(out_dir))]}
            if sv_wired is not None:
                arriba_meta["sv_vcf_used"] = sv_wired
            manifest["stages"]["arriba"] = arriba_meta
        except Exception as exc:
            record_stage_error("arriba", exc)
''')

    if "t1k-rna" in tools:
        blocks.append('''
    # --- Stage: T1K RNA allele-specific MHC + TAP1/TAP2 expression ---
    if "t1k-rna" in stages and rna_r1 is not None and not stage_already_done("t1k-rna"):
        st_t0 = time.time()
        try:
            t1k_dir, hlaidx = ensure_t1k(work_dir, ncpu)
            ref_rna_fa = hlaidx / "hlaidx_rna_seq.fa"
            t1k_rna_out = out_dir / "t1k_rna"
            t1k_rna_out.mkdir(exist_ok=True)
            cmd = [str(t1k_dir / "run-t1k"), "-1" if rna_r2 is not None else "-u", str(rna_r1)]
            if rna_r2 is not None:
                cmd.extend(["-2", str(rna_r2)])
            cmd.extend(["--preset", "hla", "-f", str(ref_rna_fa), "-t", str(ncpu), "-o", f"{sample}_rna", "--od", str(t1k_rna_out)])
            gt = t1k_rna_out / f"{sample}_rna_genotype.tsv"
            gt.unlink(missing_ok=True)
            run_cmd(cmd)
            if not gt.is_file() or not gt.stat().st_size:
                raise ValueError("T1K RNA produced no genotype table")
            manifest["stages"]["t1k-rna"] = {"status": "ok", "elapsed_s": round(time.time() - st_t0, 1), "outputs": [str(gt.relative_to(out_dir))] if gt.exists() else []}
        except Exception as exc:
            record_stage_error("t1k-rna", exc)
''')

    if "arcashla" in tools:
        blocks.append('''
    # --- Stage: arcasHLA RNA HLA genotyping & quantification ---
    if "arcashla" in stages and rna_bam_path is not None and not stage_already_done("arcashla"):
        st_t0 = time.time()
        try:
            arcas_dir = work_dir / "arcasHLA"
            if not arcas_dir.exists():
                run_cmd(["git", "clone", "--depth", "1", "https://github.com/RabadanLab/arcasHLA.git", str(arcas_dir)])
            arcas_out = out_dir / "arcashla"
            arcas_out.mkdir(exist_ok=True)
            run_cmd([str(arcas_dir / "arcasHLA"), "extract", str(rna_bam_path), "-o", str(work_dir), "-t", str(ncpu)])
            fqs = sorted(work_dir.glob("*.extracted.*.fq.gz"))
            run_cmd([str(arcas_dir / "arcasHLA"), "genotype", *[str(f) for f in fqs], "-o", str(arcas_out), "-t", str(ncpu)])
            run_cmd([str(arcas_dir / "arcasHLA"), "quant", "--ref", str(arcas_out), *[str(f) for f in fqs], "-o", str(arcas_out), "-t", str(ncpu)])
            manifest["stages"]["arcashla"] = {"status": "ok", "elapsed_s": round(time.time() - st_t0, 1), "outputs": [str(p.relative_to(out_dir)) for p in sorted(arcas_out.glob("*.tsv"))]}
        except Exception as exc:
            record_stage_error("arcashla", exc)
''')

    if "piscem" in tools:
        blocks.append('''
    # --- Stage: COMBINE-lab piscem + piscem-infer (fast tiny-RAM Rust bulk RNA TPM) ---
    if "piscem" in stages and rna_r1 is not None and cdna_fa is not None and not stage_already_done("piscem"):
        st_t0 = time.time()
        try:
            piscem_bin = shutil.which("piscem")
            if piscem_bin is None:
                run_cmd(["cargo", "install", "--locked", "piscem"])
                piscem_bin = str(Path.home() / ".cargo" / "bin" / "piscem")
            infer_bin = shutil.which("piscem-infer")
            if infer_bin is None:
                run_cmd(["cargo", "install", "--locked", "--git", RESOURCE_URLS["piscem_infer_repo"]])
                infer_bin = str(Path.home() / ".cargo" / "bin" / "piscem-infer")
            idx_prefix = work_dir / "piscem_idx" / "tx_idx"
            idx_prefix.parent.mkdir(exist_ok=True)
            build_work = work_dir / "piscem_build_work"
            build_work.mkdir(exist_ok=True)
            run_cmd([piscem_bin, "build", "-s", str(cdna_fa), "-k", "31", "-m", "19", "-t", str(ncpu), "--work-dir", str(build_work), "-o", str(idx_prefix)])
            piscem_out = out_dir / "piscem"
            piscem_out.mkdir(exist_ok=True)
            map_dir = work_dir / "piscem_map"
            map_dir.mkdir(exist_ok=True)
            map_stem = map_dir / sample
            map_cmd = [piscem_bin, "map-bulk", "-i", str(idx_prefix), "-t", str(ncpu), "-o", str(map_stem)]
            if rna_r2 is not None:
                map_cmd.extend(["-1", str(rna_r1), "-2", str(rna_r2)])
            else:
                map_cmd.extend(["-r", str(rna_r1)])
            run_cmd(map_cmd)
            quant_prefix = piscem_out / sample
            infer_cmd = [infer_bin, "quant", "-i", str(map_stem), "-l", "auto", "-t", str(ncpu), "-o", str(quant_prefix)]
            if rna_r2 is None:
                infer_cmd.extend(["--fld-mean", "200", "--fld-sd", "30"])
            Path(f"{quant_prefix}.quant").unlink(missing_ok=True)
            run_cmd(infer_cmd)
            quant_file = Path(f"{quant_prefix}.quant")
            gene_tsv = out_dir / "gene_expression.tsv"
            rollup_gencode_quant_to_gene_tsv(quant_file, gene_tsv, transcript_to_gene=tx_to_gene,
                                             id_col="target_name", tpm_col="tpm")
            manifest["stages"]["piscem"] = {"status": "ok", "elapsed_s": round(time.time() - st_t0, 1), "outputs": [str(p.relative_to(out_dir)) for p in (quant_file, gene_tsv) if p.is_file()]}
        except Exception as exc:
            record_stage_error("piscem", exc)
''')

    if "skera" in tools:
        blocks.append('''
    # --- Stage: PacBio skera (Kinnex / MAS-Iso-Seq S-read deconcatenation) ---
    if stage_already_done("skera"):
        kinnex_seg_bam = stage_resumed_output("skera", (".bam",))
    elif "skera" in stages:
        st_t0 = time.time()
        try:
            skera_bin = shutil.which("skera")
            if skera_bin is None:
                raise RuntimeError("skera not found on PATH; run inside quay.io/biocontainers/pbskera:1.4.0--h9ee0642_0.")
            src_raw = inputs.get("rna_ubam") or inputs.get("rna_bam")
            if not src_raw:
                raise RuntimeError("skera requires raw Kinnex reads in BAM format")
            src_local = fetch_local(src_raw, work_dir)
            adapters_p = fetch_local(inputs["kinnex_adapters"], work_dir)
            skera_dir = out_dir / "skera"
            skera_dir.mkdir(exist_ok=True)
            kinnex_seg_bam = skera_dir / f"{sample}.skera.segmented.bam"
            run_cmd([skera_bin, "split", "-j", str(ncpu), str(src_local), str(adapters_p), str(kinnex_seg_bam)])
            manifest["stages"]["skera"] = {
                "status": "ok",
                "elapsed_s": round(time.time() - st_t0, 1),
                "outputs": [str(kinnex_seg_bam.relative_to(out_dir))] if kinnex_seg_bam.is_file() else [],
            }
        except Exception as exc:
            record_stage_error("skera", exc)
''')

    if "isoseq" in tools:
        blocks.append('''
    # --- Stage: PacBio Iso-Seq (lima -> tag -> refine -> correct [isolated high-RAM] -> groupdedup -> splice:hq align) ---
    if stage_already_done("isoseq"):
        dedup_bam = stage_resumed_output("isoseq", (".dedup.bam",))
        isoseq_bam = stage_resumed_output("isoseq", (".aligned.bam",))
        rna_bam_path = isoseq_bam
    elif "isoseq" in stages:
        st_t0 = time.time()
        try:
            lima_bin = shutil.which("lima")
            iso_bin = shutil.which("isoseq")
            if lima_bin is None or iso_bin is None:
                raise RuntimeError("lima and isoseq must be on PATH; run inside ajslee/isoseq:4.0.0.")
            seg_src = kinnex_seg_bam or (fetch_local(inputs["rna_bam"], work_dir) if inputs.get("rna_bam") else (fetch_local(inputs["rna_fastq_1"], work_dir) if inputs.get("rna_fastq_1") else None))
            if seg_src is None:
                raise RuntimeError("isoseq requires Kinnex segmented BAM (from skera) or --rna-bam / --rna-fastq-1.")
            iso_dir = out_dir / "isoseq"
            iso_dir.mkdir(exist_ok=True)
            primers_p = fetch_local(inputs["isoseq_primers"], work_dir)
            wl_p = fetch_local(inputs["barcode_whitelist"], work_dir)
            fl_bam = work_dir / f"{sample}.fl.bam"
            flt_bam = work_dir / f"{sample}.flt.bam"
            fltnc_bam = work_dir / f"{sample}.fltnc.bam"
            corr_bam = work_dir / f"{sample}.corrected.bam"
            dedup_bam = iso_dir / f"{sample}.isoseq.dedup.bam"
            run_cmd([lima_bin, "--isoseq", "--num-threads", str(ncpu), str(seg_src), str(primers_p), str(fl_bam)])
            run_cmd([iso_bin, "tag", "--design", "T-12U-16B", "-j", str(ncpu), str(fl_bam), str(flt_bam)])
            run_cmd([iso_bin, "refine", "--require-polya", "-j", str(ncpu), str(flt_bam), str(primers_p), str(fltnc_bam)])
            run_cmd([iso_bin, "correct", "--barcodes", str(wl_p), "-j", str(ncpu), str(fltnc_bam), str(corr_bam)])
            run_cmd([iso_bin, "groupdedup", "-j", str(ncpu), str(corr_bam), str(dedup_bam)])
            ref_fa = ensure_reference_fasta(genome_build, inputs.get("reference_fasta"), work_dir)
            mm_bin = ensure_minimap2(work_dir)
            isoseq_bam = iso_dir / f"{sample}.isoseq.aligned.bam"
            run_cmd(
                f"samtools fastq -@ {ncpu} -T CB,XM,UB,XU {shlex.quote(str(dedup_bam))} "
                f"| {shlex.quote(str(mm_bin))} -y -ax splice:hq -uf --secondary=no -t {ncpu} {shlex.quote(str(ref_fa))} - "
                f"| samtools sort -@ {ncpu} -o {shlex.quote(str(isoseq_bam))} - "
                f"&& samtools index -@ {ncpu} {shlex.quote(str(isoseq_bam))}"
            )
            rna_bam_path = isoseq_bam
            manifest["stages"]["isoseq"] = {
                "status": "ok",
                "elapsed_s": round(time.time() - st_t0, 1),
                "outputs": [str(p.relative_to(out_dir)) for p in (dedup_bam, isoseq_bam) if p.is_file()],
            }
        except Exception as exc:
            record_stage_error("isoseq", exc)
''')

    if "pbfusion" in tools:
        blocks.append('''
    # --- Stage: PacBio pbfusion (Rust full-length long-read RNA gene fusion discovery) ---
    if "pbfusion" in stages and not stage_already_done("pbfusion"):
        st_t0 = time.time()
        try:
            pbf_bin = shutil.which("pbfusion")
            if pbf_bin is None:
                raise RuntimeError("pbfusion not found on PATH; run inside ajslee/pbfusion:0.5.1.")
            bam_in = isoseq_bam or rna_bam_path
            if bam_in is None:
                raise RuntimeError("pbfusion requires an aligned PacBio RNA BAM (from isoseq or --rna-bam).")
            gtf_p = ensure_annotation_gtf(genome_build, inputs.get("annotation_gtf"), work_dir, is_human=is_human)
            if gtf_p is None:
                raise RuntimeError("pbfusion requires --annotation-gtf.")
            pbf_dir = out_dir / "pbfusion"
            pbf_dir.mkdir(exist_ok=True)
            out_pref = pbf_dir / sample
            run_cmd([pbf_bin, "discover", "--threads", str(ncpu), "--gtf", str(gtf_p), "--output-prefix", str(out_pref), str(bam_in)])
            produced = [str(p.relative_to(out_dir)) for p in sorted(pbf_dir.glob("*")) if p.is_file()]
            manifest["stages"]["pbfusion"] = {"status": "ok", "elapsed_s": round(time.time() - st_t0, 1), "outputs": produced}
        except Exception as exc:
            record_stage_error("pbfusion", exc)
''')

    if "oarfish" in tools:
        blocks.append('''
    # --- Stage: COMBINE-lab oarfish (Rust coverage-aware long-read RNA-seq TPM) ---
    if "oarfish" in stages and (rna_r1 is not None or isoseq_bam is not None or inputs.get("rna_ubam")) and cdna_fa is not None and not stage_already_done("oarfish"):
        st_t0 = time.time()
        try:
            oarfish_bin = shutil.which("oarfish")
            if oarfish_bin is None:
                run_cmd(["cargo", "install", "--locked", "oarfish", "--version", "0.14.0"])
                oarfish_bin = str(Path.home() / ".cargo" / "bin" / "oarfish")
            mm_bin = ensure_minimap2(work_dir)
            tx_bam = work_dir / f"{sample}.longread_tx.bam"
            rna_src_desc = str(inputs.get("rna_ubam") or inputs.get("rna_fastq_1") or rna_r1 or "").lower()
            tx_preset = (
                "map-hifi"
                if (
                    isoseq_bam is not None
                    or inputs.get("rna_platform") == "pacbio_hifi"
                    or inputs.get("minimap2_preset") == "map-hifi"
                    or any(tok in rna_src_desc for tok in ("pacbio", "hifi", "kinnex", "flnc", "isoseq"))
                )
                else "map-ont"
            )
            if isoseq_bam is not None:
                if dedup_bam is None:
                    raise ValueError("Missing deduplicated RNA with cell barcodes")
                run_cmd(
                    f"samtools fastq -T CB,XM,UB,XU {shlex.quote(str(dedup_bam))} "
                    f"| {shlex.quote(str(mm_bin))} -y -ax {tx_preset} -N 100 -t {ncpu} {shlex.quote(str(cdna_fa))} - "
                    f"| samtools sort -n -t CB -o {shlex.quote(str(tx_bam))} -"
                )
            elif inputs.get("rna_ubam") and rna_r1 is None:
                ubam_p = fetch_local(inputs["rna_ubam"], work_dir)
                run_cmd(
                    f"samtools reset -@ {min(8, ncpu)} -O bam,level=0 --no-PG {shlex.quote(str(ubam_p))} "
                    f"| samtools fastq -@ {min(8, ncpu)} - "
                    f"| {shlex.quote(str(mm_bin))} -ax {tx_preset} -N 100 -t {ncpu} {shlex.quote(str(cdna_fa))} - "
                    f"| samtools view -@ {ncpu} -b -o {shlex.quote(str(tx_bam))} -"
                )
            else:
                run_cmd(
                    f"{shlex.quote(str(mm_bin))} -ax {tx_preset} -N 100 -t {ncpu} {shlex.quote(str(cdna_fa))} {shlex.quote(str(rna_r1))} "
                    f"| samtools view -@ {ncpu} -b -o {shlex.quote(str(tx_bam))} -"
                )
            oar_out = out_dir / "oarfish"
            oar_out.mkdir(exist_ok=True)
            out_pref = work_dir / sample
            oar_cmd = [oarfish_bin, "--alignments", str(tx_bam), "--threads", str(ncpu), "--output", str(out_pref), "--model-coverage"]
            if isoseq_bam is not None:
                oar_cmd.append("--single-cell")
            run_cmd(oar_cmd)
            produced = []
            for suffix in ((".count.mtx", ".barcodes.txt", ".features.txt") if isoseq_bam else (".quant",)):
                generated = Path(str(out_pref) + suffix)
                if not generated.is_file() or not generated.stat().st_size:
                    raise ValueError(f"Missing oarfish output {generated.name}")
                produced.append(Path(shutil.copy2(generated, oar_out)))
            if isoseq_bam is None:
                gene_tsv = out_dir / "gene_expression.tsv"
                rollup_oarfish_quant_to_gene_tsv(produced[0], gene_tsv, transcript_to_gene=tx_to_gene)
                produced.append(gene_tsv)
            manifest["stages"]["oarfish"] = {"status": "ok", "elapsed_s": round(time.time() - st_t0, 1),
                                             "outputs": [str(p.relative_to(out_dir)) for p in produced]}
        except Exception as exc:
            record_stage_error("oarfish", exc)
''')

    if "kallisto" in tools:
        blocks.append('''
    # --- Stage: Kallisto bulk transcriptome TPM -> gene_expression.tsv ---
    if "kallisto" in stages and rna_r1 is not None and cdna_fa is not None and not stage_already_done("kallisto"):
        st_t0 = time.time()
        try:
            kal_bin = shutil.which("kallisto")
            if kal_bin is None:
                kal_tar = download_file(RESOURCE_URLS["kallisto_tar"], work_dir / "kallisto.tar.gz")
                run_cmd(["tar", "-xzf", str(kal_tar), "-C", str(work_dir)])
                kal_bin = str(next(p for p in work_dir.rglob("kallisto") if p.is_file()))
            kal_idx = work_dir / "transcriptome.kallisto.idx"
            run_cmd([kal_bin, "index", "-i", str(kal_idx), str(cdna_fa)])
            kal_out = out_dir / "kallisto"
            kal_out.mkdir(exist_ok=True)
            (kal_out / "abundance.tsv").unlink(missing_ok=True)
            if rna_r2 is not None:
                run_cmd([kal_bin, "quant", "-i", str(kal_idx), "-o", str(kal_out), "-t", str(ncpu), str(rna_r1), str(rna_r2)])
            else:
                run_cmd([kal_bin, "quant", "--single", "-l", "200", "-s", "30", "-i", str(kal_idx), "-o", str(kal_out), "-t", str(ncpu), str(rna_r1)])
            abund = kal_out / "abundance.tsv"
            gene_tsv = out_dir / "gene_expression.tsv"
            rollup_gencode_quant_to_gene_tsv(abund, gene_tsv, transcript_to_gene=tx_to_gene,
                                             id_col="target_id", tpm_col="tpm")
            manifest["stages"]["kallisto"] = {"status": "ok", "elapsed_s": round(time.time() - st_t0, 1), "outputs": [str(p.relative_to(out_dir)) for p in (abund, gene_tsv) if p.is_file()]}
        except Exception as exc:
            record_stage_error("kallisto", exc)
''')

    if "salmon" in tools:
        blocks.append('''
    # --- Stage: Salmon bulk transcriptome TPM -> gene_expression.tsv ---
    if "salmon" in stages and rna_r1 is not None and cdna_fa is not None and not stage_already_done("salmon"):
        st_t0 = time.time()
        try:
            sal_bin = shutil.which("salmon")
            if sal_bin is None:
                sal_tar = download_file(RESOURCE_URLS["salmon_tar"], work_dir / "salmon.tar.gz")
                run_cmd(["tar", "-xzf", str(sal_tar), "-C", str(work_dir)])
                sal_bin = str(next(p for p in work_dir.rglob("bin/salmon") if p.is_file()))
            sal_idx = work_dir / "transcriptome.salmon.idx"
            run_cmd([sal_bin, "index", "-t", str(cdna_fa), "-i", str(sal_idx), "-p", str(ncpu)])
            sal_out = out_dir / "salmon"
            sal_out.mkdir(exist_ok=True)
            (sal_out / "quant.sf").unlink(missing_ok=True)
            if rna_r2 is not None:
                run_cmd([sal_bin, "quant", "-i", str(sal_idx), "-l", "A", "-1", str(rna_r1), "-2", str(rna_r2), "-p", str(ncpu), "-o", str(sal_out)])
            else:
                run_cmd([sal_bin, "quant", "-i", str(sal_idx), "-l", "A", "-r", str(rna_r1), "-p", str(ncpu), "-o", str(sal_out)])
            quant_sf = sal_out / "quant.sf"
            gene_tsv = out_dir / "gene_expression.tsv"
            rollup_gencode_quant_to_gene_tsv(quant_sf, gene_tsv, transcript_to_gene=tx_to_gene,
                                             id_col="Name", tpm_col="TPM")
            manifest["stages"]["salmon"] = {"status": "ok", "elapsed_s": round(time.time() - st_t0, 1), "outputs": [str(p.relative_to(out_dir)) for p in (quant_sf, gene_tsv) if p.is_file()]}
        except Exception as exc:
            record_stage_error("salmon", exc)
''')

    if "simpleaf" in tools:
        blocks.append('''
    # --- Stage: simpleaf (COMBINE-lab Rust piscem + alevin-fry 10x scRNA quantification) ---
    if stage_already_done("simpleaf"):
        scrna_gex_dir = out_dir / "simpleaf_quant"
    elif "simpleaf" in stages:
        st_t0 = time.time()
        try:
            if rna_r1 is None or rna_r2 is None:
                raise RuntimeError("simpleaf requires paired 10x scRNA FASTQs")
            whitelist = str(fetch_local(inputs["barcode_whitelist"], work_dir)) if inputs.get("barcode_whitelist") else ""
            scrna_gex_dir = out_dir / "simpleaf_quant"
            scrna_gex_dir.mkdir(exist_ok=True)
            outputs = [scrna_gex_dir / name for name in ("matrix.mtx.gz", "barcodes.tsv.gz", "features.tsv.gz")]
            single_cell_worker("simpleaf", str(work_dir), *map(str, outputs), inputs["simpleaf_index"],
                               inputs.get("scrna_chemistry") or "10xv3", str(ncpu), whitelist, str(rna_r1), str(rna_r2))
            manifest["stages"]["simpleaf"] = {"status": "ok", "elapsed_s": round(time.time() - st_t0, 1),
                                              "outputs": [str(p.relative_to(out_dir)) for p in outputs]}
        except Exception as exc:
            record_stage_error("simpleaf", exc)
''')

    if "starsolo" in tools:
        blocks.append('''
    # --- Stage: STARsolo (10x scRNA spliced alignment + barcoded BAM + filtered MEX counts) ---
    if "starsolo" in stages:
        solo_dir = out_dir / "starsolo"
        scrna_bam_path = solo_dir / f"{sample}.Aligned.sortedByCoord.out.bam"
        scrna_gex_dir = solo_dir / f"{sample}.Solo.out" / "Gene" / "filtered"
    if "starsolo" in stages and not stage_already_done("starsolo"):
        st_t0 = time.time()
        try:
            if rna_r1 is None or rna_r2 is None:
                raise RuntimeError("starsolo requires paired 10x scRNA FASTQs")
            scrna_gex_dir.mkdir(exist_ok=True, parents=True)
            outputs = [scrna_bam_path, Path(str(scrna_bam_path) + ".bai")]
            outputs.extend(scrna_gex_dir / name for name in ("matrix.mtx", "barcodes.tsv", "features.tsv"))
            single_cell_worker("starsolo", str(work_dir), *map(str, outputs), inputs["star_index"],
                               inputs.get("scrna_chemistry") or "10xv3", str(ncpu),
                               str(fetch_local(inputs["barcode_whitelist"], work_dir)), str(rna_r1), str(rna_r2))
            manifest["stages"]["starsolo"] = {"status": "ok", "elapsed_s": round(time.time() - st_t0, 1),
                                               "outputs": [str(p.relative_to(out_dir)) for p in outputs]}
        except Exception as exc:
            record_stage_error("starsolo", exc)
''')

    if "cellsnp-lite" in tools:
        blocks.append('''
    # --- Stage: cellsnp-lite (per-cell somatic mutant allele genotyping on STARsolo/10x BAM) ---
    if "cellsnp-lite" in stages and not stage_already_done("cellsnp-lite"):
        st_t0 = time.time()
        try:
            bam_in = scrna_bam_path or rna_bam_path
            if bam_in is None or somatic_vcf_path is None or scrna_gex_dir is None:
                raise RuntimeError("cellsnp-lite needs a barcoded scRNA BAM, filtered barcodes and a somatic VCF")
            barcodes = next((scrna_gex_dir / name for name in ("barcodes.tsv", "barcodes.tsv.gz")
                             if (scrna_gex_dir / name).is_file()), None)
            if not barcodes:
                raise ValueError("Missing filtered cell barcodes")
            dest = out_dir / "cellsnp_lite" / "cellSNP.cells.vcf.gz"
            dest.parent.mkdir(exist_ok=True)
            single_cell_worker("cellsnp-lite", str(work_dir), str(bam_in), str(barcodes), str(somatic_vcf_path),
                               str(ncpu), str(dest))
            if dest.is_file() and shutil.which("tabix"):
                tbi = Path(str(dest) + ".tbi")
                csi = Path(str(dest) + ".csi")
                dest_mtime = dest.stat().st_mtime_ns
                idx_fresh = (
                    (tbi.is_file() and tbi.stat().st_mtime_ns >= dest_mtime)
                    or (csi.is_file() and csi.stat().st_mtime_ns >= dest_mtime)
                )
                if not idx_fresh:
                    run_cmd(["tabix", "-f", "-p", "vcf", str(dest)], check=False)
            manifest["stages"]["cellsnp-lite"] = {"status": "ok", "elapsed_s": round(time.time() - st_t0, 1),
                                                   "outputs": [str(dest.relative_to(out_dir))]}
        except Exception as exc:
            record_stage_error("cellsnp-lite", exc)
''')

    if "longcallr" in tools:
        blocks.append('''
    # --- Stage: longcallR (Rust long-read RNA variant calling, cis-phasing & ASE) ---
    if "longcallr" in stages and not stage_already_done("longcallr"):
        st_t0 = time.time()
        try:
            lcr_bin = shutil.which("longcallR") or shutil.which("longcallr")
            if lcr_bin is None:
                raise RuntimeError("longcallR not found on PATH; run inside ajslee/longcallr:2.0.0.")
            bam_in = isoseq_bam or rna_bam_path
            if bam_in is None:
                raise RuntimeError("longcallr requires an aligned long-read RNA BAM (from isoseq or --rna-bam).")
            ref_fa = ensure_reference_fasta(genome_build, inputs.get("reference_fasta"), work_dir)
            lcr_dir = out_dir / "longcallr"
            lcr_dir.mkdir(exist_ok=True)
            lcr_preset = "hifi-isoseq" if (isoseq_bam is not None or inputs.get("rna_platform") == "pacbio_hifi") else "ont-cdna"
            out_pref = lcr_dir / sample
            run_cmd([lcr_bin, "-b", str(bam_in), "-f", str(ref_fa), "-o", str(out_pref), "-p", lcr_preset, "-t", str(ncpu)])
            produced = [str(p.relative_to(out_dir)) for p in sorted(lcr_dir.glob("*")) if p.is_file()]
            manifest["stages"]["longcallr"] = {"status": "ok", "elapsed_s": round(time.time() - st_t0, 1), "outputs": produced}
        except Exception as exc:
            record_stage_error("longcallr", exc)
''')

    if "cellranger-vdj" in tools:
        blocks.append('''
    # --- Stage: Cell Ranger V(D)J (10x 5' TCR repertoire assembly -> tcrsift) ---
    if stage_already_done("cellranger-vdj"):
        vdj_out_dir = out_dir / "cellranger_vdj"
    elif "cellranger-vdj" in stages:
        st_t0 = time.time()
        try:
            r1 = inputs.get("vdj_fastq_1_lanes") or (inputs["vdj_fastq_1"],)
            r2 = inputs.get("vdj_fastq_2_lanes") or (inputs["vdj_fastq_2"],)
            reads = [str(fetch_local(src, work_dir)) for pair in zip(r1, r2, strict=True) for src in pair]
            vdj_out_dir = out_dir / "cellranger_vdj"
            vdj_out_dir.mkdir(exist_ok=True)
            files = [vdj_out_dir / name for name in ("filtered_contig_annotations.csv", "filtered_contig.fasta")]
            single_cell_worker("cellranger-vdj", str(work_dir / "vdj"), inputs["vdj_reference"], str(ncpu),
                               *map(str, files), *reads)
            manifest["stages"]["cellranger-vdj"] = {"status": "ok", "elapsed_s": round(time.time() - st_t0, 1),
                                                    "outputs": [str(p.relative_to(out_dir)) for p in files]}
        except Exception as exc:
            record_stage_error("cellranger-vdj", exc)
''')

    if "trust4" in tools:
        blocks.append('''
    # --- Stage: TRUST4 (open-source 10x barcode-aware TCR V(D)J assembly -> tcrsift) ---
    if "trust4" in stages and not stage_already_done("trust4"):
        st_t0 = time.time()
        try:
            t4_bin = shutil.which("run-trust4")
            if t4_bin is None:
                raise RuntimeError("run-trust4 not found on PATH; run inside quay.io/biocontainers/trust4:1.1.5--h5ca1c30_0.")
            t4_dir = out_dir / "trust4"
            t4_dir.mkdir(exist_ok=True)
            v1_lanes = tuple(inputs.get("vdj_fastq_1_lanes") or ())
            v2_lanes = tuple(inputs.get("vdj_fastq_2_lanes") or ())
            if len(v1_lanes) > 1:
                v1_files = [fetch_local(src, work_dir) for src in v1_lanes]
                v1 = work_dir / "trust4_vdj_r1.fastq.gz"
                merge_fastq_lanes(v1_files, v1)
            elif v1_lanes:
                v1 = fetch_local(v1_lanes[0], work_dir)
            elif inputs.get("vdj_fastq_1"):
                v1 = fetch_local(inputs["vdj_fastq_1"], work_dir)
            else:
                v1 = rna_r1
            if len(v2_lanes) > 1:
                v2_files = [fetch_local(src, work_dir) for src in v2_lanes]
                v2 = work_dir / "trust4_vdj_r2.fastq.gz"
                merge_fastq_lanes(v2_files, v2)
            elif v2_lanes:
                v2 = fetch_local(v2_lanes[0], work_dir)
            elif inputs.get("vdj_fastq_2"):
                v2 = fetch_local(inputs["vdj_fastq_2"], work_dir)
            else:
                v2 = rna_r2
            cmd = [t4_bin, "-t", str(ncpu), "-o", str(t4_dir / sample)]
            if inputs.get("vdj_reference"):
                cmd.extend(["-f", str(fetch_local(inputs["vdj_reference"], work_dir))])
            if v1 is not None and v2 is not None:
                cmd.extend(["-1", str(v1), "-2", str(v2)])
            elif v1 is not None:
                cmd.extend(["-u", str(v1)])
            elif rna_bam_path is not None:
                cmd.extend(["-b", str(rna_bam_path)])
            else:
                raise RuntimeError("trust4 requires --vdj-fastq-1, --rna-fastq-1, or --rna-bam.")
            run_cmd(cmd)
            vdj_out_dir = t4_dir
            produced = [str(p.relative_to(out_dir)) for p in sorted(t4_dir.glob("*")) if p.is_file()]
            manifest["stages"]["trust4"] = {"status": "ok", "elapsed_s": round(time.time() - st_t0, 1), "outputs": produced}
        except Exception as exc:
            record_stage_error("trust4", exc)
''')

    if "tcrsift" in tools:
        blocks.append('''
    # --- Stage: pirl-unc/tcrsift (10x V(D)J + GEX TIL / T-cell candidate TCR prioritization & assembly) ---
    if "tcrsift" in stages and not stage_already_done("tcrsift"):
        st_t0 = time.time()
        try:
            if vdj_out_dir is None:
                raise RuntimeError("tcrsift requires a V(D)J directory (from cellranger-vdj, trust4, or --vdj-dir).")
            tcr_dir = out_dir / "tcrsift"
            tcr_dir.mkdir(exist_ok=True)
            sheet_path = tcr_dir / "tcrsift_samples.yaml"
            gex = scrna_gex_dir
            if inputs.get("vdj_assay_id"):
                if inputs.get("gex_dir"):
                    gex = fetch_local(inputs["gex_dir"], work_dir)
                elif inputs.get("vdj_gex_assay_id") != inputs.get("rna_assay_id"):
                    gex = None
            ctx = inputs.get("tcrsift_context") or "solid-tumor"
            if gex is None and ctx != "stimulated":
                raise ValueError("TCRsift prioritize requires paired GEX")
            entry = TcrSiftSampleEntry(sample=inputs.get("vdj_assay_id") or sample, vdj_dir=str(vdj_out_dir),
                                       gex_dir=str(gex) if gex else None)
            write_tcrsift_sample_sheet([entry], sheet_path)
            run_cmd(list(build_tcrsift_command(
                sheet_path, tcr_dir, context=ctx,
                species=inputs.get("species") or "human",
            )))
            expected_tcr = (
                ("data/clonotypes.csv", "data/full_sequences.csv")
                if ctx == "stimulated"
                else ("candidate_clones.csv", "candidate_constructs.csv")
            )
            missing_tcr = [
                rel for rel in expected_tcr
                if not (tcr_dir / rel).is_file() or not (tcr_dir / rel).stat().st_size
            ]
            if missing_tcr:
                raise RuntimeError(
                    f"tcrsift ({ctx}) did not produce required non-empty output(s): {', '.join(missing_tcr)}"
                )
            produced = [str(p.relative_to(out_dir)) for p in sorted(tcr_dir.rglob("*")) if p.is_file()]
            manifest["stages"]["tcrsift"] = {"status": "ok", "elapsed_s": round(time.time() - st_t0, 1), "outputs": produced}
        except Exception as exc:
            record_stage_error("tcrsift", exc)
''')

    if "trufflepig" in tools:
        blocks.append('''
    # --- Stage: Trufflepig bulk RNA tumor context & RNA purity evidence (*-purity-evidence.json) ---
    if "trufflepig" in stages and not stage_already_done("trufflepig"):
        st_t0 = time.time()
        try:
            gene_expr_src: Path | None = None
            candidate_expr = out_dir / "gene_expression.tsv"
            if candidate_expr.is_file() and any(
                "gene_expression.tsv" in st.get("outputs", ()) for st in manifest["stages"].values()
            ):
                gene_expr_src = candidate_expr
            elif inputs.get("existing_gene_expression"):
                gene_expr_src = fetch_local(inputs["existing_gene_expression"], work_dir)
            if gene_expr_src is None or not gene_expr_src.is_file():
                raise RuntimeError("Trufflepig requires gene_expression.tsv (from piscem/oarfish/kallisto/salmon or --existing-gene-expression).")
            tp_bin = shutil.which("trufflepig")
            tp_out = out_dir / "trufflepig"
            tp_out.mkdir(exist_ok=True)
            tp_cmd = [tp_bin] if tp_bin else [sys.executable, "-m", "trufflepig"]
            specimen = inputs.get("specimen_id") or sample
            context = work_dir / "clinical_context.json"
            context.write_text(json.dumps({"schema_version": 1, "specimen_id": specimen}))
            tp_workspace = work_dir / "trufflepig"
            tp_cmd.extend(["run", "--sample", str(gene_expr_src), "--workspace", str(tp_workspace),
                           "--clinical-context", str(context), "--no-figures"])
            # Keep the independent classifier blind to any annotated or suspected lineage.
            run_cmd(tp_cmd)
            produced = []
            for suffix in ("-report.json", "-purity-evidence.json"):
                matches = list(tp_workspace.rglob("*" + suffix))
                if len(matches) != 1:
                    raise ValueError(f"Trufflepig must produce a single {suffix} file")
                source = matches[0]
                content = json.loads(source.read_text())
                if suffix == "-purity-evidence.json" and (
                    content.get("schema") != "openvax2.purity_evidence.v1" or content.get("specimen_id") != specimen
                ):
                    raise ValueError("Unexpected Trufflepig purity record schema or specimen")
                target = tp_out / (sample + suffix)
                if suffix == "-report.json":
                    if not isinstance(content.get("headline"), dict):
                        raise ValueError("Missing Trufflepig report headline")
                    # Keep composition evidence separate from therapy and treatment sections.
                    summary = {"headline": content["headline"], "specimen_id": specimen}
                    components = source.with_name(source.name.removesuffix(suffix) + "-decomposition-components.tsv")
                    if components.is_file():
                        with components.open() as stream:
                            summary["deconvolution"] = {
                                row["component"]: float(row["fraction"])
                                for row in csv.DictReader(stream, delimiter="\t")
                            }
                    target.write_text(json.dumps(summary, allow_nan=False))
                else:
                    shutil.copy2(source, target)
                produced.append(str(target.relative_to(out_dir)))
            manifest["stages"]["trufflepig"] = {"status": "ok", "elapsed_s": round(time.time() - st_t0, 1), "outputs": produced}
        except Exception as exc:
            record_stage_error("trufflepig", exc)
''')

    return "\n".join(blocks)


def render_runplz_script(
    plan: PipelinePlan,
    *,
    default_resume: bool = True,
    default_fail_fast: bool = False,
) -> str:
    """Render a standalone Python script runnable via ``runplz`` (CPU or GPU) or local Python."""
    tools = set(plan.tool_names)
    apt_pkgs, pip_pkgs = _required_image_packages(plan)
    plan_json = json.dumps(plan.to_dict(), indent=2, sort_keys=True)
    urls_json = json.dumps(TOOL_RESOURCE_URLS, indent=2, sort_keys=True)
    app_slug = re.sub(r"[^a-z0-9-]+", "-", f"magnetar-{plan.inputs.sample.lower()}").strip("-") or "magnetar"
    pip_chain = f"\n        .pip_install({', '.join(repr(p) for p in pip_pkgs)})" if pip_pkgs else ""
    image_code = (
        f"Image.from_registry({plan.worker_image!r})" if plan.worker_image else
        'Image.from_registry("ubuntu:22.04")\n        .apt_install(' + ", ".join(map(repr, apt_pkgs)) + ")" + pip_chain
    )
    binaries = worker_binaries(plan.tool_names, use_gpu=plan.inputs.use_gpu)
    if plan.inputs.fingerprint_panel_vcf:
        binaries["alignment_qc"] = ["samtools", "bcftools"]
    shared_bins = default_tool_binaries()
    stage_binary_probes: dict[str, list[str]] = {
        name: list(dict.fromkeys(shared_bins.get(name, ()))) for name in plan.tool_names
    }
    # Derive upstream producer -> downstream consumer edges across planned stages (#227).
    slot_producers: dict[str, list[str]] = {}
    stage_upstreams: dict[str, list[str]] = {}
    for st in plan.stages:
        spec = get_tool(st.tool)
        needed_slots = set(st.inputs_used) | set(spec.preferred_inputs) | {
            slot for combo in spec.requires_any for slot in combo
        }
        ups: list[str] = []
        for slot in sorted(needed_slots):
            for producer in slot_producers.get(slot, ()):
                if producer != st.tool and producer not in ups:
                    ups.append(producer)
        stage_upstreams[st.tool] = ups
        for provided in set(spec.provides_slots) | set(spec.produces):
            slot_producers.setdefault(provided, []).append(st.tool)
    stage_code = _stage_blocks_for_plan(tools)
    hmf_helper_code = ""
    if tools & {"purple", "lilac"}:
        hmf_versions_json = json.dumps(HmfToolVersions().to_dict(), indent=2, sort_keys=True)
        shared_hmf_src = "\n\n".join(
            inspect.getsource(fn)
            for fn in (
                _require_nonempty,
                _normalize_hmf_ref_version,
                _normalize_lilac_ref_version,
                _safe_java_xmx_gb,
                _detect_vcf_caller_profile,
                _parse_int_field,
                _parse_ad_field,
                build_amber_command,
                build_cobalt_command,
                build_purple_command,
                build_lilac_command,
            )
        )
        hmf_helper_code = f'''
HMF_OUTPUT_MANIFEST_SCHEMA = {HMF_OUTPUT_MANIFEST_SCHEMA!r}
HMF_RUN_RECEIPT_SCHEMA = {HMF_RUN_RECEIPT_SCHEMA!r}
VALID_HMF_SOMATIC_MODES = {VALID_HMF_SOMATIC_MODES!r}
HMF_TOOL_VERSIONS = json.loads({hmf_versions_json!r})

{shared_hmf_src}


def validate_somatic_vcf_depths_inline(
    vcf_path: Path,
    *,
    tumor_sample: str | None = None,
    normal_sample: str | None = None,
    max_records: int = 5000,
) -> dict:
    opener = gzip.open if vcf_path.name.lower().endswith(".gz") else open
    meta_lines: list[str] = []
    samples: tuple[str, ...] = ()
    errors: list[str] = []
    t_idx: int | None = None
    n_idx: int | None = None
    pass_count = 0
    missing_tumor = 0
    missing_normal = 0
    with opener(vcf_path, "rt", encoding="utf-8") as fh:
        for raw in fh:
            line = raw.rstrip("\\r\\n")
            if not line:
                continue
            if line.startswith("##"):
                meta_lines.append(line)
                continue
            if line.startswith("#CHROM"):
                cols = line.split("\\t")
                samples = tuple(cols[9:]) if len(cols) > 9 else ()
                if not samples:
                    errors.append("Somatic VCF has 0 sample columns.")
                    break
                if tumor_sample and tumor_sample in samples:
                    t_idx = samples.index(tumor_sample)
                elif len(samples) >= 2 and normal_sample and samples[0] == normal_sample:
                    t_idx = 1
                else:
                    t_idx = 0
                if normal_sample and normal_sample in samples:
                    n_idx = samples.index(normal_sample)
                elif len(samples) >= 2:
                    others = [i for i in range(len(samples)) if i != t_idx]
                    n_idx = others[0] if len(others) == 1 else None
                continue
            if not samples or t_idx is None or pass_count >= max_records:
                continue
            fields = line.split("\\t")
            if len(fields) < 10 or fields[6].strip() not in ("PASS", "."):
                continue
            pass_count += 1
            fpos = {{k: i for i, k in enumerate(fields[8].split(":"))}}
            ad_i, dp_i = fpos.get("AD"), fpos.get("DP")
            t_vals = fields[9 + t_idx].split(":") if (9 + t_idx) < len(fields) else []
            t_ad = _parse_ad_field(t_vals[ad_i]) if (ad_i is not None and ad_i < len(t_vals)) else None
            t_dp = _parse_int_field(t_vals[dp_i]) if (dp_i is not None and dp_i < len(t_vals)) else None
            if t_ad is None or t_dp is None or t_dp <= 0:
                missing_tumor += 1
            if n_idx is not None:
                n_vals = fields[9 + n_idx].split(":") if (9 + n_idx) < len(fields) else []
                n_ad = _parse_ad_field(n_vals[ad_i]) if (ad_i is not None and ad_i < len(n_vals)) else None
                n_dp = _parse_int_field(n_vals[dp_i]) if (dp_i is not None and dp_i < len(n_vals)) else None
                if n_ad is None or n_dp is None or n_dp <= 0:
                    missing_normal += 1
    caller = _detect_vcf_caller_profile(meta_lines)
    if pass_count == 0:
        errors.append("Somatic VCF has 0 PASS/. records.")
    if missing_tumor > 0:
        errors.append(f"Missing tumor FORMAT/AD or FORMAT/DP on {{missing_tumor}}/{{pass_count}} PASS records.")
    if n_idx is None:
        errors.append(f"Caller {{caller!r}} VCF omits matched normal sample column; refusing to invent normal depths.")
    elif missing_normal > 0:
        errors.append(f"Missing normal FORMAT/AD or FORMAT/DP on {{missing_normal}}/{{pass_count}} PASS records.")
    return {{
        "caller_profile": caller,
        "sample_columns": list(samples),
        "pass_records_inspected": pass_count,
        "normal_column_present": n_idx is not None,
        "missing_tumor_depth_records": missing_tumor,
        "missing_normal_depth_records": missing_normal,
        "usable_for_purple_somatic": len(errors) == 0,
        "errors": errors,
    }}
'''
    gpu_val = plan.gpu_type if plan.runtime_profile == "gpu" else None
    profile_banner = f"GPU ({gpu_val})" if gpu_val else "CPU-only"
    gpu_note = f"gpu={gpu_val!r}" if gpu_val else "CPU-only, gpu=None"

    return f'''#!/usr/bin/env python3
"""Auto-generated magnetar input pipeline ({profile_banner}).

Sample:  {plan.inputs.sample}
Preset:  {plan.preset}
Stages:  {", ".join(plan.tool_names)}
Backend: {plan.backend}
Output:  {plan.output.raw}

Run remotely via runplz ({gpu_note}):
    runplz --outputs-dir <staging_dir> {plan.backend} magnetar_pipeline.py

Or execute locally:
    python3 magnetar_pipeline.py --output-dir <out_dir>
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import concurrent.futures
from collections.abc import Mapping, Sequence
from contextlib import ExitStack, contextmanager
import csv
from datetime import datetime, timezone
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import resource
import shlex
import shutil
import statistics
import subprocess
import sys
import tarfile
import tempfile
import time
import traceback

try:
    from runplz import App, ColabConfig, Image
    HAS_RUNPLZ = True
except ImportError:
    HAS_RUNPLZ = False

PLAN = json.loads({plan_json!r})
RESOURCE_URLS = json.loads({urls_json!r})

{hmf_helper_code}

if HAS_RUNPLZ:
    app = App(
        {app_slug!r},
        colab_config=ColabConfig(
            high_mem={plan.high_mem!r},
            fallback_to_standard_mem=True,
            max_runtime_seconds={plan.max_runtime_seconds!r},
        ),
    )
    app.repo_root = Path(__file__).resolve().parent
    image = (
        {image_code}
    )


_ACTIVE_LOG_DIR: Path | None = None


def _log_event(event: str, message: str, *, level: str = "INFO", details: dict | None = None) -> None:
    ts = datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")
    print(f"[magnetar {{ts}}] {{level}} {{message}}", flush=True)
    if _ACTIVE_LOG_DIR is not None:
        _ACTIVE_LOG_DIR.mkdir(parents=True, exist_ok=True)
        rec = {{"timestamp": ts, "level": level, "event": event, "message": message}}
        if details:
            rec["details"] = details
        with open(_ACTIVE_LOG_DIR / "events.jsonl", "a", encoding="utf-8") as efh:
            efh.write(json.dumps(rec, sort_keys=True) + "\\n")
        with open(_ACTIVE_LOG_DIR / "magnetar.log", "a", encoding="utf-8") as mfh:
            mfh.write(f"{{ts}} {{level:<5s}} {{message}}\\n")


def _peak_rss_mb() -> float:
    raw = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    divisor = (1024.0 * 1024.0) if sys.platform == "darwin" else 1024.0
    return round(raw / divisor, 2)


def _write_artifact_manifest(out_dir: Path, sample: str) -> str:
    items = []
    skip_dirs = {{"_work", "_staging", "__pycache__"}}
    for p in sorted(out_dir.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(out_dir)
        if any(part in skip_dirs for part in rel.parts) or p.name == "artifact_manifest.json":
            continue
        h = hashlib.sha256()
        with open(p, "rb") as fh:
            h.update(fh.read(1024 * 1024))
        sz = p.stat().st_size
        items.append({{"rel_path": rel.as_posix(), "size_bytes": sz, "sha256_prefix": h.hexdigest()[:16]}})
    dest = out_dir / "artifact_manifest.json"
    dest.write_text(
        json.dumps(
            {{
                "schema": "magnetar.artifact_manifest.v1",
                "sample": sample,
                "total_artifacts": len(items),
                "total_bytes": sum(i["size_bytes"] for i in items),
                "artifacts": items,
            }},
            indent=2,
        ) + "\\n",
        encoding="utf-8",
    )
    return str(dest.relative_to(out_dir))


def run_cmd(cmd: list[str] | str, *, cwd: Path | None = None, check: bool = True) -> subprocess.CompletedProcess:
    t_cmd = time.time()
    cmd_str = cmd if isinstance(cmd, str) else shlex.join(cmd)
    _log_event("command_start", f"$ {{cmd_str}}")
    # Always run shell pipelines under bash -euo pipefail so broken upstream producers fail loudly (#149).
    exec_argv = ["bash", "-euo", "pipefail", "-c", cmd] if isinstance(cmd, str) else cmd
    res = subprocess.run(exec_argv, cwd=str(cwd) if cwd else None, shell=False)
    dt = round(time.time() - t_cmd, 2)
    _log_event("command_end", f"rc={{res.returncode}} elapsed={{dt}}s: {{cmd_str}}", details={{"returncode": res.returncode, "elapsed_s": dt}})
    if check and res.returncode != 0:
        raise RuntimeError(f"Command failed (rc={{res.returncode}}): {{cmd}}")
    return res


def is_remote_uri(value: str | None) -> bool:
    return bool(value and str(value).lower().startswith(("http://", "https://", "ftp://", "s3://", "r2://", "gs://")))


def _s3_endpoint_for(url: str) -> str | None:
    low = url.lower()
    if low.startswith("r2://"):
        for k in ("MAGNETAR_R2_ENDPOINT_URL", "R2_ENDPOINT_URL", "MAGNETAR_S3_ENDPOINT_URL", "AWS_ENDPOINT_URL"):
            v = os.environ.get(k, "").strip()
            if v:
                return v
        acct = (os.environ.get("CLOUDFLARE_ACCOUNT_ID") or os.environ.get("R2_ACCOUNT_ID") or "").strip()
        return f"https://{{acct}}.r2.cloudflarestorage.com" if acct else None
    if low.startswith("s3://"):
        for k in ("MAGNETAR_S3_ENDPOINT_URL", "AWS_ENDPOINT_URL"):
            v = os.environ.get(k, "").strip()
            if v:
                return v
    return None


def download_file(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    meta_path = dest.with_name(dest.name + ".source.json")
    if dest.exists() and dest.stat().st_size > 0:
        if not meta_path.is_file():
            # Pre-seeded local tool/resource file (fetch_local isolates remote inputs under work/inputs/<uri_hash>/)
            return dest
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if meta.get("url") == url and meta.get("size") == dest.stat().st_size:
                return dest
        except (OSError, json.JSONDecodeError):
            pass
    tmp_dest = dest.with_name(f"{{dest.name}}.part.{{os.getpid()}}")
    low = url.lower()
    try:
        if low.startswith("r2://"):
            ep = _s3_endpoint_for(url)
            if not ep:
                raise RuntimeError(f"Cloudflare R2 URI {{url}} requires MAGNETAR_R2_ENDPOINT_URL, AWS_ENDPOINT_URL, or CLOUDFLARE_ACCOUNT_ID.")
            run_cmd(["aws", "--endpoint-url", ep, "s3", "cp", "s3://" + url[5:], str(tmp_dest)])
        elif low.startswith("s3://"):
            ep = _s3_endpoint_for(url)
            cmd = ["aws", "--endpoint-url", ep, "s3", "cp", url, str(tmp_dest)] if ep else ["aws", "s3", "cp", url, str(tmp_dest)]
            run_cmd(cmd)
        elif low.startswith("gs://"):
            if shutil.which("gcloud"):
                run_cmd(["gcloud", "storage", "cp", url, str(tmp_dest)])
            else:
                run_cmd(["gsutil", "cp", url, str(tmp_dest)])
        else:
            run_cmd(["curl", "-4", "-fL", "--retry", "4", "--retry-delay", "3", "-o", str(tmp_dest), url])
        if not tmp_dest.is_file() or tmp_dest.stat().st_size == 0:
            raise RuntimeError(f"Download produced empty file for {{url}}")
        os.replace(tmp_dest, dest)
        meta_path.write_text(json.dumps({{"url": url, "size": dest.stat().st_size}}), encoding="utf-8")
    except BaseException:
        tmp_dest.unlink(missing_ok=True)
        raise
    return dest


def fetch_local(src: str, work: Path) -> Path:
    if not is_remote_uri(src):
        return Path(src)
    # Key every remote materialization by full URI hash so identical basenames (e.g. normal/reads.bam vs tumor/reads.bam) never collide (#125).
    uri_key = hashlib.sha256(src.encode("utf-8")).hexdigest()[:16]
    fname = Path(src.split("?", 1)[0]).name or "remote_input"
    slot_dir = work / "inputs" / uri_key
    local_p = download_file(src, slot_dir / fname)
    # Also fetch companion .bai/.crai/.tbi into the same isolated URI directory
    low = fname.lower()
    for ext, idx in ((".bam", ".bai"), (".cram", ".crai"), (".vcf.gz", ".tbi")):
        if low.endswith(ext):
            try:
                download_file(src + idx, slot_dir / (fname + idx))
            except Exception:
                pass
            break
    return local_p


@contextmanager
def open_streamed_input(src: str, work: Path, *, allow_stream: bool = True, tee_to: Path | None = None):
    """Yield a POSIX FIFO streaming remote S3/R2/GCS/HTTP reads directly (with optional tee cache), or a local file path."""
    if not is_remote_uri(src):
        yield Path(src), "local"
        return
    if not allow_stream:
        yield fetch_local(src, work), "staged_download"
        return
    low = src.lower()
    if low.startswith("r2://"):
        ep = _s3_endpoint_for(src)
        if not ep:
            raise RuntimeError(f"Cloudflare R2 URI {{src}} requires MAGNETAR_R2_ENDPOINT_URL, AWS_ENDPOINT_URL, or CLOUDFLARE_ACCOUNT_ID.")
        stream_cmd = ["aws", "--endpoint-url", ep, "s3", "cp", "s3://" + src[5:], "-"]
    elif low.startswith("s3://"):
        ep = _s3_endpoint_for(src)
        stream_cmd = ["aws", "--endpoint-url", ep, "s3", "cp", src, "-"] if ep else ["aws", "s3", "cp", src, "-"]
    elif low.startswith("gs://"):
        stream_cmd = ["gcloud", "storage", "cat", src] if shutil.which("gcloud") else ["gsutil", "cat", src]
    elif low.startswith(("http://", "https://")):
        stream_cmd = ["curl", "-4", "-fsSL", src]
    else:
        yield fetch_local(src, work), "staged_download"
        return
    fifo_dir = Path(tempfile.mkdtemp(prefix="magnetar_fifo_", dir=str(work)))
    ext = ".fq.gz" if low.split("?", 1)[0].endswith(".gz") else ".fq"
    fifo_path = fifo_dir / f"stream{{ext}}"
    os.mkfifo(fifo_path)
    err_log = fifo_dir / "stream.stderr.log"
    tee_tmp: Path | None = None
    if tee_to is not None:
        tee_to.parent.mkdir(parents=True, exist_ok=True)
        tee_tmp = tee_to.with_name(f"{{tee_to.name}}.part.{{os.getpid()}}")
        writer = f"set -o pipefail; {{shlex.join(stream_cmd)}} | tee {{shlex.quote(str(tee_tmp))}} > {{shlex.quote(str(fifo_path))}}"
        mode_tag = "stream_fifo_tee"
    else:
        writer = f"{{shlex.join(stream_cmd)}} > {{shlex.quote(str(fifo_path))}}"
        mode_tag = "stream_fifo"
    print(f"[magnetar] streaming {{src}} -> FIFO {{fifo_path.name}} ({{mode_tag}})", flush=True)
    with open(err_log, "wb") as err_fh:
        proc = subprocess.Popen(["bash", "-c", writer], stderr=err_fh)
        consumer_exc = None
        try:
            yield fifo_path, mode_tag
        except BaseException as exc:
            consumer_exc = exc
            if proc.poll() is None:
                proc.terminate()
            raise
        finally:
            try:
                rc = proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
                rc = proc.wait()
            stderr_msg = err_log.read_text(encoding="utf-8", errors="replace").strip() if err_log.is_file() else ""
            shutil.rmtree(fifo_dir, ignore_errors=True)
            if consumer_exc is None and rc == 0:
                if tee_tmp is not None and tee_to is not None and tee_tmp.is_file():
                    os.replace(tee_tmp, tee_to)
            else:
                if tee_tmp is not None:
                    tee_tmp.unlink(missing_ok=True)
                if consumer_exc is None and rc != 0:
                    raise RuntimeError(f"Streaming download failed (exit {{rc}}) for {{src}}: {{stderr_msg}}")


def read_bam_sample_name(bam_path: Path) -> str:
    proc = subprocess.run(["samtools", "view", "-H", str(bam_path)], capture_output=True, text=True, check=False)
    for line in proc.stdout.splitlines():
        if line.startswith("@RG"):
            for tok in line.split("\\t"):
                if tok.startswith("SM:"):
                    return tok[3:].strip()
    return ""


def detect_bam_chr_prefix(bam_source: str, ref_fa: Path | None = None) -> str:
    cmd = ["samtools", "view", "-H"]
    if ref_fa is not None:
        cmd.extend(["-T", str(ref_fa)])
    cmd.append(bam_source)
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    proc.check_returncode()
    for line in proc.stdout.splitlines():
        fields = line.split("\\t")
        if fields[0] == "@SQ":
            if "SN:chr6" in fields:
                return "chr"
            if "SN:6" in fields:
                return ""
    raise ValueError("MHC slicing requires chr6 or 6 in the alignment header")


def slice_dna_alignment(
    aln_source: str,
    label: str,
    genome_build: str,
    work: Path,
    ncpu: int,
    *,
    ref_fa: Path | None = None,
) -> Path:
    """Slice MHC + APM regions from a local or remote BAM or CRAM into an indexed BAM."""
    out_bam = work / f"{{label}}.mhc_apm.slice.bam"

    is_cram = aln_source.lower().split("?", 1)[0].endswith(".cram")
    idx_local: Path | None = None
    if is_remote_uri(aln_source) and aln_source.lower().startswith(("http://", "https://", "ftp://")):
        idx_ext = ".crai" if is_cram else ".bai"
        idx_local = work / f"{{label}}{{idx_ext}}"
        try:
            download_file(aln_source + idx_ext, idx_local)
        except Exception:
            idx_local = None

    prefix = detect_bam_chr_prefix(aln_source, ref_fa=ref_fa)
    regions = (
        [f"{{prefix}}6:20000000-21000000", f"{{prefix}}6:28000000-34000000", f"{{prefix}}6:45000000-46000000", f"{{prefix}}6:100000000-101000000", f"{{prefix}}15:44950000-45050000"]
        if genome_build == "GRCh37"
        else [f"{{prefix}}6:20000000-21000000", f"{{prefix}}6:28500000-33600000", f"{{prefix}}6:45000000-46000000", f"{{prefix}}6:100000000-101000000", f"{{prefix}}15:44650000-44800000"]
    )

    base_cmd = ["samtools", "view", "-@", str(ncpu), "-b", "-o", str(out_bam)]
    if is_cram and ref_fa is not None:
        base_cmd.extend(["-T", str(ref_fa)])

    if idx_local is not None and idx_local.exists():
        res = run_cmd([*base_cmd, "-X", aln_source, str(idx_local), *regions], check=False)
        if res.returncode != 0:
            run_cmd([*base_cmd, aln_source, *regions])
    else:
        run_cmd([*base_cmd, aln_source, *regions])
    run_cmd(["samtools", "index", "-@", str(ncpu), str(out_bam)])
    return out_bam


def _unpack_reference_archive(path: Path, work: Path) -> Path:
    if tarfile.is_tarfile(path):
        with tarfile.open(path, "r:*") as tf:
            members = [m for m in tf.getmembers() if m.isfile() and m.name.lower().endswith((".fa", ".fasta", ".fna"))]
            if not members:
                raise RuntimeError(f"Reference tarball {{path}} contains no FASTA file")
            dest = work / Path(members[0].name).name
            if not dest.exists() or dest.stat().st_size == 0:
                src = tf.extractfile(members[0])
                if src is not None:
                    with src, open(dest, "wb") as out_fh:
                        shutil.copyfileobj(src, out_fh)
            return dest
    return path


def ensure_reference_fasta(genome_build: str, custom_fasta: str | None, work: Path) -> Path:
    if custom_fasta:
        fa = _unpack_reference_archive(fetch_local(custom_fasta, work), work)
        fai = Path(str(fa) + ".fai")
        if not fai.exists():
            if is_remote_uri(custom_fasta):
                try:
                    fetch_local(custom_fasta + ".fai", work)
                except Exception:
                    pass
            if not fai.exists():
                run_cmd(["samtools", "faidx", str(fa)])
        return fa
    url = RESOURCE_URLS["grch37_fasta"] if genome_build == "GRCh37" else RESOURCE_URLS["grch38_fasta"]
    default_name = "GRCh38.d1.vd1.fa.tar.gz" if genome_build == "GRCh38" and "api.gdc.cancer.gov" in url else Path(url).name
    downloaded = download_file(url, work / default_name)
    fa = _unpack_reference_archive(downloaded, work)
    if not Path(str(fa) + ".fai").exists():
        try:
            if not tarfile.is_tarfile(downloaded):
                download_file(url + ".fai", work / (fa.name + ".fai"))
        except Exception:
            pass
        if not Path(str(fa) + ".fai").exists():
            run_cmd(["samtools", "faidx", str(fa)])
    return fa


def _reconcile_gtf_contigs(gtf_path: Path, ref_fai: Path | None) -> Path:
    """Remap GenBank scaffold accessions (e.g. GL000008.2) to UCSC names in ref_fa.fai when needed."""
    if ref_fai is None or not ref_fai.is_file():
        return gtf_path
    ref_contigs = {{line.split("\\t", 1)[0] for line in ref_fai.read_text(encoding="utf-8").splitlines() if line.strip()}}
    scaffold_re = re.compile(r"^(?:chr[0-9XYM]+_|chrUn_)([A-Z]{{2,4}}\\d+)v(\\d+)(?:_random|_decoy)?$")
    gb_to_ucsc = {{}}
    for contig in ref_contigs:
        m = scaffold_re.match(contig)
        if m:
            gb_to_ucsc[f"{{m.group(1)}}.{{m.group(2)}}"] = contig
    needs_remap = False
    with open(gtf_path, encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            chrom = line.split("\\t", 1)[0]
            if chrom not in ref_contigs and chrom in gb_to_ucsc:
                needs_remap = True
                break
    if not needs_remap:
        return gtf_path
    reconciled = gtf_path.with_suffix(".reconciled.gtf")
    with open(gtf_path, encoding="utf-8") as src_fh, open(reconciled, "w", encoding="utf-8") as dst_fh:
        for line in src_fh:
            if line.startswith("#"):
                dst_fh.write(line)
                continue
            chrom, sep, rest = line.partition("\\t")
            if sep and chrom not in ref_contigs and chrom in gb_to_ucsc:
                dst_fh.write(f"{{gb_to_ucsc[chrom]}}\\t{{rest}}")
            else:
                dst_fh.write(line)
    return reconciled


def ensure_annotation_gtf(
    genome_build: str,
    custom_gtf: str | None,
    work: Path,
    *,
    is_human: bool = True,
    ref_fa: Path | None = None,
) -> Path | None:
    if custom_gtf:
        gtf_path = fetch_local(custom_gtf, work)
    elif is_human:
        url = (
            RESOURCE_URLS["ensembl_human_gtf_grch37"]
            if genome_build == "GRCh37"
            else RESOURCE_URLS["gencode_human_gtf_grch38"]
        )
        gtf_path = download_file(url, work / Path(url).name)
    else:
        return None
    if str(gtf_path).lower().endswith(".gz"):
        work.mkdir(parents=True, exist_ok=True)
        plain = work / gtf_path.name[:-3]
        if not plain.exists() or plain.stat().st_size == 0:
            with gzip.open(gtf_path, "rb") as src_fh, open(plain, "wb") as dst_fh:
                shutil.copyfileobj(src_fh, dst_fh)
        gtf_path = plain
    ref_fai = Path(str(ref_fa) + ".fai") if ref_fa is not None else None
    return _reconcile_gtf_contigs(gtf_path, ref_fai)


def ensure_hmf_resources(work: Path, genome_build: str, sections: tuple[str, ...]) -> Path:
    hmf_tar = download_file(RESOURCE_URLS["hmf_resources_tar"], work / "hmf_resources.tar.gz")
    hmf_dir = work / "hmf_resources"
    hmf_dir.mkdir(exist_ok=True)
    want_ver = "37" if genome_build == "GRCh37" else "38"
    other_ver = "38" if want_ver == "37" else "37"
    sec_low = tuple(s.lower() for s in sections)
    with tarfile.open(hmf_tar, "r:gz") as tf:
        for member in tf.getmembers():
            if not member.isfile():
                continue
            low = member.name.lower()
            if not any(s in low for s in sec_low):
                continue
            parts = [part for part in Path(member.name).parts if part not in ("", ".", "..", "/")]
            if other_ver in parts and want_ver not in parts:
                continue
            dest_p = hmf_dir.joinpath(*parts)
            if dest_p.exists() and dest_p.stat().st_size > 0:
                continue
            dest_p.parent.mkdir(parents=True, exist_ok=True)
            extracted = tf.extractfile(member)
            if extracted is not None:
                with extracted, open(dest_p, "wb") as out_fh:
                    shutil.copyfileobj(extracted, out_fh)
    return hmf_dir


def ensure_minimap2(work: Path) -> Path:
    existing = shutil.which("minimap2")
    if existing:
        return Path(existing)
    mm_tar = download_file(RESOURCE_URLS["minimap2_tar"], work / "minimap2.tar.bz2")
    run_cmd(["tar", "-xjf", str(mm_tar), "-C", str(work)])
    return next(p for p in work.rglob("minimap2") if p.is_file())


def materialize_rna_fastqs(
    inputs: dict,
    work: Path,
    ncpu: int,
    *,
    ref_fa: Path | None = None,
) -> tuple[Path, Path | None]:
    if inputs.get("rna_fastq_1"):
        r1 = fetch_local(inputs["rna_fastq_1"], work)
        r2 = fetch_local(inputs["rna_fastq_2"], work) if inputs.get("rna_fastq_2") else None
        return r1, r2
    if inputs.get("rna_sra_url"):
        sra_file = fetch_local(inputs["rna_sra_url"], work)
        sratk_tar = download_file(RESOURCE_URLS["sratoolkit_tar"], work / "sratoolkit.tar.gz")
        run_cmd(["tar", "-xzf", str(sratk_tar), "-C", str(work)])
        fasterq = next(p for p in work.rglob("fasterq-dump") if p.is_file())
        tmp_fq = work / "tmp_fasterq"
        tmp_fq.mkdir(exist_ok=True)
        run_cmd([str(fasterq), "--split-files", "-e", str(ncpu), "-O", str(work), "-t", str(tmp_fq), str(sra_file)])
        shutil.rmtree(tmp_fq, ignore_errors=True)
        candidates = sorted(work.glob("*.fastq"))
        if len(candidates) >= 2:
            return candidates[0], candidates[1]
        if len(candidates) == 1:
            return candidates[0], None
        raise RuntimeError(f"fasterq-dump produced no FASTQ files from {{sra_file}}")
    if inputs.get("rna_ubam"):
        source = fetch_local(inputs["rna_ubam"], work)
        single = work / "rna.flnc.fastq.gz"
        run_cmd(["samtools", "fastq", "-@", str(ncpu), "-0", str(single), "-n", str(source)])
        with gzip.open(single, "rb") as fq:
            if not fq.readline():
                raise ValueError("No single-end reads in bulk RNA uBAM")
        return single, None
    rna_aln_src = inputs.get("rna_bam") or inputs.get("existing_rna_bam")
    if rna_aln_src:
        aln_local = fetch_local(rna_aln_src, work)
        nsort = work / "rna.nsort.bam"
        r1 = work / "rna_1.fastq.gz"
        r2 = work / "rna_2.fastq.gz"
        r_unpaired = work / "rna_unpaired.fastq.gz"
        r_single = work / "rna_singleton.fastq.gz"
        ref_args = ["--reference", str(ref_fa)] if ref_fa is not None else []
        run_cmd(["samtools", "sort", "-n", "-@", str(ncpu), *ref_args, "-o", str(nsort), str(aln_local)])
        run_cmd(["samtools", "fastq", "-@", str(ncpu), *ref_args, "-1", str(r1), "-2", str(r2), "-0", str(r_unpaired), "-s", str(r_single), "-n", str(nsort)])
        # Handle single-end RNA BAM/CRAM cleanly: if paired outputs are empty, fall back to -0/-s reads.
        def _fastq_has_reads(p: Path) -> bool:
            if not p.is_file() or p.stat().st_size == 0:
                return False
            try:
                with gzip.open(p, "rt", encoding="utf-8", errors="ignore") as fh:
                    return bool(fh.readline().strip())
            except OSError:
                return p.stat().st_size > 40

        if _fastq_has_reads(r1):
            return r1, r2 if _fastq_has_reads(r2) else None
        if _fastq_has_reads(r_unpaired):
            return r_unpaired, None
        if _fastq_has_reads(r_single):
            return r_single, None
        return r1, None
    raise RuntimeError("No RNA input source available to materialize FASTQs")


def parse_lilac_alleles(lilac_tsv: Path) -> list[str]:
    alleles: list[str] = []
    if not lilac_tsv.is_file():
        return alleles
    with open(lilac_tsv, encoding="utf-8") as fh:
        for row in csv.DictReader(fh, delimiter="\\t"):
            raw = (row.get("Allele") or "").strip()
            if not raw:
                continue
            pref = protein_allele(raw)
            if pref not in alleles:
                alleles.append(pref)
    return alleles


{inspect.getsource(tcrsift_bridge).replace("from __future__ import annotations", "") if tools & {"simpleaf", "starsolo", "cellsnp-lite", "cellranger-vdj", "tcrsift"} else ""}
{inspect.getsource(hla)}
{inspect.getsource(read_inputs)}


{inspect.getsource(expression)}


def execute_pipeline(out_dir: Path, work_dir: Path, *, resume: bool = True, fail_fast: bool = False) -> dict:
    """Reuse verified outputs only. A previous sample's intermediate files must never be inputs."""
    work_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="attempt-", dir=work_dir) as attempt:
        return execute_stages(out_dir, Path(attempt), resume=resume, fail_fast=fail_fast)


def execute_stages(out_dir: Path, work_dir: Path, *, resume: bool, fail_fast: bool) -> dict:
    global _ACTIVE_LOG_DIR
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)
    # Keep immutable static tool JAR caches across attempt-* retry dirs (#284).
    tool_cache_dir = work_dir.parent if work_dir.name.startswith("attempt-") else work_dir
    _ACTIVE_LOG_DIR = out_dir / "_logs"
    _ACTIVE_LOG_DIR.mkdir(parents=True, exist_ok=True)
    ncpu = max(1, os.cpu_count() or 2)

    inputs = dict(PLAN["inputs"])
    sample = inputs["sample"]
    genome_build = inputs["genome_build"]
    is_human = str(inputs.get("species") or "human").strip().lower() in (
        "human", "homo_sapiens", "homo sapiens", "hsapiens", "9606"
    )
    stages = [s["tool"] for s in PLAN["stages"]]
    _log_event("pipeline_start", f"Starting magnetar pipeline sample={{sample}} preset={{PLAN['preset']}} stages={{stages}}", details={{"ncpu": ncpu, "genome_build": genome_build}})

    manifest_path = out_dir / "magnetar_manifest.json"
    prior_stages: dict = {{}}
    prior_identity_ok = False
    if resume and manifest_path.is_file():
        try:
            prior_payload = json.loads(manifest_path.read_text(encoding="utf-8"))
            if (
                isinstance(prior_payload, dict)
                and isinstance(prior_payload.get("stages"), dict)
                and prior_payload.get("status") == "ok"
                and prior_payload.get("sample") == sample
                and prior_payload.get("genome_build") == genome_build
                and prior_payload.get("preset") == PLAN["preset"]
            ):
                prior_stages = prior_payload["stages"]
                prior_identity_ok = True
        except (OSError, json.JSONDecodeError):
            prior_stages = {{}}

    missing_commands = [
        f"{{stage}} ({{binary}})" for stage, commands in {binaries!r}.items()
        for binary in commands if not any(shutil.which(name) for name in binary.split("|"))
    ]
    if missing_commands:
        error = "Missing worker commands before input transfer: " + ", ".join(missing_commands)
        manifest_path.write_text(json.dumps({{"status": "failed", "sample": sample, "stages": {{}}, "error": error}}))
        raise RuntimeError(error)

    if inputs.get("use_gpu") or PLAN.get("runtime_profile") == "gpu":
        nvidia_smi = shutil.which("nvidia-smi")
        gpu_ok = False
        if nvidia_smi:
            try:
                gpu_ok = subprocess.run(
                    [nvidia_smi, "-L"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=10, check=False
                ).returncode == 0
            except (OSError, subprocess.SubprocessError):
                gpu_ok = False
        if not gpu_ok:
            error = "GPU requested (use_gpu=True) but nvidia-smi probe failed before input transfer."
            manifest_path.write_text(json.dumps({{"status": "failed", "sample": sample, "stages": {{}}, "error": error}}))
            raise RuntimeError(error)

    # Cache one identity per original input, before rewriting any paths.
    originals = dict(inputs)
    local_ids = {{}}
    mutable_inputs = False
    for value in originals.values():
        for item in value if isinstance(value, (list, tuple)) else [value]:
            if not isinstance(item, str) or not item or item in local_ids:
                continue
            if is_remote_uri(item):
                mutable_inputs = True
            elif Path(item).is_file():
                local_ids[item] = file_identity(Path(item))
            elif Path(item).is_dir():
                mutable_inputs = True

    stage_upstreams = {stage_upstreams!r}
    stage_binary_probes = {stage_binary_probes!r}

    def _binary_signature(bin_name: str) -> dict | None:
        resolved = shutil.which(bin_name)
        if not resolved:
            return None
        bp = Path(resolved)
        try:
            st_info = bp.stat()
        except OSError:
            return {{"path": resolved}}
        sig = {{"path": str(bp.resolve()), "size": st_info.st_size, "mtime_ns": st_info.st_mtime_ns}}
        if st_info.st_size <= 8 * 1024 * 1024:
            try:
                sig["sha256"] = file_identity(bp)
            except OSError:
                pass
        return sig

    def _stage_binary_signatures(stage_name: str) -> dict[str, dict | None]:
        return {{name: _binary_signature(name) for name in stage_binary_probes.get(stage_name, ())}}

    def _stage_output_hashes(stage_name: str) -> dict[str, str]:
        detail = manifest["stages"].get(stage_name)
        if not isinstance(detail, dict) or detail.get("status") != "ok":
            return {{}}
        existing_hashes = detail.get("output_hashes")
        if isinstance(existing_hashes, dict) and existing_hashes:
            return existing_hashes
        computed = receipt_files(out_dir, detail.get("outputs") or [])
        if computed:
            detail["output_hashes"] = computed
        return computed

    def _stage_input_fingerprint(stage_name: str) -> str:
        upstream_outputs = {{
            up: _stage_output_hashes(up)
            for up in stage_upstreams.get(stage_name, ())
            if manifest["stages"].get(up, {{}}).get("status") == "ok"
        }}
        payload = {{
            "stage": stage_name,
            "sample": sample,
            "genome_build": genome_build,
            "preset": PLAN["preset"],
            "inputs": originals,
            "input_content": local_ids,
            "upstream_outputs": upstream_outputs,
            "binary_signatures": _stage_binary_signatures(stage_name),
            "tools": stages,
            "worker_image": PLAN.get("worker_image"),
            "resources": RESOURCE_URLS,
            "version": {__version__!r},
        }}
        return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:24]

    manifest: dict = {{
        "schema": "magnetar.pipeline_manifest.v1",
        "status": "running",
        "sample": sample,
        "collection": {{key: inputs.get(key) for key in (
            "specimen_id", "specimen_type", "site", "timepoint", "dna_assay_id", "normal_assay_id", "rna_assay_id",
            "vdj_assay_id", "vdj_gex_assay_id",
            "dna_platform", "rna_platform", "dna_assay_type", "rna_assay_type", "purity_aliquot_id",
        )}},
        "preset": PLAN["preset"],
        "genome_build": genome_build,
        "ncpu": ncpu,
        "stages": {{}},
    }}

    if PLAN.get("run_id"):
        manifest["run_id"] = PLAN["run_id"]
        manifest["run_created_at"] = PLAN["run_created_at"]

    def stage_already_done(stage_name: str) -> bool:
        if not resume or not prior_identity_ok:
            return False
        for up in stage_upstreams.get(stage_name, ()):
            up_state = manifest["stages"].get(up)
            if isinstance(up_state, dict) and not up_state.get("resumed", False):
                return False
        prev = prior_stages.get(stage_name)
        if not isinstance(prev, dict) or prev.get("status") != "ok":
            return False
        expected_fp = _stage_input_fingerprint(stage_name)
        if mutable_inputs or prev.get("input_fingerprint") != expected_fp:
            return False
        actual = receipt_files(out_dir, prev.get("outputs") or [])
        if not actual or prev.get("output_hashes") != actual:
            return False
        manifest["stages"][stage_name] = {{**prev, "resumed": True}}
        print(f"[magnetar] resuming: skipping completed stage {{stage_name}}", flush=True)
        return True

    def stage_resumed_output(stage_name: str, suffixes: tuple[str, ...] = ()) -> Path | None:
        st = manifest["stages"].get(stage_name)
        if not isinstance(st, dict) or st.get("status") != "ok":
            return None
        for rel in st.get("outputs") or []:
            cand = out_dir / rel
            if cand.is_file() and (not suffixes or str(cand).lower().endswith(suffixes)):
                return cand
        return None

    def recover_resumed_dna_bams(stage_name: str, cur_norm: Path | None, cur_tum: Path | None) -> tuple[Path | None, Path | None]:
        st = manifest["stages"].get(stage_name)
        if not isinstance(st, dict) or st.get("status") != "ok":
            return cur_norm, cur_tum
        for rel in st.get("outputs") or []:
            cand = out_dir / rel
            if not cand.is_file() or cand.name.endswith((".bai", ".crai")):
                continue
            low = cand.name.lower()
            if "_normal." in low and cur_norm is None:
                cur_norm = cand
            elif "_tumor." in low and cur_tum is None:
                cur_tum = cand
        return cur_norm, cur_tum

    failed_stages: list[str] = []
    normal_dna_expected = bool(inputs.get("normal_dna_bam") or inputs.get("normal_dna_fastq_1") or inputs.get("normal_dna_ubam"))

    def record_stage_error(stage_name: str, exc: Exception) -> None:
        manifest["stages"][stage_name] = {{"status": "error", "error": f"{{exc}}\\n{{traceback.format_exc()}}"}}
        if stage_name not in failed_stages:
            failed_stages.append(stage_name)
        if fail_fast:
            manifest["status"] = "failed"
            manifest["failed_stages"] = list(failed_stages)
            manifest["elapsed_s"] = round(time.time() - t0, 1)
            manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
            raise exc

    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    inputs = prepare_libraries(
        inputs, work_dir, ncpu, fetch_local,
        lambda: ensure_reference_fasta(genome_build, inputs.get("reference_fasta"), work_dir),
    )
    if inputs.get("library_inventory"):
        manifest["library_inventory"] = inputs["library_inventory"]
    need_full_dna = bool(inputs.get("fingerprint_panel_vcf")) or any(t in stages for t in ("pbstarphase", "cramino", "deepsomatic", "mutect2", "clairs", "strelka2", "bcftools-germline", "hiphase", "longphase", "manta", "delly", "severus", "minisv", "savana", "nanomonsv", "sniffles2", "modkit", "trgt", "facets", "sequenza", "purple"))
    norm_full_bam: Path | None = fetch_local(inputs["normal_dna_bam"], work_dir) if (need_full_dna and inputs.get("normal_dna_bam")) else None
    tum_full_bam: Path | None = fetch_local(inputs["tumor_dna_bam"], work_dir) if (need_full_dna and inputs.get("tumor_dna_bam")) else None
    somatic_vcf_path: Path | None = fetch_local(inputs["existing_vcf"], work_dir) if inputs.get("existing_vcf") else None
    sv_vcf_path: Path | None = fetch_local(inputs["existing_sv_vcf"], work_dir) if inputs.get("existing_sv_vcf") else None
    germline_vcf_path: Path | None = fetch_local(inputs["existing_germline_vcf"], work_dir) if inputs.get("existing_germline_vcf") else None
    phased_germline_vcf_path: Path | None = None
    personal_normal_fa: Path | None = None
    rna_aln_src = inputs.get("rna_bam") or inputs.get("existing_rna_bam")
    rna_bam_path: Path | None = fetch_local(rna_aln_src, work_dir) if rna_aln_src else None
    kinnex_seg_bam: Path | None = None
    dedup_bam: Path | None = None
    isoseq_bam: Path | None = None
    scrna_bam_path: Path | None = None
    scrna_gex_dir: Path | None = fetch_local(inputs["gex_dir"], work_dir) if inputs.get("gex_dir") else None
    vdj_out_dir: Path | None = fetch_local(inputs["vdj_dir"], work_dir) if inputs.get("vdj_dir") else None
    discovered_alleles: list[str] = list(inputs.get("existing_mhc_alleles") or [])
    norm_slice: Path | None = None
    tum_slice: Path | None = None

    rna_r1: Path | None = None
    rna_r2: Path | None = None
    star_will_stream_rna = (
        "star" in stages
        and bool(inputs.get("rna_fastq_1"))
        and is_remote_uri(inputs.get("rna_fastq_1"))
        and bool(inputs.get("stream_inputs", True))
    )
    if not star_will_stream_rna and any(t in stages for t in ("star", "star-fusion", "t1k-rna", "piscem", "oarfish", "kallisto", "salmon", "simpleaf", "starsolo")):
        if inputs.get("rna_fastq_1") or inputs.get("rna_sra_url") or ((rna_aln_src or inputs.get("rna_ubam")) and "skera" not in stages and "isoseq" not in stages):
            rna_ref_fa: Path | None = None
            if (
                not inputs.get("rna_fastq_1")
                and not inputs.get("rna_sra_url")
                and rna_aln_src
                and str(rna_aln_src).lower().split("?", 1)[0].endswith(".cram")
            ):
                rna_ref_fa = ensure_reference_fasta(genome_build, inputs.get("reference_fasta"), work_dir)
            rna_r1, rna_r2 = materialize_rna_fastqs(inputs, work_dir, ncpu, ref_fa=rna_ref_fa)

    cdna_fa: Path | None = None
    tx_to_gene: dict[str, tuple[str, str]] = {{}}
    if any(t in stages for t in ("piscem", "oarfish", "kallisto", "salmon")) and (rna_r1 is not None or star_will_stream_rna or "isoseq" in stages):
        custom_cdna = inputs.get("transcriptome_fasta")
        if custom_cdna:
            cdna_fa = fetch_local(custom_cdna, work_dir)
        elif is_human:
            cdna_url = (
                RESOURCE_URLS["ensembl_human_cdna_grch37"]
                if genome_build == "GRCh37"
                else RESOURCE_URLS["gencode_human_transcripts_grch38"]
            )
            cdna_fa = download_file(cdna_url, work_dir / f"human_{{genome_build}}_transcripts.fa.gz")
        else:
            raise RuntimeError(f"Non-human species {{inputs.get('species')!r}} requires --transcriptome-fasta for RNA quantification.")
        tx_to_gene = parse_cdna_tx_to_gene(cdna_fa)
{stage_code}
    for stage in stages:
        detail = manifest["stages"].get(stage)
        if detail is None:
            record_stage_error(stage, RuntimeError("Planned stage produced no receipt"))
        elif detail.get("status") == "ok":
            outputs = detail.get("outputs") or []
            if not outputs or any(not (out_dir / name).exists() for name in outputs):
                record_stage_error(stage, RuntimeError("Missing declared output from planned stage"))
                continue
            if not detail.get("resumed"):
                verified_hashes = receipt_files(out_dir, outputs)
                if not verified_hashes:
                    record_stage_error(
                        stage,
                        RuntimeError(
                            f"Stage {{stage}} produced empty output or missing/stale companion index for {{outputs}}"
                        ),
                    )
                    continue
                detail["output_hashes"] = verified_hashes
            detail["input_fingerprint"] = _stage_input_fingerprint(stage)
    manifest["elapsed_s"] = round(time.time() - t0, 1)
    manifest["peak_rss_mb"] = _peak_rss_mb()
    if failed_stages:
        manifest["status"] = "failed"
        manifest["failed_stages"] = list(failed_stages)
        manifest["artifact_manifest"] = _write_artifact_manifest(out_dir, sample)
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        _log_event("pipeline_failed", f"Magnetar pipeline failed in stage(s): {{', '.join(failed_stages)}}", details={{"failed_stages": failed_stages}})
        raise RuntimeError(f"Magnetar pipeline failed in required stage(s): {{', '.join(failed_stages)}}")
    manifest["status"] = "ok"
    manifest["artifact_manifest"] = _write_artifact_manifest(out_dir, sample)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    _log_event("pipeline_complete", f"Completed magnetar pipeline in {{manifest['elapsed_s']}}s (peak_rss_mb={{manifest['peak_rss_mb']}})", details={{"stages": {{k: v.get("status") for k, v in manifest["stages"].items()}}}})
    return manifest


def _resolve_remote_work_dir() -> Path:
    override = os.environ.get("MAGNETAR_WORK_DIR")
    if override:
        return Path(override)
    run_tag = re.sub(r"[^A-Za-z0-9._-]+", "_", str(PLAN.get("run_id") or f"run_{{os.getpid()}}"))
    colab_root = Path("/content")
    if colab_root.is_dir() and os.access(colab_root, os.W_OK):
        return colab_root / f"magnetar_work_{{run_tag}}"
    return Path(tempfile.gettempdir()) / f"magnetar_work_{{run_tag}}"


if HAS_RUNPLZ:
    @app.function(image=image, gpu={gpu_val!r}, min_memory={plan.recommended_ram_gb!r}, timeout={plan.max_runtime_seconds!r})
    def run_pipeline_remote() -> dict:
        out_dir = Path(os.environ.get("RUNPLZ_OUT", str(Path(tempfile.gettempdir()) / "magnetar_out")))
        work_dir = _resolve_remote_work_dir()
        return execute_pipeline(out_dir, work_dir, resume={default_resume!r}, fail_fast={default_fail_fast!r})

    @app.local_entrypoint()
    def main() -> None:
        run_pipeline_remote.remote()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run magnetar pipeline locally.")
    parser.add_argument("--output-dir", required=True, help="Directory for pipeline outputs.")
    parser.add_argument("--work-dir", default=None, help="Scratch working directory.")
    parser.add_argument("--force", action="store_true", help="Re-run stages even if completed outputs already exist.")
    parser.add_argument("--fail-fast", action="store_true", help="Abort immediately if any stage fails.")
    ns = parser.parse_args()
    out_p = Path(ns.output_dir).expanduser().resolve()
    work_p = Path(ns.work_dir).expanduser().resolve() if ns.work_dir else (out_p / "_work")
    print(json.dumps(execute_pipeline(out_p, work_p, resume=not ns.force, fail_fast=ns.fail_fast), indent=2))
'''


_EXCLUDED_PUBLISH_DIRS = frozenset({"_work", "_staging", "_tmp", ".tmp", ".runplz", "__pycache__"})


def _is_intermediate_dna_alignment(rel_path: str) -> bool:
    """Return True for bulky intermediate WGS/WES DNA alignments under ``dna_bam/`` (#228)."""
    parts = Path(rel_path).parts
    low = rel_path.lower()
    return (
        bool(parts)
        and parts[0].lower() == "dna_bam"
        and low.endswith((".bam", ".bam.bai", ".bam.csi", ".cram", ".cram.crai"))
    )


def collect_curated_publication_inventory(
    staging_dir: str | Path,
    *,
    include_alignments: bool = False,
) -> list[str]:
    """Return relative paths of curated outputs to publish, excluding ``_work`` and ``_staging`` (#128, #228)."""
    root = Path(staging_dir).expanduser().resolve()
    items: list[str] = []
    if not root.is_dir():
        return items
    for p in sorted(root.rglob("*")):
        if not p.is_file() or p.is_symlink() or not p.resolve().is_relative_to(root):
            continue
        if p.name in {"magnetar_plan.json", "magnetar_pipeline.py", "publication_receipt.json", "artifact_manifest.json"}:
            continue
        parts = p.relative_to(root).parts
        if any(tok in _EXCLUDED_PUBLISH_DIRS or tok.startswith(("_staging", "failed_")) for tok in parts):
            continue
        rel_posix = p.relative_to(root).as_posix()
        if not include_alignments and _is_intermediate_dna_alignment(rel_posix):
            continue
        items.append(rel_posix)
    return items


def publication_snapshot(root: Path, *, include_alignments: bool = False) -> dict[str, tuple[int, int, int]]:
    """Track which postprocessing outputs were written during this invocation."""
    snapshot = {}
    for name in collect_curated_publication_inventory(root, include_alignments=include_alignments):
        stat = (root / name).stat()
        snapshot[name] = (stat.st_ino, stat.st_size, stat.st_mtime_ns)
    return snapshot


def publish_curated_outputs_to_cloud(
    staging_dir: str | Path,
    output_meta: Mapping[str, Any],
    *,
    sink_dir: str | Path | None = None,
    before_postprocessing: Mapping[str, tuple[int, int, int]] | None = None,
    include_alignments: bool = False,
) -> dict[str, Any]:
    """Publish one verified runplz inventory after QC, excluding bulky ``dna_bam/*`` intermediates by default (#228)."""
    root = Path(staging_dir).expanduser().resolve()
    receipt_path = root / "publication_receipt.json"
    receipt_path.unlink(missing_ok=True)
    current = publication_snapshot(root, include_alignments=include_alignments)
    inventory = sorted(current)
    excluded_alignments: list[str] = []
    manifest = root / "magnetar_manifest.json"
    if manifest.exists():
        run = json.loads(manifest.read_text())
        if run.get("status") != "ok":
            raise ValueError("Cannot publish an incomplete run")
        declared = {"magnetar_manifest.json"}
        if "alignment_qc" in run:
            declared.add("alignment_qc.json")
        for stage in run["stages"].values():
            if stage.get("status") != "ok":
                raise ValueError("Cannot publish unsuccessful stages")
            for name in stage["outputs"]:
                if not include_alignments and _is_intermediate_dna_alignment(name):
                    excluded_alignments.append(name)
                    continue
                path = root / name
                if path.is_dir():
                    declared.update(n for n in current if n.startswith(name.rstrip("/") + "/"))
                elif name not in current:
                    raise ValueError(f"Missing or unsafe stage output {name}")
                else:
                    declared.add(name)
                    if name.endswith((".bam", ".cram", ".vcf.gz")):
                        declared.update(name + ext for ext in (".bai", ".crai", ".tbi", ".csi") if name + ext in current)
        inventory = sorted(name for name in current if name in declared or (
            before_postprocessing is not None and before_postprocessing.get(name) != current[name]
        ))
    scheme = str(output_meta.get("scheme") or "").lower()
    target = str(Path(sink_dir).resolve()) if sink_dir is not None else str(output_meta.get("raw") or "")
    if sink_dir is None and scheme not in ("gs", "r2", "s3"):
        return {"synced": False, "destination": str(root), "published_files": inventory}
    if not inventory or not target:
        raise ValueError("Publication requires current artifacts and a destination")
    storage = importlib.import_module("runplz.storage")
    publication = importlib.import_module("runplz.storage.publication")
    endpoint = resolve_s3_endpoint_url(target) if scheme in ("s3", "r2") and sink_dir is None else None
    destination = storage.output(target, isolate_runs=sink_dir is None, endpoint_url=endpoint)
    # Hard links keep the exact allowlist, including nested paths, without copying large BAMs.
    with tempfile.TemporaryDirectory(dir=root, prefix="_staging_publish_") as tmp:
        for name in inventory:
            entry = Path(tmp) / name
            entry.parent.mkdir(parents=True, exist_ok=True)
            os.link(root / name, entry)
        result = publication.publish_outputs(Path(tmp), [destination], ephemeral_worker=False)
    status = result.destination("default")
    verified = sorted(item.path for item in status.files if item.verified)
    ok = result.delivery_ok and verified == inventory and bool(status.manifest_sha256)
    receipt = {
        "schema": "magnetar.publication_receipt.v1",
        "synced": ok,
        "destination": status.target_uri,
        "published_files": verified,
        "excluded_dirs": sorted(_EXCLUDED_PUBLISH_DIRS),
        "excluded_alignments": sorted(set(excluded_alignments)),
        "publication": result.to_dict(),
    }
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    if not ok:
        raise RuntimeError(f"Delivery verification failed. See {receipt_path}")
    return receipt


def preflight_host_execution(plan: PipelinePlan) -> None:
    """Validate local/host prerequisites before submitting or starting ``slurm``/``ssh``/``local`` runs (#210)."""
    if plan.backend == "local":
        req = worker_binaries(plan.tool_names, use_gpu=plan.inputs.use_gpu)
        if plan.inputs.fingerprint_panel_vcf:
            req["alignment_qc"] = ["samtools", "bcftools"]
        missing = [
            f"{stage} ({binary})"
            for stage, commands in req.items()
            for binary in commands
            if not any(shutil.which(name) for name in binary.split("|"))
        ]
        if missing:
            raise RuntimeError("Missing local host commands before execution: " + ", ".join(missing))
        if plan.inputs.use_gpu or plan.runtime_profile == "gpu":
            nvidia_smi = shutil.which("nvidia-smi")
            gpu_ok = False
            if nvidia_smi:
                try:
                    gpu_ok = subprocess.run(
                        [nvidia_smi, "-L"], capture_output=True, timeout=10, check=False
                    ).returncode == 0
                except (OSError, subprocess.SubprocessError):
                    gpu_ok = False
            if not gpu_ok:
                raise RuntimeError("GPU requested (use_gpu=True) but nvidia-smi probe failed on local host.")
    elif plan.backend == "ssh":
        if shutil.which("ssh") is None:
            raise FileNotFoundError("SSH backend requires `ssh` executable on PATH.")
    elif plan.backend == "slurm" and not plan.worker_image:
        unbundled = unbundled_remote_tools(plan.tool_names, use_gpu=plan.inputs.use_gpu)
        if unbundled and shutil.which("sbatch") is None and shutil.which("ssh") is None:
            raise ValueError(
                "Slurm host preflight: neither `sbatch` nor `ssh` is on PATH and no --worker-image was supplied for: "
                + ", ".join(unbundled)
            )


def run_pipeline(
    plan: PipelinePlan,
    *,
    execute: bool = True,
    runplz_bin: str | None = None,
    resume: bool = True,
    fail_fast: bool = False,
    execute_vaxrank: bool = False,
    design_vaccine: bool = True,
    vaxrank_bin: str | None = None,
    vaxrank_output_dir: str | Path | None = None,
    vaxrank_extra_args: Sequence[str] = (),
    include_alignments: bool = False,
    genome=None,
) -> PipelineRunResult:
    """Write ``magnetar_plan.json`` and ``magnetar_pipeline.py`` and optionally run it."""
    staging = Path(plan.output.local_staging_dir).expanduser().resolve()
    staging.mkdir(parents=True, exist_ok=True)
    plan_path = staging / "magnetar_plan.json"
    script_path = staging / "magnetar_pipeline.py"

    plan_path.write_text(json.dumps(plan.to_dict(), indent=2), encoding="utf-8")
    script_path.write_text(
        render_runplz_script(plan, default_resume=resume, default_fail_fast=fail_fast),
        encoding="utf-8",
    )
    script_path.chmod(0o755)

    cmd = build_command(
        script_path,
        staging_dir=staging,
        backend=plan.backend,
        runplz_bin=runplz_bin,
        resume=resume,
        fail_fast=fail_fast,
    )

    if not execute:
        logger.info("Dry-run script written to %s. Run with: %s", script_path, shlex.join(cmd))
        return PipelineRunResult(
            plan=plan,
            staging_dir=str(staging),
            output_uri=plan.output.raw,
            script_path=str(script_path),
            plan_path=str(plan_path),
            command=cmd,
            executed=False,
        )

    if plan.missing_resources:
        raise ValueError("Missing required assay resources: " + ", ".join(plan.missing_resources))

    if plan.output.cloud_uri:
        if vaxrank_output_dir and not Path(vaxrank_output_dir).resolve().is_relative_to(staging):
            raise ValueError("Place the vaccine output inside the staging directory for cloud delivery")
        try:
            importlib.import_module("runplz.storage.publication")
        except ImportError as exc:
            raise RuntimeError("Install magnetar[runplz] for verified cloud publication") from exc
        (staging / "publication_receipt.json").unlink(missing_ok=True)
    if execute_vaxrank:
        validate_vaxrank_installation(vaxrank_bin, extra_args=vaxrank_extra_args)
    if plan.backend != "local":
        resolved_exe = shutil.which(cmd[0]) if not Path(cmd[0]).is_file() else cmd[0]
        if resolved_exe is None:
            raise FileNotFoundError(
                f"Remote backend {plan.backend!r} requires `runplz` on PATH "
                f"(or --runplz-bin / MAGNETAR_RUNPLZ_BIN). Script saved to {script_path}; "
                f"run `{shlex.join(cmd)}` from an environment with runplz."
            )

    if plan.backend in ("gcp", "aws", "modal", "brev", "colab") and not plan.worker_image:
        unbundled = unbundled_remote_tools(plan.tool_names, use_gpu=plan.inputs.use_gpu)
        if unbundled:
            raise ValueError(
                "Supply --worker-image with the required tools before submitting: " + ", ".join(unbundled)
            )
    if plan.backend in ("local", "slurm", "ssh"):
        preflight_host_execution(plan)

    proc = subprocess.run(list(cmd), check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Pipeline exited with code {proc.returncode}: {shlex.join(cmd)}")

    if not (staging / "magnetar_manifest.json").is_file():
        raise RuntimeError("Worker returned without a pipeline manifest")
    before_postprocessing = (
        publication_snapshot(staging, include_alignments=include_alignments) if plan.output.cloud_uri else None
    )
    assembled = assemble_vaxrank_inputs(
        staging,
        sample=plan.inputs.sample,
        cloud_output_uri=plan.output.cloud_uri,
        tumor_purity=plan.inputs.tumor_purity,
        purity_aliquot_id=plan.inputs.purity_aliquot_id,
        allow_rna_purity_proxy=plan.inputs.allow_rna_purity_proxy,
        cancer_type=plan.inputs.cancer_type,
        existing_inputs=plan.inputs,
        genome=genome,
    )

    evaluate_sample(assembled, plan.inputs, specimen_type=plan.inputs.specimen_type, for_ranking=execute_vaxrank)
    vaxrank_cmd: tuple[str, ...] | None = None
    vaxrank_rc: int | None = None
    effective_design = design_vaccine and "--no-vaccine-design" not in vaxrank_extra_args
    if execute_vaxrank:
        vr_out = vaxrank_output_dir or (staging / "vaxrank_out")
        vaxrank_cmd = build_vaxrank_command(
            assembled,
            vaxrank_bin=vaxrank_bin,
            output_dir=vr_out,
            extra_args=vaxrank_extra_args,
            design_vaccine=effective_design,
        )
        vr_proc = run_vaxrank(
            assembled,
            vaxrank_bin=vaxrank_bin,
            output_dir=vr_out,
            extra_args=vaxrank_extra_args,
            design_vaccine=effective_design,
            check=True,
        )
        vaxrank_rc = vr_proc.returncode

    # Publish final curated outputs (including vaxrank_inputs.json & optional Vaxrank outputs) excluding _work/_staging (#128, #228).
    if plan.output.cloud_uri:
        publish_curated_outputs_to_cloud(
            staging,
            plan.output.to_dict(),
            before_postprocessing=before_postprocessing,
            include_alignments=include_alignments,
        )

    return PipelineRunResult(
        plan=plan,
        staging_dir=str(staging),
        output_uri=plan.output.raw,
        script_path=str(script_path),
        plan_path=str(plan_path),
        command=cmd,
        executed=True,
        returncode=proc.returncode,
        assembled=assembled,
        vaxrank_command=vaxrank_cmd,
        vaxrank_returncode=vaxrank_rc,
    )
