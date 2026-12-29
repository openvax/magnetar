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

"""Dependency-aware DAG planner for ``magnetar`` pipelines."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

from .io import DataURI, OutputLocation, expand_sra_accession, named_run_metadata
from .registry import (
    VALID_BACKENDS,
    VALID_GENOME_BUILDS,
    ToolSpec,
    get_preset,
    get_tool,
)
from .requirements import get_tool_requirement, plan_tool_requirements
from .streaming import plan_streaming_for_stage
from .tcrsift_bridge import normalize_tcrsift_context

HUMAN_SPECIES_TOKENS = frozenset({"human", "homo_sapiens", "homo sapiens", "hsapiens", "9606"})
_DNA_ALIGNER_TOOLS = frozenset({"parabricks", "minibwa", "bwa-mem2", "minimap2"})
_SNV_CALLER_TOOLS = frozenset({"deepsomatic", "mutect2", "clairs", "strelka2"})
_SV_CALLER_TOOLS = frozenset({"manta", "delly", "severus", "minisv", "savana", "nanomonsv", "sniffles2"})
VALID_DEEPSOMATIC_MODELS = (
    "WGS",
    "WES",
    "PACBIO",
    "ONT",
    "FFPE_WGS",
    "FFPE_WES",
    "WGS_TUMOR_ONLY",
    "WES_TUMOR_ONLY",
    "PACBIO_TUMOR_ONLY",
    "ONT_TUMOR_ONLY",
)


@dataclass(frozen=True)
class PipelineInputs:
    """Raw local/cloud sequencing inputs (BAM, CRAM, FASTQ, SRA) and existing Vaxrank inputs."""

    sample: str = "patient"
    species: str = "human"
    genome_build: str = "GRCh38"
    tumor_dna_fastq_1: str | None = None
    tumor_dna_fastq_2: str | None = None
    normal_dna_fastq_1: str | None = None
    normal_dna_fastq_2: str | None = None
    tumor_dna_bam: str | None = None  # Accepts .bam OR .cram (local, s3://, gs://, https://)
    normal_dna_bam: str | None = None  # Accepts .bam OR .cram (local, s3://, gs://, https://)
    tumor_dna_ubam: str | None = None  # Unaligned BAM (PacBio HiFi / ONT / Illumina uBAM)
    normal_dna_ubam: str | None = None  # Unaligned BAM
    rna_fastq_1: str | None = None
    rna_fastq_2: str | None = None
    rna_sra_url: str | None = None
    rna_bam: str | None = None  # Accepts .bam OR .cram
    rna_ubam: str | None = None  # Unaligned RNA BAM (e.g. PacBio Kinnex FLNC uBAM)
    tumor_dna_fastq_1_lanes: tuple[str, ...] = field(default_factory=tuple)
    tumor_dna_fastq_2_lanes: tuple[str, ...] = field(default_factory=tuple)
    normal_dna_fastq_1_lanes: tuple[str, ...] = field(default_factory=tuple)
    normal_dna_fastq_2_lanes: tuple[str, ...] = field(default_factory=tuple)
    rna_fastq_1_lanes: tuple[str, ...] = field(default_factory=tuple)
    rna_fastq_2_lanes: tuple[str, ...] = field(default_factory=tuple)
    dna_platform: str | None = None  # "illumina" | "pacbio_hifi" | "ont"
    dna_assay_type: str | None = None
    dna_assay_id: str | None = None
    normal_assay_id: str | None = None
    rna_assay_id: str | None = None
    specimen_type: str = "tissue"
    rna_assay_type: str | None = None
    tumor_dna_bams: tuple[str, ...] = ()
    normal_dna_bams: tuple[str, ...] = ()
    rna_bams: tuple[str, ...] = ()
    tumor_dna_ubams: tuple[str, ...] = ()
    normal_dna_ubams: tuple[str, ...] = ()
    rna_ubams: tuple[str, ...] = ()
    rna_platform: str | None = None  # "illumina" | "pacbio_hifi" | "ont"
    realign_tumor_dna: bool = False
    realign_normal_dna: bool = False
    realign_rna: bool = False
    specimen_id: str | None = None
    site: str | None = None
    timepoint: str | None = None
    projection_notes: tuple[str, ...] = field(default_factory=tuple)
    reference_fasta: str | None = None
    transcriptome_fasta: str | None = None
    annotation_gtf: str | None = None
    star_index: str | None = None
    snp_panel_vcf: str | None = None
    fingerprint_panel_vcf: str | None = None
    long_reads: bool = False
    minimap2_preset: str | None = None
    stream_inputs: bool = True
    use_gpu: bool = False
    gpu_type: str | None = None
    deepsomatic_model: str | None = None
    clairs_platform: str | None = None
    mutect2_chromosomes: tuple[str, ...] = field(default_factory=tuple)
    existing_vcf: str | None = None
    existing_sv_vcf: str | None = None
    existing_germline_vcf: str | None = None
    existing_rna_bam: str | None = None
    existing_fusions: str | None = None
    existing_mhc_alleles: tuple[str, ...] = field(default_factory=tuple)
    existing_mhc_status: str | None = None
    existing_gene_expression: str | None = None
    existing_clonality_input: str | None = None
    existing_cn_segments: str | None = None
    existing_purity_evidence: str | None = None
    tumor_purity: float | None = None
    suspected_purity: float | None = None
    suspected_cancer_type: str | None = None
    purity_aliquot_id: str | None = None
    allow_rna_purity_proxy: bool = False
    allow_hmf_no_small_variant: bool = False
    hmf_resources_dir: str | None = None
    cancer_type: str | None = None
    scrna_chemistry: str | None = None
    barcode_whitelist: str | None = None
    kinnex_adapters: str | None = None
    isoseq_primers: str | None = None
    vdj_fastq_1: str | None = None
    vdj_fastq_2: str | None = None
    vdj_dir: str | None = None
    gex_dir: str | None = None
    vdj_assay_id: str | None = None
    vdj_gex_assay_id: str | None = None
    vdj_fastq_1_lanes: tuple[str, ...] = ()
    vdj_fastq_2_lanes: tuple[str, ...] = ()
    simpleaf_index: str | None = None
    vdj_reference: str | None = None
    tcrsift_context: str = "solid-tumor"

    def __post_init__(self) -> None:
        sample_clean = re.sub(r"[^A-Za-z0-9._-]+", "_", str(self.sample or "patient").strip())
        if not sample_clean:
            raise ValueError("sample name must be non-empty")
        object.__setattr__(self, "sample", sample_clean)

        sp = str(self.species or "human").strip().lower()
        if not sp:
            raise ValueError("species must be non-empty")
        object.__setattr__(self, "species", sp)

        build_raw = str(self.genome_build or "GRCh38").strip()
        build_map = {"grch37": "GRCh37", "hg19": "GRCh37", "b37": "GRCh37", "grch38": "GRCh38", "hg38": "GRCh38"}
        object.__setattr__(self, "genome_build", build_map.get(build_raw.lower(), build_raw))

        for library in ("tumor_dna", "normal_dna", "rna"):
            lanes = []
            for kind in ("fastq_1", "fastq_2", "bam", "ubam"):
                key = f"{library}_{kind}"
                group = key + ("_lanes" if kind.startswith("fastq") else "s")
                paths = tuple(getattr(self, group))
                scalar = getattr(self, key)
                if paths:
                    if len(set(paths)) != len(paths) or (scalar and paths[0] != scalar):
                        raise ValueError(f"Inconsistent or duplicate inputs for {key}")
                    object.__setattr__(self, key, paths[0])
                    object.__setattr__(self, group, paths)
                if kind.startswith("fastq"):
                    lanes.append(len(paths) or int(bool(scalar)))
            if lanes[1] and lanes[0] != lanes[1]:
                raise ValueError(f"Mismatched FASTQ lane counts for {library}")

        if self.existing_rna_bam:
            if self.rna_bam and self.rna_bam != self.existing_rna_bam:
                raise ValueError(
                    "Conflicting rna_bam and existing_rna_bam supplied; pass a single rna_bam path."
                )
            if not self.rna_bam:
                object.__setattr__(self, "rna_bam", self.existing_rna_bam)

        if self.rna_sra_url:
            object.__setattr__(self, "rna_sra_url", expand_sra_accession(self.rna_sra_url))

        if self.suspected_purity is not None and not 0 <= float(self.suspected_purity) <= 1:
            raise ValueError("suspected_purity must be between zero and one")
        if self.tumor_purity is not None and not (0.0 <= float(self.tumor_purity) <= 1.0):
            raise ValueError(f"tumor_purity must be in [0.0, 1.0]; got {self.tumor_purity!r}")

        if self.minimap2_preset is not None:
            valid_mm = ("map-ont", "map-hifi", "lr:hq", "sr", "splice", "splice:hq")
            mm_clean = str(self.minimap2_preset).strip()
            if mm_clean not in valid_mm:
                raise ValueError(f"Unknown minimap2_preset {self.minimap2_preset!r}; choose from: {', '.join(valid_mm)}")
            object.__setattr__(self, "minimap2_preset", mm_clean)

        if self.deepsomatic_model is not None:
            ds_clean = str(self.deepsomatic_model).strip().upper()
            if ds_clean not in VALID_DEEPSOMATIC_MODELS:
                raise ValueError(
                    f"Unknown deepsomatic_model {self.deepsomatic_model!r}; choose from: {', '.join(VALID_DEEPSOMATIC_MODELS)}"
                )
            object.__setattr__(self, "deepsomatic_model", ds_clean)

        if self.mutect2_chromosomes:
            clean_chroms = tuple(str(c).strip() for c in self.mutect2_chromosomes if str(c).strip())
            object.__setattr__(self, "mutect2_chromosomes", clean_chroms)

        object.__setattr__(self, "tcrsift_context", normalize_tcrsift_context(self.tcrsift_context))

    @property
    def is_human(self) -> bool:
        return self.species in HUMAN_SPECIES_TOKENS

    def available_raw_slots(self) -> set[str]:
        slots: set[str] = set()
        for name in (
            "tumor_dna_fastq_1",
            "tumor_dna_fastq_2",
            "normal_dna_fastq_1",
            "normal_dna_fastq_2",
            "tumor_dna_bam",
            "normal_dna_bam",
            "tumor_dna_ubam",
            "normal_dna_ubam",
            "rna_fastq_1",
            "rna_fastq_2",
            "rna_sra_url",
            "rna_bam",
            "rna_ubam",
            "vdj_fastq_1",
            "vdj_fastq_2",
            "vdj_dir",
            "gex_dir",
        ):
            if getattr(self, name):
                slots.add(name)
        if self.existing_rna_bam:
            slots.add("rna_bam")
        for library in ("tumor_dna", "normal_dna", "rna"):
            if getattr(self, f"realign_{library}") and f"{library}_bam" in slots:
                slots.remove(f"{library}_bam")
                slots.add(f"{library}_fastq_1")
                if (self.rna_platform if library == "rna" else self.dna_platform) == "illumina":
                    slots.add(f"{library}_fastq_2")
        if self.existing_gene_expression:
            slots.add("gene_expression_table")
        if self.existing_vcf:
            slots.add("somatic_vcf")
        if self.existing_sv_vcf:
            slots.add("sv_vcf")
        if self.existing_germline_vcf:
            slots.add("germline_vcf")
        return slots

    def has_remote_dna_alignment(self) -> bool:
        return any(
            bool(val and DataURI.parse(val).is_remote)
            for val in (self.tumor_dna_bam, self.normal_dna_bam)
        )

    def has_cram_input(self) -> bool:
        return any(
            bool(val and DataURI.parse(val).is_cram)
            for val in (self.tumor_dna_bam, self.normal_dna_bam, self.rna_bam, self.existing_rna_bam)
        )

    def missing_vaxrank_inputs(self) -> tuple[str, ...]:
        missing: list[str] = []
        if not self.existing_vcf:
            missing.append("vcf")
        if not self.existing_sv_vcf:
            missing.append("sv_vcf")
        if not self.existing_germline_vcf:
            missing.append("germline_vcf")
        if not self.existing_rna_bam and not self.rna_bam:
            missing.append("rna_bam")
        if not self.existing_fusions:
            missing.append("fusions")
        if not self.existing_mhc_alleles:
            missing.append("mhc_alleles")
        if not self.existing_mhc_status:
            missing.append("mhc_allele_status")
        if not self.existing_gene_expression:
            missing.append("gene_expression_table")
        if not self.existing_clonality_input:
            missing.append("clonality_input")
        if not self.existing_cn_segments:
            missing.append("cn_segments")
        if not self.existing_purity_evidence and self.tumor_purity is None:
            missing.append("purity_evidence")
        return tuple(missing)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PipelineStage:
    """One concrete tool stage scheduled in a :class:`PipelinePlan`."""

    tool: str
    display_name: str
    category: str
    produces: tuple[str, ...]
    reason: str
    inputs_used: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PipelinePlan:
    """Resolved multi-stage pipeline DAG ready for remote or local execution."""

    inputs: PipelineInputs
    stages: tuple[PipelineStage, ...]
    missing_vaxrank_inputs: tuple[str, ...]
    output: OutputLocation
    preset: str = "auto"
    backend: str = "local"
    runtime_profile: str = "cpu"
    worker_image: str | None = None
    gpu_type: str | None = None
    high_mem: bool = True
    max_runtime_seconds: int = 5400
    recommended_ram_gb: int = 16
    notes: tuple[str, ...] = field(default_factory=tuple)
    run_id: str | None = None
    run_created_at: str | None = None
    requirement_decisions: tuple[dict[str, Any], ...] = field(default_factory=tuple)

    @property
    def missing_resources(self) -> tuple[str, ...]:
        """Report absent assay-specific resources before a remote job is started."""
        requirements = {
            "simpleaf": ("simpleaf_index",),
            "starsolo": ("star_index", "barcode_whitelist"),
            "cellranger-vdj": ("vdj_reference", "vdj_fastq_2"),
            "skera": ("kinnex_adapters",),
            "isoseq": ("isoseq_primers", "barcode_whitelist"),
        }
        return tuple(
            "--" + field.replace("_", "-") for tool in self.tool_names
            for field in requirements.get(tool, ()) if not getattr(self.inputs, field)
        )

    @property
    def tool_names(self) -> tuple[str, ...]:
        return tuple(stage.tool for stage in self.stages)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "magnetar.pipeline_plan.v1",
            "missing_resources": list(self.missing_resources),
            **({"run_id": self.run_id, "run_created_at": self.run_created_at} if self.run_id else {}),
            "preset": self.preset,
            "backend": self.backend,
            "runtime_profile": self.runtime_profile,
            "worker_image": self.worker_image,
            "gpu_type": self.gpu_type,
            "high_mem": self.high_mem,
            "max_runtime_seconds": self.max_runtime_seconds,
            "recommended_ram_gb": self.recommended_ram_gb,
            "output": self.output.to_dict(),
            "missing_vaxrank_inputs": list(self.missing_vaxrank_inputs),
            "inputs": self.inputs.to_dict(),
            "stages": [stage.to_dict() for stage in self.stages],
            "tool_requirements": list(self.requirement_decisions),
            "notes": list(self.notes),
        }


def tool_inputs_satisfied(spec: ToolSpec, available_slots: set[str]) -> tuple[str, ...] | None:
    """Return the first satisfied input-slot tuple for ``spec``, or ``None``."""
    for combo in spec.requires_any:
        if all(slot in available_slots for slot in combo):
            used = list(combo)
            for pref in spec.preferred_inputs:
                if pref in available_slots and pref not in used:
                    used.append(pref)
            return tuple(used)
    return None


def _derive_slots(spec: ToolSpec, slots: set[str], *, rna_is_long_read: bool = False) -> set[str]:
    if spec.name in _DNA_ALIGNER_TOOLS:
        produced: set[str] = set()
        if "tumor_dna_fastq_1" in slots or "tumor_dna_ubam" in slots:
            produced.add("tumor_dna_bam")
        if "normal_dna_fastq_1" in slots or "normal_dna_ubam" in slots:
            produced.add("normal_dna_bam")
        if spec.name == "minimap2" and rna_is_long_read and ("rna_fastq_1" in slots or "rna_ubam" in slots):
            produced.add("rna_bam")
        return produced
    return set(spec.provides_slots)


def build_plan(
    inputs: PipelineInputs,
    *,
    output: str | OutputLocation = "./magnetar_out",
    preset: str = "auto",
    tools: Sequence[str] | str | None = None,
    skip_tools: Sequence[str] = (),
    backend: str = "local",
    high_mem: bool | None = None,
    max_runtime_seconds: int = 5400,
    local_staging_dir: str | None = None,
    run_name: str | None = None,
    worker_image: str | None = None,
) -> PipelinePlan:
    """Resolve raw local/cloud inputs + preset/tools into a validated :class:`PipelinePlan`."""
    backend_norm = str(backend or "local").strip().lower()
    if backend_norm not in VALID_BACKENDS:
        raise ValueError(f"Unknown backend {backend!r}; choose from: {', '.join(VALID_BACKENDS)}")
    if isinstance(max_runtime_seconds, bool) or not isinstance(max_runtime_seconds, int) or max_runtime_seconds < 60:
        raise ValueError("max_runtime_seconds must be an integer >= 60")

    out_loc = (
        output
        if isinstance(output, OutputLocation)
        else OutputLocation.parse(output, local_staging_dir=local_staging_dir)
    )
    run = named_run_metadata(run_name, sample=inputs.sample)
    run_id = run.get("run_id")
    if run_id:
        out_loc = OutputLocation.parse(
            f"{out_loc.raw.rstrip('/')}/{run_id}",
            local_staging_dir=f"{out_loc.local_staging_dir}/{run_id}",
        )
    preset_norm = str(preset or "auto").strip().lower()
    get_preset(preset_norm)

    skip_set = {get_tool(tok).name for tok in skip_tools if str(tok).strip()}
    missing = inputs.missing_vaxrank_inputs()
    missing_set = set(missing)
    notes: list[str] = []

    rna_is_long = bool(
        (inputs.rna_platform in ("pacbio_hifi", "ont"))
        or (inputs.long_reads and inputs.rna_platform is None)
    )
    rna_uris_low = " ".join(
        str(x or "").lower()
        for x in (inputs.rna_fastq_1, inputs.rna_ubam, inputs.rna_bam, inputs.minimap2_preset)
    )
    rna_is_pacbio = bool(
        inputs.rna_platform == "pacbio_hifi"
        or (
            inputs.rna_platform is None
            and (
                inputs.dna_platform == "pacbio_hifi"
                or any(tok in rna_uris_low for tok in ("pacbio", "hifi", "kinnex", "isoseq", "mas-seq"))
            )
        )
    )
    dna_is_long = bool(
        (inputs.dna_platform in ("pacbio_hifi", "ont"))
        or (inputs.long_reads and inputs.dna_platform is None)
    )
    if inputs.projection_notes:
        notes.extend(inputs.projection_notes)

    use_preset = tools is None or (isinstance(tools, str) and tools.strip().lower() == "auto")
    if use_preset:
        available = inputs.available_raw_slots()
        has_dna_fq = bool(available & {"tumor_dna_fastq_1", "normal_dna_fastq_1", "tumor_dna_ubam", "normal_dna_ubam"})
        has_dna_aln = bool(available & {"tumor_dna_bam", "normal_dna_bam"})
        has_rna = bool(available & {"rna_fastq_1", "rna_sra_url", "rna_bam", "rna_ubam"})
        has_rna_reads = bool(available & {"rna_fastq_1", "rna_sra_url", "rna_ubam"})

        if preset_norm == "auto":
            need_dna_calls = "vcf" in missing_set or "sv_vcf" in missing_set
            # A manifest declares the assay. Moving the same library into a bucket must
            # not silently switch a full patient analysis to regional HLA slicing.
            full_alignment = bool(inputs.dna_assay_id) or not inputs.has_remote_dna_alignment()
            if has_dna_fq or (has_dna_aln and full_alignment and need_dna_calls):
                if dna_is_long:
                    effective_preset = "openvax-longread"
                elif inputs.use_gpu:
                    effective_preset = "openvax-gpu"
                else:
                    effective_preset = "openvax"
            elif has_rna_reads and rna_is_long and not has_dna_aln:
                effective_preset = "openvax-longread"
            else:
                effective_preset = "mhc-rna"
                if has_dna_aln and inputs.has_remote_dna_alignment() and need_dna_calls:
                    notes.append(
                        "Auto preset selected lightweight remote-sliceable MHC + RNA prep for remote BAM/CRAM URIs; "
                        "pass --preset openvax (or --preset openvax-gpu / --preset openvax-longread) for full SNV/SV/STAR/Arriba calling."
                    )
        else:
            effective_preset = preset_norm

        spec_preset = get_preset(effective_preset)
        preset_tool_list = list(spec_preset.tools)

        def _insert_before_consumers(tool_list: list[str], additions: Sequence[str], consumers: tuple[str, ...]) -> None:
            """Insert substituted RNA tools ahead of downstream RNA consumers (t1k-rna/trufflepig; #211)."""
            anchor = min(
                (tool_list.index(c) for c in consumers if c in tool_list),
                default=len(tool_list),
            )
            for offset, add_tool in enumerate(t for t in additions if t not in tool_list):
                tool_list.insert(anchor + offset, add_tool)

        # Map ONT DNA onto ONT-native phasing/SNV callers (longphase + paired clairs) instead of PacBio-only hiphase (#211).
        dna_is_ont = bool(
            inputs.dna_platform == "ont"
            or (
                dna_is_long
                and inputs.dna_platform is None
                and inputs.minimap2_preset == "map-ont"
            )
        )
        has_matched_normal_dna = bool(available & {"normal_dna_bam", "normal_dna_fastq_1", "normal_dna_ubam"})
        if dna_is_ont and effective_preset == "openvax-longread":
            preset_tool_list = [
                "longphase" if t == "hiphase" else ("clairs" if t == "deepsomatic" and has_matched_normal_dna else t)
                for t in preset_tool_list
            ]

        # Support mixed short-read DNA + long-read RNA (e.g. Illumina DNA + PacBio Kinnex RNA; #151, #211).
        if rna_is_long and has_rna_reads and effective_preset in ("openvax", "openvax-clinical", "openvax-gpu", "openvax-bwa"):
            preset_tool_list = [t for t in preset_tool_list if t not in ("star", "arriba", "piscem")]
            lr_rna_tools = ("minimap2", "pbfusion", "oarfish") if rna_is_pacbio else ("minimap2", "oarfish")
            _insert_before_consumers(preset_tool_list, lr_rna_tools, ("t1k-rna", "trufflepig"))

        if has_rna and not rna_is_long and effective_preset == "openvax-longread":
            preset_tool_list = [t for t in preset_tool_list if t not in ("pbfusion", "oarfish", "skera", "isoseq")]
            _insert_before_consumers(preset_tool_list, ("star", "arriba", "piscem"), ("t1k-rna", "trufflepig"))

        if inputs.rna_assay_type == "scrna":
            preset_tool_list = [
                tool for tool in preset_tool_list
                if tool not in {"star", "arriba", "piscem", "salmon", "kallisto", "oarfish", "pbfusion", "t1k-rna", "trufflepig"}
            ]
            if rna_is_long:
                preset_tool_list.extend(get_preset("scrna-kinnex").tools)
            elif not {"simpleaf", "starsolo"} & set(preset_tool_list):
                preset_tool_list.append("simpleaf")
        if (
            preset_norm == "auto" and inputs.is_human and inputs.rna_assay_type == "bulk_rna"
            and "trufflepig" not in preset_tool_list
        ):
            preset_tool_list.append("trufflepig")

        if preset_norm == "auto" and (inputs.vdj_fastq_1 or inputs.vdj_dir):
            preset_tool_list.extend(("cellranger-vdj", "tcrsift"))
        selected_names: list[str] = []
        simulated = set(available)
        for tool_name in preset_tool_list:
            if tool_name in skip_set:
                continue
            if (
                tool_name == "strelka2"
                and "normal_dna_bam" not in simulated
                and "normal_dna_fastq_1" not in simulated
                and "normal_dna_ubam" not in simulated
                and "deepsomatic" not in skip_set
            ):
                # Strelka2 requires matched normal; seamlessly fall back to C++/GPU DeepSomatic for tumor-only DNA.
                tool_name = "deepsomatic"
            if not inputs.is_human:
                if tool_name == "lilac":
                    tool_name = "t1k-dna"
                elif tool_name == "mhc-baf":
                    continue
            spec = get_tool(tool_name)
            if tool_name in _DNA_ALIGNER_TOOLS:
                need_t = bool(({"tumor_dna_fastq_1", "tumor_dna_ubam"} & simulated) and "tumor_dna_bam" not in simulated)
                need_n = bool(({"normal_dna_fastq_1", "normal_dna_ubam"} & simulated) and "normal_dna_bam" not in simulated)
                need_lr_rna = bool(
                    tool_name == "minimap2"
                    and rna_is_long and inputs.rna_assay_type != "scrna"
                    and ({"rna_fastq_1", "rna_ubam"} & simulated)
                    and "rna_bam" not in simulated
                )
                if not (need_t or need_n or need_lr_rna):
                    continue
            elif (
                (tool_name == "star" and ("rna_bam" in simulated or not has_rna_reads or rna_is_long))
                or (tool_name == "arriba" and (not has_rna or "fusions" not in missing_set))
                or (tool_name == "pbfusion" and ("fusions" not in missing_set or (effective_preset == "openvax-longread" and not rna_is_pacbio)))
                or (tool_name in _SNV_CALLER_TOOLS and "vcf" not in missing_set)
                or (tool_name == "savana" and "sv_vcf" not in missing_set and "clonality_input" not in missing_set)
                or (tool_name in (_SV_CALLER_TOOLS - {"savana"}) and "sv_vcf" not in missing_set)
                or (tool_name == "bcftools-germline" and "germline_vcf" not in missing_set)
                or (
                    tool_name in ("lilac", "t1k-dna", "mhc-baf", "t1k-rna")
                    and not ({"mhc_alleles", "mhc_allele_status"} & missing_set)
                )
                or (
                    tool_name in ("piscem", "oarfish", "kallisto", "salmon")
                    and "gene_expression_table" not in missing_set
                )
                or (tool_name == "purple" and "clonality_input" not in missing_set and "purity_evidence" not in missing_set)
                or (tool_name == "trufflepig" and inputs.rna_assay_type == "scrna")
                or (tool_name in ("simpleaf", "starsolo") and "gex_dir" in simulated)
                or (tool_name in ("cellranger-vdj", "trust4") and "vdj_dir" in simulated)
                or (tool_name == "skera" and "kinnex_segmented_bam" in simulated)
            ):
                continue

            if tool_inputs_satisfied(spec, simulated) is None:
                continue
            if not inputs.is_human and spec.species_support == "human":
                continue
            if tool_name not in selected_names:
                selected_names.append(tool_name)
                simulated |= _derive_slots(spec, simulated, rna_is_long_read=rna_is_long)

        if inputs.is_human and "normal_dna_bam" in simulated and "t1k-dna" in selected_names:
            if inputs.dna_platform == "pacbio_hifi" and inputs.genome_build == "GRCh38" and inputs.dna_assay_type == "wgs":
                if "pbstarphase" not in skip_set:
                    selected_names.append("pbstarphase")
            elif inputs.dna_platform == "illumina" and "lilac" not in skip_set and "lilac" not in selected_names:
                selected_names.append("lilac")
            else:
                notes.append("Independent DNA typing unavailable for this protocol. HLA remains unconfirmed.")
        if not selected_names:
            raise ValueError(
                f"Preset {preset_norm!r} has no runnable stages for the supplied inputs "
                f"(available raw slots: {sorted(available) or 'none'}). Supply raw DNA/RNA inputs or explicit --tools."
            )
    else:
        raw_list = (
            [tok.strip() for tok in tools.split(",") if tok.strip()]
            if isinstance(tools, str)
            else [str(tok).strip() for tok in tools if str(tok).strip()]
        )
        if not raw_list:
            raise ValueError("tools must be 'auto' or a non-empty list of tool names")
        selected_names = [
            name for name in dict.fromkeys(get_tool(tok).name for tok in raw_list) if name not in skip_set
        ]
        if not selected_names:
            raise ValueError("All selected tools were excluded by skip_tools")

    if "tcrsift" in selected_names and inputs.tcrsift_context != "stimulated":
        paired_gex = not inputs.vdj_assay_id or (
            inputs.vdj_gex_assay_id and inputs.vdj_gex_assay_id == inputs.rna_assay_id
        )
        if not inputs.gex_dir and not (paired_gex and {"simpleaf", "starsolo"}.intersection(selected_names)):
            raise ValueError("TCRsift prioritize requires paired GEX. Select the matched scRNA assay or supply --gex-dir.")
    if "pbstarphase" in selected_names and (
        inputs.genome_build != "GRCh38" or inputs.dna_platform != "pacbio_hifi" or inputs.dna_assay_type != "wgs"
    ):
        raise ValueError("pb-StarPhase requires human PacBio HiFi WGS on GRCh38")
    ordered_specs = sorted((get_tool(n) for n in selected_names), key=lambda s: (s.execution_order, s.name))
    available_slots = inputs.available_raw_slots()
    stages: list[PipelineStage] = []
    peak_ram_gb = 8

    for spec in ordered_specs:
        if spec.species_support == "human" and not inputs.is_human:
            raise ValueError(
                f"Tool {spec.name!r} only supports human (HLA), not species={inputs.species!r}. "
                f"Use cross-species tools (minibwa, minimap2, strelka2, deepsomatic, manta, severus, savana, nanomonsv, sniffles2, star, arriba, t1k-dna, t1k-rna, piscem, oarfish, kallisto, salmon)."
            )
        used = tool_inputs_satisfied(spec, available_slots)
        if used is None:
            needed = " OR ".join(" + ".join(c) for c in spec.requires_any)
            raise ValueError(
                f"Tool {spec.name!r} requires ({needed}), but only {sorted(available_slots) or 'no inputs'} are available."
            )
        relevant = [m for m in spec.produces if m in missing_set]
        reason = (
            f"Generate missing {', '.join(relevant)}"
            if relevant
            else (f"Produce intermediate {', '.join(spec.provides_slots)}" if spec.provides_slots else f"Explicitly requested ({', '.join(spec.produces)})")
        )
        stages.append(
            PipelineStage(
                tool=spec.name,
                display_name=spec.display_name,
                category=spec.category,
                produces=spec.produces,
                reason=reason,
                inputs_used=used,
            )
        )
        available_slots |= _derive_slots(spec, available_slots, rna_is_long_read=rna_is_long)
        peak_ram_gb = max(peak_ram_gb, spec.recommended_ram_gb)

    if inputs.fingerprint_panel_vcf:
        if not {"normal_dna_bam", "tumor_dna_bam"} <= available_slots:
            raise ValueError("Fingerprint QC requires both normal and tumor DNA alignments.")
        if not inputs.is_human and not inputs.reference_fasta:
            raise ValueError("Fingerprint QC requires --reference-fasta for non-human samples.")
        notes.append("Check paired DNA concordance at fingerprint panel sites before somatic calling.")
    stage_set = {s.tool for s in stages}
    if not inputs.is_human and inputs.transcriptome_fasta is None and (stage_set & {"piscem", "oarfish", "kallisto", "salmon"}):
        raise ValueError(f"Non-human species {inputs.species!r} requires --transcriptome-fasta for RNA quantification.")
    if not inputs.is_human and inputs.reference_fasta is None and (
        inputs.has_cram_input()
        or bool(stage_set & (_DNA_ALIGNER_TOOLS | _SNV_CALLER_TOOLS | _SV_CALLER_TOOLS | {"bcftools-germline", "hiphase", "longphase", "modkit", "trgt", "star"}))
    ):
        raise ValueError(f"Non-human species {inputs.species!r} requires --reference-fasta for CRAM/alignment/calling.")
    if not inputs.is_human and inputs.annotation_gtf is None and "arriba" in stage_set:
        raise ValueError(f"Non-human species {inputs.species!r} requires --annotation-gtf for Arriba fusion calling.")
    if "lilac" in stage_set and inputs.genome_build not in VALID_GENOME_BUILDS:
        raise ValueError(f"LILAC requires genome_build in {VALID_GENOME_BUILDS}; got {inputs.genome_build!r}")
    if "purple" in stage_set and inputs.genome_build not in VALID_GENOME_BUILDS:
        raise ValueError(f"PURPLE requires genome_build in {VALID_GENOME_BUILDS}; got {inputs.genome_build!r}")

    if inputs.is_human and inputs.annotation_gtf is None and (stage_set & {"arriba", "star"}):
        notes.append("No --annotation-gtf supplied: will auto-download matching human GENCODE/Ensembl GTF for STAR/Arriba.")
    if "arriba" in stage_set and (bool(stage_set & _SV_CALLER_TOOLS) or bool(inputs.existing_sv_vcf)):
        notes.append("DNA somatic SV VCF will be passed into Arriba (-d) to rescue DNA-supported fusions and filter chimeric artifacts.")
    if "hifiasm" in stage_set and "minisv" in stage_set:
        notes.append("Heng Li hifiasm diploid normal assembly will feed lh3/minisv multi-reference somatic SV filtering (vg-free).")
    if "severus" in stage_set and bool(stage_set & {"hiphase", "longphase"}):
        notes.append("Phased germline VCF and haplotagged BAMs will be passed directly into Severus (--phasing-vcf).")
    if inputs.has_cram_input():
        notes.append("CRAM input detected: samtools slicing/conversion will pass -T <reference_fasta> automatically.")
    if "purple" in stage_set and "lilac" in stage_set:
        notes.append("PURPLE gene copy-number output will be passed into LILAC (-gene_copy_number).")
    if "purple" in stage_set and "trufflepig" in stage_set:
        notes.append("PURPLE DNA purity and Trufflepig RNA purity will be merged into a single multi-assay purity_evidence.json without averaging.")
    elif "trufflepig" in stage_set:
        notes.append("Trufflepig will emit RNA-derived purity evidence (*-purity-evidence.json, openvax2.purity_evidence.v1).")
    if "t1k-rna" in stage_set and (bool(stage_set & {"lilac", "t1k-dna"}) or bool(inputs.existing_mhc_alleles)):
        notes.append("T1K will type RNA independently of DNA calls using the full HLA reference.")
    req_report = plan_tool_requirements(stages, use_gpu=inputs.use_gpu)
    gpu_required_tools = [s.tool for s in stages if get_tool_requirement(s.tool).requires_gpu]
    gpu_capable_tools = [s.tool for s in stages if get_tool_requirement(s.tool).supports_gpu]
    # Hard guard: never silently route a purely CPU-only plan to GPU workers
    needs_gpu = bool(gpu_required_tools or (inputs.use_gpu and gpu_capable_tools))
    runtime_profile = "gpu" if needs_gpu else "cpu"
    effective_gpu_type = (inputs.gpu_type or "L4") if needs_gpu else None
    if inputs.use_gpu and not gpu_capable_tools:
        notes.append(
            "GPU requested (use_gpu=True), but all planned stages are CPU-only "
            f"({', '.join(s.tool for s in stages)}); enforced CPU-only worker routing to avoid idle GPU waste."
        )
    if req_report.unmeasured_tools:
        notes.append(
            f"Conservative whole-worker/headroom defaults applied for unmeasured tool(s): "
            f"{', '.join(req_report.unmeasured_tools)}."
        )

    if "mutect2" in stage_set and inputs.mutect2_chromosomes:
        notes.append(
            f"Mutect2 will run chromosome-scattered in parallel across {len(inputs.mutect2_chromosomes)} intervals before FilterMutectCalls."
        )
    if "deepsomatic" in stage_set:
        notes.append(
            f"DeepSomatic will call somatic SNVs/indels ({inputs.deepsomatic_model or 'auto-detected model_type'})."
        )
    if "clairs" in stage_set:
        notes.append(
            f"ClairS will call paired somatic SNVs/indels ({inputs.clairs_platform or 'auto-detected platform'})."
        )
    if "simpleaf" in stage_set:
        notes.append(
            f"simpleaf (Rust piscem + alevin-fry) will quantify 10x scRNA ({inputs.scrna_chemistry or '10xv3'}, ~4-8 GB RAM)."
        )
    if "starsolo" in stage_set and "cellsnp-lite" in stage_set:
        notes.append("STARsolo barcoded BAM + filtered cell barcodes will feed cellsnp-lite per-cell mutant allele genotyping.")
    if "skera" in stage_set and "isoseq" in stage_set:
        notes.append("PacBio Kinnex skera -> lima/isoseq (80G isolated) will feed pbfusion, oarfish, and longcallR.")
    if "tcrsift" in stage_set:
        notes.append(
            f"10x V(D)J + GEX TIL/T-cell repertoire outputs will be prioritized and assembled via tcrsift (context={inputs.tcrsift_context})."
        )
    remote_fqs = [
        u for u in (
            inputs.tumor_dna_fastq_1,
            inputs.tumor_dna_fastq_2,
            inputs.normal_dna_fastq_1,
            inputs.normal_dna_fastq_2,
            inputs.rna_fastq_1,
            inputs.rna_fastq_2,
        )
        if u
    ]
    if remote_fqs:
        streamed_tools = [
            st.tool
            for st in stages
            if plan_streaming_for_stage(st.tool, remote_fqs, stream_enabled=inputs.stream_inputs).mode == "stream_fifo"
        ]
        if streamed_tools:
            notes.append(
                f"Streaming remote cloud inputs via POSIX FIFOs (zero download wait) into: {', '.join(streamed_tools)}."
            )
    if out_loc.is_cloud:
        notes.append(f"Driver will verify final delivery under {out_loc.raw} ({out_loc.scheme.upper()}).")
    if backend_norm != "local":
        if needs_gpu:
            notes.append(
                f"Remote execution via runplz backend={backend_norm!r} enables GPU runtime (gpu={effective_gpu_type!r}; ~{peak_ram_gb}G RAM recommended)."
            )
        else:
            notes.append(
                f"Remote execution via runplz backend={backend_norm!r} uses CPU-only runtime (gpu=None; ~{peak_ram_gb}G RAM recommended)."
            )

    return PipelinePlan(
        inputs=inputs,
        stages=tuple(stages),
        missing_vaxrank_inputs=missing,
        output=out_loc,
        run_id=run_id,
        run_created_at=run.get("run_created_at"),
        preset=preset_norm if use_preset else "custom",
        backend=backend_norm,
        runtime_profile=runtime_profile,
        worker_image=worker_image,
        gpu_type=effective_gpu_type,
        high_mem=(peak_ram_gb > 12) if high_mem is None else bool(high_mem),
        max_runtime_seconds=int(max_runtime_seconds),
        recommended_ram_gb=peak_ram_gb,
        notes=tuple(notes),
        requirement_decisions=tuple(d.to_dict() for d in req_report.decisions),
    )
