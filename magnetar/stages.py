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

"""Typed, instantiatable Stage classes and centered ``DefaultFastPipeline`` for ``magnetar``.

Every pipeline step is a strongly-typed Python object carrying its tool metadata,
container image, GPU/CPU/RAM profile, streaming mode, CRAM/methylation support,
repository & paper citations, and canonical inputs/outputs.

99% of runs simply use :class:`DefaultFastPipeline` directly on a patient YAML
manifest (handling short reads, long reads, bulk RNA, scRNA, multi-site /
longitudinal tumors, multiple matched normals, and cancer-type priors automatically).
Power users can instantiate and compose individual :class:`Stage` subclasses to
build custom pipelines without hand-writing command strings.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .manifest import PatientManifest, load_patient_manifest
from .registry import STAGE_ONLY_TARGETS, TOOL_CONTAINER_IMAGES, TOOL_RESOURCE_URLS, tool_target


@dataclass(frozen=True)
class Stage:
    """Base class for every typed, instantiatable Magnetar pipeline stage."""

    stage_id: str = ""
    tool: str = ""
    category: str = ""
    summary: str = ""
    modalities: tuple[str, ...] = ("all",)
    implementation: str = "C/C++"
    container: str = ""
    gpu_accelerated: bool = False
    min_gpu_vram_gb: int = 0
    gpu_speedup: str = "CPU-only"
    streaming_mode: str = "local_nvme"  # stream_fifo | stream_tee | local_nvme | in_memory
    cram_native: bool = True
    preserves_methylation: bool = False
    default_cpus: int = 8
    default_ram_gb: int = 16
    typical_runtime: str = "~2-10 min"
    consumes: tuple[str, ...] = ()
    produces: tuple[str, ...] = ()
    repo_url: str = ""
    paper_url: str = ""
    after: tuple[str, ...] = field(default_factory=tuple)

    @property
    def target_version(self) -> str | None:
        """The primary tool release, when this exact tool and image are registered."""
        return tool_target(self.tool, self.container).target_version

    def properties_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable property table for introspection and docs."""
        return {**asdict(self), "target_version": self.target_version}


# ---------------------------------------------------------------------------
# 1. Preflight, Alignment & Instant QC
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class PreflightStage(Stage):
    """Fail-fast header, BGZF completeness, R1/R2 lockstep, build & 5mC tag verification."""

    stage_id: str = "preflight"
    tool: str = "magnetar-preflight"
    category: str = "qc"
    summary: str = "Verify remote/local file presence, BGZF EOF, BAM/CRAM headers, GRCh38/GRCh37 build match, R1/R2 lockstep, and MM/ML tags before compute."
    modalities: tuple[str, ...] = ("all",)
    implementation: str = "Python stdlib"
    container: str = "python:3.12-slim"
    streaming_mode: str = "stream_fifo"
    cram_native: bool = True
    preserves_methylation: bool = True
    default_cpus: int = 2
    default_ram_gb: int = 2
    typical_runtime: str = "~5-15 sec"
    consumes: tuple[str, ...] = ("manifest",)
    produces: tuple[str, ...] = ("qc/preflight.json", "manifest.resolved.yaml")
    repo_url: str = "https://github.com/openvax/magnetar"
    allow_realign: bool = False


@dataclass(frozen=True)
class AlignShortReads(Stage):
    """Illumina WES/WGS alignment + coordinate sort + duplicate marking (GPU Parabricks or CPU bwa-mem2/minibwa)."""

    stage_id: str = "align_short_dna"
    tool: str = "parabricks"
    category: str = "align"
    summary: str = "Align paired-end Illumina tumor/normal DNA via Clara Parabricks GPU fq2bam (~8-15 min) or streaming CPU bwa-mem2/minibwa."
    modalities: tuple[str, ...] = ("illumina_wgs", "illumina_wes")
    implementation: str = "CUDA/C++"
    container: str = TOOL_CONTAINER_IMAGES["parabricks"]
    gpu_accelerated: bool = True
    min_gpu_vram_gb: int = 16
    gpu_speedup: str = "10-25x on L4/A100/H100"
    streaming_mode: str = "local_nvme"
    cram_native: bool = True
    default_cpus: int = 16
    default_ram_gb: int = 32
    typical_runtime: str = "~10-20 min (GPU) / ~3-5 h (CPU)"
    consumes: tuple[str, ...] = ("dna_fastq_or_ubam", "reference_fasta")
    produces: tuple[str, ...] = ("align/{sample}.dna.cram",)
    repo_url: str = TOOL_RESOURCE_URLS.get("parabricks", ("",))[0]
    paper_url: str = "https://docs.nvidia.com/clara/parabricks/latest/index.html"
    cpu_fallback_tool: str = "bwa-mem2"
    use_minibwa: bool = False


@dataclass(frozen=True)
class AlignLongReads(Stage):
    """Zero-disk streaming PacBio HiFi / ONT DNA alignment preserving 5mC MM/ML tags & fast BGZF sort."""

    stage_id: str = "align_long_dna"
    tool: str = "minimap2"
    category: str = "align"
    summary: str = "Stream PacBio HiFi or ONT FASTQ/uBAM from cloud directly through minimap2 (-y -K 2G against /dev/shm .mmi) + fast -l 1 sort, preserving MM/ML methylation tags."
    modalities: tuple[str, ...] = ("pacbio_hifi_wgs", "ont_wgs")
    implementation: str = "C/SIMD"
    container: str = TOOL_CONTAINER_IMAGES["minimap2"]
    gpu_accelerated: bool = False
    gpu_speedup: str = "Optional Parabricks minimap2 (5-10x)"
    streaming_mode: str = "stream_fifo"
    cram_native: bool = True
    preserves_methylation: bool = True
    default_cpus: int = 24
    default_ram_gb: int = 48
    typical_runtime: str = "~8-15 min (35x HiFi, /dev/shm .mmi)"
    consumes: tuple[str, ...] = ("long_read_fastq_or_ubam", "reference_mmi_shm")
    produces: tuple[str, ...] = ("align/{sample}.long.bam",)
    repo_url: str = TOOL_RESOURCE_URLS.get("minimap2", ("",))[0]
    paper_url: str = "https://doi.org/10.1093/bioinformatics/bty191"
    preset: str = "map-hifi"
    minibatch_size: str = "2G"
    fast_bam_compression: bool = True


@dataclass(frozen=True)
class LongReadQC(Stage):
    """Ultra-fast Rust alignment QC (yield, read N50, median identity, histogram) via cramino."""

    stage_id: str = "long_read_qc"
    tool: str = "cramino"
    category: str = "qc"
    summary: str = "Instant Rust BAM/CRAM QC reporting yield, read-length N50, and mapping identity in seconds."
    modalities: tuple[str, ...] = ("pacbio_hifi_wgs", "ont_wgs", "pacbio_kinnex_rna", "ont_rna")
    implementation: str = "Rust"
    container: str = TOOL_CONTAINER_IMAGES["cramino"]
    streaming_mode: str = "local_nvme"
    cram_native: bool = True
    default_cpus: int = 8
    default_ram_gb: int = 4
    typical_runtime: str = "~10-25 sec"
    consumes: tuple[str, ...] = ("aligned_bam_or_cram",)
    produces: tuple[str, ...] = ("qc/{sample}.cramino.txt",)
    repo_url: str = TOOL_RESOURCE_URLS.get("cramino", ("",))[0]
    paper_url: str = "https://doi.org/10.1093/bioinformatics/btad311"


# ---------------------------------------------------------------------------
# 2. Germline, Somatic SNV/Indel, Phasing & Structural Variants
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class CallGermlineDeepVariant(Stage):
    """Multi-GPU germline SNV/indel calling on matched normal(s) across Illumina, PacBio HiFi, or ONT."""

    stage_id: str = "germline_deepvariant"
    tool: str = "deepvariant"
    category: str = "germline"
    summary: str = "Call matched-normal germline SNVs/indels with DeepVariant 1.8 (multi-GPU sharded call_variants) for phasing, sample-swap verification, and Isovar cis-phasing."
    modalities: tuple[str, ...] = ("illumina_wgs", "illumina_wes", "pacbio_hifi_wgs", "ont_wgs")
    implementation: str = "C++/TF-GPU"
    container: str = STAGE_ONLY_TARGETS["deepvariant"].container_image
    gpu_accelerated: bool = True
    min_gpu_vram_gb: int = 16
    gpu_speedup: str = "15-30x (multi-GPU sharded call_variants)"
    streaming_mode: str = "local_nvme"
    cram_native: bool = True
    default_cpus: int = 32
    default_ram_gb: int = 64
    typical_runtime: str = "~10-18 min (GPU) / ~6-12 h (CPU)"
    consumes: tuple[str, ...] = ("normal_dna_bam_or_cram", "reference_fasta")
    produces: tuple[str, ...] = ("variants/{normal}.germline.vcf.gz",)
    repo_url: str = "https://github.com/google/deepvariant"
    paper_url: str = "https://doi.org/10.1038/nbt.4235"
    model_type: str = "PACBIO"
    multi_gpu_shards: bool = True
    primary_chroms_only: bool = True


@dataclass(frozen=True)
class CallSomaticDeepSomatic(Stage):
    """Multi-GPU somatic SNV/indel calling across ALL 3 DNA platforms (Illumina, PacBio HiFi, ONT)."""

    stage_id: str = "somatic_deepsomatic"
    tool: str = "deepsomatic"
    category: str = "somatic_snv"
    summary: str = "Unified CNN somatic SNV/indel caller for Illumina WES/WGS, PacBio HiFi, and ONT with multi-GPU sharded inference and primary-chromosome focus."
    modalities: tuple[str, ...] = ("illumina_wgs", "illumina_wes", "pacbio_hifi_wgs", "ont_wgs")
    implementation: str = "C++/TF-GPU"
    container: str = TOOL_CONTAINER_IMAGES["deepsomatic"]
    gpu_accelerated: bool = True
    min_gpu_vram_gb: int = 16
    gpu_speedup: str = "15-30x (multi-GPU sharded call_variants)"
    streaming_mode: str = "local_nvme"
    cram_native: bool = True
    default_cpus: int = 32
    default_ram_gb: int = 64
    typical_runtime: str = "~12-20 min (GPU) / ~10-24 h (CPU)"
    consumes: tuple[str, ...] = ("tumor_dna_bam_or_cram", "normal_dna_bam_or_cram", "reference_fasta")
    produces: tuple[str, ...] = ("variants/{sample}.deepsomatic.pass.vcf.gz",)
    repo_url: str = TOOL_RESOURCE_URLS.get("deepsomatic", ("",))[0]
    paper_url: str = "https://doi.org/10.1101/2024.08.16.608331"
    model_type: str = "PACBIO"
    multi_gpu_shards: bool = True
    primary_chroms_only: bool = True


@dataclass(frozen=True)
class CallSomaticClairS(Stage):
    """ONT R10.4.1 / HiFi neural somatic SNV/indel caller (EPI2ME production standard)."""

    stage_id: str = "somatic_clairs"
    tool: str = "clairs"
    category: str = "somatic_snv"
    summary: str = "Fast neural pileup + full-alignment somatic SNV/indel caller tuned for ONT R10.4.1 Dorado SUP and PacBio HiFi."
    modalities: tuple[str, ...] = ("ont_wgs", "pacbio_hifi_wgs")
    implementation: str = "Python/PyTorch-GPU"
    container: str = TOOL_CONTAINER_IMAGES["clairs"]
    gpu_accelerated: bool = True
    min_gpu_vram_gb: int = 16
    gpu_speedup: str = "8-15x on L4/T4/A100"
    streaming_mode: str = "local_nvme"
    cram_native: bool = True
    default_cpus: int = 16
    default_ram_gb: int = 32
    typical_runtime: str = "~25-45 min (GPU)"
    consumes: tuple[str, ...] = ("tumor_dna_bam_or_cram", "normal_dna_bam_or_cram", "reference_fasta")
    produces: tuple[str, ...] = ("variants/{sample}.clairs.vcf.gz",)
    repo_url: str = TOOL_RESOURCE_URLS.get("clairs", ("",))[0]
    paper_url: str = "https://doi.org/10.1038/s41467-025-64547-z"
    platform: str = "ont_r10_dorado_sup_5khz"


@dataclass(frozen=True)
class CallSomaticMutect2(Stage):
    """Opt-in GATK Mutect2 (chromosome-scattered on CPU or GPU Parabricks mutectcaller)."""

    stage_id: str = "somatic_mutect2"
    tool: str = "mutect2"
    category: str = "somatic_snv"
    summary: str = "Haplotype-reassembling somatic SNV/indel caller; scattered by chromosome on CPU or accelerated via Parabricks mutectcaller on GPU."
    modalities: tuple[str, ...] = ("illumina_wgs", "illumina_wes")
    implementation: str = "Java / CUDA"
    container: str = TOOL_CONTAINER_IMAGES["mutect2"]
    gpu_accelerated: bool = True
    min_gpu_vram_gb: int = 16
    gpu_speedup: str = "25-50x via Parabricks mutectcaller"
    streaming_mode: str = "local_nvme"
    cram_native: bool = True
    default_cpus: int = 4
    default_ram_gb: int = 16
    typical_runtime: str = "~20-40 min (GPU) / ~1.5-3 h (24-chr scatter)"
    consumes: tuple[str, ...] = ("tumor_dna_bam_or_cram", "normal_dna_bam_or_cram", "reference_fasta")
    produces: tuple[str, ...] = ("variants/{sample}.mutect2.vcf.gz",)
    repo_url: str = TOOL_RESOURCE_URLS.get("mutect2", ("",))[0]
    paper_url: str = "https://doi.org/10.1101/861054"
    scatter_by_chrom: bool = True


@dataclass(frozen=True)
class PhaseAndHaplotagHiPhase(Stage):
    """Rust HiPhase joint variant phasing + read haplotagging feeding Severus somatic SV calling."""

    stage_id: str = "phase_hiphase"
    tool: str = "hiphase"
    category: str = "phasing"
    summary: str = "Rust read-backed germline phasing and tumor/normal BAM haplotagging (HP/PS tags) for haplotype-resolved SV calling and cis-phasing."
    modalities: tuple[str, ...] = ("pacbio_hifi_wgs", "ont_wgs")
    implementation: str = "Rust"
    container: str = TOOL_CONTAINER_IMAGES["hiphase"]
    streaming_mode: str = "local_nvme"
    cram_native: bool = False
    preserves_methylation: bool = True
    default_cpus: int = 32
    default_ram_gb: int = 32
    typical_runtime: str = "~4-8 min (35x HiFi)"
    consumes: tuple[str, ...] = ("germline_vcf", "tumor_dna_bam", "normal_dna_bam", "reference_fasta")
    produces: tuple[str, ...] = ("variants/{normal}.germline.phased.vcf.gz", "align/{sample}.haplotagged.bam")
    repo_url: str = TOOL_RESOURCE_URLS.get("hiphase", ("",))[0]
    paper_url: str = "https://doi.org/10.1093/bioinformatics/btae042"


@dataclass(frozen=True)
class CallSomaticSVSeverus(Stage):
    """Haplotype-resolved long-read somatic SV caller (production standard across ONT & PacBio)."""

    stage_id: str = "somatic_sv_severus"
    tool: str = "severus"
    category: str = "somatic_sv"
    summary: str = "Breakpoint-graph somatic structural variant caller (DEL/DUP/INV/INS/BND) on haplotagged PacBio HiFi or ONT tumor/normal BAMs."
    modalities: tuple[str, ...] = ("pacbio_hifi_wgs", "ont_wgs")
    implementation: str = "Python/Cython"
    container: str = TOOL_CONTAINER_IMAGES["severus"]
    streaming_mode: str = "local_nvme"
    cram_native: bool = True
    default_cpus: int = 32
    default_ram_gb: int = 32
    typical_runtime: str = "~5-12 min (35x HiFi)"
    consumes: tuple[str, ...] = ("tumor_haplotagged_bam", "normal_haplotagged_bam", "phased_germline_vcf")
    produces: tuple[str, ...] = ("variants/{sample}.severus.somatic_sv.vcf.gz",)
    repo_url: str = TOOL_RESOURCE_URLS.get("severus", ("",))[0]
    paper_url: str = "https://doi.org/10.1038/s41587-025-02618-8"


@dataclass(frozen=True)
class CallSomaticSVManta(Stage):
    """Short-read somatic SV & indel caller (Manta, optionally paired with DELLY)."""

    stage_id: str = "somatic_sv_manta"
    tool: str = "manta"
    category: str = "somatic_sv"
    summary: str = "Fast paired-end/split-read somatic SV caller for Illumina WGS/WES; outputs wire directly into Arriba -d and Vaxrank/Isovar."
    modalities: tuple[str, ...] = ("illumina_wgs", "illumina_wes")
    implementation: str = "C++"
    container: str = TOOL_CONTAINER_IMAGES["manta"]
    streaming_mode: str = "local_nvme"
    cram_native: bool = False
    default_cpus: int = 16
    default_ram_gb: int = 16
    typical_runtime: str = "~30-60 min (WGS) / ~5 min (WES)"
    consumes: tuple[str, ...] = ("tumor_dna_bam", "normal_dna_bam", "reference_fasta")
    produces: tuple[str, ...] = ("variants/{sample}.manta.somatic_sv.vcf.gz",)
    repo_url: str = TOOL_RESOURCE_URLS.get("manta", ("",))[0]
    paper_url: str = "https://doi.org/10.1093/bioinformatics/btv710"


@dataclass(frozen=True)
class PersonalNormalAssembly(Stage):
    """Opt-in Heng Li diploid personal normal assembly (hifiasm) + lh3/minisv somatic SV false-positive filtering."""

    stage_id: str = "personal_normal_minisv"
    tool: str = "hifiasm+minisv"
    category: str = "somatic_sv"
    summary: str = "De novo diploid assembly of matched normal with hifiasm + lh3/minisv joint evaluation against GRCh38 and personal normal contigs to eliminate germline VNTR/polymorphic SV false positives."
    modalities: tuple[str, ...] = ("pacbio_hifi_wgs", "ont_wgs")
    implementation: str = "C/C++"
    container: str = TOOL_CONTAINER_IMAGES["hifiasm"]
    streaming_mode: str = "local_nvme"
    cram_native: bool = False
    default_cpus: int = 48
    default_ram_gb: int = 128
    typical_runtime: str = "~2-4 h (opt-in --hifiasm-minisv)"
    consumes: tuple[str, ...] = ("normal_long_reads", "tumor_long_reads", "reference_fasta")
    produces: tuple[str, ...] = ("variants/{sample}.minisv.somatic_sv.vcf.gz",)
    repo_url: str = "https://github.com/lh3/minisv"
    paper_url: str = "https://doi.org/10.1101/2024.08.28.610150"


@dataclass(frozen=True)
class CopyNumberPurityPurple(Stage):
    """Hartwig AMBER + COBALT + PURPLE somatic copy number, purity, ploidy, and subclonal CCF."""

    stage_id: str = "cn_purity_purple"
    tool: str = "purple"
    category: str = "cn_purity"
    summary: str = "Specimen-scoped Hartwig AMBER, COBALT (concurrent under one budget) and PURPLE purity, ploidy, QC, segment, gene and variant copy-number profiling feeding LILAC and purity_evidence.v1."
    modalities: tuple[str, ...] = ("illumina_wgs", "pacbio_hifi_wgs", "ont_wgs")
    implementation: str = "Java"
    container: str = TOOL_CONTAINER_IMAGES["purple"]
    streaming_mode: str = "local_nvme"
    cram_native: bool = True
    default_cpus: int = 16
    default_ram_gb: int = 32
    typical_runtime: str = "~25-45 min (WGS)"
    consumes: tuple[str, ...] = ("tumor_dna_bam", "normal_dna_bam", "somatic_vcf", "sv_vcf")
    produces: tuple[str, ...] = (
        "purity/{sample}.purple.purity.tsv",
        "purity/{sample}.purple.purity.range.tsv",
        "purity/{sample}.purple.qc",
        "purity/{sample}.purple.cnv.somatic.tsv",
        "purity/{sample}.purple.cnv.gene.tsv",
    )
    repo_url: str = TOOL_RESOURCE_URLS.get("purple", ("",))[0]
    paper_url: str = "https://doi.org/10.1038/s41586-019-1689-y"


@dataclass(frozen=True)
class ClonalDeconvParakeet(Stage):
    """First-party Parakeet GPU/multicore variational multi-sample clonal deconstructor (PyClone-VI compatible)."""

    stage_id: str = "clonality_parakeet"
    tool: str = "parakeet_clonality"
    category: str = "clonality"
    summary: str = "Multi-sample nuclear-SNV genotype-state variational clonal deconvolution accelerated on CUDA/Metal GPUs or OpenMP CPU cores via Parakeet (~1s for 5k WGS SNVs), emitting Vaxrank --clonality-input tables."
    modalities: tuple[str, ...] = ("illumina_wgs", "illumina_wes", "pacbio_hifi_wgs", "ont_wgs")
    implementation: str = "Python/Parakeet-GPU"
    container: str = TOOL_CONTAINER_IMAGES["parakeet_clonality"]
    gpu_accelerated: bool = True
    min_gpu_vram_gb: int = 4
    gpu_speedup: str = "10-50x via Parakeet CUDA/Metal/OpenMP"
    streaming_mode: str = "in_memory"
    cram_native: bool = True
    default_cpus: int = 8
    default_ram_gb: int = 8
    typical_runtime: str = "~1-5 sec (5k-50k SNVs)"
    consumes: tuple[str, ...] = ("somatic_vcf", "tumor_dna_bam", "cn_segments", "purity_evidence")
    produces: tuple[str, ...] = ("clonality/{sample}.parakeet_clonality.results.tsv", "clonality/{sample}.vaxrank_clonality.tsv")
    repo_url: str = "https://github.com/openvax/magnetar"


@dataclass(frozen=True)
class UnifiedTumorProfileStage(Stage):
    """Single-pass Parakeet GPU/multicore engine for CN, purity/ploidy, LOH, HLA/APM, and clonality."""

    stage_id: str = "unified_tumor_profile"
    tool: str = "parakeet_profiler"
    category: str = "tumor_profile"
    summary: str = "Jointly infers genome-wide allele-specific CN, purity/ploidy, LOH, HLA typing/somatic variants/DNA-LOH/RNA-ASE, and variational clonal clusters in one zero-R/Perl/Java Parakeet pass (~5-20s)."
    modalities: tuple[str, ...] = ("illumina_wgs", "illumina_wes", "pacbio_hifi_wgs", "ont_wgs")
    implementation: str = "Python/Parakeet-GPU"
    container: str = TOOL_CONTAINER_IMAGES["parakeet_profiler"]
    gpu_accelerated: bool = True
    min_gpu_vram_gb: int = 4
    gpu_speedup: str = "10-50x via Parakeet CUDA/Metal/OpenMP"
    streaming_mode: str = "local_nvme"
    cram_native: bool = True
    default_cpus: int = 8
    default_ram_gb: int = 8
    typical_runtime: str = "~5-20 sec (WGS)"
    consumes: tuple[str, ...] = ("tumor_dna_bam", "normal_dna_bam", "phased_germline_vcf", "somatic_vcf", "rna_bam", "gene_expression_tsv")
    produces: tuple[str, ...] = (
        "tumor_profile/{sample}.cn_segments.tsv",
        "tumor_profile/{sample}.loh_regions.bed",
        "tumor_profile/{sample}.purity_evidence.json",
        "tumor_profile/{sample}.mhc_allele_status.json",
        "tumor_profile/{sample}.parakeet_clonality.results.tsv",
        "tumor_profile/{sample}.tumor_profile.json",
    )
    repo_url: str = "https://github.com/openvax/magnetar"


@dataclass(frozen=True)
class MethylationModkit(Stage):
    """Rust modkit 5mC/5hmC methylation pileup across MHC/APM and driver promoters from preserved MM/ML tags."""

    stage_id: str = "methylation_modkit"
    tool: str = "modkit"
    category: str = "methylation"
    summary: str = "Compute CpG 5mC methylation across chr6 MHC-I/II and APM loci (B2M, NLRC5, CIITA, TAP1/2, JAK1/2) directly from preserved HiFi/ONT MM/ML tags to detect epigenetic immune escape."
    modalities: tuple[str, ...] = ("pacbio_hifi_wgs", "ont_wgs")
    implementation: str = "Rust"
    container: str = TOOL_CONTAINER_IMAGES["modkit"]
    streaming_mode: str = "local_nvme"
    cram_native: bool = True
    preserves_methylation: bool = True
    default_cpus: int = 8
    default_ram_gb: int = 8
    typical_runtime: str = "~15-30 sec (MHC/APM panel)"
    consumes: tuple[str, ...] = ("tumor_haplotagged_bam", "reference_fasta")
    produces: tuple[str, ...] = ("methylation/{sample}.mhc_apm.5mc.bed",)
    repo_url: str = TOOL_RESOURCE_URLS.get("modkit", ("",))[0]
    paper_url: str = "https://github.com/nanoporetech/modkit"


# ---------------------------------------------------------------------------
# 3. Bulk RNA, Long-Read RNA, Fusions, Single-Cell RNA & TIL V(D)J Repertoire
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class AlignBulkShortRNA(Stage):
    """Illumina bulk RNA alignment via Parabricks GPU rna_fq2bam (default with GPU) or CPU STAR 2-pass."""

    stage_id: str = "align_short_rna"
    tool: str = "parabricks"
    category: str = "rna_align"
    summary: str = "Chimeric splice-aware alignment for Illumina bulk RNA via Parabricks GPU rna_fq2bam (2-pass CUDA STAR + GPU sort/write) by default on GPU, falling back to CPU STAR 2-pass (Pass-1 FIFO tee-cached to NVMe)."
    modalities: tuple[str, ...] = ("illumina_bulk_rna",)
    implementation: str = "CUDA / C++"
    container: str = TOOL_CONTAINER_IMAGES["parabricks"]
    gpu_accelerated: bool = True
    min_gpu_vram_gb: int = 24
    gpu_speedup: str = "5-10x with Parabricks rna_fq2bam (--gpusort --gpuwrite)"
    streaming_mode: str = "stream_tee"
    cram_native: bool = True
    default_cpus: int = 16
    default_ram_gb: int = 40
    typical_runtime: str = "~15-30 min (CPU) / ~4-8 min (GPU)"
    consumes: tuple[str, ...] = ("rna_fastqs", "star_index")
    produces: tuple[str, ...] = ("align/{sample}.rna.bam",)
    repo_url: str = TOOL_RESOURCE_URLS.get("star", ("",))[0]
    paper_url: str = "https://doi.org/10.1093/bioinformatics/bts635"


@dataclass(frozen=True)
class QuantShortRNA(Stage):
    """Ultra-fast Rust short-read bulk RNA quantification via piscem + piscem-infer."""

    stage_id: str = "quant_short_rna"
    tool: str = "piscem"
    category: str = "rna_quant"
    summary: str = "Rust streaming transcript quantification rolled up to PAR_Y-safe linear GENCODE gene TPM for pirlygenes sleuth and Vaxrank."
    modalities: tuple[str, ...] = ("illumina_bulk_rna",)
    implementation: str = "Rust"
    container: str = TOOL_CONTAINER_IMAGES["piscem"]
    streaming_mode: str = "stream_fifo"
    cram_native: bool = True
    default_cpus: int = 8
    default_ram_gb: int = 8
    typical_runtime: str = "~2-5 min"
    consumes: tuple[str, ...] = ("rna_fastqs", "piscem_index")
    produces: tuple[str, ...] = ("expression/gene_expression.tsv",)
    repo_url: str = TOOL_RESOURCE_URLS.get("piscem", ("",))[0]
    paper_url: str = "https://doi.org/10.1093/bioinformatics/btad533"


@dataclass(frozen=True)
class AlignAndQuantLongRNA(Stage):
    """Single-pass streaming PacBio Kinnex / ONT RNA genome+transcriptome tee alignment + Rust oarfish TPM."""

    stage_id: str = "align_quant_long_rna"
    tool: str = "minimap2+oarfish"
    category: str = "rna_align"
    summary: str = "One GCS stream simultaneously aligns spliced full-length RNA to GRCh38 (minimap2 -ax splice:hq) and GENCODE transcripts for Rust oarfish coverage-aware EM gene TPM."
    modalities: tuple[str, ...] = ("pacbio_kinnex_rna", "ont_rna")
    implementation: str = "C/SIMD + Rust"
    container: str = TOOL_CONTAINER_IMAGES["oarfish"]
    streaming_mode: str = "stream_tee"
    cram_native: bool = True
    default_cpus: int = 12
    default_ram_gb: int = 24
    typical_runtime: str = "~3-6 min (13 GB Kinnex FLNC)"
    consumes: tuple[str, ...] = ("long_rna_reads", "splice_mmi_shm", "transcripts_fa_shm")
    produces: tuple[str, ...] = ("align/{sample}.kinnex_rna.bam", "expression/gene_expression.tsv")
    repo_url: str = TOOL_RESOURCE_URLS.get("oarfish", ("",))[0]
    paper_url: str = "https://doi.org/10.1038/s41592-025-02776-2"


@dataclass(frozen=True)
class DetectFusionsArriba(Stage):
    """Illumina bulk RNA fusion caller wired directly with DNA SV breakpoints (-d)."""

    stage_id: str = "fusions_arriba"
    tool: str = "arriba"
    category: str = "fusions"
    summary: str = "High-sensitivity clinical RNA fusion caller leveraging chimeric STAR alignments and matched DNA SV breakpoints (-d)."
    modalities: tuple[str, ...] = ("illumina_bulk_rna",)
    implementation: str = "C++"
    container: str = TOOL_CONTAINER_IMAGES["arriba"]
    streaming_mode: str = "local_nvme"
    cram_native: bool = False
    default_cpus: int = 4
    default_ram_gb: int = 8
    typical_runtime: str = "~2-5 min"
    consumes: tuple[str, ...] = ("rna_bam", "sv_vcf", "reference_fasta", "annotation_gtf")
    produces: tuple[str, ...] = ("fusions/fusions.tsv",)
    repo_url: str = TOOL_RESOURCE_URLS.get("arriba", ("",))[0]
    paper_url: str = "https://doi.org/10.1101/gr.257246.119"


@dataclass(frozen=True)
class DetectFusionsPbfusion(Stage):
    """Rust pbfusion full-length splice-snapped fusion caller for PacBio Kinnex / Iso-Seq RNA."""

    stage_id: str = "fusions_pbfusion"
    tool: str = "pbfusion"
    category: str = "fusions"
    summary: str = "Fast Rust long-read RNA fusion discovery producing breakpoint groups and reading-frame annotations directly from aligned Kinnex/Iso-Seq BAMs."
    modalities: tuple[str, ...] = ("pacbio_kinnex_rna", "pacbio_scrna")
    implementation: str = "Rust"
    container: str = TOOL_CONTAINER_IMAGES["pbfusion"]
    streaming_mode: str = "local_nvme"
    cram_native: bool = False
    default_cpus: int = 8
    default_ram_gb: int = 16
    typical_runtime: str = "~1-3 min"
    consumes: tuple[str, ...] = ("long_rna_bam", "annotation_gtf")
    produces: tuple[str, ...] = ("fusions/{sample}.pbfusion.breakpoints.groups.bed",)
    repo_url: str = TOOL_RESOURCE_URLS.get("pbfusion", ("",))[0]
    paper_url: str = "https://github.com/PacificBiosciences/pbfusion"


@dataclass(frozen=True)
class QuantSingleCellShortRNA(Stage):
    """10x Illumina scRNA quantification via Rust simpleaf (or STARsolo + cellsnp-lite for mutant allele genotyping)."""

    stage_id: str = "scrna_illumina"
    tool: str = "simpleaf"
    category: str = "scrna"
    summary: str = "Fast Rust 10x Illumina scRNA gene-by-cell counting (simpleaf/piscem+alevin-fry, ~4-8 GB RAM) with optional STARsolo + cellsnp-lite per-cell somatic genotyping."
    modalities: tuple[str, ...] = ("illumina_scrna",)
    implementation: str = "Rust"
    container: str = TOOL_CONTAINER_IMAGES["simpleaf"]
    streaming_mode: str = "stream_fifo"
    cram_native: bool = True
    default_cpus: int = 16
    default_ram_gb: int = 16
    typical_runtime: str = "~5-15 min"
    consumes: tuple[str, ...] = ("scrna_fastqs", "simpleaf_index")
    produces: tuple[str, ...] = ("scrna/quants_mat.mtx",)
    repo_url: str = TOOL_RESOURCE_URLS.get("simpleaf", ("",))[0]
    paper_url: str = "https://doi.org/10.1093/bioinformatics/btad614"
    quantifier: str = "simpleaf"


@dataclass(frozen=True)
class ProcessSingleCellLongRNA(Stage):
    """PacBio Kinnex MAS-Iso-Seq scRNA (skera -> lima -> isoseq + Rust pbfusion + oarfish + longcallR)."""

    stage_id: str = "scrna_pacbio_kinnex"
    tool: str = "isoseq+oarfish+longcallr"
    category: str = "scrna"
    summary: str = "Isolates high-RAM isoseq correct on its own memory-bounded step, then feeds Rust oarfish, pbfusion, and longcallR for phased single-cell mutant allele expression."
    modalities: tuple[str, ...] = ("pacbio_scrna",)
    implementation: str = "C++ / Rust"
    container: str = TOOL_CONTAINER_IMAGES["isoseq"]
    streaming_mode: str = "local_nvme"
    cram_native: bool = False
    default_cpus: int = 32
    default_ram_gb: int = 96
    typical_runtime: str = "~1-4 h (isolated high-RAM step)"
    consumes: tuple[str, ...] = ("kinnex_raw_reads", "kinnex_adapters", "isoseq_primers", "barcode_whitelist")
    produces: tuple[str, ...] = ("scrna/kinnex_isoforms.quant", "fusions/kinnex.pbfusion.breakpoints.groups.bed")
    repo_url: str = "https://github.com/PacificBiosciences/IsoSeq"
    paper_url: str = "https://doi.org/10.1038/s41587-023-01815-7"


@dataclass(frozen=True)
class RepertoireTcrSift(Stage):
    """10x 5' TIL/Tc V(D)J + GEX clonotype prioritization via Cell Ranger VDJ / TRUST4 -> tcrsift."""

    stage_id: str = "til_vdj_tcrsift"
    tool: str = "tcrsift"
    category: str = "vdj_tcr"
    summary: str = "Assembles paired alpha/beta TCR clonotypes from 10x 5' TIL/Tc V(D)J + GEX data and ranks antigen-reactive candidate TCRs via tcrsift."
    modalities: tuple[str, ...] = ("illumina_vdj_tcr",)
    implementation: str = "C++ / Python"
    container: str = TOOL_CONTAINER_IMAGES["tcrsift"]
    streaming_mode: str = "local_nvme"
    cram_native: bool = True
    default_cpus: int = 16
    default_ram_gb: int = 32
    typical_runtime: str = "~15-30 min"
    consumes: tuple[str, ...] = ("vdj_fastqs_or_dir", "gex_dir")
    produces: tuple[str, ...] = ("tcrsift/candidate_clones.csv", "tcrsift/full_sequences.csv")
    repo_url: str = TOOL_RESOURCE_URLS.get("tcrsift", ("",))[0]
    paper_url: str = "https://github.com/pirl-unc/tcrsift"


# ---------------------------------------------------------------------------
# 4. HLA Genotyping, LOH & Allele-Specific Expression
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class TypeHLALilac(Stage):
    """Hartwig LILAC DNA HLA-I genotyping + copy-number/somatic LOH + MHC-BAF audit (sliced chr6)."""

    stage_id: str = "hla_lilac"
    tool: str = "lilac"
    category: str = "hla"
    summary: str = "Slices only chr6 MHC reads (even from remote cloud BAM/CRAM) to call 4-digit HLA-I alleles, somatic HLA mutations, and allele-specific copy-number LOH."
    modalities: tuple[str, ...] = ("illumina_wgs", "illumina_wes")
    implementation: str = "Java"
    container: str = TOOL_CONTAINER_IMAGES["lilac"]
    streaming_mode: str = "stream_fifo"
    cram_native: bool = False
    default_cpus: int = 8
    default_ram_gb: int = 16
    typical_runtime: str = "~3-8 min (MHC slice)"
    consumes: tuple[str, ...] = ("tumor_dna_bam", "normal_dna_bam", "purple_dir")
    produces: tuple[str, ...] = ("hla/{sample}.lilac.tsv", "hla/mhc_allele_status.tsv")
    repo_url: str = TOOL_RESOURCE_URLS.get("lilac", ("",))[0]
    paper_url: str = "https://doi.org/10.1038/s41588-023-01367-1"


@dataclass(frozen=True)
class TypeHLAT1K(Stage):
    """Fast C++ RNA/DNA HLA-I & HLA-II genotyping + allele-specific expression via T1K."""

    stage_id: str = "hla_t1k"
    tool: str = "t1k"
    category: str = "hla"
    summary: str = "Calls HLA-I/II genotypes and quantifies allele-specific RNA expression from short- or long-read RNA BAMs/FASTQs."
    modalities: tuple[str, ...] = ("illumina_bulk_rna", "pacbio_kinnex_rna", "ont_rna")
    implementation: str = "C++"
    container: str = STAGE_ONLY_TARGETS["t1k"].container_image
    streaming_mode: str = "stream_fifo"
    cram_native: bool = True
    default_cpus: int = 8
    default_ram_gb: int = 8
    typical_runtime: str = "~2-5 min"
    consumes: tuple[str, ...] = ("rna_bam_or_fastqs",)
    produces: tuple[str, ...] = ("hla/{sample}_rna_genotype.tsv", "hla/mhc_allele_status.tsv")
    repo_url: str = TOOL_RESOURCE_URLS.get("t1k", ("",))[0]
    paper_url: str = "https://doi.org/10.1101/gr.277585.122"


# ---------------------------------------------------------------------------
# 5. Cross-Assay Consensus, Holistic Sleuth QC, OpenVax TSA & Streaming Publish
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ReconcileConsensus(Stage):
    """Pure-Python multi-platform somatic SNV/indel + SV consensus reconciler with provenance."""

    stage_id: str = "reconcile_consensus"
    tool: str = "magnetar-consensus"
    category: str = "consensus"
    summary: str = "Normalizes contigs (chr-prefix + paired BND-DEL END) and reconciles somatic SNVs/indels and SVs across Illumina, PacBio, and ONT without pooling raw BAMs."
    modalities: tuple[str, ...] = ("all",)
    implementation: str = "Python stdlib"
    container: str = "python:3.12-slim"
    streaming_mode: str = "in_memory"
    cram_native: bool = True
    default_cpus: int = 2
    default_ram_gb: int = 4
    typical_runtime: str = "~2-10 sec"
    consumes: tuple[str, ...] = ("per_assay_somatic_vcfs", "per_assay_sv_vcfs")
    produces: tuple[str, ...] = ("consensus/{sample}.consensus.somatic.vcf", "consensus/{sample}.consensus.somatic_sv.vcf")
    repo_url: str = "https://github.com/openvax/magnetar"


@dataclass(frozen=True)
class HolisticSleuth(Stage):
    """Sample-set sleuthing: swap checks across multiple normals, multi-site clonality, cancer priors & TME deconvolution."""

    stage_id: str = "holistic_sleuth"
    tool: str = "magnetar-sleuth+pirlygenes"
    category: str = "qc_sleuth"
    summary: str = "Checks sample swaps across multiple normals/tumors, short-vs-long concordance, shared VCF detections across sites and timepoints, pirlygenes cancer-type priors, coding drivers/immune escape, and bulk TME deconvolution (with optional Trufflepig integration)."
    modalities: tuple[str, ...] = ("all",)
    implementation: str = "Python + pirlygenes"
    container: str = "python:3.12-slim"
    streaming_mode: str = "in_memory"
    cram_native: bool = True
    default_cpus: int = 2
    default_ram_gb: int = 4
    typical_runtime: str = "~1-5 sec"
    consumes: tuple[str, ...] = ("germline_vcfs", "somatic_vcfs", "gene_expression_tsv", "cancer_type_prior")
    produces: tuple[str, ...] = ("sleuth/{sample}.sleuth.json", "sleuth/{sample}.sleuth.md")
    repo_url: str = "https://github.com/pirl-unc/pirlygenes"
    paper_url: str = "https://github.com/pirl-unc/trufflepig"


@dataclass(frozen=True)
class RunOpenVax(Stage):
    """Unified GPU-accelerated Isovar + Topiary + Vaxrank pass preserving all standalone outputs."""

    stage_id: str = "run_openvax"
    tool: str = "vaxrank+isovar+topiary"
    category: str = "openvax"
    summary: str = "Runs Vaxrank + GPU MHCflurry over somatic SNVs/indels, SVs, fusions, germline cis-phasing, RNA BAM, gene TPM, and HLA allele status while preserving standalone isovar/ CSV+JSON, topiary/ epitope TSV/CSV, and vaxrank/ tumor_board_dossier.json."
    modalities: tuple[str, ...] = ("all",)
    implementation: str = "Python + PyTorch-GPU"
    container: str = "ghcr.io/openvax/vaxrank:latest"
    gpu_accelerated: bool = True
    min_gpu_vram_gb: int = 8
    gpu_speedup: str = "5-15x on MHCflurry PyTorch CUDA"
    streaming_mode: str = "local_nvme"
    cram_native: bool = True
    default_cpus: int = 16
    default_ram_gb: int = 32
    typical_runtime: str = "~2-6 min (GPU)"
    consumes: tuple[str, ...] = ("somatic_vcf", "sv_vcf", "germline_vcf", "rna_bam", "gene_expression_tsv", "mhc_alleles")
    produces: tuple[str, ...] = (
        "isovar/{sample}.isovar.csv",
        "topiary/{sample}.epitopes.tsv",
        "topiary/{sample}.neoepitopes.csv",
        "vaxrank/ranked_candidates.csv",
        "vaxrank/{sample}.tumor_board_dossier.json",
    )
    repo_url: str = "https://github.com/openvax/vaxrank"
    paper_url: str = "https://doi.org/10.1007/978-1-0716-0327-7_18"
    preserve_isovar_topiary: bool = True


@dataclass(frozen=True)
class StreamPublishArtifacts(Stage):
    """Background artifact-only GCS/S3/R2 publisher + live RAM/VRAM/NVMe early bail-out watchdog."""

    stage_id: str = "stream_publish_artifacts"
    tool: str = "magnetar-publish"
    category: str = "publish"
    summary: str = "Streams only curated final deliverables, reports, logs, and hardware telemetry JSONL to cloud buckets as stages finish while excluding scratch BAM/CRAM/FASTQ/TFRecord/CellRanger bloat."
    modalities: tuple[str, ...] = ("all",)
    implementation: str = "Python stdlib"
    container: str = "python:3.12-slim"
    streaming_mode: str = "stream_fifo"
    cram_native: bool = True
    default_cpus: int = 1
    default_ram_gb: int = 1
    typical_runtime: str = "Continuous background (~30s cadence)"
    consumes: tuple[str, ...] = ("final_artifacts", "logs", "telemetry")
    produces: tuple[str, ...] = ("telemetry/metrics.jsonl", "telemetry/timings.json")
    repo_url: str = "https://github.com/openvax/magnetar"


ALL_STAGE_CLASSES: tuple[type[Stage], ...] = (
    PreflightStage,
    AlignShortReads,
    AlignLongReads,
    LongReadQC,
    CallGermlineDeepVariant,
    CallSomaticDeepSomatic,
    CallSomaticClairS,
    CallSomaticMutect2,
    PhaseAndHaplotagHiPhase,
    CallSomaticSVSeverus,
    CallSomaticSVManta,
    PersonalNormalAssembly,
    CopyNumberPurityPurple,
    ClonalDeconvParakeet,
    UnifiedTumorProfileStage,
    MethylationModkit,
    AlignBulkShortRNA,
    QuantShortRNA,
    AlignAndQuantLongRNA,
    DetectFusionsArriba,
    DetectFusionsPbfusion,
    QuantSingleCellShortRNA,
    ProcessSingleCellLongRNA,
    RepertoireTcrSift,
    TypeHLALilac,
    TypeHLAT1K,
    ReconcileConsensus,
    HolisticSleuth,
    RunOpenVax,
    StreamPublishArtifacts,
)


@dataclass(frozen=True)
class DefaultFastPipeline:
    """Opinionated, blazing-fast default Magnetar pipeline for ANY patient manifest.

    Automatically handles short + long reads, bulk + single-cell RNA, TIL V(D)J,
    multi-site / longitudinal tumors, multiple normals, cancer-type priors,
    cross-modality sanity checks, and single-pass Isovar/Topiary/Vaxrank output.
    """

    patient_id: str
    output_uri: str
    stages: tuple[Stage, ...]
    gpu: bool = True
    hifiasm_minisv: bool = False

    @classmethod
    def from_manifest(
        cls,
        manifest: PatientManifest | str | Path,
        *,
        output_uri: str,
        gpu: bool = True,
        hifiasm_minisv: bool = False,
        include_purple: bool = False,
    ) -> DefaultFastPipeline:
        """Instantiate the minimal fast set of typed :class:`Stage` objects for ``manifest``."""
        pm = manifest if isinstance(manifest, PatientManifest) else load_patient_manifest(manifest)
        stages: list[Stage] = [PreflightStage(), StreamPublishArtifacts()]

        has_ilmn_dna = any(a.platform == "illumina" and a.assay_type in ("wgs", "wes") for a in pm.assays)
        has_pb_dna = any(a.platform == "pacbio_hifi" and a.assay_type in ("wgs", "wes") for a in pm.assays)
        has_ont_dna = any(a.platform == "ont" and a.assay_type in ("wgs", "wes") for a in pm.assays)
        has_ilmn_rna = any(a.platform == "illumina" and a.assay_type == "bulk_rna" for a in pm.assays)
        has_long_rna = any(a.platform in ("pacbio_hifi", "ont") and a.assay_type == "bulk_rna" for a in pm.assays)
        has_ilmn_scrna = any(a.platform == "illumina" and a.assay_type == "scrna" for a in pm.assays)
        has_pb_scrna = any(a.platform == "pacbio_hifi" and a.assay_type == "scrna" for a in pm.assays)
        has_vdj = any(a.assay_type == "scrna_vdj" for a in pm.assays)

        if has_ilmn_dna:
            stages.append(AlignShortReads(gpu_accelerated=gpu, after=("preflight",)))
            stages.append(CallGermlineDeepVariant(stage_id="germline_ilmn", model_type="WGS", gpu_accelerated=gpu, after=("align_short_dna",)))
            stages.append(CallSomaticDeepSomatic(stage_id="somatic_ilmn", model_type="WGS", gpu_accelerated=gpu, after=("align_short_dna",)))
            stages.append(CallSomaticSVManta(after=("align_short_dna",)))
            if include_purple:
                stages.append(CopyNumberPurityPurple(after=("somatic_ilmn", "somatic_sv_manta")))
                stages.append(TypeHLALilac(after=("align_short_dna", "cn_purity_purple")))
            else:
                stages.append(TypeHLAT1K(stage_id="hla_t1k_dna", after=("align_short_dna",)))

        if has_pb_dna:
            stages.append(AlignLongReads(stage_id="align_pacbio_dna", preset="map-hifi", after=("preflight",)))
            stages.append(LongReadQC(stage_id="qc_pacbio_dna", after=("align_pacbio_dna",)))
            stages.append(CallGermlineDeepVariant(stage_id="germline_pacbio", model_type="PACBIO", gpu_accelerated=gpu, after=("align_pacbio_dna",)))
            stages.append(CallSomaticDeepSomatic(stage_id="somatic_pacbio", model_type="PACBIO", gpu_accelerated=gpu, after=("align_pacbio_dna",)))
            stages.append(PhaseAndHaplotagHiPhase(stage_id="phase_pacbio", after=("germline_pacbio",)))
            stages.append(CallSomaticSVSeverus(stage_id="sv_pacbio", after=("phase_pacbio",)))
            stages.append(MethylationModkit(stage_id="modkit_pacbio", after=("phase_pacbio",)))

        if has_ont_dna:
            stages.append(AlignLongReads(stage_id="align_ont_dna", preset="map-ont", after=("preflight",)))
            stages.append(LongReadQC(stage_id="qc_ont_dna", after=("align_ont_dna",)))
            stages.append(CallGermlineDeepVariant(stage_id="germline_ont", model_type="ONT_R104", gpu_accelerated=gpu, after=("align_ont_dna",)))
            stages.append(CallSomaticClairS(stage_id="somatic_ont", gpu_accelerated=gpu, after=("align_ont_dna",)))
            stages.append(PhaseAndHaplotagHiPhase(stage_id="phase_ont", after=("germline_ont",)))
            stages.append(CallSomaticSVSeverus(stage_id="sv_ont", after=("phase_ont",)))
            stages.append(MethylationModkit(stage_id="modkit_ont", after=("phase_ont",)))

        if hifiasm_minisv and (has_pb_dna or has_ont_dna):
            stages.append(PersonalNormalAssembly(after=("preflight",)))

        if has_ilmn_rna:
            stages.append(AlignBulkShortRNA(gpu_accelerated=gpu, after=("preflight",)))
            stages.append(QuantShortRNA(after=("preflight",)))
            stages.append(DetectFusionsArriba(after=("align_short_rna",)))
            stages.append(TypeHLAT1K(stage_id="hla_t1k_ilmn", after=("align_short_rna",)))

        if has_long_rna:
            stages.append(AlignAndQuantLongRNA(after=("preflight",)))
            stages.append(LongReadQC(stage_id="qc_long_rna", after=("align_quant_long_rna",)))
            stages.append(DetectFusionsPbfusion(after=("align_quant_long_rna",)))
            stages.append(TypeHLAT1K(stage_id="hla_t1k_long", after=("align_quant_long_rna",)))

        if has_ilmn_scrna:
            stages.append(QuantSingleCellShortRNA(after=("preflight",)))

        if has_pb_scrna:
            stages.append(ProcessSingleCellLongRNA(after=("preflight",)))

        if has_vdj:
            stages.append(RepertoireTcrSift(after=("preflight",)))

        # Cross-modality consensus, holistic sample-set sleuth (multi-normal, multi-site,
        # multi-timepoint, cancer priors & TME deconvolution), and unified OpenVax ranking!
        upstream_ids = tuple(s.stage_id for s in stages if s.stage_id not in ("preflight", "stream_publish_artifacts"))
        stages.append(ReconcileConsensus(after=upstream_ids))
        stages.append(HolisticSleuth(after=("reconcile_consensus",)))
        stages.append(RunOpenVax(gpu_accelerated=gpu, after=("holistic_sleuth",)))

        return cls(
            patient_id=pm.patient_id,
            output_uri=output_uri,
            stages=tuple(stages),
            gpu=gpu,
            hifiasm_minisv=hifiasm_minisv,
        )

    def stage_ids(self) -> tuple[str, ...]:
        return tuple(s.stage_id for s in self.stages)


def render_stages_reference_markdown() -> str:
    """Render a complete, auto-synced Markdown Stage & Tool Reference from typed Stage classes."""
    lines = [
        "# Stage & Tool Reference",
        "",
        "Every step in Magnetar's default fast pipeline is an instantiatable, typed Python class in `magnetar.stages` with explicit hardware, streaming, CRAM, methylation, and citation metadata.",
        "",
        "## Quick Property Matrix",
        "",
        "| Stage Class | Tool | Category | Lang / Engine | GPU Speedup | Streaming | CRAM | 5mC Tags | Typical Runtime | Links |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for cls in ALL_STAGE_CLASSES:
        s = cls()
        gpu_s = s.gpu_speedup if s.gpu_accelerated else "CPU"
        cram_s = "Yes" if s.cram_native else "BAM"
        meth_s = "Yes" if s.preserves_methylation else "—"
        links: list[str] = []
        if s.repo_url:
            links.append(f"[repo]({s.repo_url})")
        if s.paper_url and s.paper_url != s.repo_url:
            links.append(f"[paper]({s.paper_url})")
        link_s = " · ".join(links) or "—"
        lines.append(
            f"| `{cls.__name__}` | `{s.tool}` | {s.category} | {s.implementation} | {gpu_s} | `{s.streaming_mode}` | {cram_s} | {meth_s} | {s.typical_runtime} | {link_s} |"
        )

    lines.extend([
        "",
        "## Image defaults",
        "",
        (
            "The registry supplies workflow defaults. Some images are specific to typed stages. "
            "Rows match exact tool names, so a composite stage can have its own row. "
            "A dash means there is no matching entry. Base images such as `ubuntu:22.04` "
            "specify the OS only. See [tool versions and compatibility](compatibility.md) "
            "before interpreting a tag as evidence of support."
        ),
        "",
        "| Tool | Target version | Registry image | Typed stage image |",
        "|---|---|---|---|",
    ])
    stage_images: dict[str, set[str]] = {}
    for cls in ALL_STAGE_CLASSES:
        stage = cls()
        stage_images.setdefault(stage.tool, set()).add(stage.container)
    for tool in sorted(TOOL_CONTAINER_IMAGES.keys() | stage_images.keys()):
        image = TOOL_CONTAINER_IMAGES.get(tool)
        default = f"`{image}`" if image else "—"
        images = sorted(stage_images.get(tool, ()))
        declared = "Same" if images == [image] else ", ".join(f"`{ref}`" for ref in images)
        target_image = image or (images[0] if len(images) == 1 else "")
        version = tool_target(tool, target_image).target_version
        lines.append(f"| `{tool}` | {version or '—'} | {default} | {declared or '—'} |")

    lines.extend(["", "## Detailed Stage Specifications", ""])
    for cls in ALL_STAGE_CLASSES:
        s = cls()
        lines.extend(
            [
                f"### `{cls.__name__}` (`{s.stage_id}`)",
                "",
                f"{s.summary}",
                "",
                f"- **Tool / Container**: `{s.tool}` (`{s.container}`)",
                f"- **Modalities**: `{', '.join(s.modalities)}`",
                f"- **Compute defaults**: `{s.default_cpus} vCPU`, `{s.default_ram_gb} GB RAM`"
                + (f", GPU >= `{s.min_gpu_vram_gb} GB VRAM` ({s.gpu_speedup})" if s.gpu_accelerated else " (CPU-only)"),
                f"- **I/O properties**: streaming=`{s.streaming_mode}`, CRAM-native=`{s.cram_native}`, preserves 5mC MM/ML=`{s.preserves_methylation}`",
                f"- **Consumes**: `{', '.join(s.consumes) or '—'}` -> **Produces**: `{', '.join(s.produces) or '—'}`",
                "",
            ]
        )
    return "\n".join(lines)


__all__ = [
    "ALL_STAGE_CLASSES",
    "AlignAndQuantLongRNA",
    "AlignBulkShortRNA",
    "AlignLongReads",
    "AlignShortReads",
    "CallGermlineDeepVariant",
    "CallSomaticClairS",
    "CallSomaticDeepSomatic",
    "CallSomaticMutect2",
    "CallSomaticSVManta",
    "CallSomaticSVSeverus",
    "ClonalDeconvParakeet",
    "CopyNumberPurityPurple",
    "DefaultFastPipeline",
    "DetectFusionsArriba",
    "DetectFusionsPbfusion",
    "HolisticSleuth",
    "LongReadQC",
    "MethylationModkit",
    "PersonalNormalAssembly",
    "PhaseAndHaplotagHiPhase",
    "PreflightStage",
    "ProcessSingleCellLongRNA",
    "QuantShortRNA",
    "QuantSingleCellShortRNA",
    "ReconcileConsensus",
    "RepertoireTcrSift",
    "RunOpenVax",
    "Stage",
    "StreamPublishArtifacts",
    "TypeHLALilac",
    "TypeHLAT1K",
    "UnifiedTumorProfileStage",
    "render_stages_reference_markdown",
]
