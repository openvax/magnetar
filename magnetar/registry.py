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

"""Curated optional bioinformatics tool registry and presets for ``magnetar``.

Modern 2026 CPU-first defaults:
- Short-read DNA alignment: ``minibwa`` (Heng Li, lh3/minibwa) with ``bwa-mem2`` opt-in
- Long-read DNA alignment & somatic SVs: ``minimap2`` + ``severus`` (with ``savana``, ``nanomonsv``, ``sniffles2`` opt-in)
- Short-read somatic SNVs/indels, germline & SVs: ``mutect2`` / ``strelka2``, ``bcftools-germline``, ``manta`` / ``delly``
- Chimeric RNA alignment & fusions: ``star`` (2-pass chimeric) + ``arriba`` (wired to DNA SVs via ``-d``)
- MHC typing, DNA LOH, BAF & RNA ASE/APM: ``lilac``, ``mhc-baf``, ``t1k-dna``, ``t1k-rna``
- Fast Rust bulk RNA quantification: ``piscem`` + ``piscem-infer`` (short-read), ``oarfish`` (long-read), plus ``kallisto`` / ``salmon`` opt-in
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

VALID_BACKENDS = ("colab", "brev", "gcp", "aws", "modal", "slurm", "ssh", "local")
VALID_GENOME_BUILDS = ("GRCh37", "GRCh38")

# Pinned container images per curated tool for multi-container runplz (Slurm/Apptainer,
# Modal, GCP, local Docker). Reuses proven pirl-unc/nexus and upstream vendor images
# rather than cramming incompatible toolchains into one monolithic Ubuntu container.
TOOL_CONTAINER_IMAGES: dict[str, str] = {
    "chopper": "ubuntu:22.04",
    "cramino": "ubuntu:22.04",
    "minibwa": "ubuntu:22.04",
    "bwa-mem2": "ajslee/bwamem2:2.3",
    "minimap2": "ajslee/minimap2:2.31",
    "mutect2": "ajslee/gatk4:4.4.0.0",
    "strelka2": "ajslee/strelka2:2.9.10",
    "deepsomatic": "google/deepsomatic:1.8.0",
    "clairs": "hkubal/clairs:v0.3.0",
    "parabricks": "nvcr.io/nvidia/clara/clara-parabricks:4.4.0-1",
    "bcftools-germline": "ajslee/samtools:1.18",
    "manta": "ajslee/manta:1.6.0",
    "delly": "ajslee/delly2:1.2.6",
    "severus": "ajslee/severus:1.1",
    "savana": "ajslee/savana:1.3.8",
    "nanomonsv": "friend1ws/nanomonsv:v0.8.0",
    "sniffles2": "ajslee/sniffles2:2.3.3",
    "hifiasm": "ajslee/hifiasm:0.25.0-r726",
    "minisv": "ubuntu:22.04",
    "hiphase": "ajslee/hiphase:1.6.0",
    "longphase": "ajslee/longphase:2.0.1",
    "modkit": "ubuntu:22.04",
    "trgt": "ajslee/trgt:4.0.0",
    "facets": "ubuntu:22.04",
    "sequenza": "ajslee/sequenza:3.0.0",
    "purple": "ubuntu:22.04",
    "lilac": "ubuntu:22.04",
    "t1k-dna": "ubuntu:22.04",
    "mhc-baf": "ubuntu:22.04",
    "lohhla": "ubuntu:22.04",
    "star": "ajslee/star:2.7.11b",
    "arriba": "ajslee/arriba:2.4.0",
    "star-fusion": "trinityctat/starfusion:1.15.1",
    "t1k-rna": "ubuntu:22.04",
    "arcashla": "ajslee/arcashla:0.6.0",
    "piscem": "ubuntu:22.04",
    "simpleaf": "ubuntu:22.04",
    "starsolo": "ajslee/star:2.7.11b",
    "oarfish": "ajslee/oarfish:0.6.2",
    "pbfusion": "ajslee/pbfusion:0.5.1",
    "isoseq": "ajslee/isoseq:4.0.0",
    "longcallr": "ajslee/longcallr:2.0.0",
    "kallisto": "ajslee/kallisto:0.51.1",
    "salmon": "ajslee/salmon:1.10.3",
    "trufflepig": "python:3.12-slim",
    "assemble": "python:3.12-slim",
}

VAXRANK_INPUT_TARGETS = (
    "vcf",
    "sv_vcf",
    "germline_vcf",
    "rna_bam",
    "fusions",
    "clonality_input",
    "cn_segments",
    "purity_evidence",
    "mhc_alleles",
    "mhc_allele_status",
    "gene_expression_table",
)

TOOL_RESOURCE_URLS: dict[str, str] = {
    "minibwa_repo": "https://github.com/lh3/minibwa.git",
    "bwa_mem2_tar": "https://github.com/bwa-mem2/bwa-mem2/releases/download/v2.2.1/bwa-mem2-2.2.1_x64-linux.tar.bz2",
    "minimap2_tar": "https://github.com/lh3/minimap2/releases/download/v2.28/minimap2-2.28_x64-linux.tar.bz2",
    "gatk_zip": "https://github.com/broadinstitute/gatk/releases/download/4.5.0.0/gatk-4.5.0.0.zip",
    "strelka2_tar": "https://github.com/Illumina/strelka/releases/download/v2.9.10/strelka-2.9.10.centos6_x86_64.tar.bz2",
    "manta_tar": "https://github.com/Illumina/manta/releases/download/v1.6.0/manta-1.6.0.centos6_x86_64.tar.bz2",
    "delly_bin": "https://github.com/dellytools/delly/releases/download/v1.2.6/delly_v1.2.6_linux_x86_64bit",
    "hifiasm_repo": "https://github.com/chhylp123/hifiasm.git",
    "minisv_repo": "https://github.com/lh3/minisv.git",
    "k8_tar": "https://zenodo.org/records/11357203/files/k8-1.2.tar.bz2?download=1",
    "severus_vntr_grch38": "https://raw.githubusercontent.com/KolmogorovLab/Severus/main/vntrs/human_GRCh38_no_alt_analysis_set.trf.bed",
    "severus_vntr_grch37": "https://raw.githubusercontent.com/PacificBiosciences/pbsv/master/annotations/human_hs37d5.trf.bed",
    "lilac_jar": "https://github.com/hartwigmedical/hmftools/releases/download/lilac-v2.0.1/lilac_v2.0.1.jar",
    "amber_jar": "https://github.com/hartwigmedical/hmftools/releases/download/amber-v4.0.1/amber_v4.0.1.jar",
    "cobalt_jar": "https://github.com/hartwigmedical/hmftools/releases/download/cobalt-v1.16/cobalt_v1.16.jar",
    "purple_jar": "https://github.com/hartwigmedical/hmftools/releases/download/purple-v4.0.2/purple_v4.0.2.jar",
    "hmf_resources_tar": "https://storage.googleapis.com/hmf-public/HMFtools-Resources/pipeline/oncoanalyser/3.1.0/pipeline-resources.hmftools.3_1_0-4.tar.gz",
    "grch37_fasta": "https://storage.googleapis.com/hmf-public/HMFtools-Resources/ref_genome/37/Homo_sapiens.GRCh37.GATK.illumina.fasta",
    "grch38_fasta": "https://storage.googleapis.com/hmf-public/HMFtools-Resources/ref_genome/38/GCA_000001405.15_GRCh38_no_alt_analysis_set.fna",
    "t1k_repo": "https://github.com/mourisl/T1K.git",
    "t1k_tag": "v1.0.10",
    # Plain HTTP for EBI because cloud/Colab VMs often block port 443 to ftp.ebi.ac.uk.
    "imgt_hla_dat_zip": "http://ftp.ebi.ac.uk/pub/databases/ipd/imgt/hla/hla.dat.zip",
    "star_tar": "https://github.com/alexdobin/STAR/archive/refs/tags/2.7.11b.tar.gz",
    "arriba_tar": "https://github.com/suhrig/arriba/releases/download/v2.4.0/arriba_v2.4.0.tar.gz",
    "piscem_repo": "https://github.com/COMBINE-lab/piscem.git",
    "piscem_infer_repo": "https://github.com/COMBINE-lab/piscem-infer.git",
    "oarfish_repo": "https://github.com/COMBINE-lab/oarfish.git",
    "chopper_repo": "https://github.com/wdecoster/chopper.git",
    "cramino_repo": "https://github.com/wdecoster/cramino.git",
    "kallisto_tar": "https://github.com/pachterlab/kallisto/releases/download/v0.52.0/kallisto_linux-v0.52.0.tar.gz",
    "salmon_tar": "https://github.com/COMBINE-lab/salmon/releases/download/v1.10.0/salmon-1.10.0_linux_x86_64.tar.gz",
    "sratoolkit_tar": "https://ftp-trace.ncbi.nlm.nih.gov/sra/sdk/current/sratoolkit.current-ubuntu64.tar.gz",
    "ensembl_human_cdna_grch38": "https://ftp.ensembl.org/pub/release-112/fasta/homo_sapiens/cdna/Homo_sapiens.GRCh38.cdna.all.fa.gz",
    "ensembl_human_cdna_grch37": "https://ftp.ensembl.org/pub/grch37/release-112/fasta/homo_sapiens/cdna/Homo_sapiens.GRCh37.cdna.all.fa.gz",
    # GRCh38 GENCODE uses chr-prefixed contigs (matching grch38_fasta); GRCh37 Ensembl 87 uses unprefixed contigs (matching grch37_fasta).
    "gencode_human_gtf_grch38": "http://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_human/release_46/gencode.v46.primary_assembly.annotation.gtf.gz",
    "ensembl_human_gtf_grch37": "https://ftp.ensembl.org/pub/grch37/release-87/gtf/homo_sapiens/Homo_sapiens.GRCh37.87.gtf.gz",
}


@dataclass(frozen=True)
class ToolSpec:
    """Declarative specification for one curated optional bioinformatics tool."""

    name: str
    display_name: str
    category: str
    produces: tuple[str, ...]
    provides_slots: tuple[str, ...] = field(default_factory=tuple)
    requires_any: tuple[tuple[str, ...], ...] = field(default_factory=tuple)
    preferred_inputs: tuple[str, ...] = field(default_factory=tuple)
    species_support: str = "cross_species"
    default_in_auto: bool = False
    runtime_profile: str = "cpu"
    execution_order: int = 50
    recommended_ram_gb: int = 8
    summary: str = ""
    upstream_url: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PresetSpec:
    """Named multi-stage workflow preset."""

    name: str
    summary: str
    tools: tuple[str, ...]
    recommended_ram_gb: int = 16

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


TOOLS: dict[str, ToolSpec] = {
    # --- 1. DNA Alignment ---
    "parabricks": ToolSpec(
        name="parabricks",
        display_name="NVIDIA Clara Parabricks (GPU fq2bam / minimap2)",
        category="dna_alignment",
        produces=("tumor_dna_bam", "normal_dna_bam"),
        provides_slots=("tumor_dna_bam", "normal_dna_bam"),
        requires_any=(("tumor_dna_fastq_1",), ("normal_dna_fastq_1",)),
        preferred_inputs=("tumor_dna_fastq_1", "tumor_dna_fastq_2", "normal_dna_fastq_1", "normal_dna_fastq_2"),
        species_support="cross_species",
        default_in_auto=False,
        runtime_profile="gpu",
        execution_order=3,
        recommended_ram_gb=32,
        summary="GPU-accelerated DNA alignment + sort + markdup (pbrun fq2bam for Illumina, pbrun minimap2 for long reads; ~10-40x speedup).",
        upstream_url="https://docs.nvidia.com/clara/parabricks/",
    ),
    "minibwa": ToolSpec(
        name="minibwa",
        display_name="minibwa (Heng Li, lh3/minibwa)",
        category="dna_alignment",
        produces=("tumor_dna_bam", "normal_dna_bam"),
        provides_slots=("tumor_dna_bam", "normal_dna_bam"),
        requires_any=(("tumor_dna_fastq_1",), ("normal_dna_fastq_1",)),
        preferred_inputs=("tumor_dna_fastq_1", "tumor_dna_fastq_2", "normal_dna_fastq_1", "normal_dna_fastq_2"),
        species_support="cross_species",
        default_in_auto=True,
        execution_order=4,
        recommended_ram_gb=16,
        summary="Fast BWT-SMEM + minimap2-chaining short-read / accurate long-read DNA aligner (~2x faster than bwa-mem2, lower RAM).",
        upstream_url="https://github.com/lh3/minibwa",
    ),
    "bwa-mem2": ToolSpec(
        name="bwa-mem2",
        display_name="bwa-mem2 (v2.2.1, opt-in)",
        category="dna_alignment",
        produces=("tumor_dna_bam", "normal_dna_bam"),
        provides_slots=("tumor_dna_bam", "normal_dna_bam"),
        requires_any=(("tumor_dna_fastq_1",), ("normal_dna_fastq_1",)),
        preferred_inputs=("tumor_dna_fastq_1", "tumor_dna_fastq_2", "normal_dna_fastq_1", "normal_dna_fastq_2"),
        species_support="cross_species",
        default_in_auto=False,
        execution_order=5,
        recommended_ram_gb=32,
        summary="Classic short-read paired DNA aligner + coordinate sorting + duplicate marking.",
        upstream_url="https://github.com/bwa-mem2/bwa-mem2",
    ),
    "minimap2": ToolSpec(
        name="minimap2",
        display_name="minimap2 (v2.28, long-read)",
        category="dna_alignment",
        produces=("tumor_dna_bam", "normal_dna_bam"),
        provides_slots=("tumor_dna_bam", "normal_dna_bam"),
        requires_any=(("tumor_dna_fastq_1",), ("normal_dna_fastq_1",)),
        preferred_inputs=("tumor_dna_fastq_1", "normal_dna_fastq_1"),
        species_support="cross_species",
        default_in_auto=False,
        execution_order=6,
        recommended_ram_gb=16,
        summary="ONT/PacBio HiFi long-read DNA alignment (auto-selects map-hifi vs map-ont) to coordinate-sorted indexed BAM.",
        upstream_url="https://github.com/lh3/minimap2",
    ),
    "chopper": ToolSpec(
        name="chopper",
        display_name="chopper (Rust NanoPack2 long-read FASTQ filter)",
        category="qc",
        produces=("longread_qc",),
        requires_any=(("tumor_dna_fastq_1",), ("normal_dna_fastq_1",), ("rna_fastq_1",)),
        preferred_inputs=("tumor_dna_fastq_1", "normal_dna_fastq_1", "rna_fastq_1"),
        species_support="cross_species",
        default_in_auto=False,
        execution_order=3,
        recommended_ram_gb=4,
        summary="Fast Rust quality/length filter for ONT/PacBio FASTQs (NanoPack2 replacement for NanoFilt).",
        upstream_url="https://github.com/wdecoster/chopper",
    ),
    "cramino": ToolSpec(
        name="cramino",
        display_name="cramino (Rust NanoPack2 BAM/CRAM QC)",
        category="qc",
        produces=("longread_qc",),
        requires_any=(("tumor_dna_bam",), ("normal_dna_bam",), ("rna_bam",)),
        preferred_inputs=("tumor_dna_bam", "normal_dna_bam", "rna_bam"),
        species_support="cross_species",
        default_in_auto=False,
        execution_order=8,
        recommended_ram_gb=4,
        summary="Instant Rust long-read BAM/CRAM QC summary (yield, N50, depth, gap-compressed identity).",
        upstream_url="https://github.com/wdecoster/cramino",
    ),
    # --- 2. Somatic SNV & Indel Calling ---
    "deepsomatic": ToolSpec(
        name="deepsomatic",
        display_name="Google DeepSomatic (ILMN + PacBio + ONT)",
        category="somatic_snv_indel",
        produces=("vcf",),
        provides_slots=("somatic_vcf",),
        requires_any=(("tumor_dna_bam",),),
        preferred_inputs=("tumor_dna_bam", "normal_dna_bam"),
        species_support="cross_species",
        default_in_auto=False,
        runtime_profile="gpu_optional",
        execution_order=11,
        recommended_ram_gb=32,
        summary="Unified deep-learning somatic SNV + indel caller across Illumina WES/WGS/FFPE, PacBio HiFi, and ONT (paired or tumor-only; GPU-accelerated) -> --vcf.",
        upstream_url="https://github.com/google/deepsomatic",
    ),
    "mutect2": ToolSpec(
        name="mutect2",
        display_name="GATK Mutect2 (v4.5.0.0)",
        category="somatic_snv_indel",
        produces=("vcf",),
        provides_slots=("somatic_vcf",),
        requires_any=(("tumor_dna_bam",),),
        preferred_inputs=("tumor_dna_bam", "normal_dna_bam"),
        species_support="cross_species",
        default_in_auto=True,
        runtime_profile="gpu_optional",
        execution_order=12,
        recommended_ram_gb=16,
        summary="Paired tumor/normal (or tumor-only) somatic SNV + indel calling (supports BAM/CRAM, chromosome scatter-gather, and GPU Parabricks) -> --vcf.",
        upstream_url="https://gatk.broadinstitute.org/",
    ),
    "clairs": ToolSpec(
        name="clairs",
        display_name="ClairS (ONT / PacBio / Illumina somatic SNV+indel)",
        category="somatic_snv_indel",
        produces=("vcf",),
        provides_slots=("somatic_vcf",),
        requires_any=(("tumor_dna_bam", "normal_dna_bam"),),
        preferred_inputs=("tumor_dna_bam", "normal_dna_bam"),
        species_support="cross_species",
        default_in_auto=False,
        runtime_profile="gpu_optional",
        execution_order=13,
        recommended_ram_gb=24,
        summary="Paired somatic SNV + indel caller (ONT EPI2ME wf-somatic-variation standard; also supports PacBio HiFi and Illumina; GPU-accelerated) -> --vcf.",
        upstream_url="https://github.com/HKU-BAL/ClairS",
    ),
    "strelka2": ToolSpec(
        name="strelka2",
        display_name="Illumina Strelka2 (v2.9.10, opt-in)",
        category="somatic_snv_indel",
        produces=("vcf",),
        provides_slots=("somatic_vcf",),
        requires_any=(("tumor_dna_bam", "normal_dna_bam"),),
        preferred_inputs=("tumor_dna_bam", "normal_dna_bam"),
        species_support="cross_species",
        default_in_auto=False,
        execution_order=14,
        recommended_ram_gb=16,
        summary="Fast paired tumor/normal somatic SNV + indel calling (ingests Manta candidateSmallIndels when present) -> --vcf.",
        upstream_url="https://github.com/Illumina/strelka",
    ),
    # --- 3. Matched Germline Calling (for Isovar cis-phasing) ---
    "bcftools-germline": ToolSpec(
        name="bcftools-germline",
        display_name="bcftools Matched Germline Caller",
        category="matched_germline",
        produces=("germline_vcf",),
        provides_slots=("germline_vcf",),
        requires_any=(("normal_dna_bam",),),
        preferred_inputs=("normal_dna_bam",),
        species_support="cross_species",
        default_in_auto=True,
        execution_order=15,
        recommended_ram_gb=8,
        summary="Matched-normal germline calling (BAM or CRAM) for Isovar cis-phasing and germline filtering -> --germline-vcf.",
        upstream_url="https://samtools.github.io/bcftools/",
    ),
    # --- 3b. Personal Normal Assembly & Long-Read Phasing (Heng Li / Rust) ---
    "hifiasm": ToolSpec(
        name="hifiasm",
        display_name="hifiasm (Heng Li, diploid personal normal assembly)",
        category="personal_assembly",
        produces=("personal_normal_assembly",),
        provides_slots=("personal_normal_assembly",),
        requires_any=(("normal_dna_fastq_1",),),
        preferred_inputs=("normal_dna_fastq_1",),
        species_support="cross_species",
        default_in_auto=False,
        execution_order=10,
        recommended_ram_gb=48,
        summary="Haplotype-resolved diploid matched-normal assembly (vg-free personal reference feeding lh3/minisv).",
        upstream_url="https://github.com/chhylp123/hifiasm",
    ),
    "hiphase": ToolSpec(
        name="hiphase",
        display_name="HiPhase (PacBio Rust phasing & haplotagging)",
        category="longread_phasing",
        produces=("phased_germline_vcf",),
        provides_slots=("phased_germline_vcf",),
        requires_any=(("normal_dna_bam", "germline_vcf"),),
        preferred_inputs=("normal_dna_bam", "tumor_dna_bam", "germline_vcf"),
        species_support="cross_species",
        default_in_auto=False,
        execution_order=16,
        recommended_ram_gb=16,
        summary="PacBio Rust joint variant phasing & BAM haplotagging feeding Severus --phasing-vcf.",
        upstream_url="https://github.com/PacificBiosciences/HiPhase",
    ),
    "longphase": ToolSpec(
        name="longphase",
        display_name="LongPhase (ONT/PacBio phasing & haplotagging)",
        category="longread_phasing",
        produces=("phased_germline_vcf",),
        provides_slots=("phased_germline_vcf",),
        requires_any=(("normal_dna_bam", "germline_vcf"),),
        preferred_inputs=("normal_dna_bam", "tumor_dna_bam", "germline_vcf"),
        species_support="cross_species",
        default_in_auto=False,
        execution_order=16,
        recommended_ram_gb=16,
        summary="Fast ONT/PacBio variant phasing & tumor/normal BAM haplotagging feeding Severus --phasing-vcf.",
        upstream_url="https://github.com/twolinin/longphase",
    ),
    # --- 4. Somatic Structural Variants ---
    "manta": ToolSpec(
        name="manta",
        display_name="Illumina Manta (v1.6.0)",
        category="somatic_sv",
        produces=("sv_vcf",),
        provides_slots=("sv_vcf",),
        requires_any=(("tumor_dna_bam", "normal_dna_bam"), ("tumor_dna_bam",)),
        preferred_inputs=("tumor_dna_bam", "normal_dna_bam"),
        species_support="cross_species",
        default_in_auto=True,
        execution_order=16,
        recommended_ram_gb=16,
        summary="Somatic structural variant + large indel calling (somaticSV.vcf.gz, BAM/CRAM) feeding Arriba -d and Vaxrank SV-RNA -> repeatable --vcf.",
        upstream_url="https://github.com/Illumina/manta",
    ),
    "delly": ToolSpec(
        name="delly",
        display_name="DELLY (v1.2.6, opt-in)",
        category="somatic_sv",
        produces=("sv_vcf",),
        provides_slots=("sv_vcf",),
        requires_any=(("tumor_dna_bam", "normal_dna_bam"),),
        preferred_inputs=("tumor_dna_bam", "normal_dna_bam"),
        species_support="cross_species",
        default_in_auto=False,
        execution_order=17,
        recommended_ram_gb=16,
        summary="Paired short-read somatic structural variant calling (DEL/DUP/INV/BND) feeding Arriba -d and Vaxrank -> repeatable --vcf.",
        upstream_url="https://github.com/dellytools/delly",
    ),
    "severus": ToolSpec(
        name="severus",
        display_name="Severus (long-read somatic SV)",
        category="somatic_sv",
        produces=("sv_vcf",),
        provides_slots=("sv_vcf",),
        requires_any=(("tumor_dna_bam", "normal_dna_bam"), ("tumor_dna_bam",)),
        preferred_inputs=("tumor_dna_bam", "normal_dna_bam", "phased_germline_vcf"),
        species_support="cross_species",
        default_in_auto=False,
        execution_order=17,
        recommended_ram_gb=16,
        summary="Breakpoint-graph long-read (ONT/PacBio) somatic SV caller resolving complex cancer rearrangements/chromothripsis -> Arriba -d & repeatable --vcf.",
        upstream_url="https://github.com/KolmogorovLab/Severus",
    ),
    "minisv": ToolSpec(
        name="minisv",
        display_name="minisv (Heng Li, lh3/minisv multi-ref somatic SV)",
        category="somatic_sv",
        produces=("sv_vcf",),
        provides_slots=("sv_vcf",),
        requires_any=(("tumor_dna_fastq_1", "normal_dna_fastq_1"), ("tumor_dna_bam", "normal_dna_bam")),
        preferred_inputs=("tumor_dna_fastq_1", "normal_dna_fastq_1", "personal_normal_assembly"),
        species_support="cross_species",
        default_in_auto=False,
        execution_order=17,
        recommended_ram_gb=16,
        summary="Heng Li vg-free multi-reference + hifiasm personal-normal somatic SV caller eliminating germline/VNTR FPs -> Arriba -d & repeatable --vcf.",
        upstream_url="https://github.com/lh3/minisv",
    ),
    "savana": ToolSpec(
        name="savana",
        display_name="SAVANA (long-read somatic SV + CNA, opt-in)",
        category="somatic_sv",
        produces=("sv_vcf", "clonality_input"),
        provides_slots=("sv_vcf", "clonality_input"),
        requires_any=(("tumor_dna_bam", "normal_dna_bam"),),
        preferred_inputs=("tumor_dna_bam", "normal_dna_bam"),
        species_support="cross_species",
        default_in_auto=False,
        execution_order=18,
        recommended_ram_gb=24,
        summary="Paired long-read (ONT/PacBio) somatic SV + absolute copy-number/purity caller -> Arriba -d & repeatable --vcf.",
        upstream_url="https://github.com/cortes-ciriano-lab/savana",
    ),
    "nanomonsv": ToolSpec(
        name="nanomonsv",
        display_name="nanomonsv (long-read somatic SV + MEI, opt-in)",
        category="somatic_sv",
        produces=("sv_vcf",),
        provides_slots=("sv_vcf",),
        requires_any=(("tumor_dna_bam", "normal_dna_bam"),),
        preferred_inputs=("tumor_dna_bam", "normal_dna_bam"),
        species_support="cross_species",
        default_in_auto=False,
        execution_order=18,
        recommended_ram_gb=16,
        summary="High-precision paired long-read somatic SV + LINE-1 mobile element & viral integration caller -> Arriba -d & repeatable --vcf.",
        upstream_url="https://github.com/friend1ws/nanomonsv",
    ),
    "sniffles2": ToolSpec(
        name="sniffles2",
        display_name="Sniffles2 (long-read SV, opt-in)",
        category="somatic_sv",
        produces=("sv_vcf",),
        provides_slots=("sv_vcf",),
        requires_any=(("tumor_dna_bam",),),
        preferred_inputs=("tumor_dna_bam", "normal_dna_bam"),
        species_support="cross_species",
        default_in_auto=False,
        execution_order=18,
        recommended_ram_gb=16,
        summary="Fast long-read (ONT/PacBio) SV calling (paired tumor/normal subtraction or tumor-only mosaic) -> Arriba -d & repeatable --vcf.",
        upstream_url="https://github.com/fritzsedlazeck/Sniffles",
    ),
    # --- 5. Purity / Ploidy / CN / Clonality ---
    "facets": ToolSpec(
        name="facets",
        display_name="FACETS (opt-in CN/purity)",
        category="clonality_cn",
        produces=("clonality_input",),
        provides_slots=("clonality_input",),
        requires_any=(("tumor_dna_bam", "normal_dna_bam"),),
        preferred_inputs=("tumor_dna_bam", "normal_dna_bam"),
        species_support="human",
        default_in_auto=False,
        execution_order=19,
        recommended_ram_gb=16,
        summary="Allele-specific copy number, tumor purity, and ploidy -> --clonality-input (requires --snp-panel-vcf).",
        upstream_url="https://github.com/mskcc/facets",
    ),
    "sequenza": ToolSpec(
        name="sequenza",
        display_name="Sequenza (opt-in cross-species CN/purity)",
        category="clonality_cn",
        produces=("cn_segments", "purity_evidence"),
        provides_slots=("cn_segments",),
        requires_any=(("tumor_dna_bam", "normal_dna_bam"),),
        preferred_inputs=("tumor_dna_bam", "normal_dna_bam"),
        species_support="cross_species",
        default_in_auto=False,
        execution_order=19,
        recommended_ram_gb=12,
        summary="Cross-species allele-specific copy-number segments (*_segments.txt) and cellularity (*_confints_CP.txt) -> --cn-segments.",
        upstream_url="https://sequenza-utils.readthedocs.io/",
    ),
    "purple": ToolSpec(
        name="purple",
        display_name="Hartwig AMBER + COBALT + PURPLE (opt-in CN/purity/LILAC CN)",
        category="clonality_cn",
        produces=("clonality_input", "purity_evidence"),
        provides_slots=("clonality_input", "purple_gene_cn", "purity_evidence"),
        requires_any=(("tumor_dna_bam", "normal_dna_bam"),),
        preferred_inputs=("tumor_dna_bam", "normal_dna_bam", "somatic_vcf", "sv_vcf"),
        species_support="human",
        default_in_auto=False,
        execution_order=19,
        recommended_ram_gb=32,
        summary="Hartwig AMBER + COBALT + PURPLE purity/ploidy/copy-number caller; wires purple.cnv.gene.tsv into LILAC and emits purity_evidence.json.",
        upstream_url="https://github.com/hartwigmedical/hmftools/tree/master/purple",
    ),
    # --- 6. MHC Typing, DNA LOH & BAF ---
    "lilac": ToolSpec(
        name="lilac",
        display_name="Hartwig LILAC (v2.0.1)",
        category="mhc_typing_and_loh",
        produces=("mhc_alleles", "mhc_allele_status"),
        requires_any=(("tumor_dna_bam",), ("normal_dna_bam",)),
        preferred_inputs=("normal_dna_bam", "tumor_dna_bam"),
        species_support="human",
        default_in_auto=True,
        execution_order=20,
        recommended_ram_gb=12,
        summary="Class I + II HLA typing, somatic HLA mutations, and allele CN/fragment support from sliced MHC BAM/CRAM.",
        upstream_url="https://github.com/hartwigmedical/hmftools/tree/master/lilac",
    ),
    "t1k-dna": ToolSpec(
        name="t1k-dna",
        display_name="T1K DNA (v1.0.10)",
        category="mhc_typing_and_loh",
        produces=("mhc_alleles", "mhc_allele_status"),
        requires_any=(("tumor_dna_bam",), ("normal_dna_bam",)),
        preferred_inputs=("normal_dna_bam", "tumor_dna_bam"),
        species_support="cross_species",
        default_in_auto=True,
        execution_order=22,
        recommended_ram_gb=8,
        summary="Fast cross-species MHC genotyping from MHC-sliced DNA BAM/CRAM reads.",
        upstream_url="https://github.com/mourisl/T1K",
    ),
    "mhc-baf": ToolSpec(
        name="mhc-baf",
        display_name="Orthogonal MHC & APM Germline BAF/Depth Audit",
        category="mhc_dna_baf",
        produces=("mhc_allele_status",),
        requires_any=(("tumor_dna_bam", "normal_dna_bam"),),
        preferred_inputs=("tumor_dna_bam", "normal_dna_bam"),
        species_support="human",
        default_in_auto=True,
        execution_order=25,
        recommended_ram_gb=8,
        summary="Joint tumor/normal bcftools pileup germline het-SNP BAF and depth ratio across chr6p MHC and chr15q21 B2M.",
        upstream_url="https://samtools.github.io/bcftools/",
    ),
    "lohhla": ToolSpec(
        name="lohhla",
        display_name="LOHHLA (opt-in DNA HLA LOH)",
        category="mhc_typing_and_loh",
        produces=("mhc_allele_status",),
        requires_any=(("tumor_dna_bam", "normal_dna_bam"),),
        preferred_inputs=("tumor_dna_bam", "normal_dna_bam"),
        species_support="human",
        default_in_auto=False,
        execution_order=28,
        recommended_ram_gb=16,
        summary="Classic allele-specific HLA copy-number LOH caller emitting *.HLAlossPrediction_CI.tsv.",
        upstream_url="https://bitbucket.org/mcgranahanlab/lohhla/",
    ),
    # --- 6b. Optional Rust Long-Read Epigenetics & Tandem Repeats ---
    "modkit": ToolSpec(
        name="modkit",
        display_name="modkit (ONT Rust 5mC/5hmC methylation pileup)",
        category="epigenetics",
        produces=("methylation_bed",),
        requires_any=(("tumor_dna_bam",), ("normal_dna_bam",)),
        preferred_inputs=("tumor_dna_bam", "normal_dna_bam"),
        species_support="cross_species",
        default_in_auto=False,
        execution_order=26,
        recommended_ram_gb=8,
        summary="Rust ONT/PacBio MM/ML modified-base pileup (bedMethyl) for HLA/APM/TSG promoter silencing checks.",
        upstream_url="https://github.com/nanoporetech/modkit",
    ),
    "trgt": ToolSpec(
        name="trgt",
        display_name="TRGT (PacBio Rust tandem repeat / MSI genotyping)",
        category="tandem_repeats",
        produces=("trgt_vcf",),
        requires_any=(("tumor_dna_bam",),),
        preferred_inputs=("tumor_dna_bam", "normal_dna_bam"),
        species_support="cross_species",
        default_in_auto=False,
        execution_order=26,
        recommended_ram_gb=8,
        summary="PacBio Rust tandem repeat & repeat-expansion genotyper on HiFi BAMs.",
        upstream_url="https://github.com/PacificBiosciences/trgt",
    ),
    # --- 7. Chimeric RNA Alignment & RNA Fusions ---
    "star": ToolSpec(
        name="star",
        display_name="STAR (v2.7.11b, 2-pass chimeric)",
        category="rna_alignment",
        produces=("rna_bam",),
        provides_slots=("rna_bam",),
        requires_any=(("rna_fastq_1",), ("rna_sra_url",)),
        preferred_inputs=("rna_fastq_1", "rna_fastq_2"),
        species_support="cross_species",
        default_in_auto=True,
        execution_order=30,
        recommended_ram_gb=36,
        summary="2-pass RNA alignment with --chimSegmentMin 12 --chimOutType WithinBAM -> --bam (Isovar + SV-RNA + Arriba).",
        upstream_url="https://github.com/alexdobin/STAR",
    ),
    "arriba": ToolSpec(
        name="arriba",
        display_name="Arriba (v2.4.0, RNA fusions)",
        category="rna_fusions",
        produces=("fusions",),
        requires_any=(("rna_bam",),),
        preferred_inputs=("rna_bam", "sv_vcf"),
        species_support="cross_species",
        default_in_auto=True,
        execution_order=34,
        recommended_ram_gb=16,
        summary="Fast RNA gene-fusion detection directly on STAR chimeric BAM (wires DNA SVs via -d when available) -> fusions.tsv (--fusions).",
        upstream_url="https://github.com/suhrig/arriba",
    ),
    "star-fusion": ToolSpec(
        name="star-fusion",
        display_name="STAR-Fusion (opt-in RNA fusions)",
        category="rna_fusions",
        produces=("fusions",),
        requires_any=(("rna_fastq_1",), ("rna_sra_url",)),
        preferred_inputs=("rna_fastq_1", "rna_fastq_2"),
        species_support="human",
        default_in_auto=False,
        execution_order=35,
        recommended_ram_gb=36,
        summary="CTAT STAR-Fusion chimeric junction calling from bulk RNA-seq FASTQs -> --fusions.",
        upstream_url="https://github.com/STAR-Fusion/STAR-Fusion",
    ),
    # --- 8. Allele-Specific MHC RNA & APM Expression ---
    "t1k-rna": ToolSpec(
        name="t1k-rna",
        display_name="T1K RNA (v1.0.10)",
        category="mhc_rna_expression",
        produces=("mhc_alleles", "mhc_allele_status"),
        requires_any=(("rna_fastq_1",), ("rna_sra_url",), ("rna_bam",)),
        preferred_inputs=("rna_fastq_1", "rna_fastq_2"),
        species_support="cross_species",
        default_in_auto=True,
        execution_order=38,
        recommended_ram_gb=8,
        summary="Bulk RNA-seq allele-specific MHC Class I/II + TAP1/TAP2 expression (auto-filtered to DNA-typed alleles).",
        upstream_url="https://github.com/mourisl/T1K",
    ),
    "arcashla": ToolSpec(
        name="arcashla",
        display_name="arcasHLA (opt-in RNA HLA quant)",
        category="mhc_rna_expression",
        produces=("mhc_alleles", "mhc_allele_status"),
        requires_any=(("rna_bam",),),
        preferred_inputs=("rna_bam",),
        species_support="human",
        default_in_auto=False,
        execution_order=39,
        recommended_ram_gb=8,
        summary="Human RNA-seq HLA genotyping and allele quantification from aligned RNA BAM -> *.quant.tsv.",
        upstream_url="https://github.com/RabadanLab/arcasHLA",
    ),
    # --- 9. Bulk Linear TPM Gene Expression (COMBINE-lab Rust + classic) ---
    "piscem": ToolSpec(
        name="piscem",
        display_name="piscem + piscem-infer (COMBINE-lab Rust)",
        category="bulk_gene_expression",
        produces=("gene_expression_table",),
        provides_slots=("gene_expression_table",),
        requires_any=(("rna_fastq_1",), ("rna_sra_url",), ("rna_bam",)),
        preferred_inputs=("rna_fastq_1", "rna_fastq_2"),
        species_support="cross_species",
        default_in_auto=True,
        execution_order=40,
        recommended_ram_gb=4,
        summary="Fast, tiny-memory Rust colored de Bruijn graph mapper + EM inference (piscem map-bulk -> piscem-infer) rolled up to linear gene TPM.",
        upstream_url="https://github.com/COMBINE-lab/piscem",
    ),
    "oarfish": ToolSpec(
        name="oarfish",
        display_name="oarfish (COMBINE-lab Rust, long-read RNA)",
        category="bulk_gene_expression",
        produces=("gene_expression_table",),
        provides_slots=("gene_expression_table",),
        requires_any=(("rna_fastq_1",), ("rna_sra_url",), ("rna_bam",)),
        preferred_inputs=("rna_fastq_1", "rna_bam"),
        species_support="cross_species",
        default_in_auto=False,
        execution_order=41,
        recommended_ram_gb=8,
        summary="Coverage-aware Rust EM transcript quantifier for ONT/PacBio long-read RNA-seq rolled up to linear gene TPM.",
        upstream_url="https://github.com/COMBINE-lab/oarfish",
    ),
    "kallisto": ToolSpec(
        name="kallisto",
        display_name="Kallisto (v0.52.0, opt-in)",
        category="bulk_gene_expression",
        produces=("gene_expression_table",),
        provides_slots=("gene_expression_table",),
        requires_any=(("rna_fastq_1",), ("rna_sra_url",), ("rna_bam",)),
        preferred_inputs=("rna_fastq_1", "rna_fastq_2"),
        species_support="cross_species",
        default_in_auto=False,
        execution_order=42,
        recommended_ram_gb=8,
        summary="Fast CPU pseudoalignment rolled up to linear gene_expression.tsv -> --gene-expression.",
        upstream_url="https://pachterlab.github.io/kallisto/",
    ),
    "salmon": ToolSpec(
        name="salmon",
        display_name="Salmon (v1.10.0, opt-in)",
        category="bulk_gene_expression",
        produces=("gene_expression_table",),
        provides_slots=("gene_expression_table",),
        requires_any=(("rna_fastq_1",), ("rna_sra_url",), ("rna_bam",)),
        preferred_inputs=("rna_fastq_1", "rna_fastq_2"),
        species_support="cross_species",
        default_in_auto=False,
        execution_order=45,
        recommended_ram_gb=12,
        summary="Selective-alignment transcript quantification rolled up to linear gene_expression.tsv -> --gene-expression.",
        upstream_url="https://combine-lab.github.io/salmon/",
    ),
    # --- 10. Bulk RNA Tumor Context & RNA Purity Evidence ---
    "trufflepig": ToolSpec(
        name="trufflepig",
        display_name="Trufflepig (opt-in RNA tumor context & purity evidence)",
        category="rna_tumor_context",
        produces=("purity_evidence",),
        provides_slots=("purity_evidence",),
        requires_any=(("gene_expression_table",),),
        preferred_inputs=("gene_expression_table",),
        species_support="human",
        default_in_auto=False,
        execution_order=48,
        recommended_ram_gb=8,
        summary="Bulk RNA tumor-context deconvolution & machine-readable RNA purity evidence (*-purity-evidence.json, openvax2.purity_evidence.v1).",
        upstream_url="https://github.com/pirl-unc/trufflepig",
    ),
}


PRESETS: dict[str, PresetSpec] = {
    "auto": PresetSpec(
        name="auto",
        summary=(
            "Smart default: lightweight remote-sliceable MHC + RNA prep (lilac, mhc-baf, t1k-rna, piscem) "
            "for remote BAM/CRAM URIs, or full Magnetar workflow when starting from raw DNA FASTQs."
        ),
        tools=(),
        recommended_ram_gb=16,
    ),
    "mhc-rna": PresetSpec(
        name="mhc-rna",
        summary="Lightweight MHC typing/LOH/BAF + RNA ASE + fast Rust TPM (lilac, mhc-baf, t1k-rna, piscem); slices remote BAM/CRAM.",
        tools=("lilac", "mhc-baf", "t1k-rna", "piscem"),
        recommended_ram_gb=12,
    ),
    "rna-quant": PresetSpec(
        name="rna-quant",
        summary="RNA-only workflow: STAR chimeric BAM + Arriba fusions + T1K MHC/TAP RNA + piscem Rust linear TPM.",
        tools=("star", "arriba", "t1k-rna", "piscem"),
        recommended_ram_gb=36,
    ),
    "openvax": PresetSpec(
        name="openvax",
        summary=(
            "Full modern Magnetar short-read pipeline: minibwa (if FASTQ) + Mutect2 SNVs/indels + "
            "bcftools matched germline + Manta somatic SVs + STAR chimeric RNA + Arriba fusions + "
            "LILAC + mhc-baf + T1K RNA + piscem linear TPM."
        ),
        tools=(
            "minibwa",
            "mutect2",
            "bcftools-germline",
            "manta",
            "lilac",
            "mhc-baf",
            "star",
            "arriba",
            "t1k-rna",
            "piscem",
        ),
        recommended_ram_gb=36,
    ),
    "openvax-clinical": PresetSpec(
        name="openvax-clinical",
        summary=(
            "Full clinical short-read pipeline adding AMBER+COBALT+PURPLE DNA purity/CN "
            "(wiring CN into LILAC) and Trufflepig bulk RNA context & purity evidence."
        ),
        tools=(
            "minibwa",
            "mutect2",
            "bcftools-germline",
            "manta",
            "purple",
            "lilac",
            "mhc-baf",
            "star",
            "arriba",
            "t1k-rna",
            "piscem",
            "trufflepig",
        ),
        recommended_ram_gb=36,
    ),
    "openvax-longread": PresetSpec(
        name="openvax-longread",
        summary=(
            "Long-read (ONT/PacBio) somatic + RNA workflow: minimap2 (if FASTQ) + Severus breakpoint-graph somatic SVs + "
            "bcftools matched germline + LILAC + mhc-baf + T1K RNA + oarfish coverage-aware long-read RNA TPM."
        ),
        tools=(
            "minimap2",
            "bcftools-germline",
            "severus",
            "lilac",
            "mhc-baf",
            "t1k-rna",
            "oarfish",
        ),
        recommended_ram_gb=24,
    ),
    "openvax-bwa": PresetSpec(
        name="openvax-bwa",
        summary=(
            "Conservative clinical short-read preset using battle-tested bwa-mem2 (instead of minibwa) + "
            "Mutect2 + bcftools germline + Manta SVs + STAR + Arriba + LILAC + mhc-baf + T1K RNA + piscem."
        ),
        tools=(
            "bwa-mem2",
            "mutect2",
            "bcftools-germline",
            "manta",
            "lilac",
            "mhc-baf",
            "star",
            "arriba",
            "t1k-rna",
            "piscem",
        ),
        recommended_ram_gb=36,
    ),
    "openvax-v1": PresetSpec(
        name="openvax-v1",
        summary=(
            "Legacy OpenVax v1 sanity-check comparison baseline: classic bwa-mem2 + Mutect2 + Strelka2 + "
            "bcftools germline + Manta SVs + STAR + Arriba + LILAC + T1K RNA + Kallisto TPM."
        ),
        tools=(
            "bwa-mem2",
            "mutect2",
            "strelka2",
            "bcftools-germline",
            "manta",
            "lilac",
            "star",
            "arriba",
            "t1k-rna",
            "kallisto",
        ),
        recommended_ram_gb=36,
    ),
    "openvax-gpu": PresetSpec(
        name="openvax-gpu",
        summary=(
            "GPU-accelerated clinical workflow: Clara Parabricks alignment (fq2bam/minimap2) + DeepSomatic SNVs/indels "
            "+ bcftools germline + Manta SVs + PURPLE + LILAC + mhc-baf + STAR + Arriba + T1K RNA + piscem + Trufflepig."
        ),
        tools=(
            "parabricks",
            "deepsomatic",
            "bcftools-germline",
            "manta",
            "purple",
            "lilac",
            "mhc-baf",
            "star",
            "arriba",
            "t1k-rna",
            "piscem",
            "trufflepig",
        ),
        recommended_ram_gb=36,
    ),
}


def list_tools() -> list[ToolSpec]:
    """Return all curated optional tools in deterministic execution order."""
    return sorted(TOOLS.values(), key=lambda spec: (spec.execution_order, spec.name))


def get_tool(name: str) -> ToolSpec:
    """Look up a curated optional tool by canonical name."""
    key = str(name or "").strip().lower()
    if key not in TOOLS:
        valid = ", ".join(spec.name for spec in list_tools())
        raise ValueError(f"Unknown magnetar tool {name!r}; choose from: {valid}")
    return TOOLS[key]


def list_presets() -> list[PresetSpec]:
    """Return all curated workflow presets."""
    return list(PRESETS.values())


def get_preset(name: str) -> PresetSpec:
    """Look up a named workflow preset."""
    key = str(name or "").strip().lower()
    if key not in PRESETS:
        valid = ", ".join(PRESETS)
        raise ValueError(f"Unknown magnetar preset {name!r}; choose from: {valid}")
    return PRESETS[key]
