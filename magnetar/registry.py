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

Modern 2026 C++/Rust/GPU-first defaults (zero R, Perl, or Java in default/auto presets):
- Short-read DNA alignment: ``minibwa`` (C/SIMD) on CPU, ``parabricks`` (CUDA) on GPU, ``bwa-mem2`` opt-in
- Long-read DNA alignment, phasing & somatic SVs: ``minimap2`` + ``hiphase`` (Rust) + ``severus`` (``savana``, ``nanomonsv``, ``sniffles2`` opt-in)
- Somatic SNVs/indels & germline: ``strelka2`` (multicore C++, paired CPU), ``deepsomatic`` (C++/TF-GPU, short & long reads + tumor-only), ``clairs`` (PyTorch-GPU, ONT), ``bcftools-germline`` (C/htslib)
- Short-read somatic SVs: ``manta`` (C++, wired to Strelka2 & Arriba ``-d``) with ``delly`` opt-in
- Chimeric RNA alignment & fusions: ``star`` (C++ 2-pass chimeric) + ``arriba`` (C++), ``pbfusion`` (Rust, long-read)
- MHC typing, DNA BAF & RNA ASE: ``t1k-dna`` (C++), ``mhc-baf`` (C/Python), ``t1k-rna`` (C++) (Hartwig ``purple`` + ``lilac`` opt-in via ``openvax-clinical``)
- Fast Rust bulk/single-cell RNA quantification: ``piscem`` + ``piscem-infer`` (short-read), ``oarfish`` (long-read), ``simpleaf`` (10x scRNA)
- Multi-sample clonal deconvolution: ``parakeet_clonality`` (Parakeet GPU/OpenMP/Metal variational clustering, zero-dep core) with ``pyclone_vi`` opt-in
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

OARFISH_INSTALL = (
    "set -eu; arch=$(uname -m); case $arch in "
    "x86_64) sha=35cb715d996b7a0cd4328386571fd4cda43fa1a46f7859c7b3ca7c51be1cbc46 ;; "
    "aarch64) sha=4c7bd76e99ea494fdc005011ff3a3c9a0ddfd39f0586f370f90a4379229dc0a5 ;; "
    "*) exit 1 ;; esac; pkg=oarfish-$arch-unknown-linux-gnu; "
    "curl -fsSL https://github.com/COMBINE-lab/oarfish/releases/download/v0.14.0/$pkg.tar.xz -o /tmp/oar.tar.xz; "
    "echo \"$sha  /tmp/oar.tar.xz\" | sha256sum -c -; "
    "tar -xJf /tmp/oar.tar.xz --strip-components=1 -C /usr/local/bin $pkg/oarfish; oarfish --version"
)
LONGPHASE_VERSION = "2.1.2"
LONGPHASE_URL = f"https://github.com/twolinin/longphase/releases/download/v{LONGPHASE_VERSION}/longphase_linux-x64.tar.xz"
LONGPHASE_SHA256 = "02fd88966d7d8e1a21a05e75bf135cdb1670c463c1700b16d06f9d2f69db89f1"
TRUFFLEPIG_REQUIREMENT = "pirl-trufflepig==1.33.5"

# Declarative container build layers for tools backed by base OS/Python images so compiled
# multi-container workflows never execute bare ubuntu:22.04/python:3.12-slim without the tool (#210).
TOOL_IMAGE_LAYERS: dict[str, dict[str, tuple[str, ...]]] = {
    "tcrsift": {
        "pip": ("tcrsift>=3.46.9,<4",),
    },
    "t1k-dna": {
        "apt": ("git", "ca-certificates", "samtools", "build-essential", "zlib1g-dev", "perl"),
        "pip": ("datacache>=2,<3", "mhcgnomes>=3.107,<4"),
    },
    "t1k-rna": {
        "apt": ("git", "ca-certificates", "samtools", "build-essential", "zlib1g-dev", "perl"),
        "pip": ("datacache>=2,<3", "mhcgnomes>=3.107,<4"),
    },
    "trufflepig": {
        "pip": (TRUFFLEPIG_REQUIREMENT,),
    },
    "oarfish": {
        "apt": ("ca-certificates", "curl", "xz-utils", "samtools", "minimap2"),
        "run_commands": (OARFISH_INSTALL,),
    },
    "piscem": {
        "apt": (
            "ca-certificates", "curl", "git", "build-essential", "cmake", "pkg-config",
            "libssl-dev", "zlib1g-dev", "cargo", "rustc", "samtools", "python3",
        ),
        "run_commands": (
            (
                "set -eu; cargo install --locked --git https://github.com/COMBINE-lab/piscem.git; "
                "cargo install --locked --git https://github.com/COMBINE-lab/piscem-infer.git; "
                "ln -sf /root/.cargo/bin/piscem /usr/local/bin/piscem; "
                "ln -sf /root/.cargo/bin/piscem-infer /usr/local/bin/piscem-infer"
            ),
        ),
    },
    "cramino": {
        "apt": ("ca-certificates", "curl", "cargo", "rustc"),
        "run_commands": (
            (
                "set -eu; cargo install --locked cramino; "
                "ln -sf /root/.cargo/bin/cramino /usr/local/bin/cramino"
            ),
        ),
    },
    "chopper": {
        "apt": ("ca-certificates", "curl", "cargo", "rustc"),
        "run_commands": (
            (
                "set -eu; cargo install --locked chopper; "
                "ln -sf /root/.cargo/bin/chopper /usr/local/bin/chopper"
            ),
        ),
    },
    "pbstarphase": {
        "apt": ("ca-certificates", "curl", "samtools"),
        "run_commands": (
            (
                "set -eu; curl -fsSL https://github.com/PacificBiosciences/pb-StarPhase/releases/download/v2.3.0/"
                "pbstarphase-v2.3.0-x86_64-unknown-linux-gnu.tar.gz -o /tmp/pbstarphase.tar.gz; "
                "tar -xzf /tmp/pbstarphase.tar.gz -C /usr/local/bin; rm -f /tmp/pbstarphase.tar.gz"
            ),
        ),
    },
    "mhc-baf": {
        "apt": ("samtools", "bcftools", "tabix"),
        "pip": ("pysam",),
    },
    "minibwa": {
        "apt": ("ca-certificates", "git", "build-essential", "zlib1g-dev", "samtools"),
        "run_commands": (
            (
                "set -eu; git clone --depth 1 https://github.com/lh3/minibwa.git /tmp/minibwa; "
                "make -C /tmp/minibwa -j; install -m 0755 /tmp/minibwa/minibwa /usr/local/bin/minibwa; "
                "rm -rf /tmp/minibwa"
            ),
        ),
    },
    "modkit": {
        "apt": ("ca-certificates", "curl"),
        "run_commands": (
            (
                "set -eu; curl -fsSL https://github.com/nanoporetech/modkit/releases/download/v0.4.1/"
                "modkit_v0.4.1_u16_x86_64.tar.gz -o /tmp/modkit.tar.gz; "
                "tar -xzf /tmp/modkit.tar.gz --strip-components=1 -C /usr/local/bin; rm -f /tmp/modkit.tar.gz"
            ),
        ),
    },
    "minisv": {
        "apt": ("ca-certificates", "curl", "git", "bzip2", "bcftools", "tabix", "samtools", "minimap2"),
        "run_commands": (
            (
                "set -eu; curl -fsSL 'https://zenodo.org/records/11357203/files/k8-1.2.tar.bz2?download=1' -o /tmp/k8.tar.bz2; "
                "tar -xjf /tmp/k8.tar.bz2 -C /tmp; install -m 0755 /tmp/k8-1.2/k8-x86_64-Linux /usr/local/bin/k8; "
                "git clone --depth 1 https://github.com/lh3/minisv.git /opt/minisv; "
                "ln -sf /opt/minisv/minisv.js /usr/local/bin/minisv.js; rm -rf /tmp/k8.tar.bz2 /tmp/k8-1.2"
            ),
        ),
    },
    "assemble": {
        "apt": ("samtools", "bcftools", "tabix"),
        "pip": ("magnetar",),
    },
}

VALID_BACKENDS = ("colab", "brev", "gcp", "aws", "modal", "slurm", "ssh", "local")
VALID_GENOME_BUILDS = ("GRCh37", "GRCh38")


@dataclass(frozen=True)
class ToolTarget:
    """Declared workflow image and intended release, independent of runtime verification."""

    container_image: str
    target_version: str | None = None


def _release(repository: str, version: str, *, prefix: str = "", suffix: str = "") -> ToolTarget:
    """Keep the intended release and its image tag together, including packaging details."""
    return ToolTarget(f"{repository}:{prefix}{version}{suffix}", version)


# Only declare a version when the tag identifies the primary tool. An OS, interpreter
# or companion tool (e.g. samtools for bcftools-germline) does not establish one.
TOOL_TARGETS: dict[str, ToolTarget] = {
    "chopper": ToolTarget("ubuntu:22.04"),
    "cramino": ToolTarget("ubuntu:22.04"),
    "minibwa": ToolTarget("ubuntu:22.04"),
    "bwa-mem2": _release("ajslee/bwamem2", "2.3"),
    "minimap2": _release("ajslee/minimap2", "2.31"),
    "mutect2": _release("ajslee/gatk4", "4.4.0.0"),
    "strelka2": _release("ajslee/strelka2", "2.9.10"),
    "deepsomatic": _release("google/deepsomatic", "1.9.0"),
    "clairs": _release("hkubal/clairs", "0.3.0", prefix="v"),
    "parabricks": _release("nvcr.io/nvidia/clara/clara-parabricks", "4.8.0-1"),
    "samtools": _release("ajslee/samtools", "1.18"),
    "bcftools-germline": ToolTarget("ajslee/samtools:1.18"),
    "manta": _release("ajslee/manta", "1.6.0"),
    "delly": _release("ajslee/delly2", "1.2.6"),
    "severus": _release("ajslee/severus", "1.1"),
    "savana": _release("ajslee/savana", "1.3.8"),
    "nanomonsv": _release("friend1ws/nanomonsv", "0.8.0", prefix="v"),
    "sniffles2": _release("ajslee/sniffles2", "2.3.3"),
    "hifiasm": _release("ajslee/hifiasm", "0.25.0-r726"),
    "minisv": ToolTarget("ubuntu:22.04"),
    "hiphase": _release("ajslee/hiphase", "1.6.0"),
    "longphase": _release("ajslee/longphase", "2.0.1"),
    "modkit": ToolTarget("ubuntu:22.04"),
    "trgt": _release("ajslee/trgt", "4.0.0"),
    "amber": _release("quay.io/biocontainers/hmftools-amber", "4.0.1", suffix="--hdfd78af_0"),
    "cobalt": _release("quay.io/biocontainers/hmftools-cobalt", "1.16", suffix="--hdfd78af_0"),
    "purple": _release("quay.io/biocontainers/hmftools-purple", "4.0.2", suffix="--hdfd78af_0"),
    "parakeet_clonality": ToolTarget("python:3.12-slim"),
    "parakeet_profiler": ToolTarget("python:3.12-slim"),
    "pyclone_vi": _release("quay.io/biocontainers/pyclone-vi", "0.1.6", suffix="--pyhdfd78af_0"),
    "lilac": _release("quay.io/biocontainers/hmftools-lilac", "2.0.1", suffix="--hdfd78af_0"),
    "pbstarphase": ToolTarget("ubuntu:22.04"),
    "t1k-dna": ToolTarget("python:3.12-slim", "1.0.10"),
    "mhc-baf": ToolTarget("ubuntu:22.04"),
    "star": _release("ajslee/star", "2.7.11b"),
    "arriba": _release("ajslee/arriba", "2.4.0"),
    "t1k-rna": ToolTarget("ubuntu:22.04"),
    "arcashla": _release("ajslee/arcashla", "0.6.0"),
    "piscem": ToolTarget("ubuntu:22.04"),
    "simpleaf": _release("quay.io/biocontainers/simpleaf", "0.17.3", suffix="--ha6fb395_0"),
    "starsolo": _release("ajslee/star", "2.7.11b"),
    "cellsnp-lite": _release("quay.io/biocontainers/cellsnp-lite", "1.2.3", suffix="--h919a2d8_2"),
    "skera": _release("quay.io/biocontainers/pbskera", "1.4.0", suffix="--h9ee0642_0"),
    "oarfish": ToolTarget("python:3.12-slim", "0.14.0"),
    "pbfusion": _release("ajslee/pbfusion", "0.5.1"),
    "isoseq": _release("ajslee/isoseq", "4.0.0"),
    "longcallr": _release("ajslee/longcallr", "2.0.0"),
    "cellranger-vdj": _release("cumulusprod/cellranger", "8.0.1"),
    "trust4": _release("quay.io/biocontainers/trust4", "1.1.5", suffix="--h5ca1c30_0"),
    "tcrsift": ToolTarget("python:3.12-slim"),
    "kallisto": _release("ajslee/kallisto", "0.51.1"),
    "salmon": _release("ajslee/salmon", "1.10.3"),
    "trufflepig": ToolTarget("python:3.12-slim"),
    "assemble": ToolTarget("python:3.12-slim"),
}

# These typed stages have an image but no workflow or DSL default.
STAGE_ONLY_TARGETS = {
    "deepvariant": _release("google/deepvariant", "1.8.0", suffix="-gpu"),
    "t1k": _release("quay.io/biocontainers/t1k", "1.0.5", suffix="--h43eeafb_0"),
}

# Keep the image-string API used by the DSL and existing callers.
TOOL_CONTAINER_IMAGES: dict[str, str] = {name: target.container_image for name, target in TOOL_TARGETS.items()}


def tool_target(tool: str, image: str) -> ToolTarget:
    """Never assign the default version to an override or to a different implementation."""
    default = TOOL_TARGETS.get(tool) or STAGE_ONLY_TARGETS.get(tool)
    return default if default and default.container_image == image else ToolTarget(image)


# Verified CRAM compatibility across the multi-modality tool chain:
# - All 60x WGS DNA alignment/calling/SV/CN/HLA stages work natively on CRAM when given the reference FASTA.
# - Only a handful of specialized long-read RNA / PacBio / scRNA tools require BAM input.
CRAM_NATIVE_TOOLS: frozenset[str] = frozenset({
    "bwa-mem2",
    "minibwa",
    "minimap2",
    "parabricks",
    "samtools",
    "cramino",
    "mutect2",
    "strelka2",
    "deepsomatic",
    "clairs",
    "bcftools-germline",
    "manta",
    "delly",
    "severus",
    "amber",
    "cobalt",
    "purple",
    "lilac",
    "t1k-dna",
    "t1k-rna",
    "arriba",
    "modkit",
})

BAM_ONLY_TOOLS: frozenset[str] = frozenset({
    "skera",
    "isoseq",
    "pbfusion",
    "longcallr",
    "cellsnp-lite",
})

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
    "longphase_tar": LONGPHASE_URL,
    "severus_vntr_grch38": "https://raw.githubusercontent.com/KolmogorovLab/Severus/main/vntrs/human_GRCh38_no_alt_analysis_set.trf.bed",
    "severus_vntr_grch37": "https://raw.githubusercontent.com/PacificBiosciences/pbsv/master/annotations/human_hs37d5.trf.bed",
    "lilac_jar": "https://github.com/hartwigmedical/hmftools/releases/download/lilac-v2.0.1/lilac_v2.0.1.jar",
    "amber_jar": "https://github.com/hartwigmedical/hmftools/releases/download/amber-v4.0.1/amber_v4.0.1.jar",
    "cobalt_jar": "https://github.com/hartwigmedical/hmftools/releases/download/cobalt-v1.16/cobalt_v1.16.jar",
    "purple_jar": "https://github.com/hartwigmedical/hmftools/releases/download/purple-v4.0.2/purple_v4.0.2.jar",
    "hmf_resources_tar": "https://storage.googleapis.com/hmf-public/HMFtools-Resources/pipeline/oncoanalyser/3.1.0/pipeline-resources.hmftools.3_1_0-4.tar.gz",
    "grch37_fasta": "https://storage.googleapis.com/hmf-public/HMFtools-Resources/ref_genome/37/Homo_sapiens.GRCh37.GATK.illumina.fasta",
    # NCI GDC GRCh38.d1.vd1 (GRCh38 no-alt + hs38d1 decoys + human viruses; MD5 3ffbcfe2d05d43206f57f81ebb251dc9).
    "grch38_fasta": "https://api.gdc.cancer.gov/data/254f697d-310d-4d7d-a27b-27fbf767a834",
    "grch38_fasta_gcs": "gs://magnetar-refs-us-east1/GRCh38.d1.vd1_gencode.v49/GRCh38.d1.vd1.fa",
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
    # Unified GRCh38 annotation + transcriptome: GENCODE v49 == Ensembl 115 (matches pyensembl 115 & GRCh38.d1.vd1 chr-prefixed contigs).
    "gencode_human_transcripts_grch38": "http://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_human/release_49/gencode.v49.transcripts.fa.gz",
    "gencode_human_transcripts_grch38_gcs": "gs://magnetar-refs-us-east1/GRCh38.d1.vd1_gencode.v49/gencode.v49.primary_assembly.transcripts.fa",
    "ensembl_human_cdna_grch38": "http://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_human/release_49/gencode.v49.transcripts.fa.gz",
    "ensembl_human_cdna_grch37": "https://ftp.ensembl.org/pub/grch37/release-112/fasta/homo_sapiens/cdna/Homo_sapiens.GRCh37.cdna.all.fa.gz",
    # GRCh38 GENCODE v49 uses chr-prefixed contigs (matching GRCh38.d1.vd1); GRCh37 Ensembl 87 uses unprefixed contigs.
    "gencode_human_gtf_grch38": "http://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_human/release_49/gencode.v49.primary_assembly.annotation.gtf.gz",
    "gencode_human_gtf_grch38_gcs": "gs://magnetar-refs-us-east1/GRCh38.d1.vd1_gencode.v49/gencode.v49.primary_assembly.annotation.gtf",
    "ensembl_human_gtf_grch37": "https://ftp.ensembl.org/pub/grch37/release-87/gtf/homo_sapiens/Homo_sapiens.GRCh37.87.gtf.gz",
}

# Canonical verified reference bundles shared across alignment, variant calling, RNA quant, fusion calling, and Vaxrank.
REFERENCE_BUNDLES: dict[str, dict[str, Any]] = {
    "GRCh38": {
        "bundle_id": "GRCh38.d1.vd1_gencode.v49",
        "genome_build": "GRCh38",
        "genome_source": "NCI GDC GRCh38.d1.vd1 (GRCh38 no-alt + hs38d1 decoys + human viruses)",
        "annotation_release": "GENCODE v49 (primary_assembly)",
        "ensembl_release": 115,
        "gcs_prefix": "gs://magnetar-refs-us-east1/GRCh38.d1.vd1_gencode.v49",
        "reference_fasta": "gs://magnetar-refs-us-east1/GRCh38.d1.vd1_gencode.v49/GRCh38.d1.vd1.fa",
        "reference_fai": "gs://magnetar-refs-us-east1/GRCh38.d1.vd1_gencode.v49/GRCh38.d1.vd1.fa.fai",
        "annotation_gtf": "gs://magnetar-refs-us-east1/GRCh38.d1.vd1_gencode.v49/gencode.v49.primary_assembly.annotation.gtf",
        "transcriptome_fasta": "gs://magnetar-refs-us-east1/GRCh38.d1.vd1_gencode.v49/gencode.v49.primary_assembly.transcripts.fa",
        "gdc_fasta_url": "https://api.gdc.cancer.gov/data/254f697d-310d-4d7d-a27b-27fbf767a834",
        "gdc_fasta_md5": "3ffbcfe2d05d43206f57f81ebb251dc9",
        "gencode_gtf_url": "http://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_human/release_49/gencode.v49.primary_assembly.annotation.gtf.gz",
        "gencode_gtf_md5": "8486a6bdcd27a8a7a08232d01cc13b77",
        "gencode_transcripts_url": "http://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_human/release_49/gencode.v49.transcripts.fa.gz",
        "gencode_transcripts_md5": "ce72162016c56f64918a7dde76535ddb",
    },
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

    @property
    def operating_mode(self) -> str:
        """Canonical operating mode: 'cpu_only', 'optional_gpu', or 'required_gpu'."""
        if self.runtime_profile == "gpu":
            return "required_gpu"
        if self.runtime_profile == "gpu_optional":
            return "optional_gpu"
        return "cpu_only"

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
        produces=("tumor_dna_bam", "normal_dna_bam", "rna_bam"),
        provides_slots=("tumor_dna_bam", "normal_dna_bam", "rna_bam"),
        requires_any=(
            ("tumor_dna_fastq_1",),
            ("normal_dna_fastq_1",),
            ("tumor_dna_ubam",),
            ("normal_dna_ubam",),
            ("rna_ubam",),
            ("rna_fastq_1",),
        ),
        preferred_inputs=(
            "tumor_dna_fastq_1",
            "normal_dna_fastq_1",
            "tumor_dna_ubam",
            "normal_dna_ubam",
            "rna_ubam",
            "rna_fastq_1",
        ),
        species_support="cross_species",
        default_in_auto=False,
        execution_order=6,
        recommended_ram_gb=16,
        summary="ONT/PacBio HiFi long-read DNA & spliced RNA alignment (auto-selects map-hifi/map-ont/splice:hq) to coordinate-sorted indexed BAM.",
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
        display_name="GATK Mutect2 (v4.5.0.0, opt-in)",
        category="somatic_snv_indel",
        produces=("vcf",),
        provides_slots=("somatic_vcf",),
        requires_any=(("tumor_dna_bam",),),
        preferred_inputs=("tumor_dna_bam", "normal_dna_bam"),
        species_support="cross_species",
        default_in_auto=False,
        runtime_profile="gpu_optional",
        execution_order=12,
        recommended_ram_gb=16,
        summary="Opt-in paired tumor/normal (or tumor-only) GATK Mutect2 somatic SNV + indel calling (supports BAM/CRAM, chromosome scatter-gather, and GPU Parabricks) -> --vcf.",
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
        display_name="Illumina Strelka2 (v2.9.10, multicore C++)",
        category="somatic_snv_indel",
        produces=("vcf",),
        provides_slots=("somatic_vcf",),
        requires_any=(("tumor_dna_bam", "normal_dna_bam"),),
        preferred_inputs=("tumor_dna_bam", "normal_dna_bam"),
        species_support="cross_species",
        default_in_auto=True,
        execution_order=14,
        recommended_ram_gb=16,
        summary="Fast multicore C++ paired tumor/normal somatic SNV + indel calling (ingests Manta candidateSmallIndels when present) -> --vcf.",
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
    "purple": ToolSpec(
        name="purple",
        display_name="Hartwig AMBER + COBALT + PURPLE (opt-in clinical CN/purity/LILAC CN)",
        category="clonality_cn",
        produces=("clonality_input", "purity_evidence"),
        provides_slots=("clonality_input", "purple_gene_cn", "purity_evidence"),
        requires_any=(("tumor_dna_bam", "normal_dna_bam"),),
        preferred_inputs=("tumor_dna_bam", "normal_dna_bam", "somatic_vcf", "sv_vcf"),
        species_support="human",
        default_in_auto=False,
        execution_order=19,
        recommended_ram_gb=32,
        summary="Opt-in Hartwig AMBER + COBALT + PURPLE purity/ploidy/copy-number caller; wires purple.cnv.gene.tsv into LILAC and emits purity_evidence.json.",
        upstream_url="https://github.com/hartwigmedical/hmftools/tree/master/purple",
    ),
    "parakeet_clonality": ToolSpec(
        name="parakeet_clonality",
        display_name="Parakeet Clonality (GPU/multicore variational SNV clustering)",
        category="clonality_cn",
        produces=("clonality_input",),
        provides_slots=("clonality_input",),
        requires_any=(("somatic_vcf", "tumor_dna_bam"),),
        preferred_inputs=("somatic_vcf", "tumor_dna_bam", "cn_segments", "purity_evidence"),
        species_support="cross_species",
        default_in_auto=False,
        runtime_profile="gpu_optional",
        execution_order=20,
        recommended_ram_gb=8,
        summary="First-party Parakeet GPU (CUDA/Metal) and multicore (OpenMP/GCD) multi-sample variational clonal deconstructor with PyClone-VI-compatible --clonality-input output.",
        upstream_url="https://github.com/openvax/magnetar",
    ),
    "parakeet_profiler": ToolSpec(
        name="parakeet_profiler",
        display_name="Parakeet Unified Tumor Profiler (CN + Purity + LOH + HLA/APM + Clonality)",
        category="clonality_cn",
        produces=("cn_segments", "purity_evidence", "clonality_input", "mhc_alleles", "mhc_allele_status"),
        provides_slots=("cn_segments", "purity_evidence", "clonality_input"),
        requires_any=(("tumor_dna_bam", "normal_dna_bam"),),
        preferred_inputs=("tumor_dna_bam", "normal_dna_bam", "somatic_vcf", "germline_vcf", "rna_bam", "gene_expression_table"),
        species_support="cross_species",
        default_in_auto=False,
        runtime_profile="gpu_optional",
        execution_order=19,
        recommended_ram_gb=8,
        summary="Unified GPU/multicore Parakeet engine for genome-wide CN/purity/ploidy/LOH, HLA typing/variants/LOH/RNA-ASE, and variational clonality in one fast pass (zero R/Perl/Java).",
        upstream_url="https://github.com/openvax/magnetar",
    ),
    "pyclone_vi": ToolSpec(
        name="pyclone_vi",
        display_name="PyClone-VI (opt-in multi-sample SNV joint clustering)",
        category="clonality_cn",
        produces=("clonality_input",),
        provides_slots=("clonality_input",),
        requires_any=(("somatic_vcf", "tumor_dna_bam"),),
        preferred_inputs=("somatic_vcf", "tumor_dna_bam", "cn_segments", "purity_evidence"),
        species_support="cross_species",
        default_in_auto=False,
        execution_order=20,
        recommended_ram_gb=8,
        summary="Opt-in pinned external PyClone-VI multi-sample nuclear SNV clustering with explicit callable-site exclusion accounting -> --clonality-input (prefer parakeet_clonality for WGS throughput).",
        upstream_url="https://github.com/Roth-Lab/pyclone-vi",
    ),
    # --- 6. MHC Typing, DNA LOH & BAF ---
    "lilac": ToolSpec(
        name="lilac",
        display_name="Hartwig LILAC (v2.0.1, opt-in clinical HLA LOH)",
        category="mhc_typing_and_loh",
        produces=("mhc_alleles", "mhc_allele_status"),
        requires_any=(("tumor_dna_bam",), ("normal_dna_bam",)),
        preferred_inputs=("normal_dna_bam", "tumor_dna_bam"),
        species_support="human",
        default_in_auto=False,
        execution_order=20,
        recommended_ram_gb=12,
        summary="Class I HLA typing, somatic HLA mutations, and allele CN/fragment support from sliced MHC BAM/CRAM (paired with PURPLE in openvax-clinical).",
        upstream_url="https://github.com/hartwigmedical/hmftools/tree/master/lilac",
    ),
    "pbstarphase": ToolSpec(
        name="pbstarphase",
        display_name="PacBio pb-StarPhase v2.3.0",
        category="mhc_typing_and_loh",
        produces=("mhc_alleles",),
        requires_any=(("normal_dna_bam",),),
        preferred_inputs=("normal_dna_bam",),
        species_support="human",
        default_in_auto=True,
        execution_order=21,
        recommended_ram_gb=8,
        summary="Independent germline HLA diplotypes from indexed normal HiFi WGS on GRCh38.",
        upstream_url="https://github.com/PacificBiosciences/pb-StarPhase",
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
        summary="Fast C++ cross-species MHC genotyping from MHC-sliced DNA BAM/CRAM reads.",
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
        summary="Fast C++ RNA gene-fusion detection directly on STAR chimeric BAM (wires DNA SVs via -d when available) -> fusions.tsv (--fusions).",
        upstream_url="https://github.com/suhrig/arriba",
    ),
    # --- 8. Allele-Specific MHC RNA & APM Expression ---
    "t1k-rna": ToolSpec(
        name="t1k-rna",
        display_name="T1K RNA (v1.0.10)",
        category="mhc_rna_expression",
        produces=("mhc_alleles", "mhc_allele_status"),
        requires_any=(("rna_fastq_1",), ("rna_ubam",), ("rna_sra_url",), ("rna_bam",)),
        preferred_inputs=("rna_fastq_1", "rna_fastq_2", "rna_ubam"),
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
        requires_any=(("rna_fastq_1",), ("rna_ubam",), ("rna_sra_url",), ("rna_bam",)),
        preferred_inputs=("rna_fastq_1", "rna_ubam", "rna_bam"),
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
        display_name="Trufflepig (bulk RNA composition and purity evidence)",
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
    # --- 11. Single-Cell RNA (10x Illumina & PacBio Kinnex / Long-Read RNA) ---
    "simpleaf": ToolSpec(
        name="simpleaf",
        display_name="simpleaf (COMBINE-lab Rust piscem + alevin-fry 10x scRNA)",
        category="scrna_quant",
        produces=("scrna_counts",),
        provides_slots=("gex_dir", "scrna_counts"),
        requires_any=(("rna_fastq_1", "rna_fastq_2"),),
        preferred_inputs=("rna_fastq_1", "rna_fastq_2"),
        species_support="cross_species",
        default_in_auto=False,
        execution_order=42,
        recommended_ram_gb=8,
        summary="Lightweight Rust piscem + alevin-fry 10x single-cell RNA quantification (~4-8 GB RAM) emitting 10x MEX counts.",
        upstream_url="https://github.com/COMBINE-lab/simpleaf",
    ),
    "starsolo": ToolSpec(
        name="starsolo",
        display_name="STARsolo (10x scRNA alignment + barcoded BAM + MEX counts)",
        category="scrna_quant",
        produces=("scrna_counts", "rna_bam"),
        provides_slots=("gex_dir", "scrna_counts", "scrna_bam", "rna_bam"),
        requires_any=(("rna_fastq_1", "rna_fastq_2"),),
        preferred_inputs=("rna_fastq_1", "rna_fastq_2"),
        species_support="cross_species",
        default_in_auto=False,
        execution_order=42,
        recommended_ram_gb=36,
        summary="10x Genomics STARsolo spliced single-cell alignment producing barcoded BAM + MEX counts (feeds cellsnp-lite & tcrsift).",
        upstream_url="https://github.com/alexdobin/STAR",
    ),
    "cellsnp-lite": ToolSpec(
        name="cellsnp-lite",
        display_name="cellsnp-lite (per-cell somatic mutant allele genotyping)",
        category="scrna_genotyping",
        produces=("scrna_genotypes",),
        provides_slots=("scrna_genotypes",),
        requires_any=(("scrna_bam", "somatic_vcf"), ("rna_bam", "somatic_vcf")),
        preferred_inputs=("scrna_bam", "rna_bam", "somatic_vcf"),
        species_support="cross_species",
        default_in_auto=False,
        execution_order=44,
        recommended_ram_gb=8,
        summary="Fast C pileup genotyping of somatic SNVs/indels per single cell on STARsolo/10x barcoded BAMs.",
        upstream_url="https://github.com/single-cell-genetics/cellsnp-lite",
    ),
    "skera": ToolSpec(
        name="skera",
        display_name="skera (PacBio Kinnex / MAS-Iso-Seq S-read deconcatenation)",
        category="longread_scrna",
        produces=("kinnex_segmented_bam",),
        provides_slots=("kinnex_segmented_bam",),
        requires_any=(("rna_bam",), ("rna_ubam",)),
        preferred_inputs=("rna_bam", "rna_ubam"),
        species_support="cross_species",
        default_in_auto=False,
        execution_order=31,
        recommended_ram_gb=16,
        summary="Splits PacBio Kinnex concatenated HiFi arrays into individual S-reads ahead of lima/isoseq.",
        upstream_url="https://skera.how/",
    ),
    "isoseq": ToolSpec(
        name="isoseq",
        display_name="PacBio Iso-Seq (lima -> tag -> refine -> correct -> groupdedup)",
        category="longread_scrna",
        produces=("rna_bam", "scrna_counts"),
        provides_slots=("isoseq_bam", "rna_bam"),
        requires_any=(("kinnex_segmented_bam",), ("rna_bam",), ("rna_fastq_1",)),
        preferred_inputs=("kinnex_segmented_bam", "rna_bam", "rna_fastq_1"),
        species_support="cross_species",
        default_in_auto=False,
        execution_order=33,
        recommended_ram_gb=80,
        summary="Isolated high-RAM PacBio Kinnex single-cell demux/barcode-correction/dedup + splice:hq genome alignment.",
        upstream_url="https://isoseq.how/",
    ),
    "pbfusion": ToolSpec(
        name="pbfusion",
        display_name="pbfusion (PacBio Rust full-length RNA fusion discovery)",
        category="rna_fusions",
        produces=("fusions",),
        provides_slots=("pbfusion_bed",),
        requires_any=(("isoseq_bam",), ("rna_bam",)),
        preferred_inputs=("isoseq_bam", "rna_bam"),
        species_support="cross_species",
        default_in_auto=False,
        execution_order=36,
        recommended_ram_gb=16,
        summary="Fast Rust splice-snapped full-length gene fusion caller for PacBio Iso-Seq / Kinnex aligned BAMs.",
        upstream_url="https://github.com/PacificBiosciences/pbfusion",
    ),
    "longcallr": ToolSpec(
        name="longcallr",
        display_name="longcallR (Rust long-read RNA variant calling, cis-phasing & ASE)",
        category="longread_rna_ase",
        produces=("longread_rna_ase",),
        provides_slots=("longread_rna_ase",),
        requires_any=(("isoseq_bam",), ("rna_bam",)),
        preferred_inputs=("isoseq_bam", "rna_bam"),
        species_support="cross_species",
        default_in_auto=False,
        execution_order=43,
        recommended_ram_gb=16,
        summary="Rust long-read RNA SNP calling, haplotype cis-phasing, and allele-specific expression (ASE) on PacBio/ONT RNA BAMs.",
        upstream_url="https://github.com/huangnengCSU/longcallR",
    ),
    # --- 12. 10x V(D)J + GEX TIL / T-Cell Repertoire -> tcrsift ---
    "cellranger-vdj": ToolSpec(
        name="cellranger-vdj",
        display_name="Cell Ranger V(D)J (10x 5' TCR repertoire assembly)",
        category="til_vdj",
        produces=("vdj_contigs",),
        provides_slots=("vdj_dir",),
        requires_any=(("vdj_fastq_1",),),
        preferred_inputs=("vdj_fastq_1", "vdj_fastq_2"),
        species_support="cross_species",
        default_in_auto=False,
        execution_order=44,
        recommended_ram_gb=32,
        summary="10x Genomics Cell Ranger V(D)J TCR contig assembly emitting filtered_contig_annotations.csv for tcrsift.",
        upstream_url="https://www.10xgenomics.com/support/software/cell-ranger",
    ),
    "trust4": ToolSpec(
        name="trust4",
        display_name="TRUST4 (open-source 10x barcode-aware TCR V(D)J assembly)",
        category="til_vdj",
        produces=("vdj_contigs",),
        provides_slots=("vdj_dir",),
        requires_any=(("vdj_fastq_1",), ("rna_fastq_1",), ("rna_bam",)),
        preferred_inputs=("vdj_fastq_1", "vdj_fastq_2", "rna_fastq_1", "rna_fastq_2", "rna_bam"),
        species_support="cross_species",
        default_in_auto=False,
        execution_order=44,
        recommended_ram_gb=16,
        summary="Open-source single-cell TCR V(D)J repertoire assembler emitting 10x-compatible contig annotations for tcrsift.",
        upstream_url="https://github.com/liulab-dfci/TRUST4",
    ),
    "tcrsift": ToolSpec(
        name="tcrsift",
        display_name="tcrsift (pirl-unc TIL / T-cell candidate TCR prioritization & assembly)",
        category="til_tcr_prioritization",
        produces=("tcrsift_candidates",),
        provides_slots=("tcrsift_candidates",),
        requires_any=(("vdj_dir", "gex_dir"), ("vdj_dir",)),
        preferred_inputs=("vdj_dir", "gex_dir"),
        species_support="cross_species",
        default_in_auto=False,
        execution_order=49,
        recommended_ram_gb=8,
        summary="Prioritizes tumor-reactive TIL/T-cell clones from paired 10x V(D)J + GEX (or VDJ-only) and assembles full-length TCR sequences.",
        upstream_url="https://github.com/pirl-unc/tcrsift",
    ),
}


PRESETS: dict[str, PresetSpec] = {
    "auto": PresetSpec(
        name="auto",
        summary=(
            "Smart C++/Rust/GPU default (zero R/Perl/Java): lightweight remote-sliceable MHC + RNA prep "
            "(t1k-dna, mhc-baf, t1k-rna, piscem) for remote BAM/CRAM URIs, openvax-gpu when GPU is requested, "
            "openvax-longread for long reads, or full CPU openvax workflow for raw short-read DNA FASTQs."
        ),
        tools=(),
        recommended_ram_gb=16,
    ),
    "mhc-rna": PresetSpec(
        name="mhc-rna",
        summary="Lightweight C++/Rust MHC typing/BAF + RNA ASE + linear TPM (t1k-dna, mhc-baf, t1k-rna, piscem); slices remote BAM/CRAM.",
        tools=("t1k-dna", "mhc-baf", "t1k-rna", "piscem"),
        recommended_ram_gb=8,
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
            "Full modern C++/Rust Magnetar short-read pipeline (zero R/Perl/Java): minibwa (if FASTQ) + "
            "Strelka2 paired SNVs/indels (auto-falls back to DeepSomatic if tumor-only) + bcftools germline + "
            "Manta somatic SVs + STAR chimeric RNA + Arriba fusions + T1K DNA/RNA + mhc-baf + piscem linear TPM."
        ),
        tools=(
            "minibwa",
            "strelka2",
            "bcftools-germline",
            "manta",
            "t1k-dna",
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
            "Opt-in clinical short-read pipeline adding Hartwig AMBER+COBALT+PURPLE DNA purity/CN "
            "(wiring CN into LILAC) and Trufflepig bulk RNA context & purity evidence."
        ),
        tools=(
            "minibwa",
            "strelka2",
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
            "Long-read (ONT/PacBio) C++/Rust/GPU somatic + RNA workflow (zero R/Perl/Java): minimap2 (if FASTQ) + "
            "DeepSomatic SNVs/indels + bcftools germline + HiPhase phasing + Severus breakpoint-graph somatic SVs + "
            "T1K DNA/RNA + mhc-baf + pbfusion + oarfish coverage-aware long-read RNA TPM."
        ),
        tools=(
            "minimap2",
            "deepsomatic",
            "bcftools-germline",
            "hiphase",
            "severus",
            "t1k-dna",
            "mhc-baf",
            "pbfusion",
            "t1k-rna",
            "oarfish",
        ),
        recommended_ram_gb=32,
    ),
    "openvax-bwa": PresetSpec(
        name="openvax-bwa",
        summary=(
            "Short-read C++/Rust preset using bwa-mem2 (instead of minibwa) + Strelka2 + bcftools germline + "
            "Manta SVs + T1K DNA/RNA + mhc-baf + STAR + Arriba + piscem."
        ),
        tools=(
            "bwa-mem2",
            "strelka2",
            "bcftools-germline",
            "manta",
            "t1k-dna",
            "mhc-baf",
            "star",
            "arriba",
            "t1k-rna",
            "piscem",
        ),
        recommended_ram_gb=36,
    ),
    "openvax-gpu": PresetSpec(
        name="openvax-gpu",
        summary=(
            "GPU-accelerated short-read C++/Rust/CUDA workflow (zero R/Perl/Java): Clara Parabricks alignment "
            "+ DeepSomatic SNVs/indels + bcftools germline + Manta SVs + T1K DNA/RNA + mhc-baf + STAR + Arriba "
            "+ piscem + Trufflepig."
        ),
        tools=(
            "parabricks",
            "deepsomatic",
            "bcftools-germline",
            "manta",
            "t1k-dna",
            "mhc-baf",
            "star",
            "arriba",
            "t1k-rna",
            "piscem",
            "trufflepig",
        ),
        recommended_ram_gb=36,
    ),
    "scrna-10x": PresetSpec(
        name="scrna-10x",
        summary="Illumina 10x single-cell RNA quantification via lightweight Rust simpleaf (piscem + alevin-fry, ~4-8 GB RAM).",
        tools=("simpleaf",),
        recommended_ram_gb=8,
    ),
    "scrna-10x-genotype": PresetSpec(
        name="scrna-10x-genotype",
        summary="Illumina 10x scRNA alignment (STARsolo) + per-cell somatic mutant allele genotyping (cellsnp-lite).",
        tools=("starsolo", "cellsnp-lite"),
        recommended_ram_gb=36,
    ),
    "scrna-kinnex": PresetSpec(
        name="scrna-kinnex",
        summary="PacBio Kinnex / MAS-Iso-Seq full-length scRNA: skera -> lima/isoseq (80G isolated) -> pbfusion + oarfish + longcallR.",
        tools=("skera", "isoseq", "pbfusion", "oarfish", "longcallr"),
        recommended_ram_gb=80,
    ),
    "til-tcr": PresetSpec(
        name="til-tcr",
        summary="10x V(D)J + GEX TIL / T-cell single-cell repertoire pipeline (simpleaf GEX + TRUST4/Cell Ranger VDJ -> tcrsift prioritization & assembly).",
        tools=("simpleaf", "trust4", "tcrsift"),
        recommended_ram_gb=16,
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
