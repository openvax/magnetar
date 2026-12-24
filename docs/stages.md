# Stage & Tool Reference

Every step in Magnetar's default fast pipeline is an instantiatable, typed Python class in `magnetar.stages` with explicit hardware, streaming, CRAM, methylation, and citation metadata.

## Quick Property Matrix

| Stage Class | Tool | Category | Lang / Engine | GPU Speedup | Streaming | CRAM | 5mC Tags | Typical Runtime | Links |
|---|---|---|---|---|---|---|---|---|---|
| `PreflightStage` | `magnetar-preflight` | qc | Python stdlib | CPU | `stream_fifo` | Yes | Yes | ~5-15 sec | [repo](https://github.com/openvax/magnetar) |
| `AlignShortReads` | `parabricks` | align | CUDA/C++ | 10-25x on L4/A100/H100 | `local_nvme` | Yes | — | ~10-20 min (GPU) / ~3-5 h (CPU) | [paper](https://docs.nvidia.com/clara/parabricks/latest/index.html) |
| `AlignLongReads` | `minimap2` | align | C/SIMD | CPU | `stream_fifo` | Yes | Yes | ~8-15 min (35x HiFi, /dev/shm .mmi) | [paper](https://doi.org/10.1093/bioinformatics/bty191) |
| `LongReadQC` | `cramino` | qc | Rust | CPU | `local_nvme` | Yes | — | ~10-25 sec | [paper](https://doi.org/10.1093/bioinformatics/btad311) |
| `CallGermlineDeepVariant` | `deepvariant` | germline | C++/TF-GPU | 15-30x (multi-GPU sharded call_variants) | `local_nvme` | Yes | — | ~10-18 min (GPU) / ~6-12 h (CPU) | [repo](https://github.com/google/deepvariant) · [paper](https://doi.org/10.1038/nbt.4235) |
| `CallSomaticDeepSomatic` | `deepsomatic` | somatic_snv | C++/TF-GPU | 15-30x (multi-GPU sharded call_variants) | `local_nvme` | Yes | — | ~12-20 min (GPU) / ~10-24 h (CPU) | [paper](https://doi.org/10.1101/2024.08.16.608331) |
| `CallSomaticClairS` | `clairs` | somatic_snv | Python/PyTorch-GPU | 8-15x on L4/T4/A100 | `local_nvme` | Yes | — | ~25-45 min (GPU) | [paper](https://doi.org/10.1038/s41467-025-64547-z) |
| `CallSomaticMutect2` | `mutect2` | somatic_snv | Java / CUDA | 25-50x via Parabricks mutectcaller | `local_nvme` | Yes | — | ~20-40 min (GPU) / ~1.5-3 h (24-chr scatter) | [paper](https://doi.org/10.1101/861054) |
| `PhaseAndHaplotagHiPhase` | `hiphase` | phasing | Rust | CPU | `local_nvme` | BAM | Yes | ~4-8 min (35x HiFi) | [paper](https://doi.org/10.1093/bioinformatics/btae042) |
| `CallSomaticSVSeverus` | `severus` | somatic_sv | Python/Cython | CPU | `local_nvme` | Yes | — | ~5-12 min (35x HiFi) | [paper](https://doi.org/10.1038/s41587-025-02618-8) |
| `CallSomaticSVManta` | `manta` | somatic_sv | C++ | CPU | `local_nvme` | BAM | — | ~30-60 min (WGS) / ~5 min (WES) | [paper](https://doi.org/10.1093/bioinformatics/btv710) |
| `PersonalNormalAssembly` | `hifiasm+minisv` | somatic_sv | C/C++ | CPU | `local_nvme` | BAM | — | ~2-4 h (opt-in --hifiasm-minisv) | [repo](https://github.com/lh3/minisv) · [paper](https://doi.org/10.1101/2024.08.28.610150) |
| `CopyNumberPurityPurple` | `purple` | cn_purity | Java | CPU | `local_nvme` | Yes | — | ~25-45 min (WGS) | [paper](https://doi.org/10.1038/s41586-019-1689-y) |
| `ClonalDeconvParakeet` | `parakeet_clonality` | clonality | Python/Parakeet-GPU | 10-50x via Parakeet CUDA/Metal/OpenMP | `in_memory` | Yes | — | ~1-5 sec (5k-50k SNVs) | [repo](https://github.com/openvax/magnetar) |
| `UnifiedTumorProfileStage` | `parakeet_profiler` | tumor_profile | Python/Parakeet-GPU | 10-50x via Parakeet CUDA/Metal/OpenMP | `local_nvme` | Yes | — | ~5-20 sec (WGS) | [repo](https://github.com/openvax/magnetar) |
| `MethylationModkit` | `modkit` | methylation | Rust | CPU | `local_nvme` | Yes | Yes | ~15-30 sec (MHC/APM panel) | [paper](https://github.com/nanoporetech/modkit) |
| `AlignBulkShortRNA` | `parabricks` | rna_align | CUDA / C++ | 5-10x with Parabricks rna_fq2bam (--gpusort --gpuwrite) | `stream_tee` | Yes | — | ~15-30 min (CPU) / ~4-8 min (GPU) | [paper](https://doi.org/10.1093/bioinformatics/bts635) |
| `QuantShortRNA` | `piscem` | rna_quant | Rust | CPU | `stream_fifo` | Yes | — | ~2-5 min | [paper](https://doi.org/10.1093/bioinformatics/btad533) |
| `AlignAndQuantLongRNA` | `minimap2+oarfish` | rna_align | C/SIMD + Rust | CPU | `stream_tee` | Yes | — | ~3-6 min (13 GB Kinnex FLNC) | [paper](https://doi.org/10.1038/s41592-025-02776-2) |
| `DetectFusionsArriba` | `arriba` | fusions | C++ | CPU | `local_nvme` | BAM | — | ~2-5 min | [paper](https://doi.org/10.1101/gr.257246.119) |
| `DetectFusionsPbfusion` | `pbfusion` | fusions | Rust | CPU | `local_nvme` | BAM | — | ~1-3 min | [paper](https://github.com/PacificBiosciences/pbfusion) |
| `QuantSingleCellShortRNA` | `simpleaf` | scrna | Rust | CPU | `stream_fifo` | Yes | — | ~5-15 min | [paper](https://doi.org/10.1093/bioinformatics/btad614) |
| `ProcessSingleCellLongRNA` | `isoseq+oarfish+longcallr` | scrna | C++ / Rust | CPU | `local_nvme` | BAM | — | ~1-4 h (isolated high-RAM step) | [repo](https://github.com/PacificBiosciences/IsoSeq) · [paper](https://doi.org/10.1038/s41587-023-01815-7) |
| `RepertoireTcrSift` | `tcrsift` | vdj_tcr | C++ / Python | CPU | `local_nvme` | Yes | — | ~15-30 min | [paper](https://github.com/pirl-unc/tcrsift) |
| `TypeHLALilac` | `lilac` | hla | Java | CPU | `stream_fifo` | BAM | — | ~3-8 min (MHC slice) | [paper](https://doi.org/10.1038/s41588-023-01367-1) |
| `TypeHLAT1K` | `t1k` | hla | C++ | CPU | `stream_fifo` | Yes | — | ~2-5 min | [paper](https://doi.org/10.1101/gr.277585.122) |
| `ReconcileConsensus` | `magnetar-consensus` | consensus | Python stdlib | CPU | `in_memory` | Yes | — | ~2-10 sec | [repo](https://github.com/openvax/magnetar) |
| `HolisticSleuth` | `magnetar-sleuth+pirlygenes` | qc_sleuth | Python + pirlygenes | CPU | `in_memory` | Yes | — | ~1-5 sec | [repo](https://github.com/pirl-unc/pirlygenes) · [paper](https://github.com/pirl-unc/trufflepig) |
| `RunOpenVax` | `vaxrank+isovar+topiary` | openvax | Python + PyTorch-GPU | 5-15x on MHCflurry PyTorch CUDA | `local_nvme` | Yes | — | ~2-6 min (GPU) | [repo](https://github.com/openvax/vaxrank) · [paper](https://doi.org/10.1007/978-1-0716-0327-7_18) |
| `StreamPublishArtifacts` | `magnetar-publish` | publish | Python stdlib | CPU | `stream_fifo` | Yes | — | Continuous background (~30s cadence) | [repo](https://github.com/openvax/magnetar) |

## Image defaults

The registry supplies workflow defaults. Some images are specific to typed stages. Rows match exact tool names, so a composite stage can have its own row. A dash means there is no matching entry. Base images such as `ubuntu:22.04` specify the OS only. See [tool versions and compatibility](compatibility.md) before interpreting a tag as evidence of support.

| Tool | Target version | Registry image | Typed stage image |
|---|---|---|---|
| `amber` | 4.0.1 | `quay.io/biocontainers/hmftools-amber:4.0.1--hdfd78af_0` | — |
| `arcashla` | 0.6.0 | `ajslee/arcashla:0.6.0` | — |
| `arriba` | 2.4.0 | `ajslee/arriba:2.4.0` | Same |
| `assemble` | — | `python:3.12-slim` | — |
| `bcftools-germline` | — | `ajslee/samtools:1.18` | — |
| `bwa-mem2` | 2.3 | `ajslee/bwamem2:2.3` | — |
| `cellranger-vdj` | 8.0.1 | `cumulusprod/cellranger:8.0.1` | — |
| `cellsnp-lite` | 1.2.3 | `quay.io/biocontainers/cellsnp-lite:1.2.3--h919a2d8_2` | — |
| `chopper` | — | `ubuntu:22.04` | — |
| `clairs` | 0.3.0 | `hkubal/clairs:v0.3.0` | Same |
| `cobalt` | 1.16 | `quay.io/biocontainers/hmftools-cobalt:1.16--hdfd78af_0` | — |
| `cramino` | — | `ubuntu:22.04` | Same |
| `deepsomatic` | 1.9.0 | `google/deepsomatic:1.9.0` | Same |
| `deepvariant` | 1.8.0 | — | `google/deepvariant:1.8.0-gpu` |
| `delly` | 1.2.6 | `ajslee/delly2:1.2.6` | — |
| `hifiasm` | 0.25.0-r726 | `ajslee/hifiasm:0.25.0-r726` | — |
| `hifiasm+minisv` | — | — | `ajslee/hifiasm:0.25.0-r726` |
| `hiphase` | 1.6.0 | `ajslee/hiphase:1.6.0` | Same |
| `isoseq` | 4.0.0 | `ajslee/isoseq:4.0.0` | — |
| `isoseq+oarfish+longcallr` | — | — | `ajslee/isoseq:4.0.0` |
| `kallisto` | 0.51.1 | `ajslee/kallisto:0.51.1` | — |
| `lilac` | 2.0.1 | `quay.io/biocontainers/hmftools-lilac:2.0.1--hdfd78af_0` | Same |
| `longcallr` | 2.0.0 | `ajslee/longcallr:2.0.0` | — |
| `longphase` | 2.0.1 | `ajslee/longphase:2.0.1` | — |
| `magnetar-consensus` | — | — | `python:3.12-slim` |
| `magnetar-preflight` | — | — | `python:3.12-slim` |
| `magnetar-publish` | — | — | `python:3.12-slim` |
| `magnetar-sleuth+pirlygenes` | — | — | `python:3.12-slim` |
| `manta` | 1.6.0 | `ajslee/manta:1.6.0` | Same |
| `mhc-baf` | — | `ubuntu:22.04` | — |
| `minibwa` | — | `ubuntu:22.04` | — |
| `minimap2` | 2.31 | `ajslee/minimap2:2.31` | Same |
| `minimap2+oarfish` | — | — | `ajslee/oarfish:0.6.2` |
| `minisv` | — | `ubuntu:22.04` | — |
| `modkit` | — | `ubuntu:22.04` | Same |
| `mutect2` | 4.4.0.0 | `ajslee/gatk4:4.4.0.0` | Same |
| `nanomonsv` | 0.8.0 | `friend1ws/nanomonsv:v0.8.0` | — |
| `oarfish` | 0.6.2 | `ajslee/oarfish:0.6.2` | — |
| `parabricks` | 4.8.0-1 | `nvcr.io/nvidia/clara/clara-parabricks:4.8.0-1` | Same |
| `parakeet_clonality` | — | `python:3.12-slim` | Same |
| `parakeet_profiler` | — | `python:3.12-slim` | Same |
| `pbfusion` | 0.5.1 | `ajslee/pbfusion:0.5.1` | Same |
| `pbstarphase` | — | `ubuntu:22.04` | — |
| `piscem` | — | `ubuntu:22.04` | Same |
| `purple` | 4.0.2 | `quay.io/biocontainers/hmftools-purple:4.0.2--hdfd78af_0` | Same |
| `pyclone_vi` | 0.1.6 | `quay.io/biocontainers/pyclone-vi:0.1.6--pyhdfd78af_0` | — |
| `salmon` | 1.10.3 | `ajslee/salmon:1.10.3` | — |
| `samtools` | 1.18 | `ajslee/samtools:1.18` | — |
| `savana` | 1.3.8 | `ajslee/savana:1.3.8` | — |
| `severus` | 1.1 | `ajslee/severus:1.1` | Same |
| `simpleaf` | 0.17.3 | `quay.io/biocontainers/simpleaf:0.17.3--ha6fb395_0` | Same |
| `skera` | 1.4.0 | `quay.io/biocontainers/pbskera:1.4.0--h9ee0642_0` | — |
| `sniffles2` | 2.3.3 | `ajslee/sniffles2:2.3.3` | — |
| `star` | 2.7.11b | `ajslee/star:2.7.11b` | — |
| `starsolo` | 2.7.11b | `ajslee/star:2.7.11b` | — |
| `strelka2` | 2.9.10 | `ajslee/strelka2:2.9.10` | — |
| `t1k` | 1.0.5 | — | `quay.io/biocontainers/t1k:1.0.5--h43eeafb_0` |
| `t1k-dna` | — | `ubuntu:22.04` | — |
| `t1k-rna` | — | `ubuntu:22.04` | — |
| `tcrsift` | — | `python:3.12-slim` | Same |
| `trgt` | 4.0.0 | `ajslee/trgt:4.0.0` | — |
| `trufflepig` | — | `python:3.12-slim` | — |
| `trust4` | 1.1.5 | `quay.io/biocontainers/trust4:1.1.5--h5ca1c30_0` | — |
| `vaxrank+isovar+topiary` | — | — | `ghcr.io/openvax/vaxrank:latest` |

## Detailed Stage Specifications

### `PreflightStage` (`preflight`)

Verify remote/local file presence, BGZF EOF, BAM/CRAM headers, GRCh38/GRCh37 build match, R1/R2 lockstep, and MM/ML tags before compute.

- **Tool / Container**: `magnetar-preflight` (`python:3.12-slim`)
- **Modalities**: `all`
- **Compute defaults**: `2 vCPU`, `2 GB RAM` (CPU-only)
- **I/O properties**: streaming=`stream_fifo`, CRAM-native=`True`, preserves 5mC MM/ML=`True`
- **Consumes**: `manifest` -> **Produces**: `qc/preflight.json, manifest.resolved.yaml`

### `AlignShortReads` (`align_short_dna`)

Align paired-end Illumina tumor/normal DNA via Clara Parabricks GPU fq2bam (~8-15 min) or streaming CPU bwa-mem2/minibwa.

- **Tool / Container**: `parabricks` (`nvcr.io/nvidia/clara/clara-parabricks:4.8.0-1`)
- **Modalities**: `illumina_wgs, illumina_wes`
- **Compute defaults**: `16 vCPU`, `32 GB RAM`, GPU >= `16 GB VRAM` (10-25x on L4/A100/H100)
- **I/O properties**: streaming=`local_nvme`, CRAM-native=`True`, preserves 5mC MM/ML=`False`
- **Consumes**: `dna_fastq_or_ubam, reference_fasta` -> **Produces**: `align/{sample}.dna.cram`

### `AlignLongReads` (`align_long_dna`)

Stream PacBio HiFi or ONT FASTQ/uBAM from cloud directly through minimap2 (-y -K 2G against /dev/shm .mmi) + fast -l 1 sort, preserving MM/ML methylation tags.

- **Tool / Container**: `minimap2` (`ajslee/minimap2:2.31`)
- **Modalities**: `pacbio_hifi_wgs, ont_wgs`
- **Compute defaults**: `24 vCPU`, `48 GB RAM` (CPU-only)
- **I/O properties**: streaming=`stream_fifo`, CRAM-native=`True`, preserves 5mC MM/ML=`True`
- **Consumes**: `long_read_fastq_or_ubam, reference_mmi_shm` -> **Produces**: `align/{sample}.long.bam`

### `LongReadQC` (`long_read_qc`)

Instant Rust BAM/CRAM QC reporting yield, read-length N50, and mapping identity in seconds.

- **Tool / Container**: `cramino` (`ubuntu:22.04`)
- **Modalities**: `pacbio_hifi_wgs, ont_wgs, pacbio_kinnex_rna, ont_rna`
- **Compute defaults**: `8 vCPU`, `4 GB RAM` (CPU-only)
- **I/O properties**: streaming=`local_nvme`, CRAM-native=`True`, preserves 5mC MM/ML=`False`
- **Consumes**: `aligned_bam_or_cram` -> **Produces**: `qc/{sample}.cramino.txt`

### `CallGermlineDeepVariant` (`germline_deepvariant`)

Call matched-normal germline SNVs/indels with DeepVariant 1.8 (multi-GPU sharded call_variants) for phasing, sample-swap verification, and Isovar cis-phasing.

- **Tool / Container**: `deepvariant` (`google/deepvariant:1.8.0-gpu`)
- **Modalities**: `illumina_wgs, illumina_wes, pacbio_hifi_wgs, ont_wgs`
- **Compute defaults**: `32 vCPU`, `64 GB RAM`, GPU >= `16 GB VRAM` (15-30x (multi-GPU sharded call_variants))
- **I/O properties**: streaming=`local_nvme`, CRAM-native=`True`, preserves 5mC MM/ML=`False`
- **Consumes**: `normal_dna_bam_or_cram, reference_fasta` -> **Produces**: `variants/{normal}.germline.vcf.gz`

### `CallSomaticDeepSomatic` (`somatic_deepsomatic`)

Unified CNN somatic SNV/indel caller for Illumina WES/WGS, PacBio HiFi, and ONT with multi-GPU sharded inference and primary-chromosome focus.

- **Tool / Container**: `deepsomatic` (`google/deepsomatic:1.9.0`)
- **Modalities**: `illumina_wgs, illumina_wes, pacbio_hifi_wgs, ont_wgs`
- **Compute defaults**: `32 vCPU`, `64 GB RAM`, GPU >= `16 GB VRAM` (15-30x (multi-GPU sharded call_variants))
- **I/O properties**: streaming=`local_nvme`, CRAM-native=`True`, preserves 5mC MM/ML=`False`
- **Consumes**: `tumor_dna_bam_or_cram, normal_dna_bam_or_cram, reference_fasta` -> **Produces**: `variants/{sample}.deepsomatic.pass.vcf.gz`

### `CallSomaticClairS` (`somatic_clairs`)

Fast neural pileup + full-alignment somatic SNV/indel caller tuned for ONT R10.4.1 Dorado SUP and PacBio HiFi.

- **Tool / Container**: `clairs` (`hkubal/clairs:v0.3.0`)
- **Modalities**: `ont_wgs, pacbio_hifi_wgs`
- **Compute defaults**: `16 vCPU`, `32 GB RAM`, GPU >= `16 GB VRAM` (8-15x on L4/T4/A100)
- **I/O properties**: streaming=`local_nvme`, CRAM-native=`True`, preserves 5mC MM/ML=`False`
- **Consumes**: `tumor_dna_bam_or_cram, normal_dna_bam_or_cram, reference_fasta` -> **Produces**: `variants/{sample}.clairs.vcf.gz`

### `CallSomaticMutect2` (`somatic_mutect2`)

Haplotype-reassembling somatic SNV/indel caller; scattered by chromosome on CPU or accelerated via Parabricks mutectcaller on GPU.

- **Tool / Container**: `mutect2` (`ajslee/gatk4:4.4.0.0`)
- **Modalities**: `illumina_wgs, illumina_wes`
- **Compute defaults**: `4 vCPU`, `16 GB RAM`, GPU >= `16 GB VRAM` (25-50x via Parabricks mutectcaller)
- **I/O properties**: streaming=`local_nvme`, CRAM-native=`True`, preserves 5mC MM/ML=`False`
- **Consumes**: `tumor_dna_bam_or_cram, normal_dna_bam_or_cram, reference_fasta` -> **Produces**: `variants/{sample}.mutect2.vcf.gz`

### `PhaseAndHaplotagHiPhase` (`phase_hiphase`)

Rust read-backed germline phasing and tumor/normal BAM haplotagging (HP/PS tags) for haplotype-resolved SV calling and cis-phasing.

- **Tool / Container**: `hiphase` (`ajslee/hiphase:1.6.0`)
- **Modalities**: `pacbio_hifi_wgs, ont_wgs`
- **Compute defaults**: `32 vCPU`, `32 GB RAM` (CPU-only)
- **I/O properties**: streaming=`local_nvme`, CRAM-native=`False`, preserves 5mC MM/ML=`True`
- **Consumes**: `germline_vcf, tumor_dna_bam, normal_dna_bam, reference_fasta` -> **Produces**: `variants/{normal}.germline.phased.vcf.gz, align/{sample}.haplotagged.bam`

### `CallSomaticSVSeverus` (`somatic_sv_severus`)

Breakpoint-graph somatic structural variant caller (DEL/DUP/INV/INS/BND) on haplotagged PacBio HiFi or ONT tumor/normal BAMs.

- **Tool / Container**: `severus` (`ajslee/severus:1.1`)
- **Modalities**: `pacbio_hifi_wgs, ont_wgs`
- **Compute defaults**: `32 vCPU`, `32 GB RAM` (CPU-only)
- **I/O properties**: streaming=`local_nvme`, CRAM-native=`True`, preserves 5mC MM/ML=`False`
- **Consumes**: `tumor_haplotagged_bam, normal_haplotagged_bam, phased_germline_vcf` -> **Produces**: `variants/{sample}.severus.somatic_sv.vcf.gz`

### `CallSomaticSVManta` (`somatic_sv_manta`)

Fast paired-end/split-read somatic SV caller for Illumina WGS/WES; outputs wire directly into Arriba -d and Vaxrank/Isovar.

- **Tool / Container**: `manta` (`ajslee/manta:1.6.0`)
- **Modalities**: `illumina_wgs, illumina_wes`
- **Compute defaults**: `16 vCPU`, `16 GB RAM` (CPU-only)
- **I/O properties**: streaming=`local_nvme`, CRAM-native=`False`, preserves 5mC MM/ML=`False`
- **Consumes**: `tumor_dna_bam, normal_dna_bam, reference_fasta` -> **Produces**: `variants/{sample}.manta.somatic_sv.vcf.gz`

### `PersonalNormalAssembly` (`personal_normal_minisv`)

De novo diploid assembly of matched normal with hifiasm + lh3/minisv joint evaluation against GRCh38 and personal normal contigs to eliminate germline VNTR/polymorphic SV false positives.

- **Tool / Container**: `hifiasm+minisv` (`ajslee/hifiasm:0.25.0-r726`)
- **Modalities**: `pacbio_hifi_wgs, ont_wgs`
- **Compute defaults**: `48 vCPU`, `128 GB RAM` (CPU-only)
- **I/O properties**: streaming=`local_nvme`, CRAM-native=`False`, preserves 5mC MM/ML=`False`
- **Consumes**: `normal_long_reads, tumor_long_reads, reference_fasta` -> **Produces**: `variants/{sample}.minisv.somatic_sv.vcf.gz`

### `CopyNumberPurityPurple` (`cn_purity_purple`)

Specimen-scoped Hartwig AMBER, COBALT (concurrent under one budget) and PURPLE purity, ploidy, QC, segment, gene and variant copy-number profiling feeding LILAC and purity_evidence.v1.

- **Tool / Container**: `purple` (`quay.io/biocontainers/hmftools-purple:4.0.2--hdfd78af_0`)
- **Modalities**: `illumina_wgs, pacbio_hifi_wgs, ont_wgs`
- **Compute defaults**: `16 vCPU`, `32 GB RAM` (CPU-only)
- **I/O properties**: streaming=`local_nvme`, CRAM-native=`True`, preserves 5mC MM/ML=`False`
- **Consumes**: `tumor_dna_bam, normal_dna_bam, somatic_vcf, sv_vcf` -> **Produces**: `purity/{sample}.purple.purity.tsv, purity/{sample}.purple.purity.range.tsv, purity/{sample}.purple.qc, purity/{sample}.purple.cnv.somatic.tsv, purity/{sample}.purple.cnv.gene.tsv`

### `ClonalDeconvParakeet` (`clonality_parakeet`)

Multi-sample nuclear-SNV genotype-state variational clonal deconvolution accelerated on CUDA/Metal GPUs or OpenMP CPU cores via Parakeet (~1s for 5k WGS SNVs), emitting Vaxrank --clonality-input tables.

- **Tool / Container**: `parakeet_clonality` (`python:3.12-slim`)
- **Modalities**: `illumina_wgs, illumina_wes, pacbio_hifi_wgs, ont_wgs`
- **Compute defaults**: `8 vCPU`, `8 GB RAM`, GPU >= `4 GB VRAM` (10-50x via Parakeet CUDA/Metal/OpenMP)
- **I/O properties**: streaming=`in_memory`, CRAM-native=`True`, preserves 5mC MM/ML=`False`
- **Consumes**: `somatic_vcf, tumor_dna_bam, cn_segments, purity_evidence` -> **Produces**: `clonality/{sample}.parakeet_clonality.results.tsv, clonality/{sample}.vaxrank_clonality.tsv`

### `UnifiedTumorProfileStage` (`unified_tumor_profile`)

Jointly infers genome-wide allele-specific CN, purity/ploidy, LOH, HLA typing/somatic variants/DNA-LOH/RNA-ASE, and variational clonal clusters in one zero-R/Perl/Java Parakeet pass (~5-20s).

- **Tool / Container**: `parakeet_profiler` (`python:3.12-slim`)
- **Modalities**: `illumina_wgs, illumina_wes, pacbio_hifi_wgs, ont_wgs`
- **Compute defaults**: `8 vCPU`, `8 GB RAM`, GPU >= `4 GB VRAM` (10-50x via Parakeet CUDA/Metal/OpenMP)
- **I/O properties**: streaming=`local_nvme`, CRAM-native=`True`, preserves 5mC MM/ML=`False`
- **Consumes**: `tumor_dna_bam, normal_dna_bam, phased_germline_vcf, somatic_vcf, rna_bam, gene_expression_tsv` -> **Produces**: `tumor_profile/{sample}.cn_segments.tsv, tumor_profile/{sample}.loh_regions.bed, tumor_profile/{sample}.purity_evidence.json, tumor_profile/{sample}.mhc_allele_status.json, tumor_profile/{sample}.parakeet_clonality.results.tsv, tumor_profile/{sample}.tumor_profile.json`

### `MethylationModkit` (`methylation_modkit`)

Compute CpG 5mC methylation across chr6 MHC-I/II and APM loci (B2M, NLRC5, CIITA, TAP1/2, JAK1/2) directly from preserved HiFi/ONT MM/ML tags to detect epigenetic immune escape.

- **Tool / Container**: `modkit` (`ubuntu:22.04`)
- **Modalities**: `pacbio_hifi_wgs, ont_wgs`
- **Compute defaults**: `8 vCPU`, `8 GB RAM` (CPU-only)
- **I/O properties**: streaming=`local_nvme`, CRAM-native=`True`, preserves 5mC MM/ML=`True`
- **Consumes**: `tumor_haplotagged_bam, reference_fasta` -> **Produces**: `methylation/{sample}.mhc_apm.5mc.bed`

### `AlignBulkShortRNA` (`align_short_rna`)

Chimeric splice-aware alignment for Illumina bulk RNA via Parabricks GPU rna_fq2bam (2-pass CUDA STAR + GPU sort/write) by default on GPU, falling back to CPU STAR 2-pass (Pass-1 FIFO tee-cached to NVMe).

- **Tool / Container**: `parabricks` (`nvcr.io/nvidia/clara/clara-parabricks:4.8.0-1`)
- **Modalities**: `illumina_bulk_rna`
- **Compute defaults**: `16 vCPU`, `40 GB RAM`, GPU >= `24 GB VRAM` (5-10x with Parabricks rna_fq2bam (--gpusort --gpuwrite))
- **I/O properties**: streaming=`stream_tee`, CRAM-native=`True`, preserves 5mC MM/ML=`False`
- **Consumes**: `rna_fastqs, star_index` -> **Produces**: `align/{sample}.rna.bam`

### `QuantShortRNA` (`quant_short_rna`)

Rust streaming transcript quantification rolled up to PAR_Y-safe linear GENCODE gene TPM for pirlygenes sleuth and Vaxrank.

- **Tool / Container**: `piscem` (`ubuntu:22.04`)
- **Modalities**: `illumina_bulk_rna`
- **Compute defaults**: `8 vCPU`, `8 GB RAM` (CPU-only)
- **I/O properties**: streaming=`stream_fifo`, CRAM-native=`True`, preserves 5mC MM/ML=`False`
- **Consumes**: `rna_fastqs, piscem_index` -> **Produces**: `expression/gene_expression.tsv`

### `AlignAndQuantLongRNA` (`align_quant_long_rna`)

One GCS stream simultaneously aligns spliced full-length RNA to GRCh38 (minimap2 -ax splice:hq) and GENCODE transcripts for Rust oarfish coverage-aware EM gene TPM.

- **Tool / Container**: `minimap2+oarfish` (`ajslee/oarfish:0.6.2`)
- **Modalities**: `pacbio_kinnex_rna, ont_rna`
- **Compute defaults**: `12 vCPU`, `24 GB RAM` (CPU-only)
- **I/O properties**: streaming=`stream_tee`, CRAM-native=`True`, preserves 5mC MM/ML=`False`
- **Consumes**: `long_rna_reads, splice_mmi_shm, transcripts_fa_shm` -> **Produces**: `align/{sample}.kinnex_rna.bam, expression/gene_expression.tsv`

### `DetectFusionsArriba` (`fusions_arriba`)

High-sensitivity clinical RNA fusion caller leveraging chimeric STAR alignments and matched DNA SV breakpoints (-d).

- **Tool / Container**: `arriba` (`ajslee/arriba:2.4.0`)
- **Modalities**: `illumina_bulk_rna`
- **Compute defaults**: `4 vCPU`, `8 GB RAM` (CPU-only)
- **I/O properties**: streaming=`local_nvme`, CRAM-native=`False`, preserves 5mC MM/ML=`False`
- **Consumes**: `rna_bam, sv_vcf, reference_fasta, annotation_gtf` -> **Produces**: `fusions/fusions.tsv`

### `DetectFusionsPbfusion` (`fusions_pbfusion`)

Fast Rust long-read RNA fusion discovery producing breakpoint groups and reading-frame annotations directly from aligned Kinnex/Iso-Seq BAMs.

- **Tool / Container**: `pbfusion` (`ajslee/pbfusion:0.5.1`)
- **Modalities**: `pacbio_kinnex_rna, pacbio_scrna`
- **Compute defaults**: `8 vCPU`, `16 GB RAM` (CPU-only)
- **I/O properties**: streaming=`local_nvme`, CRAM-native=`False`, preserves 5mC MM/ML=`False`
- **Consumes**: `long_rna_bam, annotation_gtf` -> **Produces**: `fusions/{sample}.pbfusion.breakpoints.groups.bed`

### `QuantSingleCellShortRNA` (`scrna_illumina`)

Fast Rust 10x Illumina scRNA gene-by-cell counting (simpleaf/piscem+alevin-fry, ~4-8 GB RAM) with optional STARsolo + cellsnp-lite per-cell somatic genotyping.

- **Tool / Container**: `simpleaf` (`quay.io/biocontainers/simpleaf:0.17.3--ha6fb395_0`)
- **Modalities**: `illumina_scrna`
- **Compute defaults**: `16 vCPU`, `16 GB RAM` (CPU-only)
- **I/O properties**: streaming=`stream_fifo`, CRAM-native=`True`, preserves 5mC MM/ML=`False`
- **Consumes**: `scrna_fastqs, simpleaf_index` -> **Produces**: `scrna/quants_mat.mtx`

### `ProcessSingleCellLongRNA` (`scrna_pacbio_kinnex`)

Isolates high-RAM isoseq correct on its own memory-bounded step, then feeds Rust oarfish, pbfusion, and longcallR for phased single-cell mutant allele expression.

- **Tool / Container**: `isoseq+oarfish+longcallr` (`ajslee/isoseq:4.0.0`)
- **Modalities**: `pacbio_scrna`
- **Compute defaults**: `32 vCPU`, `96 GB RAM` (CPU-only)
- **I/O properties**: streaming=`local_nvme`, CRAM-native=`False`, preserves 5mC MM/ML=`False`
- **Consumes**: `kinnex_raw_reads, kinnex_adapters, isoseq_primers, barcode_whitelist` -> **Produces**: `scrna/kinnex_isoforms.quant, fusions/kinnex.pbfusion.breakpoints.groups.bed`

### `RepertoireTcrSift` (`til_vdj_tcrsift`)

Assembles paired alpha/beta TCR clonotypes from 10x 5' TIL/Tc V(D)J + GEX data and ranks antigen-reactive candidate TCRs via tcrsift.

- **Tool / Container**: `tcrsift` (`python:3.12-slim`)
- **Modalities**: `illumina_vdj_tcr`
- **Compute defaults**: `16 vCPU`, `32 GB RAM` (CPU-only)
- **I/O properties**: streaming=`local_nvme`, CRAM-native=`True`, preserves 5mC MM/ML=`False`
- **Consumes**: `vdj_fastqs_or_dir, gex_dir` -> **Produces**: `tcrsift/candidate_clones.csv, tcrsift/full_sequences.csv`

### `TypeHLALilac` (`hla_lilac`)

Slices only chr6 MHC reads (even from remote cloud BAM/CRAM) to call 4-digit HLA-I alleles, somatic HLA mutations, and allele-specific copy-number LOH.

- **Tool / Container**: `lilac` (`quay.io/biocontainers/hmftools-lilac:2.0.1--hdfd78af_0`)
- **Modalities**: `illumina_wgs, illumina_wes`
- **Compute defaults**: `8 vCPU`, `16 GB RAM` (CPU-only)
- **I/O properties**: streaming=`stream_fifo`, CRAM-native=`False`, preserves 5mC MM/ML=`False`
- **Consumes**: `tumor_dna_bam, normal_dna_bam, purple_dir` -> **Produces**: `hla/{sample}.lilac.tsv, hla/mhc_allele_status.tsv`

### `TypeHLAT1K` (`hla_t1k`)

Calls HLA-I/II genotypes and quantifies allele-specific RNA expression from short- or long-read RNA BAMs/FASTQs.

- **Tool / Container**: `t1k` (`quay.io/biocontainers/t1k:1.0.5--h43eeafb_0`)
- **Modalities**: `illumina_bulk_rna, pacbio_kinnex_rna, ont_rna`
- **Compute defaults**: `8 vCPU`, `8 GB RAM` (CPU-only)
- **I/O properties**: streaming=`stream_fifo`, CRAM-native=`True`, preserves 5mC MM/ML=`False`
- **Consumes**: `rna_bam_or_fastqs` -> **Produces**: `hla/{sample}_rna_genotype.tsv, hla/mhc_allele_status.tsv`

### `ReconcileConsensus` (`reconcile_consensus`)

Normalizes contigs (chr-prefix + paired BND-DEL END) and reconciles somatic SNVs/indels and SVs across Illumina, PacBio, and ONT without pooling raw BAMs.

- **Tool / Container**: `magnetar-consensus` (`python:3.12-slim`)
- **Modalities**: `all`
- **Compute defaults**: `2 vCPU`, `4 GB RAM` (CPU-only)
- **I/O properties**: streaming=`in_memory`, CRAM-native=`True`, preserves 5mC MM/ML=`False`
- **Consumes**: `per_assay_somatic_vcfs, per_assay_sv_vcfs` -> **Produces**: `consensus/{sample}.consensus.somatic.vcf, consensus/{sample}.consensus.somatic_sv.vcf`

### `HolisticSleuth` (`holistic_sleuth`)

Checks sample swaps across multiple normals/tumors, short-vs-long concordance, shared VCF detections across sites and timepoints, pirlygenes cancer-type priors, coding drivers/immune escape, and bulk TME deconvolution (with optional Trufflepig integration).

- **Tool / Container**: `magnetar-sleuth+pirlygenes` (`python:3.12-slim`)
- **Modalities**: `all`
- **Compute defaults**: `2 vCPU`, `4 GB RAM` (CPU-only)
- **I/O properties**: streaming=`in_memory`, CRAM-native=`True`, preserves 5mC MM/ML=`False`
- **Consumes**: `germline_vcfs, somatic_vcfs, gene_expression_tsv, cancer_type_prior` -> **Produces**: `sleuth/{sample}.sleuth.json, sleuth/{sample}.sleuth.md`

### `RunOpenVax` (`run_openvax`)

Runs Vaxrank + GPU MHCflurry over somatic SNVs/indels, SVs, fusions, germline cis-phasing, RNA BAM, gene TPM, and HLA allele status while preserving standalone isovar/ CSV+JSON, topiary/ epitope TSV/CSV, and vaxrank/ tumor_board_dossier.json.

- **Tool / Container**: `vaxrank+isovar+topiary` (`ghcr.io/openvax/vaxrank:latest`)
- **Modalities**: `all`
- **Compute defaults**: `16 vCPU`, `32 GB RAM`, GPU >= `8 GB VRAM` (5-15x on MHCflurry PyTorch CUDA)
- **I/O properties**: streaming=`local_nvme`, CRAM-native=`True`, preserves 5mC MM/ML=`False`
- **Consumes**: `somatic_vcf, sv_vcf, germline_vcf, rna_bam, gene_expression_tsv, mhc_alleles` -> **Produces**: `isovar/{sample}.isovar.csv, topiary/{sample}.epitopes.tsv, topiary/{sample}.neoepitopes.csv, vaxrank/ranked_candidates.csv, vaxrank/{sample}.tumor_board_dossier.json`

### `StreamPublishArtifacts` (`stream_publish_artifacts`)

Streams only curated final deliverables, reports, logs, and hardware telemetry JSONL to cloud buckets as stages finish while excluding scratch BAM/CRAM/FASTQ/TFRecord/CellRanger bloat.

- **Tool / Container**: `magnetar-publish` (`python:3.12-slim`)
- **Modalities**: `all`
- **Compute defaults**: `1 vCPU`, `1 GB RAM` (CPU-only)
- **I/O properties**: streaming=`stream_fifo`, CRAM-native=`True`, preserves 5mC MM/ML=`False`
- **Consumes**: `final_artifacts, logs, telemetry` -> **Produces**: `telemetry/metrics.jsonl, telemetry/timings.json`
