# Curated Tool Reference

Every tool wired into `magnetar` is chosen for production maturity, external adoption, predictable RAM/runtime bounds, and clean containerization (reusing pinned [`pirl-unc/nexus`](https://github.com/pirl-unc/nexus) `ajslee/*` images and official vendor containers).

## Orchestration & OpenVax / PIRL Ecosystem

| Tool | Repository | Role in `magnetar` |
|---|---|---|
| **runplz** (`>=5.0.0`) | [pirl-unc/runplz](https://github.com/pirl-unc/runplz) | Sole execution backend (Slurm/Apptainer, GCP, Modal, Brev, AWS, Colab, SSH, local) |
| **OpenVax CLI** | [openvax/openvax](https://github.com/openvax/openvax) | Lightweight zero-dep front-door router into `vaxrank` or `magnetar` |
| **Vaxrank** | [openvax/vaxrank](https://github.com/openvax/vaxrank) | Downstream neoantigen / tumor-specific antigen vaccine ranking |
| **Isovar** | [openvax/isovar](https://github.com/openvax/isovar) | RNA-supported mutant peptide assembly & phasing |
| **Topiary** | [openvax/topiary](https://github.com/openvax/topiary) | Epitope prediction & MHC/target scoring |
| **Varcode** | [openvax/varcode](https://github.com/openvax/varcode) | Genomic variant effect prediction |
| **pirlygenes** | [pirl-unc/pirlygenes](https://github.com/pirl-unc/pirlygenes) | Curated cancer lineage, TME, MHC-I/II APM, immune-escape, driver, and host-organ parenchyma panels |
| **trufflepig** | [pirl-unc/trufflepig](https://github.com/pirl-unc/trufflepig) | Bulk RNA tumor context, TME deconvolution, cancer-type matching & `purity_evidence.v1` |
| **tcrsift** | [pirl-unc/tcrsift](https://github.com/pirl-unc/tcrsift) | TIL 10x VDJ/GEX T-cell clonotype prioritization |
| **nexus** | [pirl-unc/nexus](https://github.com/pirl-unc/nexus) | Proven pinned bioinformatics container recipes (`ajslee/*`) |

## DNA Alignment & Read QC

| Tool | Repository / Docs | Primary Paper | Compute / CRAM | Notes |
|---|---|---|---|---|
| **NVIDIA Clara Parabricks** (`fq2bam`, `minimap2`, `rna_fq2bam`) | [NVIDIA Parabricks Docs](https://docs.nvidia.com/clara/parabricks/) | [O'Connell et al., *Nature Comms* 2023](https://doi.org/10.1038/s41467-023-41170-w) | GPU (`>=16 GB` VRAM), CRAM-native | ~10–25× speedup on 60× WGS alignment; requests `local_nvme_gb` |
| **bwa-mem2** | [bwa-mem2/bwa-mem2](https://github.com/bwa-mem2/bwa-mem2) | [Vasimuddin et al., *IEEE IPDPS* 2019](https://doi.org/10.1109/IPDPS.2019.00041) | CPU (32 GB), CRAM-native | Battle-tested Illumina DNA aligner; streams from uBAM via `-p -C` |
| **minibwa** | [lh3/minibwa](https://github.com/lh3/minibwa) | Heng Li (preprint / repo) | CPU (16 GB), CRAM-native | Low-RAM BWT-SMEM + minimap2-chaining short-read aligner |
| **minimap2** | [lh3/minimap2](https://github.com/lh3/minimap2) | [Li, *Bioinformatics* 2018](https://doi.org/10.1093/bioinformatics/bty191); [Li, *Bioinformatics* 2021](https://doi.org/10.1093/bioinformatics/btab705) | CPU (16–24 GB), CRAM-native | Standard ONT (`map-ont`) and PacBio HiFi (`map-hifi`) aligner; `-y` preserves `MM`/`ML` |
| **samtools / bcftools** | [samtools/samtools](https://github.com/samtools/samtools) · [samtools/bcftools](https://github.com/samtools/bcftools) | [Danecek et al., *GigaScience* 2021](https://doi.org/10.1093/gigascience/giab008) | CPU, CRAM-native | Sorting, indexing, uBAM tag-preserving FASTQ streaming, germline calling |
| **chopper** (Rust) | [wdecoster/chopper](https://github.com/wdecoster/chopper) | [De Coster & Rademakers, *Bioinformatics* 2023](https://doi.org/10.1093/bioinformatics/btad311) | CPU (4 GB) | Fast Rust long-read FASTQ quality/length filter (NanoPack2) |
| **cramino** (Rust) | [wdecoster/cramino](https://github.com/wdecoster/cramino) | [De Coster & Rademakers, *Bioinformatics* 2023](https://doi.org/10.1093/bioinformatics/btad311) | CPU (4 GB), CRAM-native | Instant Rust BAM/CRAM yield, N50, depth, and identity QC |

## Somatic SNV & Indel Calling

| Tool | Repository / Docs | Primary Paper | Compute / CRAM | Notes |
|---|---|---|---|---|
| **Google DeepSomatic** | [google/deepsomatic](https://github.com/google/deepsomatic) | [Park et al., *Nature Biotechnology* 2025](https://doi.org/10.1038/s41587-025-02830-6) | GPU optional (`>=16 GB` VRAM), CRAM-native | Unified somatic caller across Illumina WES/WGS, PacBio HiFi, and ONT (~15–30× GPU speedup) |
| **ClairS** | [HKU-BAL/ClairS](https://github.com/HKU-BAL/ClairS) | [Zheng et al., *bioRxiv* 2023](https://doi.org/10.1101/2023.08.17.553778) | GPU optional (`>=16 GB` VRAM), CRAM-native | Production ONT somatic caller (EPI2ME `wf-somatic-variation` standard) |
| **GATK Mutect2** | [broadinstitute/gatk](https://github.com/broadinstitute/gatk) | [Benjamin et al., *bioRxiv* 2019](https://doi.org/10.1101/861054) | CPU (24-chrom `.map()` scatter) or Parabricks GPU, CRAM-native | Never run unscattered on CPU WGS; scattered by chromosome with retry escalation |
| **Strelka2** | [Illumina/strelka](https://github.com/Illumina/strelka) | [Kim et al., *Nature Methods* 2018](https://doi.org/10.1038/s41592-018-0051-x) | CPU (16 GB), CRAM-native | Fast CPU Illumina somatic caller & `openvax-v1` parity baseline |

## Personal Normal Assembly, Phasing & Structural Variants

| Tool | Repository / Docs | Primary Paper | Compute / CRAM | Notes |
|---|---|---|---|---|
| **hifiasm** | [chhylp123/hifiasm](https://github.com/chhylp123/hifiasm) | [Cheng et al., *Nature Methods* 2021](https://doi.org/10.1038/s41592-020-01056-5) | CPU (64 GB, `local_nvme_gb=250`) | Diploid haplotype-resolved personal matched-normal assembly (`vg`-free) |
| **minisv** | [lh3/minisv](https://github.com/lh3/minisv) | [Qin & Li, *bioRxiv* 2025](https://doi.org/10.1101/2025.02.27.640615) | CPU (12 GB) | Multi-reference + personal normal somatic SV filtering (cuts germline VNTR FPs) |
| **Severus** | [KolmogorovLab/Severus](https://github.com/KolmogorovLab/Severus) | [Keskus et al., *Nature Biotechnology* 2025](https://doi.org/10.1038/s41587-025-02618-8) | CPU (24–32 GB), CRAM-native | Breakpoint-graph long-read somatic SV caller (production standard for ONT & PacBio) |
| **HiPhase** (Rust) | [PacificBiosciences/HiPhase](https://github.com/PacificBiosciences/HiPhase) | [Holt et al., *Bioinformatics* 2024](https://doi.org/10.1093/bioinformatics/btae042) | CPU (16 GB) | Joint SNV/SV/STR phasing and haplotagging for PacBio WGS |
| **LongPhase** | [twolinin/longphase](https://github.com/twolinin/longphase) | [Lin et al., *Bioinformatics* 2022](https://doi.org/10.1093/bioinformatics/btac058) | CPU (16 GB) | Fast C++ long-read co-phasing of SNVs, SVs, and 5mC (ONT & PacBio) |
| **Manta** | [Illumina/manta](https://github.com/Illumina/manta) | [Chen et al., *Bioinformatics* 2016](https://doi.org/10.1093/bioinformatics/btv710) | CPU (16 GB), CRAM-native (`--referenceFasta`) | Short-read somatic SV caller feeding Arriba `-d` and consensus |
| **DELLY** | [dellytools/delly](https://github.com/dellytools/delly) | [Rausch et al., *Bioinformatics* 2012](https://doi.org/10.1093/bioinformatics/bts378) | CPU (16 GB), CRAM-native (`-g`) | Opt-in short-read somatic SV caller |
| **SAVANA** | [cortes-ciriano-lab/savana](https://github.com/cortes-ciriano-lab/savana) | [Elrick et al., *Nature Methods* 2025](https://doi.org/10.1038/s41592-025-02708-0) | CPU (24 GB) | Opt-in long-read somatic SV & CNA caller |
| **nanomonsv** | [friend1ws/nanomonsv](https://github.com/friend1ws/nanomonsv) | [Shiraishi et al., *Nucleic Acids Research* 2023](https://doi.org/10.1093/nar/gkad526) | CPU (16 GB) | Opt-in low-RAM long-read somatic SV caller |
| **Sniffles2** | [fritzsedlazeck/Sniffles](https://github.com/fritzsedlazeck/Sniffles) | [Smolka et al., *Nature Biotechnology* 2024](https://doi.org/10.1038/s41587-023-02024-y) | CPU (16 GB) | Opt-in long-read germline/mosaic SV caller |

## Epigenetics, Repeats, Copy Number, Purity & HLA/MHC

| Tool | Repository / Docs | Primary Paper | Compute / CRAM | Notes |
|---|---|---|---|---|
| **modkit** (Rust) | [nanoporetech/modkit](https://github.com/nanoporetech/modkit) | ONT official Rust toolkit | CPU (8 GB), CRAM-native | 5mC/5hmC pileups & DMRs from `MM`/`ML` tags (epigenetic HLA/APM silencing check) |
| **TRGT** (Rust) | [PacificBiosciences/trgt](https://github.com/PacificBiosciences/trgt) | [Dolzhenko et al., *Nature Biotechnology* 2024](https://doi.org/10.1038/s41587-023-02057-3) | CPU (8 GB) | PacBio HiFi tandem repeat & MSI genotyping |
| **Hartwig AMBER / COBALT / PURPLE** | [hartwigmedical/hmftools](https://github.com/hartwigmedical/hmftools/tree/master/purple) | [Priestley et al., *Nature* 2019](https://doi.org/10.1038/s41586-019-1689-y) | CPU (32 GB), CRAM-native (`-ref_genome`) | Clinical-grade WGS purity, ploidy, somatic CN, and subclonal structure |
| **Hartwig LILAC** | [hartwigmedical/hmftools](https://github.com/hartwigmedical/hmftools/tree/master/lilac) | [Priestley et al., *Nature* 2019](https://doi.org/10.1038/s41586-019-1689-y) | CPU (12 GB), CRAM-native (`-ref_genome`) | HLA Class I typing, copy number, somatic HLA mutations, and LOH |
| **T1K** | [mourisl/T1K](https://github.com/mourisl/T1K) | [Song et al., *Genome Research* 2023](https://doi.org/10.1101/gr.277585.122) | CPU (8 GB), CRAM-native | Fast HLA Class I & II genotyping (DNA) and allele-specific expression (RNA) |
| **FACETS** | [mskcc/facets](https://github.com/mskcc/facets) | [Shen & Seshan, *Nucleic Acids Research* 2016](https://doi.org/10.1093/nar/gkw520) | CPU (16 GB) | Allele-specific copy number & purity for WES/WGS |
| **Sequenza** | [Sequenza Docs](https://sequenza-utils.readthedocs.io/) | [Favero et al., *Annals of Oncology* 2015](https://doi.org/10.1093/annonc/mdu479) | CPU (12 GB) | Allele-specific copy number, cellularity, and ploidy |
| **LOHHLA** | [mcgranahanlab/lohhla](https://bitbucket.org/mcgranahanlab/lohhla/) | [McGranahan et al., *Cell* 2017](https://doi.org/10.1016/j.cell.2017.10.001) | CPU (16 GB) | Opt-in / `openvax-v1` HLA loss of heterozygosity caller |
| **arcasHLA** | [RabadanLab/arcasHLA](https://github.com/RabadanLab/arcasHLA) | [Orenbuch et al., *Bioinformatics* 2020](https://doi.org/10.1093/bioinformatics/btz474) | CPU (8 GB) | Opt-in / `openvax-v1` RNA-seq HLA typer |

## Bulk RNA, Fusions, Single-Cell RNA & TIL VDJ

| Tool | Repository / Docs | Primary Paper | Compute / CRAM | Notes |
|---|---|---|---|---|
| **STAR / STARsolo** | [alexdobin/STAR](https://github.com/alexdobin/STAR) | [Dobin et al., *Bioinformatics* 2013](https://doi.org/10.1093/bioinformatics/bts635); [Kaminow et al., *bioRxiv* 2021](https://doi.org/10.1101/2021.05.05.442755) | CPU (36 GB, `local_nvme_gb=250`) or Parabricks GPU | 2-pass chimeric bulk RNA (Pass-1 tee-streaming for remote URIs) + barcoded 10x scRNA |
| **Arriba** | [suhrig/arriba](https://github.com/suhrig/arriba) | [Uhrig et al., *Genome Research* 2021](https://doi.org/10.1101/gr.257246.119) | CPU (16 GB), CRAM-native (`-a`) | Fast clinical gene-fusion caller wired to DNA SVs via `-d` |
| **STAR-Fusion** | [STAR-Fusion/STAR-Fusion](https://github.com/STAR-Fusion/STAR-Fusion) | [Haas et al., *Genome Biology* 2019](https://doi.org/10.1186/s13059-019-1842-9) | CPU (36 GB) | Opt-in fusion caller |
| **piscem + piscem-infer** (Rust) | [COMBINE-lab/piscem](https://github.com/COMBINE-lab/piscem) · [piscem-infer](https://github.com/COMBINE-lab/piscem-infer) | [Fan et al., *Bioinformatics* 2024](https://doi.org/10.1093/bioinformatics/btad770) | CPU (4–6 GB) | Tiny-RAM Rust bulk RNA TPM quantification (minutes per sample) |
| **simpleaf / alevin-fry** (Rust) | [COMBINE-lab/simpleaf](https://github.com/COMBINE-lab/simpleaf) | [He et al., *Nature Methods* 2022](https://doi.org/10.1038/s41592-022-01408-3); [He & Patro, *Bioinformatics* 2023](https://doi.org/10.1093/bioinformatics/btad614) | CPU (8 GB) | Fast low-RAM Rust 10x Illumina scRNA quantification |
| **cellsnp-lite** | [single-cell-genetics/cellsnp-lite](https://github.com/single-cell-genetics/cellsnp-lite) | [Huang & Huang, *Bioinformatics* 2021](https://doi.org/10.1093/bioinformatics/btab358) | CPU (8 GB), BAM-only | Per-cell somatic variant allele genotyping on STARsolo BAMs |
| **skera / isoseq** | [skera.how](https://skera.how/) · [isoseq.how](https://isoseq.how/) | PacBio official Kinnex / MAS-Iso-Seq suite | CPU (`isoseq` isolated on 80 GB + `local_nvme_gb=200`), BAM-only | Kinnex array de-concatenation (`skera`) + barcode/UMI clustering (`isoseq`) |
| **pbfusion** (Rust) | [PacificBiosciences/pbfusion](https://github.com/PacificBiosciences/pbfusion) | PacBio official Rust fusion caller | CPU (16 GB), BAM-only | Splice-snapped full-length long-read RNA fusion detection |
| **oarfish** (Rust) | [COMBINE-lab/oarfish](https://github.com/COMBINE-lab/oarfish) | [Jousheghani et al., *bioRxiv* 2025](https://doi.org/10.1101/2025.02.28.640861) | CPU (8–12 GB) | Coverage-aware EM long-read bulk & single-cell transcript quantification |
| **longcallR** (Rust) | [huangnengCSU/longcallR](https://github.com/huangnengCSU/longcallR) | [Huang et al., *bioRxiv* 2024](https://doi.org/10.1101/2024.11.08.622706) | CPU (16 GB), BAM-only | Long-read RNA variant calling, cis-phasing, and allele-specific expression |
| **kallisto / salmon** | [pachterlab/kallisto](https://github.com/pachterlab/kallisto) · [COMBINE-lab/salmon](https://github.com/COMBINE-lab/salmon) | [Bray et al., *Nature Biotech* 2016](https://doi.org/10.1038/nbt.3519); [Patro et al., *Nature Methods* 2017](https://doi.org/10.1038/nmeth.4197) | CPU (8–12 GB) | Opt-in / `openvax-v1` bulk RNA quantification |
| **TRUST4** | [liulab-dfci/TRUST4](https://github.com/liulab-dfci/TRUST4) | [Song et al., *Nature Methods* 2021](https://doi.org/10.1038/s41592-021-01142-2) | CPU (16 GB) | Open-source V(D)J immune repertoire reconstruction (alternative to Cell Ranger VDJ) |
| **Cell Ranger VDJ** | [10x Genomics Cell Ranger](https://www.10xgenomics.com/support/software/cell-ranger) | [Zheng et al., *Nature Comms* 2017](https://doi.org/10.1038/ncomms14049) | CPU (32 GB) | 10x 5' VDJ contig assembly feeding `tcrsift` |
