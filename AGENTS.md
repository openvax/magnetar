# AGENTS.md — magnetar

Guide for coding agents working in `openvax/magnetar`.

## Scope

`magnetar` is the OpenVax organization's heavyweight multi-modality cancer NGS pipeline feeding `vaxrank` and downstream oncology tools. It owns:

- Flexible local and cloud I/O (`local`, `s3://`, `gs://`, `https://`, SRA) across BAM, CRAM, FASTQ, VCF, and clinical vendor delivery manifests/PDFs (BostonGene, Tempus, etc.).
- Multi-modality patient manifests (`PatientManifest` / `AssayInput`) spanning up to 7 concurrent modalities: Illumina WES, Illumina WGS, ONT WGS, PacBio HiFi WGS, Illumina bulk RNA, Illumina 10x scRNA, and PacBio Kinnex scRNA.
- A simple, readable Python workflow DSL (`Pipeline` / `WorkflowSpec` / `StageSpec`) compiling to a **single execution backend: `runplz`** (`slurm` + Apptainer, `modal`, `gcp`, `colab`, `brev`, `aws`, `ssh`, `local`) with content-hash receipts, atomic output staging, and `temp_outputs` cleanup.
- Curated tools: `parabricks`, `minibwa`, `bwa-mem2`, `minimap2`, `chopper`, `cramino`, `deepsomatic`, `mutect2` (chrom-scattered), `clairs`, `strelka2`, `bcftools-germline`, `hifiasm`, `hiphase`, `longphase`, `manta`, `delly`, `severus`, `minisv`, `savana`, `nanomonsv`, `sniffles2`, `modkit`, `trgt`, `purple`, `sequenza`, `facets`, `lilac`, `mhc-baf`, `t1k`, `star`, `arriba` (`-d`), `piscem`, `oarfish`, `kallisto`, `salmon`, `trufflepig`.
- Pure-Python cross-modality SNV/indel and SV consensus reconciliation (`magnetar consensus`) and shared DNA/RNA purity evidence (`openvax2.purity_evidence.v1`).

## Rules

1. Never commit directly to `main`; always branch and land via PR.
2. Keep `magnetar`'s core Python dependencies minimal (stdlib-only; external bioinformatics tools, `runplz`, `pypdf`, cloud SDKs, `trufflepig`, and `vaxrank` stay optional).
3. Keep `runplz` as the sole execution backend — do not introduce parallel Nextflow or Snakemake codepaths.
4. Run `./lint.sh` (`ruff check` + `ty check --error-on-warning`) and `./test.sh` (`pytest`) before opening a PR.
5. Never commit patient PHI, vendor credentials, or large sequencing fixtures.
