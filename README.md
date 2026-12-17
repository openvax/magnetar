# Magnetar

[![Checks](https://github.com/openvax/magnetar/actions/workflows/checks.yml/badge.svg)](https://github.com/openvax/magnetar/actions/workflows/checks.yml)
[![Python 3.11–3.14](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13%20%7C%203.14-blue)](https://github.com/openvax/magnetar/blob/main/pyproject.toml)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![Checked with ty](https://img.shields.io/badge/type--checked-ty-261230)](https://github.com/astral-sh/ty)
[![Zero core dependencies](https://img.shields.io/badge/core%20deps-stdlib%20only-brightgreen)](https://github.com/openvax/magnetar/blob/main/pyproject.toml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](https://github.com/openvax/magnetar/blob/main/LICENSE)

**Multi-modality cancer NGS pipeline** from [OpenVax](https://github.com/openvax) — built around a readable Python workflow DSL running on a **single execution backend: [`runplz`](https://github.com/pirl-unc/runplz) (`>=5.0.0`)** across UNC Slurm HPC (Apptainer/Singularity), GCP, Modal, Brev, AWS, Google Colab, SSH, and local machines.

`magnetar` performs the heavy raw-sequencing work (**everything upstream of vaccine design**) across up to **7 concurrent modalities per patient** plus TIL scRNA VDJ/GEX:

1. Illumina WES (tumor + normal)
2. Illumina WGS (tumor + normal)
3. Oxford Nanopore (ONT) WGS (tumor + normal, FASTQ / CRAM / methylation-preserving uBAM)
4. PacBio HiFi WGS (tumor + normal, FASTQ / CRAM / methylation-preserving uBAM)
5. Illumina bulk RNA (tumor)
6. Illumina 10x single-cell RNA (tumor + optional TIL VDJ/GEX -> [`tcrsift`](https://github.com/pirl-unc/tcrsift))
7. PacBio Kinnex / MAS-Iso-Seq single-cell RNA (tumor)

Its canonical outputs — reconciled somatic SNV/indel + SV VCFs, matched germline VCF, chimeric RNA BAM, fusions, HLA Class I/II typing + LOH + RNA ASE, gene TPM, holistic QC (`sleuth`), and shared DNA+RNA `purity_evidence.json` — hand off directly to [`vaxrank`](https://github.com/openvax/vaxrank), [`topiary`](https://github.com/openvax/topiary), [`isovar`](https://github.com/openvax/isovar), and the lightweight [`openvax`](https://github.com/openvax/openvax) front-door CLI.

## Documentation

| Guide | What it covers |
|---|---|
| **[Architecture & Overview](docs/index.md)** | 7-modality DAG layout, OpenVax ecosystem split, legacy `openvax-v1` parity mode |
| **[Curated Tool Reference](docs/tools.md)** | Every tool's GitHub repo, primary paper / DOI, container image, CRAM/uBAM support, and GPU speedup |
| **[Patient Manifests & Preflight](docs/manifests.md)** | `patient:` + `samples:` YAML schema, brace ranges (`L{001..024}`), cloud globs, GCS/R2 mirrors, and `magnetar preflight` |
| **[Workflow DSL & `runplz 5.0`](docs/dsl.md)** | `@task` / `@workflow` / `sh()` / `temp()` / `.map()`, decoupled `RuntimeProfile` YAML, capability-based GPU VRAM scheduling, `Retries(...)`, `.spawn()`/`gather()`, `$RUNPLZ_SCRATCH`, and R2/GCS `outputs=` |
| **[CRAM & uBAM Guide](docs/cram-and-ubam.md)** | CRAM-native WGS chain, BAM-only exceptions, streaming ONT/PacBio uBAM with `MM`/`ML`/`RG` preservation, and OpenVax downstream status |
| **[Holistic QC (`sleuth`) & Benchmarking](docs/sleuth.md)** | Sample-swap/TiN checks, short-vs-long concordance, clonal sharing, [`pirlygenes`](https://github.com/pirl-unc/pirlygenes) panels, [`trufflepig`](https://github.com/pirl-unc/trufflepig) deconvolution, cell-line/LCL/FFPE context, and truth-set scoring |

## Friendly Python DSL & Patient YAML

Define a patient in familiar OpenVax YAML (with per-sample specimen types, brace-range multi-lane patterns, CRAM/uBAM inputs, and zero-egress Cloudflare R2 mirrors):

```yaml
patient:
  id: COLO829
  cancer_type: SKCM
  hla: [HLA-A*01:01, HLA-B*07:02, HLA-C*07:02]

reference:
  build: GRCh38
  genome: gs://my-bucket/ref/GRCh38_no_alt.fa
  gtf: gs://my-bucket/ref/gencode.v46.gtf

mirrors:
  gcp: gs://my-bucket/colo829
  r2: https://pub-colo829.r2.dev

samples:
  - id: colo829_ilmn_wgs
    role: tumor
    specimen_type: cell_line
    platform: illumina
    assay: wgs
    cram: gs://my-bucket/colo829/ilmn/COLO829.cram

  - id: colo829bl_ilmn_wgs
    role: normal
    specimen_type: lcl
    platform: illumina
    assay: wgs
    cram: gs://my-bucket/colo829/ilmn/COLO829BL.cram

  - id: colo829_pb_wgs
    role: tumor
    specimen_type: cell_line
    platform: pacbio_hifi
    assay: wgs
    ubam: gs://my-bucket/colo829/pb/COLO829.cell{1..2}.hifi.ubam

  - id: colo829_bulk_rna
    role: tumor
    specimen_type: cell_line
    platform: illumina
    assay: bulk_rna
    r1: gs://my-bucket/colo829/rna/COLO829_L{001..004}_R1.fq.gz
    r2: gs://my-bucket/colo829/rna/COLO829_L{001..004}_R2.fq.gz
```

And write scientific workflows cleanly separated from cluster/GPU hardware details (no hardcoded GPU SKUs — stages declare `vram_gb`, letting `runplz` pick the cheapest eligible GPU):

```python
from magnetar import RuntimeProfile, sh, task, temp, workflow

@task(tool="parabricks", out="{sample}.markdup.cram", cpu=16, ram_gb=32, vram_gb=16, local_nvme_gb=400)
def align_dna(sample, r1, r2, ref):
    return sh("pbrun fq2bam --ref {ref} --in-fq {r1} {r2} --out-bam {out}")

@task(tool="mutect2", out=temp("{sample}.mutect2.{chrom}.vcf.gz"), cpu=4, ram_gb=16, retries=2)
def call_mutect2(sample, tumor_cram, normal_cram, ref, chrom):
    return sh("gatk Mutect2 -R {ref} -I {tumor_cram} -I {normal_cram} -L {chrom} -O {out}")

@workflow
def somatic_dna(patient, chroms=("chr1", "chr17")):
    normal = align_dna(sample="normal", r1=patient.normal.r1, r2=patient.normal.r2, ref=patient.ref)
    for tumor in patient.tumors:
        t_aln = align_dna(sample=tumor.id, r1=tumor.r1, r2=tumor.r2, ref=patient.ref)
        call_mutect2.map(chrom=chroms, sample=tumor.id, tumor_cram=t_aln.out, normal_cram=normal.out, ref=patient.ref)

wf = somatic_dna.compile("colo829.yaml", runtime=RuntimeProfile(backend="slurm", use_gpu=True, mirror="r2"))
Path("colo829_runplz.py").write_text(wf.render_runplz())
```

Every compiled `runplz 5.0` script automatically provides:
- **Per-stage pinned containers** (reusing [`pirl-unc/nexus`](https://github.com/pirl-unc/nexus) `ajslee/*` images plus upstream vendor containers)
- **Concurrent DAG wave dispatch** via `Function.spawn()` + `runplz.gather()`
- **OOM/timeout retry escalation** via `Retries(n, memory_multiplier=2.0, timeout_multiplier=1.5)`
- **Local NVMe scratch** via `local_nvme_gb` + `$RUNPLZ_SCRATCH` (`TMPDIR` / `MAGNETAR_SCRATCH_DIR`)
- **Cloud durable publication** via `runplz.storage.output(..., endpoint_url=...)` for `r2://`, `s3://`, and `gs://`
- **Content-hash stage caching**, atomic staging, `temp_outputs` cleanup, and peak child RSS / walltime receipts

## CLI Quick Start

```bash
# 1. Inspect tools, presets, and local environment
magnetar tools
magnetar presets
magnetar doctor --preset openvax --backend slurm

# 2. Preflight check: expand brace/glob patterns, verify R1<->R2 pairing, BGZF EOF, BAM/CRAM headers & genome build
magnetar preflight --manifest colo829.yaml --resolve-out colo829.resolved.yaml

# 3. Compile a patient manifest with a decoupled cluster/cloud RuntimeProfile YAML
magnetar workflow build --manifest colo829.yaml --profile unc-slurm.yaml --mirror r2 -o ./wf_out

# 4. Reconcile somatic SNVs/indels & SVs across Illumina + PacBio + ONT without pooling raw BAMs
magnetar consensus \
  --somatic ILMN_WGS=ilmn.deepsomatic.vcf.gz \
  --somatic PB_WGS=pb.deepsomatic.vcf.gz \
  --somatic ONT_WGS=ont.clairs.vcf.gz \
  --sv PB_SEVERUS=pb.severus.vcf.gz \
  --sv ILMN_MANTA=ilmn.manta.vcf.gz \
  -o ./consensus_out

# 5. Holistic biological QC (sample swaps, replicate agreement, clonal sharing, cancer lineage & TME)
magnetar sleuth --sample COLO829 --cancer-type SKCM --gene-expression expr.tsv \
  --assay-somatic ILMN=ilmn.vcf.gz --assay-somatic ONT=ont.vcf.gz -o ./sleuth_out

# 6. Score calls against a benchmark truth set (e.g. NYGC / Valle-Inclan COLO829)
magnetar benchmark consensus.somatic.vcf.gz colo829_truth.vcf.gz --label COLO829

# 7. Assemble canonical downstream / Vaxrank inputs
magnetar assemble ./run_out --sample COLO829 --reconcile-vcfs
```

## Curated Tool Stack

Full citations, DOIs, container images, CRAM/uBAM compatibility, and GPU speedups are in **[docs/tools.md](docs/tools.md)**.

- **Orchestration & OpenVax / PIRL ecosystem:** [`runplz`](https://github.com/pirl-unc/runplz), [`openvax`](https://github.com/openvax/openvax), [`vaxrank`](https://github.com/openvax/vaxrank), [`isovar`](https://github.com/openvax/isovar), [`topiary`](https://github.com/openvax/topiary), [`varcode`](https://github.com/openvax/varcode), [`pirlygenes`](https://github.com/pirl-unc/pirlygenes), [`trufflepig`](https://github.com/pirl-unc/trufflepig), [`tcrsift`](https://github.com/pirl-unc/tcrsift), [`nexus`](https://github.com/pirl-unc/nexus)
- **DNA alignment & QC:** [NVIDIA Clara Parabricks](https://docs.nvidia.com/clara/parabricks/) (`fq2bam` / `minimap2` GPU), [`bwa-mem2`](https://github.com/bwa-mem2/bwa-mem2), [`minibwa`](https://github.com/lh3/minibwa), [`minimap2`](https://github.com/lh3/minimap2), [`samtools`](https://github.com/samtools/samtools), Rust [`chopper`](https://github.com/wdecoster/chopper) & [`cramino`](https://github.com/wdecoster/cramino)
- **Somatic SNVs/indels & germline:** [`DeepSomatic`](https://github.com/google/deepsomatic), [`ClairS`](https://github.com/HKU-BAL/ClairS), [`GATK Mutect2`](https://github.com/broadinstitute/gatk), [`Strelka2`](https://github.com/Illumina/strelka), [`bcftools`](https://github.com/samtools/bcftools)
- **Personal normal assembly, phasing & SVs:** [`hifiasm`](https://github.com/chhylp123/hifiasm) + [`minisv`](https://github.com/lh3/minisv) (`vg`-free), Rust [`HiPhase`](https://github.com/PacificBiosciences/HiPhase), [`LongPhase`](https://github.com/twolinin/longphase), [`Severus`](https://github.com/KolmogorovLab/Severus), [`Manta`](https://github.com/Illumina/manta), [`DELLY`](https://github.com/dellytools/delly), [`SAVANA`](https://github.com/cortes-ciriano-lab/savana), [`nanomonsv`](https://github.com/friend1ws/nanomonsv), [`Sniffles2`](https://github.com/fritzsedlazeck/Sniffles)
- **Epigenetics & tandem repeats (Rust):** [`modkit`](https://github.com/nanoporetech/modkit) (5mC/5hmC from ONT/PacBio), [`TRGT`](https://github.com/PacificBiosciences/trgt)
- **Purity, copy number & HLA/MHC:** Hartwig [`AMBER` / `COBALT` / `PURPLE` / `LILAC`](https://github.com/hartwigmedical/hmftools), [`T1K`](https://github.com/mourisl/T1K), [`FACETS`](https://github.com/mskcc/facets), [`Sequenza`](https://sequenza-utils.readthedocs.io/), [`LOHHLA`](https://bitbucket.org/mcgranahanlab/lohhla/), [`arcasHLA`](https://github.com/RabadanLab/arcasHLA)
- **Bulk RNA, fusions, scRNA & TIL VDJ:** [`STAR` / `STARsolo`](https://github.com/alexdobin/STAR), [`Arriba`](https://github.com/suhrig/arriba), [`STAR-Fusion`](https://github.com/STAR-Fusion/STAR-Fusion), Rust [`piscem`](https://github.com/COMBINE-lab/piscem) + [`piscem-infer`](https://github.com/COMBINE-lab/piscem-infer), [`simpleaf`](https://github.com/COMBINE-lab/simpleaf), [`cellsnp-lite`](https://github.com/single-cell-genetics/cellsnp-lite), [`skera`](https://skera.how/) / [`isoseq`](https://isoseq.how/) / [`pbfusion`](https://github.com/PacificBiosciences/pbfusion), Rust [`oarfish`](https://github.com/COMBINE-lab/oarfish), [`longcallR`](https://github.com/huangnengCSU/longcallR), [`kallisto`](https://github.com/pachterlab/kallisto), [`salmon`](https://github.com/COMBINE-lab/salmon), [`TRUST4`](https://github.com/liulab-dfci/TRUST4), [Cell Ranger VDJ](https://www.10xgenomics.com/support/software/cell-ranger)

## Quality, Linting, Type Checking & Tests

Every PR and push to `main` is verified across **Python 3.11, 3.12, 3.13, and 3.14** in [`.github/workflows/checks.yml`](.github/workflows/checks.yml):

```bash
./lint.sh   # ruff check magnetar tests  +  ty check --error-on-warning magnetar
./test.sh   # pytest unit suite (69 tests covering YAML/DSL, preflight, CRAM/uBAM, consensus, sleuth, runplz 5.0)
```

## License

Apache License 2.0.
