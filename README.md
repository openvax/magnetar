# Magnetar

[![Checks](https://github.com/openvax/magnetar/actions/workflows/checks.yml/badge.svg)](https://github.com/openvax/magnetar/actions/workflows/checks.yml)
[![Python 3.11–3.14](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13%20%7C%203.14-blue)](https://github.com/openvax/magnetar/blob/main/pyproject.toml)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![Checked with ty](https://img.shields.io/badge/type--checked-ty-261230)](https://github.com/astral-sh/ty)
[![Zero core dependencies](https://img.shields.io/badge/core%20deps-stdlib%20only-brightgreen)](https://github.com/openvax/magnetar/blob/main/pyproject.toml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](https://github.com/openvax/magnetar/blob/main/LICENSE)

**FAST AF, zero-bloat multi-modality cancer NGS pipeline** from [OpenVax](https://github.com/openvax) — turning raw DNA & RNA reads in cloud buckets into verified [`vaxrank`](https://github.com/openvax/vaxrank)/[`topiary`](https://github.com/openvax/topiary)/[`isovar`](https://github.com/openvax/isovar) tumor-specific antigen (TSA) predictions on a **single execution backend: [`runplz`](https://github.com/pirl-unc/runplz) (`>=5.0.0`)** across [Slurm HPC](https://slurm.schedmd.com/) ([Apptainer](https://apptainer.org/)/Singularity), [Google Cloud (GCP)](https://cloud.google.com/compute), [Modal](https://modal.com/), [NVIDIA Brev](https://brev.nvidia.com/), [AWS](https://aws.amazon.com/ec2/), [Google Colab](https://colab.research.google.com/), SSH, and local machines.

## Mission & Speed Target

> **Goal:** Take a full ~35× human tumor/normal WGS + RNA sample (short **or** long read) from a cloud bucket (`gs://`, `s3://`, `r2://`) to verified germline + somatic SNVs/indels + somatic SVs + RNA quantification/fusions + HLA + holistic QC + **Isovar / Topiary / Vaxrank** outputs in **under 1 hour on GPU** (and **under 30 minutes** on 4–8× GPU with pre-baked images and RAM-pinned indexes) — while streaming only final curated artifacts back to the bucket (**zero BAM / CellRanger bloat**).

See **[Live Benchmarks (`docs/benchmarks.md`)](docs/benchmarks.md)** for real measured stage-by-stage wall-clock timings, RAM/VRAM/SSD peaks, SMaHT/Hartwig precision/recall/F1, and DIA-MS peptide recovery on COLO829, showing exactly where we stand against the `< 60 min` / `< 30 min` targets and what bottlenecks remain.

## One Command. One Default Fast Pipeline.

You do **not** need to memorize six separate subcommands. Point **`openvax`** (or **`magnetar`**) at a patient YAML manifest and one output directory or cloud bucket:

```bash
# Recommended front door (runs Magnetar NGS + Sleuth QC + Vaxrank preserving Isovar & Topiary outputs)
openvax run --manifest patient.yaml --gpu -o gs://my-bucket/PT01

# Or invoke magnetar directly
magnetar run --manifest patient.yaml --gpu --run-vaxrank -o gs://my-bucket/PT01
```

That single default pipeline automatically adapts to **whatever data your patient has**:

- **Short reads AND long reads**: Illumina WES/WGS (`Parabricks` GPU / `bwa-mem2` + `DeepSomatic` GPU + `Manta`), PacBio HiFi WGS (`minimap2` streaming preserving 5mC `MM`/`ML` + `DeepVariant`/`DeepSomatic` GPU + Rust `HiPhase` + `Severus` + Rust `modkit`), and ONT R10.4.1 WGS (`minimap2` + `ClairS` GPU + `Severus`).
- **Bulk RNA AND single-cell RNA + TIL V(D)J**: Illumina bulk (`STAR` Pass-1 tee-streaming + `Arriba -d` + Rust `piscem`), PacBio Kinnex / ONT RNA (single-pass genome+transcriptome `tee` + Rust `oarfish` + Rust `pbfusion`), 10x Illumina scRNA (Rust `simpleaf` / `STARsolo` + `cellsnp-lite`), PacBio Kinnex scRNA (`skera` -> `lima` -> `isoseq` + `oarfish` + `longcallR`), and 10x 5' TIL V(D)J/GEX -> [`tcrsift`](https://github.com/pirl-unc/tcrsift).
- **Multi-site, multi-timepoint, multiple normals & cancer-type priors**: Automatically checks sample swaps & tumor-in-normal contamination across multiple normals and tumor biopsies, measures short-vs-long concordance, splits somatic variants into truncal vs branch vs private across sites/timepoints, verifies lineage expression & coding drivers/immune-escape against cancer-type priors via [`pirlygenes`](https://github.com/pirl-unc/pirlygenes) + [`trufflepig`](https://github.com/pirl-unc/trufflepig) deconvolution.
- **Overlapped streaming I/O with zero bucket bloat**: Streams inputs from `gs://`, `s3://`, `r2://` (Cloudflare R2 zero-egress), or `https://`; starts fast RNA/QC stages while WGS is still aligning; continuously publishes **only final curated artifacts + live logs & RAM/VRAM/disk telemetry** back to your bucket (never scratch BAM/FASTQ/TFRecord/CellRanger bloat); and runs [`vaxrank`](https://github.com/openvax/vaxrank) preserving standalone [`isovar`](https://github.com/openvax/isovar) (`isovar/*.csv`) and [`topiary`](https://github.com/openvax/topiary) (`topiary/*.tsv`) outputs in a single pass.

## Minimal Standard Examples

### 1. Paired Illumina WES/WGS + Bulk RNA ([`examples/illumina_wes_rna.yaml`](examples/illumina_wes_rna.yaml))

```yaml
patient:
  id: PT01
  cancer_type: LUAD

reference:
  build: GRCh38
  genome: gs://my-bucket/ref/GRCh38.fa
  gtf: gs://my-bucket/ref/gencode.v46.gtf

samples:
  - id: tumor_wes
    role: tumor
    specimen_type: fresh_frozen
    platform: illumina
    assay: wes
    r1: gs://my-bucket/PT01/tumor_L{001..004}_R1.fq.gz
    r2: gs://my-bucket/PT01/tumor_L{001..004}_R2.fq.gz

  - id: normal_blood
    role: normal
    specimen_type: whole_blood
    platform: illumina
    assay: wes
    r1: gs://my-bucket/PT01/normal_L{001..004}_R1.fq.gz
    r2: gs://my-bucket/PT01/normal_L{001..004}_R2.fq.gz

  - id: tumor_rna
    role: tumor
    specimen_type: fresh_frozen
    platform: illumina
    assay: bulk_rna
    r1: gs://my-bucket/PT01/rna_R1.fq.gz
    r2: gs://my-bucket/PT01/rna_R2.fq.gz
```

### 2. PacBio HiFi WGS + PacBio Kinnex RNA ([`examples/pacbio_wgs_kinnex.yaml`](examples/pacbio_wgs_kinnex.yaml))

```yaml
patient:
  id: COLO829
  cancer_type: SKCM
  hla: [HLA-A*01:01, HLA-B*08:01, HLA-B*40:02, HLA-C*03:04, HLA-C*07:06]

reference:
  build: GRCh38
  genome: gs://raft-refs/references/Homo_sapiens.assembly38.fa
  gtf: gs://igi-sbx-984037-refs/raft/references/gencode.v44.annotation.gtf

samples:
  - id: colo829_hifi_wgs
    role: tumor
    specimen_type: cell_line
    tumor_purity: 1.0
    platform: pacbio_hifi
    assay: wgs
    ubam: gs://my-bucket/COLO829/COLO829.hifi_reads.ubam

  - id: colo829bl_hifi_wgs
    role: normal
    specimen_type: lcl
    platform: pacbio_hifi
    assay: wgs
    ubam: gs://my-bucket/COLO829/COLO829BL.hifi_reads.ubam

  - id: colo829_kinnex_rna
    role: tumor
    specimen_type: cell_line
    platform: pacbio_hifi
    assay: bulk_rna
    ubam: gs://my-bucket/COLO829/COLO829.kinnex_flnc.ubam
```

### 3. Multi-Site, Longitudinal, Multiple Normals + Short/Long + scRNA & TIL V(D)J

See [`examples/multisite_multimodal.yaml`](examples/multisite_multimodal.yaml) — runs with the **exact same single command** (`openvax run --manifest examples/multisite_multimodal.yaml --gpu -o gs://my-bucket/PT42`).

## Documentation & Complete Stage Reference

| Guide | What it covers |
|---|---|
| **[Live Benchmarks (`docs/benchmarks.md`)](docs/benchmarks.md)** | Real measured COLO829 GPU wall-clock timings, RAM/VRAM/disk telemetry, SMaHT/Hartwig/DIA-MS accuracy, and gap to `< 30 min` |
| **[Stage & Tool Reference (`docs/stages.md`)](docs/stages.md)** | Every typed `Stage` class and its exact properties (tool, language/Rust/CUDA, GPU speedup, streaming mode, CRAM & 5mC support, CPU/RAM/VRAM defaults, runtime, repo & paper links) |
| **[Curated Tool Catalog (`docs/tools.md`)](docs/tools.md)** | Full citations, DOIs, container images, and external production benchmarks |
| **[Patient Manifests & Preflight (`docs/manifests.md`)](docs/manifests.md)** | `patient:` + `samples:` YAML schema, brace ranges (`L{001..024}`), cloud globs, GCS/R2 mirrors, multiple normals, and preflight checks |
| **[Holistic QC (`sleuth`) & Benchmarking (`docs/sleuth.md`)](docs/sleuth.md)** | Sample-swap/TiN checks, short-vs-long concordance, multi-site/timepoint clonality, `pirlygenes` cancer-type priors, `trufflepig` TME deconvolution, and truth-set scoring |
| **[CRAM & uBAM Guide (`docs/cram-and-ubam.md`)](docs/cram-and-ubam.md)** | CRAM-native WGS chain, streaming ONT/PacBio uBAM preserving `MM`/`ML`/`RG` tags, and OpenVax downstream support |
| **[Architecture & Legacy `openvax-v1` (`docs/index.md`)](docs/index.md)** | Multi-container `runplz 5.0` architecture, streaming artifact publisher / watchdog, and legacy parity mode |
| **[Composing Custom Pipelines (`docs/dsl.md`)](docs/dsl.md)** | Typed `Stage` classes, `@task`/`@workflow`, decoupled `RuntimeProfile` YAML, and `runplz 5.0` primitives |

## Advanced: Composing Custom Pipelines with Typed `Stage` Classes

When you need to customize or build a brand-new workflow beyond `DefaultFastPipeline`, every pipeline step is a strongly-typed, instantiatable Python class in `magnetar.stages` with inspectable `.tool`, `.container`, `.gpu_accelerated`, `.streaming_mode`, `.cram_native`, `.preserves_methylation`, `.default_cpus`, and `.default_ram_gb` properties — no raw CLI command strings required:

```python
from magnetar.stages import (
    AlignLongReads,
    AlignAndQuantLongRNA,
    CallGermlineDeepVariant,
    CallSomaticDeepSomatic,
    CallSomaticSVSeverus,
    DefaultFastPipeline,
    HolisticSleuth,
    PhaseAndHaplotagHiPhase,
    RunOpenVax,
)

# Inspect what the default fast pipeline schedules for any patient YAML:
pipe = DefaultFastPipeline.from_manifest("examples/pacbio_wgs_kinnex.yaml", output_uri="gs://my-bucket/COLO829", gpu=True)
for st in pipe.stages:
    print(f"{st.__class__.__name__:<26s} tool={st.tool:<22s} gpu={st.gpu_accelerated!s:<5s} stream={st.streaming_mode}")

# Or instantiate and tune individual typed stages directly:
align = AlignLongReads(preset="map-hifi", minibatch_size="2G", fast_bam_compression=True)
germline = CallGermlineDeepVariant(model_type="PACBIO", multi_gpu_shards=True)
somatic = CallSomaticDeepSomatic(model_type="PACBIO", multi_gpu_shards=True)
phase = PhaseAndHaplotagHiPhase()
sv = CallSomaticSVSeverus()
rna = AlignAndQuantLongRNA()
sleuth = HolisticSleuth()
openvax = RunOpenVax(preserve_isovar_topiary=True)
```

Power-user standalone subcommands (`magnetar preflight`, `magnetar finalize`, `magnetar sleuth`, `magnetar consensus`, `magnetar benchmark`, `magnetar intake`, `magnetar doctor`) remain available whenever you want to re-run or inspect a single phase independently — see **[docs/dsl.md](docs/dsl.md)**.

## Installation

```bash
pip install magnetar                  # zero core dependencies (pure Python stdlib)
pip install "magnetar[runplz]"        # adds runplz>=5.0.0 cloud/HPC execution
pip install "magnetar[sleuth]"        # adds pirlygenes>=6.5.0 biological gene panels
```

## License

Apache License 2.0. See [LICENSE](LICENSE).
