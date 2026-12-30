# Magnetar

[![CI](https://github.com/openvax/magnetar/actions/workflows/checks.yml/badge.svg?branch=main)](https://github.com/openvax/magnetar/actions/workflows/checks.yml)
[![Docs](https://img.shields.io/badge/docs-guides-blue)](docs/index.md)
[![Zero core dependencies](https://img.shields.io/badge/core%20deps-stdlib%20only-brightgreen)](https://github.com/openvax/magnetar/blob/main/pyproject.toml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](https://github.com/openvax/magnetar/blob/main/LICENSE)

Multi-modality cancer NGS pipeline from [OpenVax](https://github.com/openvax) for turning raw DNA and RNA sequencing data in local storage or cloud buckets into reconciled inputs for [`vaxrank`](https://github.com/openvax/vaxrank) (vaccine peptide ranking), [`isovar`](https://github.com/openvax/isovar) (RNA-supported mutant protein assembly), and [`topiary`](https://github.com/openvax/topiary) (MHC epitope prediction). All remote execution compiles to a single backend, [`runplz`](https://github.com/pirl-unc/runplz) (`>=5.28.2`), supporting Slurm HPC (Apptainer/Singularity), GCP, Modal, NVIDIA Brev, AWS, Google Colab, SSH, and local execution.

## Mission & Speed Target

> **Engineering target:** Process paired ~30x normal / ~60x tumor WGS plus tumor RNA (short or long read) from cloud object storage (`gs://`, `s3://`, `r2://`) through QC, germline/somatic SNV/indel/SV calling, RNA quantification, HLA typing, and `isovar` / `topiary` / `vaxrank` vaccine ranking in **under 60 minutes on GPU**, publishing only final curated artifacts back to the result bucket.

See the **[Living Benchmark Report (`docs/benchmarks.md`)](docs/benchmarks.md)** for dated, version-stamped measurements across completed runs (`v7`, Dec 19 T4, Dec 20 two-H100), failed/incomplete traces (Dec 23 `r13` 4-shard `ultra`), and re-scored structural-variant benchmarks, keeping engineering targets distinct from verified end-to-end results.

## Entry Points: Planning, Inspection, Local Fixtures, and Cloud Execution

Start with a dry run to inspect the selected assays and callers before allocating compute.

| Workflow | Command / API | Spends cloud? | What it does |
|---|---|---|---|
| **General preset runner (plan)** | `magnetar run --manifest examples/pacbio_wgs_kinnex.yaml --gpu --dry-run -o ./out` | No | Validates manifest, expands inputs (including PacBio uBAMs), writes `magnetar_plan.json` and `magnetar_pipeline.py` without executing tools |
| **General preset runner (execute)** | `magnetar run --manifest patient.yaml --gpu --run-vaxrank -o gs://my-bucket/PT01` | Yes (remote backends) | Executes planned stages via `runplz`, runs holistic QC (`sleuth`), assembles `vaxrank_inputs.json` (and `vaxrank_input_manifest.json` when combining direct VCF/BAM with translated fusions), and optionally invokes Vaxrank |
| **Typed Python inspection** | `DefaultFastPipeline.from_manifest("examples/pacbio_wgs_kinnex.yaml", ...)` | No | Pure-Python inspection of selected typed `Stage` classes, GPU flags, and streaming modes; does not submit jobs |
| **Compiled workflow (`WorkflowSpec`)** | `magnetar workflow build --manifest examples/pacbio_wgs_kinnex.yaml --gpu -o ./plan` then `magnetar tools --workflow ./plan/workflow_spec.json` | No (`build`); Yes (`submit`) | Compiles a portable `WorkflowSpec` JSON + `runplz` driver bound to an explicit `RuntimeProfile` YAML (`--profile`) |
| **Local cloud-pipeline smoke fixture** | `magnetar cloud run fixture --directory "$dir" --image magnetar-smoke:local` | No | Runs isolated local alignment, read reset, indexing, tag preservation (`MM`/`ML`), and handoff integrity checks without GPU callers |
| **Multi-wave cloud pipeline** | `magnetar cloud run plan --manifest patient.yaml ...` and `magnetar cloud launch --manifest patient.yaml ...` (both default to `--pipeline-profile auto`, which schedules the balanced 6-shard `ultra` DAG automatically) | No (`plan`); Yes (`probe`, `full`, `launch`) | General-purpose patient-agnostic multi-wave PacBio/WGS/RNA cloud engine; scheduler selects balanced 6-shard execution by default (`--pipeline-profile legacy` remains available for parity). Standalone COLO829 benchmark script lives in `benchmarks/colo829.py`. |

Standalone post-NGS subcommands (`magnetar preflight`, `magnetar finalize`, `magnetar assemble`, `magnetar sleuth`, `magnetar consensus`, `magnetar benchmark`, `magnetar purity`, `magnetar intake`, `magnetar doctor`) operate on local or staged outputs without launching compute clusters.

## Supported Modalities & Input Requirements

- **DNA (short and long read)**: Illumina WES/WGS (`Parabricks` GPU / `bwa-mem2` + `DeepSomatic` GPU + `Manta`), PacBio HiFi WGS (`minimap2` preserving `MM`/`ML` modification tags + `DeepVariant`/`DeepSomatic` GPU + `HiPhase` + `Severus`), and ONT R10.4.1 WGS (`minimap2` + `ClairS` GPU + `Severus`).
- **RNA (bulk, single-cell, and TIL V(D)J)**: Illumina bulk (`STAR` + `Arriba -d` + `piscem`), PacBio Kinnex / ONT bulk (`minimap2` + `oarfish` + `pbfusion`), 10x Illumina scRNA (`simpleaf` / `STARsolo` + `cellsnp-lite`), PacBio Kinnex scRNA (`skera` -> `isoseq` + `oarfish` + `longcallR`), and 10x 5' TIL V(D)J/GEX -> [`tcrsift`](https://github.com/pirl-unc/tcrsift).
- **Specimen & format rules**: Declare `role` (`tumor` / `normal`), `specimen_type`, `platform`, `assay`, and input paths (`r1`/`r2` FASTQs, `bam`, `cram`, or `ubam`; set `realign: true` when resetting aligned BAM/CRAM inputs). Cross-patient inputs raise `CrossPatientError`.
- **Expected curated artifacts**: `magnetar_manifest.json` (stage statuses and committed outputs), `vaxrank_inputs.json` (assembled inputs and flags), `vaxrank_input_manifest.json` (`vaxrank.input_manifest.v1` emitted automatically when direct VCF/BAM inputs coexist with translated fusion tables), `purity_evidence.json` (`openvax2.purity_evidence.v1`), and optional `sleuth/` and `benchmark/` reports. Scratch `_work/` and `_staging/` directories are excluded from curated publication.
- **Pre-run and failure checks**: Run `magnetar preflight --manifest patient.yaml` (validates paired FASTQs, BGZF EOF, headers, and build alignment) and `magnetar doctor` before executing; stage failures propagate non-zero exit status and stop downstream ranking.

## Non-Spending Quickstart Examples

### 1. Plan & Inspect the PacBio HiFi WGS + Kinnex Example ([`examples/pacbio_wgs_kinnex.yaml`](examples/pacbio_wgs_kinnex.yaml))

```bash
# 1. Dry-run through the general preset runner (writes magnetar_plan.json + magnetar_pipeline.py; no compute spent)
magnetar run --manifest examples/pacbio_wgs_kinnex.yaml --gpu --dry-run -o ./pacbio_plan

# 2. Compile a portable WorkflowSpec and inspect resolved images/commands
magnetar workflow build --manifest examples/pacbio_wgs_kinnex.yaml --gpu -o ./pacbio_wf
magnetar tools --workflow ./pacbio_wf/workflow_spec.json
```

Replace the placeholder `gs://my-bucket/...` URIs in [`examples/pacbio_wgs_kinnex.yaml`](examples/pacbio_wgs_kinnex.yaml) with reachable inputs before omitting `--dry-run`. To reproduce the COLO829 benchmark on real public inputs instead, use the standalone script [`benchmarks/colo829.py`](benchmarks/colo829.py) with [`benchmarks/colo829-gdc-v49.yaml`](benchmarks/colo829-gdc-v49.yaml) and follow [`docs/colo829-recipe.md`](docs/colo829-recipe.md).

For an expected tumor fraction or diagnosis, add `--suspected-purity 0.4`
or `--suspected-cancer-type melanoma` to `magnetar run`. These are QC
comparisons. Use `--tumor-purity` to supply a measured fraction. Use `--specimen-id`, `--site` or
`--timepoint` with `run` or `finalize` to select a unique tumor collection.
For example, `magnetar run --manifest examples/multisite_multimodal.yaml --timepoint baseline --dry-run -o ./baseline`
shows the selected primary biopsy and lists the assays excluded by the preset. The preset chooses DNA and RNA
tools separately, so HiFi DNA can accompany Illumina bulk RNA.

For paired 10x libraries, give the GEX and V(D)J assays the same
`aliquot_id` and mount the `simpleaf_index` and `vdj_reference` directories on
the workers. The [progression sample](examples/multisite_multimodal.yaml)
shows the fields. Use a simpleaf index with a two-column transcript-to-gene
map. TCRsift prioritization needs expression from the same cell population.
Use `workflow build` to plan multiple libraries together.

To screen the tumor and normal before somatic calling, supply a small
common-SNP panel matching the reference with `--fingerprint-panel-vcf`.
The preset writes `alignment_qc.json` and stops if fewer than five sites
have comparable variant genotypes or concordance is below 75%. These are
screening thresholds. Review borderline results and the number of sites
compared. Without a panel, the paired DNA fingerprint is unassessed.
The specimen report in `sleuth/` shows the recorded and inferred values
together. With Trufflepig it includes RNA purity confidence and available
cell fractions. RNA purity requires explicit opt-in for use as a DNA proxy.

For a human bulk RNA manifest, automatic planning includes Trufflepig.
Use `--skip-tools trufflepig` to omit decomposition. Automatic planning
keeps whole-genome or exome calls enabled for manifest DNA alignments in
object storage. To work only on the HLA regions and RNA, select the
`mhc-rna` preset explicitly.

Single-cell RNA is handled separately. For raw Kinnex arrays, provide
`--kinnex-adapters`, `--isoseq-primers` and `--barcode-whitelist`.
The preset reports missing kit resources during planning. It keeps
cell-level matrices separate from bulk gene expression.

For paired GRCh38 HiFi WGS, both the preset and the compiled workflow
run T1K and pb-StarPhase on normal DNA. For local typing install
`magnetar[hla]` and the toolchain for samtools, git, make, Perl and C++.
The pinned pb-StarPhase executable needs Linux x86-64. Review
`hla_concordance.json` if either caller is uncertain or disagrees. Tumor allele dropout alone cannot
establish HLA loss. Install `magnetar[vaxrank]` on the driver for ranking.
Supply a complete `--worker-image` when the preset needs external binaries
such as DeepSomatic, HiPhase and pbfusion on GCP. A dry run only builds the
plan. Each worker checks required commands before transferring the libraries.
The driver publishes verified results under an isolated run prefix after
postprocessing. Read `publication_receipt.json` for the exact destination.

Compiled workflows resolve object metadata during submission. In Python, call
`bind_external_inputs(worker_workflow(spec))` before rendering a driver that
uses external objects. Each worker stages its own files and checks their
identities. Keep reference indexes next to the corresponding data files,
including `.fa.fai`, `.bam.bai` and `.cram.crai`. Directory inputs such as a
STAR genome index still need a worker-visible filesystem.

### 2. Inspect Typed Stages in Python (No Submission)

```python
from magnetar.stages import DefaultFastPipeline

pipe = DefaultFastPipeline.from_manifest(
    "examples/pacbio_wgs_kinnex.yaml",
    output_uri="gs://my-bucket/COLO829",
    gpu=True,
)
for st in pipe.stages:
    print(f"{st.__class__.__name__:<26s} tool={st.tool:<22s} gpu={st.gpu_accelerated!s:<5s} stream={st.streaming_mode}")
```

### 3. Paired Illumina WES/WGS + Bulk RNA and Multi-Site Manifests

- [`examples/illumina_wes_rna.yaml`](examples/illumina_wes_rna.yaml): paired Illumina WES + bulk RNA with brace-expanded lane files (`L{001..004}`).
- [`examples/multisite_multimodal.yaml`](examples/multisite_multimodal.yaml): multi-site, longitudinal, multiple normals, short+long read, scRNA, and TIL V(D)J manifest.

## Documentation

| Guide | What it covers |
|---|---|
| **[Living Benchmarks (`docs/benchmarks.md`)](docs/benchmarks.md)** | Version-stamped COLO829 timings, failed `r13` trace, re-scored SV benchmarks, and historical `v7` baseline |
| **[Tool Versions & Compatibility (`docs/compatibility.md`)](docs/compatibility.md)** | Canonical install floors (`pyproject.toml`), CI pins, COLO829 worker pins, and `legacy`/`fast`/`ultra` profile DAG table |
| **[COLO829 Benchmark Recipe (`docs/colo829-recipe.md`)](docs/colo829-recipe.md)** | Local fixture, offline `plan`, profile differences (`legacy`/`fast`/`ultra`), GPU placement, and audit checks |
| **[Scheduling & Storage (`docs/execution-and-storage.md`)](docs/execution-and-storage.md)** | Sortable run IDs (`--run-name`), CLI status console, worker handoffs, and storage retention |
| **[Typed Stage & Tool Reference (`docs/stages.md`)](docs/stages.md)** | Generated reference for every typed `Stage` class and workflow registry image default |
| **[Curated Tool Catalog (`docs/tools.md`)](docs/tools.md)** | Upstream repos, papers/DOIs, containers, and GPU support |
| **[Patient Manifests & Preflight (`docs/manifests.md`)](docs/manifests.md)** | YAML schema, brace ranges, cloud globs, mirrors, multiple normals, and preflight checks |
| **[Holistic QC (`sleuth`) & Benchmarking (`docs/sleuth.md`)](docs/sleuth.md)** | Sample-swap/TiN checks, short-vs-long concordance, [`pirlygenes`](https://github.com/pirl-unc/pirlygenes) lineage panels, [`trufflepig`](https://github.com/pirl-unc/trufflepig) deconvolution, and truth scoring |
| **[CRAM & uBAM Guide (`docs/cram-and-ubam.md`)](docs/cram-and-ubam.md)** | CRAM-native WGS edges and methylation-preserving (`MM`/`ML`) uBAM streaming |
| **[Architecture & Legacy `openvax-v1` (`docs/index.md`)](docs/index.md)** | Ecosystem layout (`openvax`, `magnetar`, `runplz >= 5.28.2`) and legacy parity preset |
| **[Workflow DSL & Runtime Profiles (`docs/dsl.md`)](docs/dsl.md)** | `@task`/`@workflow`, `RuntimeProfile` YAML, and `runplz >= 5.28.2` primitives |

## Installation

Core `magnetar` uses only the Python 3.11+ standard library. Optional extras declare exact minimum floors in [`pyproject.toml`](pyproject.toml):

```bash
pip install magnetar                  # Python >= 3.11, stdlib-only core
pip install "magnetar[runplz]"        # adds runplz>=5.28.2 for cloud/HPC execution
pip install "magnetar[vaxrank]"       # adds vaxrank>=3.156.0 for downstream ranking
pip install "magnetar[sleuth]"        # adds pirlygenes biological gene panels
```

## License

Apache License 2.0. See [LICENSE](LICENSE).
