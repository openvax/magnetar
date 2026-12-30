# Magnetar

[![CI](https://github.com/openvax/magnetar/actions/workflows/checks.yml/badge.svg?branch=main)](https://github.com/openvax/magnetar/actions/workflows/checks.yml)
[![Docs](https://img.shields.io/badge/docs-guides-blue)](docs/index.md)
[![Zero core dependencies](https://img.shields.io/badge/core%20deps-stdlib%20only-brightgreen)](https://github.com/openvax/magnetar/blob/main/pyproject.toml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](https://github.com/openvax/magnetar/blob/main/LICENSE)

Multi-modality cancer NGS pipeline from [OpenVax](https://github.com/openvax) for turning raw DNA and RNA sequencing data in local storage or cloud buckets into quality-checked inputs and vaccine rankings for [`vaxrank`](https://github.com/openvax/vaxrank) (vaccine peptide ranking), [`isovar`](https://github.com/openvax/isovar) (RNA-supported mutant protein assembly), and [`topiary`](https://github.com/openvax/topiary) (MHC epitope prediction). All remote execution compiles to a single backend, [`runplz`](https://github.com/pirl-unc/runplz) (`>=5.30.0`), supporting Slurm HPC (Apptainer/Singularity), GCP, Modal, NVIDIA Brev, AWS, SSH, and local execution.

> **Speed target:** Process paired tumor/normal WGS plus tumor RNA from cloud object storage (`gs://`, `s3://`, `r2://`) through alignment, somatic SNV/indel/SV calling, RNA quantification, copy-number/clonality/HLA profiling, holistic QC, and `vaxrank` ranking in **under 60 minutes on GPU**. See the **[Living Technical Report & Benchmarks (`docs/benchmarks.md`)](docs/benchmarks.md)** for dated, version-stamped COLO829 measurements across CRAM v3.1, Parakeet CN/clonality, and Vaxrank 4.0 Parquet v2 runs.

---

## Installation

Core `magnetar` uses only the Python 3.11+ standard library. Optional extras declare exact minimum floors in [`pyproject.toml`](pyproject.toml):

```bash
pip install magnetar                  # Python >= 3.11, stdlib-only core
pip install "magnetar[runplz]"        # adds runplz>=5.30.0 for cloud/HPC execution
pip install "magnetar[vaxrank]"       # adds vaxrank>=4.0.0 for downstream ranking
pip install "magnetar[sleuth]"        # adds pirlygenes biological gene panels
```

---

## Your First 5 Minutes (No Cloud Spend)

Start with a dry run on the bundled PacBio HiFi WGS + Kinnex RNA example manifest ([`examples/pacbio_wgs_kinnex.yaml`](examples/pacbio_wgs_kinnex.yaml)) to inspect the resolved stages, container images, and commands before launching compute:

```bash
# 1. Check local binaries and optional companions
magnetar doctor

# 2. Dry-run through the preset runner (writes magnetar_plan.json + magnetar_pipeline.py)
magnetar run --manifest examples/pacbio_wgs_kinnex.yaml --gpu --dry-run -o ./pacbio_plan

# 3. Compile a portable WorkflowSpec and inspect every resolved image & command
magnetar workflow build --manifest examples/pacbio_wgs_kinnex.yaml --gpu -o ./pacbio_wf
magnetar tools --workflow ./pacbio_wf/workflow_spec.json
```

Or inspect the typed pipeline directly in Python:

```python
from magnetar.stages import DefaultFastPipeline

pipe = DefaultFastPipeline.from_manifest(
    "examples/pacbio_wgs_kinnex.yaml",
    output_uri="gs://my-bucket/PT01",
    gpu=True,
)
for st in pipe.stages:
    print(f"{st.__class__.__name__:<26s} tool={st.tool:<22s} gpu={st.gpu_accelerated!s:<5s} stream={st.streaming_mode}")
```

---

## Which Command Should I Use?

| Goal | Command | Spends cloud? |
|---|---|---|
| **Plan or run locally / single worker** | `magnetar run --manifest patient.yaml --gpu [--dry-run] -o ./out` | Only on remote `--backend` |
| **Compile a multi-modality Slurm / GCP / Modal DAG** | `magnetar workflow build --manifest patient.yaml --profile site.yaml -o ./wf` | Only with `--submit` |
| **Run the sharded multi-wave GCP pipeline** | `magnetar cloud launch --manifest patient.yaml --project P --subnet S --storage gs://...` | Yes (`plan`/`fixture` spend $0) |
| **Local zero-spend cloud smoke fixture** | `magnetar cloud run fixture --directory ./smoke --image magnetar-smoke:local` | No |
| **Post-process finished NGS outputs into Vaxrank** | `magnetar finalize ./out --manifest patient.yaml --run-vaxrank` | No |

Both `magnetar cloud run` and `magnetar cloud launch` default to `--pipeline-profile auto` (balanced 6-shard `ultra` DAG for full WGS; `--pipeline-profile legacy` remains available for parity). See **[`docs/cli.md`](docs/cli.md)** for the complete CLI guide and environment variables, and [`benchmarks/colo829.py`](benchmarks/colo829.py) + [`docs/colo829-recipe.md`](docs/colo829-recipe.md) to reproduce the public COLO829 benchmark.

---

## Supported Modalities & Artifacts

- **DNA (short and long read):** Illumina WES/WGS (`Parabricks` GPU / `bwa-mem2` + `DeepSomatic` GPU + `Manta`), PacBio HiFi WGS (`minimap2` preserving `MM`/`ML` modification tags + `DeepVariant`/`DeepSomatic` GPU + `LongPhase`/`HiPhase` + `Severus`), and ONT R10.4.1 WGS (`minimap2` + `ClairS` GPU + `Severus`).
- **RNA (bulk, single-cell, and TIL V(D)J):** Illumina bulk (`STAR` + `Arriba -d` + `piscem`), PacBio Kinnex / ONT bulk (`minimap2` + `oarfish`/`spearfish` + `pbfusion`), 10x Illumina scRNA (`simpleaf` / `STARsolo` + `cellsnp-lite`), PacBio Kinnex scRNA (`skera` -> `isoseq` + `oarfish` + `longcallR`), and 10x 5' TIL V(D)J/GEX -> [`tcrsift`](https://github.com/pirl-unc/tcrsift).
- **Curated outputs:** `magnetar_manifest.json`, `vaxrank_inputs.json`, `vaxrank_input_manifest.json` (`vaxrank.input_manifest.v1`), `purity_evidence.json` (`openvax2.purity_evidence.v1`), and optional `sleuth/` and `benchmark/` reports. Transient scratch directories are excluded from curated publication.
- **Example manifests:** [`examples/pacbio_wgs_kinnex.yaml`](examples/pacbio_wgs_kinnex.yaml), [`examples/illumina_wes_rna.yaml`](examples/illumina_wes_rna.yaml), and [`examples/multisite_multimodal.yaml`](examples/multisite_multimodal.yaml).

---

## Documentation

| Guide | What it covers |
|---|---|
| **[Documentation Hub (`docs/index.md`)](docs/index.md)** | Architecture overview, ecosystem split (`openvax`, `magnetar`, `runplz >= 5.30.0`), and guide index |
| **[CLI Guide (`docs/cli.md`)](docs/cli.md)** | Which command to use, all subcommands by stage, quickstart recipes, and `CloudExecutionPolicy` env vars |
| **[Patient Manifests & Preflight (`docs/manifests.md`)](docs/manifests.md)** | YAML schema, specimen selection, mirrors, fingerprint panels, 10x/Kinnex kit inputs, and preflight checks |
| **[Workflow DSL & Backends (`docs/dsl.md`)](docs/dsl.md)** | `@task`/`@workflow`, `RuntimeProfile` YAML, external object binding, and `runplz >= 5.30.0` execution |
| **[Scheduling & Storage (`docs/execution-and-storage.md`)](docs/execution-and-storage.md)** | Sortable run IDs (`--run-name`), live progress console, worker handoffs, and storage retention |
| **[Curated Tools (`docs/tools.md`)](docs/tools.md)** & **[Stages (`docs/stages.md`)](docs/stages.md)** | Upstream tool catalog, container images, GPU support, and typed `Stage` reference |
| **[CRAM & uBAM Guide (`docs/cram-and-ubam.md`)](docs/cram-and-ubam.md)** | CRAM-native WGS edges and methylation-preserving (`MM`/`ML`) uBAM streaming |
| **[Holistic QC (`docs/sleuth.md`)](docs/sleuth.md)** & **[Clonality (`docs/clonality.md`)](docs/clonality.md)** | Sample-swap/TiN checks, [`pirlygenes`](https://github.com/pirl-unc/pirlygenes) lineage panels, [`trufflepig`](https://github.com/pirl-unc/trufflepig) deconvolution, and purity/CCF rules |
| **[Compatibility Matrix (`docs/compatibility.md`)](docs/compatibility.md)** | Canonical install floors (`pyproject.toml`), CI/worker pins, and `legacy`/`fast`/`ultra` profile comparison |
| **[Living Technical Report (`docs/benchmarks.md`)](docs/benchmarks.md)** | Version-stamped COLO829 timings, SV benchmarks, and engineering notes ([reproduction recipe](docs/colo829-recipe.md)) |

## License

Apache License 2.0. See [LICENSE](LICENSE).
